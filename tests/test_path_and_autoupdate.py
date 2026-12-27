from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, PROJECT_SRC)

from orbo.config import Config, get_paths
from orbo.detect import analyze_url_routes
from orbo.installers import install_local_path, install_route
from orbo.models import RouteCandidate, TrackedInstall, UpdateItem
from orbo.pathmgr import (
    MARKER_END,
    MARKER_START,
    detect_deb_extra_bin_dirs,
    ensure_manager_shell_env,
    ensure_path_entries,
    shell_env_for_manager,
)
from orbo.registry import Registry, utc_now_iso
from orbo.updater import _floating_source_url, update_installs


class TestPathAndShellConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fake_home = self.root / "home"
        self.fake_home.mkdir()
        self.old_env = {
            k: os.environ.get(k)
            for k in (
                "ORBO_CONFIG_DIR",
                "ORBO_DATA_DIR",
                "ORBO_STATE_DIR",
                "ORBO_CACHE_DIR",
                "ORBO_BIN_DIR",
                "ORBO_APPS_DIR",
                "HOME",
                "SHELL",
                "NO_COLOR",
            )
        }
        os.environ["HOME"] = str(self.fake_home)
        os.environ["SHELL"] = "/bin/bash"
        os.environ["ORBO_CONFIG_DIR"] = str(self.root / "cfg")
        os.environ["ORBO_DATA_DIR"] = str(self.root / "data")
        os.environ["ORBO_STATE_DIR"] = str(self.root / "state")
        os.environ["ORBO_CACHE_DIR"] = str(self.root / "cache")
        os.environ["ORBO_BIN_DIR"] = str(self.root / "bin")
        os.environ["ORBO_APPS_DIR"] = str(self.root / "apps")
        os.environ["NO_COLOR"] = "1"
        self.paths = get_paths()
        self.paths.ensure_dirs()
        self.reg = Registry(self.paths.db_file)

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_multi_dir_and_shell_hooks_share_single_idempotent_block(self) -> None:
        bashrc = self.fake_home / ".bashrc"
        bashrc.write_text("# user bashrc\n", encoding="utf-8")
        cfg = Config(npm_prefix=str(self.fake_home / ".npm-global"))

        r1 = ensure_manager_shell_env("cargo", self.paths, cfg, home=self.fake_home, path_env="/usr/bin:/bin")
        self.assertIn(str(bashrc), r1.modified_files)

        r2 = ensure_manager_shell_env("npm", self.paths, cfg, home=self.fake_home, path_env="/usr/bin:/bin")
        self.assertIn(str(bashrc), r2.modified_files)

        r3 = ensure_manager_shell_env("brew", self.paths, cfg, home=self.fake_home, path_env="/usr/bin:/bin")
        self.assertIn(str(bashrc), r3.modified_files)

        content = bashrc.read_text(encoding="utf-8")
        self.assertEqual(content.count(MARKER_START), 1)
        self.assertEqual(content.count(MARKER_END), 1)
        self.assertIn(str(self.fake_home / ".cargo" / "bin"), content)
        self.assertIn(str(self.fake_home / ".npm-global" / "bin"), content)
        self.assertIn("brew shellenv", content)

        # Re-running all three must be 100% idempotent
        for mgr in ("cargo", "npm", "brew"):
            rr = ensure_manager_shell_env(mgr, self.paths, cfg, home=self.fake_home, path_env="/usr/bin:/bin")
            self.assertEqual(rr.modified_files, [])
        self.assertEqual(bashrc.read_text(encoding="utf-8"), content)

    def test_skips_when_installer_already_configured_shell_rc(self) -> None:
        bashrc = self.fake_home / ".bashrc"
        bashrc.write_text(
            '# existing setup\n'
            '. "$HOME/.cargo/env"\n'
            'eval "$(/home/linuxbrew/.linuxbrew/bin/brew shellenv)"\n'
            'export PATH="$HOME/.local/bin:$PATH"\n',
            encoding="utf-8",
        )
        before = bashrc.read_text(encoding="utf-8")
        cfg = Config()

        for mgr in ("cargo", "brew"):
            res = ensure_manager_shell_env(mgr, self.paths, cfg, home=self.fake_home, path_env="/usr/bin:/bin")
            self.assertEqual(res.modified_files, [], f"should not duplicate {mgr}")

        local_bin = self.fake_home / ".local" / "bin"
        res_local = ensure_path_entries([local_bin], home=self.fake_home, path_env="/usr/bin:/bin")
        self.assertEqual(res_local.modified_files, [])
        self.assertEqual(bashrc.read_text(encoding="utf-8"), before)

    def test_fish_shell_config_writes_fish_syntax(self) -> None:
        os.environ["SHELL"] = "/usr/bin/fish"
        fish_rc = self.fake_home / ".config" / "fish" / "config.fish"
        cfg = Config()
        res = ensure_manager_shell_env("brew", self.paths, cfg, home=self.fake_home, path_env="/usr/bin:/bin")
        self.assertIn(str(fish_rc), res.modified_files)
        content = fish_rc.read_text(encoding="utf-8")
        self.assertIn("eval (/home/linuxbrew/.linuxbrew/bin/brew shellenv)", content)

    def test_shell_script_installer_auto_adds_new_bin_dir_only_if_script_did_not(self) -> None:
        bashrc = self.fake_home / ".bashrc"
        bashrc.write_text("# clean\n", encoding="utf-8")
        cfg = Config(auto_add_path=True)

        # Case 1: script installs into ~/bin and does NOT edit ~/.bashrc -> orbo adds ~/bin
        s1 = self.root / "install-tool1.sh"
        s1.write_text(
            "#!/bin/sh\n"
            f'mkdir -p "{self.fake_home}/bin"\n'
            f'printf "#!/bin/sh\\necho ok\\n" > "{self.fake_home}/bin/mytool1"\n'
            f'chmod +x "{self.fake_home}/bin/mytool1"\n',
            encoding="utf-8",
        )
        old_path = os.environ.get("PATH", "")
        try:
            os.environ["PATH"] = "/usr/bin:/bin"
            res1 = install_local_path(s1, self.paths, cfg, self.reg, allow_scripts=True)
            self.assertTrue(res1.ok, res1.reason)
            self.assertIn(str(self.fake_home / "bin"), bashrc.read_text(encoding="utf-8"))

            # Case 2: script installs into ~/.bun/bin AND edits ~/.bashrc itself -> orbo does NOT duplicate
            s2 = self.root / "install-tool2.sh"
            s2.write_text(
                "#!/bin/sh\n"
                f'mkdir -p "{self.fake_home}/.bun/bin"\n'
                f'printf "#!/bin/sh\\necho bun\\n" > "{self.fake_home}/.bun/bin/bun"\n'
                f'chmod +x "{self.fake_home}/.bun/bin/bun"\n'
                f'echo \'export PATH="$HOME/.bun/bin:$PATH"\' >> "{bashrc}"\n',
                encoding="utf-8",
            )
            res2 = install_local_path(s2, self.paths, cfg, self.reg, allow_scripts=True)
            self.assertTrue(res2.ok, res2.reason)
            content = bashrc.read_text(encoding="utf-8")
            self.assertEqual(content.count(".bun/bin"), 1)
        finally:
            os.environ["PATH"] = old_path

    def test_detect_deb_extra_bin_dirs_handles_opt_only_packages(self) -> None:
        opt_bin = self.root / "opt" / "vendor" / "bin"
        opt_bin.mkdir(parents=True)
        exe = opt_bin / "vcli"
        exe.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        os.chmod(exe, 0o755)

        fake_dpkg = subprocess.CompletedProcess([], 0, stdout=f"{opt_bin}\n{exe}\n", stderr="")
        with mock.patch("orbo.pathmgr.shutil.which", return_value="/usr/bin/dpkg"), \
             mock.patch("orbo.pathmgr.subprocess.run", return_value=fake_dpkg):
            extra = detect_deb_extra_bin_dirs("vendor-cli", path_env="/usr/bin:/bin")
        self.assertEqual(extra, [opt_bin])

        # If package also installs into /usr/bin, return empty list
        usr_bin_dir = self.root / "usr" / "bin"
        usr_bin_dir.mkdir(parents=True)
        usr_exe = usr_bin_dir / "vcli"
        usr_exe.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        os.chmod(usr_exe, 0o755)
        fake_dpkg2 = subprocess.CompletedProcess([], 0, stdout=f"{exe}\n{usr_exe}\n", stderr="")
        with mock.patch("orbo.pathmgr.shutil.which", return_value="/usr/bin/dpkg"), \
             mock.patch("orbo.pathmgr.subprocess.run", return_value=fake_dpkg2):
            extra2 = detect_deb_extra_bin_dirs("vendor-cli", path_env=f"{usr_bin_dir}:/usr/bin:/bin")
        self.assertEqual(extra2, [])


class TestLatestResolutionArchiveAndAutoUpdate(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fake_home = self.root / "home"
        self.fake_home.mkdir()
        self.old_env = {
            k: os.environ.get(k)
            for k in (
                "ORBO_CONFIG_DIR",
                "ORBO_DATA_DIR",
                "ORBO_STATE_DIR",
                "ORBO_CACHE_DIR",
                "ORBO_BIN_DIR",
                "ORBO_APPS_DIR",
                "HOME",
                "NO_COLOR",
            )
        }
        os.environ["HOME"] = str(self.fake_home)
        os.environ["ORBO_CONFIG_DIR"] = str(self.root / "cfg")
        os.environ["ORBO_DATA_DIR"] = str(self.root / "data")
        os.environ["ORBO_STATE_DIR"] = str(self.root / "state")
        os.environ["ORBO_CACHE_DIR"] = str(self.root / "cache")
        os.environ["ORBO_BIN_DIR"] = str(self.root / "bin")
        os.environ["ORBO_APPS_DIR"] = str(self.root / "apps")
        os.environ["NO_COLOR"] = "1"
        self.paths = get_paths()
        self.paths.ensure_dirs()
        self.reg = Registry(self.paths.db_file)

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_nodejs_url_resolves_latest_stable_unless_exact_version_pinned(self) -> None:
        cfg = Config()
        fake_index = [
            {"version": "v27.0.0-alpha.0.5.0", "lts": False, "files": ["linux-x64"]},
            {"version": "v26.15.1", "lts": "Lithium", "files": ["linux-x64", "linux-arm64"]},
            {"version": "v20.11.0", "lts": "Iron", "files": ["linux-x64", "linux-arm64"]},
        ]
        stale_url = "https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz"

        with mock.patch("orbo.detect.normalize_host_arch", return_value="x86_64"):
            cands, warnings = analyze_url_routes(
                stale_url,
                cfg,
                json_fetcher=lambda _u: fake_index,
                enabled_override={"archive"},
            )
            self.assertEqual(len(cands), 1)
            self.assertEqual(cands[0].version, "26.15.1")
            self.assertIn("v26.15.1", cands[0].target)
            self.assertEqual(cands[0].checksum_url, "https://nodejs.org/dist/v26.15.1/SHASUMS256.txt")
            self.assertEqual(cands[0].metadata.get("upstream_kind"), "nodejs")
            self.assertTrue(any("v26.15.1" in w and "--exact-version" in w for w in warnings))

            # Explicit pin honors exact v20.11.0
            pinned_cands, _ = analyze_url_routes(
                stale_url,
                cfg,
                exact_version=True,
                json_fetcher=lambda _u: fake_index,
                enabled_override={"archive"},
            )
            self.assertEqual(len(pinned_cands), 1)
            self.assertEqual(pinned_cands[0].version, "20.11.0")
            self.assertEqual(pinned_cands[0].target, stale_url)
            self.assertEqual(pinned_cands[0].metadata.get("pinned_version"), "20.11.0")

    def test_github_versioned_urls_upgrade_to_latest_unless_pinned(self) -> None:
        cfg = Config()
        seen_api_urls: list[str] = []

        def _fake_gh(url: str):
            seen_api_urls.append(url)
            tag = "v1.0.0" if "/tags/v1.0.0" in url else "v2.5.0"
            ver = tag.lstrip("v")
            return {
                "tag_name": tag,
                "assets": [
                    {
                        "name": f"demo-{ver}-x86_64.AppImage",
                        "browser_download_url": f"https://github.com/org/demo/releases/download/{tag}/demo-{ver}-x86_64.AppImage",
                    },
                    {
                        "name": f"demo_{ver}_amd64.deb",
                        "browser_download_url": f"https://github.com/org/demo/releases/download/{tag}/demo_{ver}_amd64.deb",
                    },
                ],
            }

        with mock.patch("orbo.detect.normalize_host_arch", return_value="x86_64"):
            # Release download URL defaults to latest matching manager (.AppImage)
            cands, warns = analyze_url_routes(
                "https://github.com/org/demo/releases/download/v1.0.0/demo-1.0.0-x86_64.AppImage",
                cfg,
                json_fetcher=_fake_gh,
                enabled_override={"appimage", "deb"},
            )
            self.assertEqual(len(cands), 1)
            self.assertEqual(cands[0].manager, "appimage")
            self.assertEqual(cands[0].version, "2.5.0")
            self.assertTrue(any("v2.5.0" in w for w in warns))

            # Release tag URL with exact_version=True honors v1.0.0 and pins it
            cands_pin, _ = analyze_url_routes(
                "https://github.com/org/demo/releases/tag/v1.0.0",
                cfg,
                exact_version=True,
                json_fetcher=_fake_gh,
                enabled_override={"appimage", "deb"},
            )
            self.assertTrue(all(c.version == "1.0.0" for c in cands_pin))
            self.assertTrue(all(c.metadata.get("pinned_version") == "1.0.0" for c in cands_pin))

    def test_archive_extract_preserves_bin_symlinks_and_cleans_stale_links(self) -> None:
        # Build a Node-like tarball with bin/node, symlink bin/npm -> ../lib/node_modules/npm/bin/npm-cli.js,
        # plus internal lib/node_modules/npm/bin/npm.cmd that MUST NOT be linked.
        tar_path = self.root / "node-v26.15.1-linux-x64.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            def _add_file(name: str, data: bytes, mode: int = 0o755) -> None:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = mode
                tf.addfile(info, io.BytesIO(data))

            _add_file("node-v26.15.1-linux-x64/bin/node", b"#!/bin/sh\necho v26.15.1\n")
            _add_file("node-v26.15.1-linux-x64/lib/node_modules/npm/bin/npm-cli.js", b"#!/bin/sh\necho npm-cli\n")
            _add_file("node-v26.15.1-linux-x64/lib/node_modules/npm/bin/npm.cmd", b"@echo off\n")
            _add_file("node-v26.15.1-linux-x64/lib/node_modules/npm/bin/npm", b"#!/bin/sh\necho wrong-wrapper\n")

            sym = tarfile.TarInfo("node-v26.15.1-linux-x64/bin/npm")
            sym.type = tarfile.SYMTYPE
            sym.linkname = "../lib/node_modules/npm/bin/npm-cli.js"
            tf.addfile(sym)

        # Seed a stale old record with a junk symlink in bin_dir to verify upgrade cleanup
        stale_link = self.paths.bin_dir / "npm.cmd"
        stale_target = self.paths.managed_apps_dir / "node" / "lib" / "npm.cmd"
        self.paths.bin_dir.mkdir(parents=True, exist_ok=True)
        os.symlink(str(stale_target), str(stale_link))
        now = utc_now_iso()
        self.reg.upsert_install(
            TrackedInstall(
                id="node-old",
                name="node",
                version="20.11.0",
                manager="archive",
                install_kind="archive",
                source="https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz",
                source_url="https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz",
                package_name="node",
                install_path=str(self.paths.managed_apps_dir / "node"),
                bin_paths=[str(self.paths.bin_dir / "node"), str(stale_link)],
                aliases=["node"],
                source_sha256="a" * 64,
                installed_at=now,
                updated_at=now,
            )
        )

        cfg = Config(auto_add_path=False)
        res = install_local_path(tar_path, self.paths, cfg, self.reg, name_override="node")
        self.assertTrue(res.ok, res.reason)
        linked_names = sorted(Path(p).name for p in res.bin_paths)
        self.assertEqual(linked_names, ["node", "npm"])
        # Verify bin/npm symlink points to apps/node/bin/npm (NOT lib/node_modules/...)
        self.assertEqual(
            os.readlink(self.paths.bin_dir / "npm"),
            str(self.paths.managed_apps_dir / "node" / "bin" / "npm"),
        )
        # Verify stale npm.cmd symlink was cleaned up automatically
        self.assertFalse(stale_link.is_symlink())

    def test_updater_floats_legacy_nodejs_url_and_respects_pinned_version(self) -> None:
        now = utc_now_iso()
        legacy_node = TrackedInstall(
            id="node-legacy",
            name="node",
            version="20.11.0",
            manager="archive",
            install_kind="archive",
            source="https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz",
            source_url="https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz",
            package_name="node",
            install_path=None,
            bin_paths=[],
            aliases=["node"],
            source_sha256="a" * 64,
            installed_at=now,
            updated_at=now,
            metadata={},
        )
        self.assertEqual(_floating_source_url(legacy_node), "https://nodejs.org/dist/latest/")

        # Pinned record is skipped unless force_unpin=True
        pinned_node = TrackedInstall(
            id="node-pinned",
            name="node",
            version="20.11.0",
            manager="archive",
            install_kind="archive",
            source="https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz",
            source_url="https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz",
            package_name="node",
            install_path=None,
            bin_paths=[],
            aliases=["node"],
            source_sha256="a" * 64,
            installed_at=now,
            updated_at=now,
            metadata={"pinned_version": "20.11.0"},
        )
        cfg = Config(verify_before_update=False)
        items = update_installs([pinned_node], self.paths, cfg, self.reg, dry_run=True)
        self.assertEqual(items[0].status, "up_to_date")
        self.assertIn("pinned at version 20.11.0", items[0].message)

    def test_npm_install_uses_latest_and_auto_updates_orbo_managed_node_on_ebadengine(self) -> None:
        now = utc_now_iso()
        self.reg.upsert_install(
            TrackedInstall(
                id="node-811e7f",
                name="node",
                version="20.11.0",
                manager="archive",
                install_kind="archive",
                source="https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz",
                source_url="https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz",
                package_name="node",
                install_path=str(self.paths.managed_apps_dir / "node"),
                bin_paths=[],
                aliases=["node"],
                source_sha256="a" * 64,
                installed_at=now,
                updated_at=now,
            )
        )
        # Seed recent cache entry so proactive check is skipped and reactive EBADENGINE path is exercised
        cache_file = self.paths.cache_dir / "runtime_autoupdate.json"
        cache_file.write_text(json.dumps({"node-811e7f": 9999999999.0}), encoding="utf-8")

        cfg = Config(auto_add_path=False, auto_update=True)
        route = RouteCandidate(
            manager="npm",
            kind="manager_pkg",
            target="cf",
            score=95,
            label="npm install -g cf",
            reason="npm",
            package_name="cf",
        )

        npm_calls: list[list[str]] = []

        def _fake_run(cmd, **_kw):
            npm_calls.append(list(cmd))
            if len(npm_calls) == 1:
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout="",
                    stderr="npm error code EBADENGINE\nnpm error required: { node: '>=22.19.0' }, current: { node: 'v20.11.0' }",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="added 1 package", stderr="")

        fake_update_item = UpdateItem(
            install_id="node-811e7f",
            name="node",
            manager="archive",
            status="updated",
            old_version="20.11.0",
            new_version="26.15.1",
            message="Updated 'node' (20.11.0 -> 26.15.1).",
        )

        with mock.patch("orbo.installers._run_cmd", side_effect=_fake_run), \
             mock.patch("orbo.updater.update_installs", return_value=[fake_update_item]) as upd_mock:
            res = install_route(route, self.paths, cfg, self.reg, source_url="https://www.npmjs.com/package/cf")

        self.assertTrue(res.ok, res.reason)
        self.assertEqual(len(npm_calls), 2)
        # Always requests @latest unless pinned
        self.assertEqual(npm_calls[0][-1], "cf@latest")
        upd_mock.assert_called_once()
        self.assertTrue(any("20.11.0 -> 26.15.1" in inst for inst in res.instructions))


if __name__ == "__main__":
    unittest.main()
