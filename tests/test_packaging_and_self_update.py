"""Tests for packaging (.deb, .pyz, .whl, APT repo, install.sh) and deb/APT/zipapp/pip self-update."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "packaging") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "packaging"))

import build_apt_repo
import build_release
from orbo import __version__
from orbo.config import Config, get_paths
from orbo.updater import ORBO_UPSTREAM_GIT_URL, self_update_orbo


class TestPackagingAndAptRepo(unittest.TestCase):
    def test_build_release_deb_pyz_wheel_sha256_and_apt_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            dist = tpath / "dist"
            apt_dir = tpath / "apt"

            rc = build_release.main(["--out-dir", str(dist)])
            self.assertEqual(rc, 0)

            deb = dist / f"orbo_{__version__}_all.deb"
            pyz = dist / f"orbo-{__version__}.pyz"
            whl = dist / f"orbo-{__version__}-py3-none-any.whl"
            sdist = dist / f"orbo-{__version__}.tar.gz"
            sums = dist / "SHA256SUMS"
            self.assertTrue(deb.is_file())
            self.assertTrue(pyz.is_file())
            self.assertTrue(whl.is_file())
            self.assertTrue(sdist.is_file())
            self.assertTrue(sums.is_file())

            # Inspect built .deb control & contents
            ctrl = subprocess.run(["dpkg-deb", "-f", str(deb)], check=True, capture_output=True, text=True).stdout
            self.assertIn("Package: orbo", ctrl)
            self.assertIn(f"Version: {__version__}", ctrl)
            self.assertIn("python3 (>= 3.11)", ctrl)

            contents = subprocess.run(["dpkg-deb", "-c", str(deb)], check=True, capture_output=True, text=True).stdout
            self.assertIn("./usr/bin/orbo", contents)
            self.assertIn("./usr/lib/python3/dist-packages/orbo/cli.py", contents)
            self.assertIn("./usr/share/bash-completion/completions/orbo", contents)
            self.assertIn("./usr/share/zsh/vendor-completions/_orbo", contents)
            self.assertIn("./usr/share/fish/vendor_completions.d/orbo.fish", contents)

            # Execute built single-file .pyz zipapp directly
            pyz_ver = subprocess.run([sys.executable, str(pyz), "--version"], check=True, capture_output=True, text=True)
            self.assertIn(__version__, pyz_ver.stdout)
            pyz_comp = subprocess.run([sys.executable, str(pyz), "completions", "bash"], check=True, capture_output=True, text=True)
            self.assertIn("_orbo_completions", pyz_comp.stdout)

            # Verify SHA256SUMS matches every built file
            for line in sums.read_text(encoding="utf-8").splitlines():
                h, fname = line.split()
                actual = hashlib.sha256((dist / fname).read_bytes()).hexdigest()
                self.assertEqual(actual, h)

            # Build static APT repo (and GPG-sign if gpg is installed)
            gpg_key = None
            gpg_home = tpath / "gnupg"
            env_gpg = dict(os.environ)
            if shutil.which("gpg"):
                gpg_home.mkdir(mode=0o700)
                env_gpg["GNUPGHOME"] = str(gpg_home)
                batch = (
                    "%echo Generating test key\n"
                    "%no-protection\n"
                    "Key-Type: RSA\n"
                    "Key-Length: 2048\n"
                    "Name-Real: Orbo Test Signer\n"
                    "Name-Email: test@example.invalid\n"
                    "Expire-Date: 1d\n"
                    "%commit\n"
                )
                proc_g = subprocess.run(
                    ["gpg", "--batch", "--gen-key"],
                    input=batch,
                    text=True,
                    env=env_gpg,
                    capture_output=True,
                )
                if proc_g.returncode == 0:
                    fpr_out = subprocess.run(
                        ["gpg", "--list-secret-keys", "--with-colons"],
                        text=True,
                        env=env_gpg,
                        capture_output=True,
                        check=True,
                    ).stdout
                    for gline in fpr_out.splitlines():
                        if gline.startswith("fpr:"):
                            gpg_key = gline.split(":")[9]
                            break

            with mock.patch.dict(os.environ, env_gpg, clear=False):
                build_apt_repo.build_apt_repo([deb], apt_dir, gpg_key=gpg_key)

            self.assertTrue((apt_dir / "pool" / "main" / "o" / "orbo" / deb.name).is_file())
            for arch in ("all", "amd64", "arm64"):
                pkg_idx = apt_dir / "dists" / "stable" / "main" / f"binary-{arch}" / "Packages"
                self.assertTrue(pkg_idx.is_file())
                self.assertIn(f"pool/main/o/orbo/{deb.name}", pkg_idx.read_text(encoding="utf-8"))
                self.assertTrue(pkg_idx.with_name("Packages.gz").is_file())
            rel_txt = (apt_dir / "dists" / "stable" / "Release").read_text(encoding="utf-8")
            self.assertIn("SHA256:", rel_txt)
            setup_sh = (apt_dir / "setup.sh").read_text(encoding="utf-8")
            self.assertIn("Types: deb", setup_sh)

            if gpg_key:
                self.assertTrue((apt_dir / "dists" / "stable" / "Release.gpg").is_file())
                self.assertTrue((apt_dir / "dists" / "stable" / "InRelease").is_file())
                self.assertTrue((apt_dir / "orbo-archive-keyring.gpg").is_file())
                vproc = subprocess.run(
                    ["gpg", "--verify", str(apt_dir / "dists" / "stable" / "Release.gpg"), str(apt_dir / "dists" / "stable" / "Release")],
                    env=env_gpg,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(vproc.returncode, 0, vproc.stderr)

    def test_install_sh_syntax_help_and_local_zipapp(self) -> None:
        install_sh = REPO_ROOT / "install.sh"
        syn = subprocess.run(["bash", "-n", str(install_sh)], capture_output=True, text=True)
        self.assertEqual(syn.returncode, 0, syn.stderr)
        hlp = subprocess.run(["bash", str(install_sh), "--help"], capture_output=True, text=True)
        self.assertEqual(hlp.returncode, 0)
        self.assertIn("--deb", hlp.stdout)
        self.assertIn("--pip", hlp.stdout)
        self.assertIn("--zipapp", hlp.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bin"
            env = {**os.environ, "HOME": tmp, "ORBO_BIN_DIR": str(bdir)}
            inst = subprocess.run(
                ["bash", str(install_sh), "--zipapp", "--bin-dir", str(bdir)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(inst.returncode, 0, inst.stderr)
            target = bdir / "orbo"
            self.assertTrue(target.is_file() and os.access(target, os.X_OK))
            ver = subprocess.run([str(target), "--version"], capture_output=True, text=True)
            self.assertEqual(ver.returncode, 0, ver.stderr)
            self.assertIn(__version__, ver.stdout)


class TestSelfUpdateChannels(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_env = {k: os.environ.get(k) for k in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "ORBO_BIN_DIR", "ORBO_APPS_DIR")}
        os.environ["HOME"] = str(self.root)
        os.environ["XDG_CONFIG_HOME"] = str(self.root / ".config")
        os.environ["XDG_DATA_HOME"] = str(self.root / ".local/share")
        os.environ["XDG_STATE_HOME"] = str(self.root / ".local/state")
        os.environ["XDG_CACHE_HOME"] = str(self.root / ".cache")
        os.environ["ORBO_BIN_DIR"] = str(self.root / ".local/bin")
        os.environ["ORBO_APPS_DIR"] = str(self.root / "Applications")
        self.paths = get_paths()
        self.paths.ensure_dirs()
        self.cfg = Config()

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_self_update_apt_repo_and_deb_asset_and_no_sudo(self) -> None:
        ran: list[list[str]] = []

        def _ok_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            ran.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        # 1. Configured APT repo respects no_sudo
        blocked = self_update_orbo(
            self.paths,
            self.cfg,
            no_sudo=True,
            use_source_dir=False,
            deb_installed_override=True,
            apt_candidate_override="9.9.9",
            json_fetcher=lambda _u: {"tag_name": "v9.9.9"},
        )
        self.assertEqual(blocked.status, "failed")
        self.assertIn("apt-get install --only-upgrade", blocked.suggestion or "")

        # 2. Configured APT repo dry-run + real upgrade (mocking root or sudo)
        with mock.patch("orbo.updater.sudo_prefix", return_value=["sudo"]):
            dry_apt = self_update_orbo(
                self.paths,
                self.cfg,
                dry_run=True,
                use_source_dir=False,
                deb_installed_override=True,
                apt_candidate_override="9.9.9",
                json_fetcher=lambda _u: {"tag_name": "v9.9.9"},
            )
            self.assertEqual(dry_apt.status, "updated")
            self.assertEqual(dry_apt.manager, "apt")

            real_apt = self_update_orbo(
                self.paths,
                self.cfg,
                dry_run=False,
                use_source_dir=False,
                deb_installed_override=True,
                apt_candidate_override="9.9.9",
                cmd_runner=_ok_runner,
                which_fn=lambda b: f"/usr/bin/{b}" if b == "apt-get" else None,
                json_fetcher=lambda _u: {"tag_name": "v9.9.9"},
            )
            self.assertEqual(real_apt.status, "updated")
            self.assertEqual(real_apt.manager, "apt")
            self.assertIn(["sudo", "/usr/bin/apt-get", "update"], ran)
            self.assertIn(["sudo", "/usr/bin/apt-get", "install", "--only-upgrade", "-y", "orbo"], ran)

            # 3. Standalone .deb (no APT repo) downloads & verifies release .deb asset
            ran.clear()
            rel_with_deb = {
                "tag_name": "v9.9.9",
                "assets": [
                    {"name": "orbo_9.9.9_all.deb", "browser_download_url": "https://github.com/wakeleyresearch/orbo/releases/download/v9.9.9/orbo_9.9.9_all.deb", "digest": "sha256:" + "a" * 64},
                    {"name": "SHA256SUMS", "browser_download_url": "https://github.com/wakeleyresearch/orbo/releases/download/v9.9.9/SHA256SUMS"},
                ],
            }

            def _fake_dl(url: str, dest_dir: Path, **_kw) -> tuple[Path, str]:
                f = dest_dir / Path(url).name
                f.write_bytes(b"deb")
                return f, "a" * 64

            real_deb = self_update_orbo(
                self.paths,
                self.cfg,
                use_source_dir=False,
                deb_installed_override=True,
                apt_candidate_override=None,
                json_fetcher=lambda _u: rel_with_deb,
                cmd_runner=_ok_runner,
                downloader=_fake_dl,
                which_fn=lambda b: f"/usr/bin/{b}" if b == "apt-get" else None,
            )
            self.assertEqual(real_deb.status, "updated")
            self.assertEqual(real_deb.manager, "deb")
            self.assertTrue(any("install" in c and any("orbo_9.9.9_all.deb" in tok for tok in c) for c in ran))

    def test_self_update_zipapp_and_pip_venv_and_wheel_asset(self) -> None:
        # 1. Zipapp self-replacement
        fake_pyz = self.root / ".local" / "bin" / "orbo"
        fake_pyz.parent.mkdir(parents=True, exist_ok=True)
        fake_pyz.write_bytes(b"#!/usr/bin/env python3\nold")
        rel_pyz = {
            "tag_name": "v9.9.9",
            "assets": [
                {"name": "orbo-9.9.9.pyz", "browser_download_url": "https://github.com/wakeleyresearch/orbo/releases/download/v9.9.9/orbo-9.9.9.pyz"},
                {"name": "orbo-9.9.9-py3-none-any.whl", "browser_download_url": "https://github.com/wakeleyresearch/orbo/releases/download/v9.9.9/orbo-9.9.9-py3-none-any.whl"},
            ],
        }

        def _dl_pyz(url: str, dest_dir: Path, **_kw) -> tuple[Path, str]:
            out = dest_dir / Path(url).name
            out.write_bytes(b"#!/usr/bin/env python3\nnew-zipapp")
            return out, "0" * 64

        res_pyz = self_update_orbo(
            self.paths,
            self.cfg,
            use_source_dir=False,
            zipapp_path_override=fake_pyz,
            json_fetcher=lambda _u: rel_pyz,
            downloader=_dl_pyz,
        )
        self.assertEqual(res_pyz.status, "updated")
        self.assertEqual(res_pyz.manager, "zipapp")
        self.assertIn(b"new-zipapp", fake_pyz.read_bytes())

        # 2. pip inside virtualenv uses --upgrade WITHOUT --user and prefers release .whl when present
        pip_cmds: list[list[str]] = []

        def _pip_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            pip_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="Successfully installed orbo", stderr="")

        with mock.patch.object(sys, "prefix", "/tmp/venv"), mock.patch.object(sys, "base_prefix", "/usr"):
            res_pip = self_update_orbo(
                self.paths,
                self.cfg,
                use_source_dir=False,
                which_fn=lambda _b: None,
                json_fetcher=lambda _u: rel_pyz,
                cmd_runner=_pip_runner,
            )
        self.assertEqual(res_pip.status, "updated")
        self.assertEqual(res_pip.manager, "pip")
        self.assertNotIn("--user", pip_cmds[0])
        self.assertTrue(any("orbo-9.9.9-py3-none-any.whl" in tok for tok in pip_cmds[0]))

        # 3. pip outside virtualenv still uses --user and falls back to git URL if no wheel asset
        pip_cmds.clear()
        with mock.patch.object(sys, "prefix", "/usr"), mock.patch.object(sys, "base_prefix", "/usr"):
            res_user = self_update_orbo(
                self.paths,
                self.cfg,
                use_source_dir=False,
                which_fn=lambda _b: None,
                json_fetcher=lambda _u: {"tag_name": "v9.9.9"},
                cmd_runner=_pip_runner,
            )
        self.assertEqual(res_user.status, "updated")
        self.assertIn("--user", pip_cmds[0])
        self.assertIn(f"git+{ORBO_UPSTREAM_GIT_URL}", pip_cmds[0])


if __name__ == "__main__":
    unittest.main()
