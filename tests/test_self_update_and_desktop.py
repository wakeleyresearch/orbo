from __future__ import annotations

import functools
import http.server
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

PROJECT_SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, PROJECT_SRC)

from orbo import __version__
from orbo.config import Config, get_paths
from orbo.detect import analyze_url_routes
from orbo.installers import install_from_url, install_local_path, remove_tracked_install
from orbo.integrity import verify_all
from orbo.registry import Registry
from orbo.security import sha256_file
from orbo.updater import ORBO_UPSTREAM_GIT_URL, self_update_orbo, update_installs


def _make_elf(machine: int = 0x3E, appimage: bool = False, extra: bytes = b"") -> bytes:
    buf = bytearray(64)
    buf[0:4] = b"\x7fELF"
    buf[4] = 2
    buf[5] = 1
    if appimage:
        buf[8:11] = b"AI\x02"
    buf[18:20] = machine.to_bytes(2, "little")
    return bytes(buf) + extra


def _make_electron_tarball(path: Path, app_name: str = "marktext", version: str = "0.24.0") -> None:
    """Create a realistic Linux Electron desktop tarball (like MarkText v0.24.0)."""
    root_dir = f"{app_name}-{version}"
    with tarfile.open(path, "w:gz") as tf:
        files = [
            (f"{root_dir}/{app_name}", _make_elf(extra=b"main-app-bin"), 0o755),
            (f"{root_dir}/chrome-sandbox", _make_elf(extra=b"sandbox"), 0o755),
            (f"{root_dir}/chrome_crashpad_handler", _make_elf(extra=b"crashpad"), 0o755),
            (f"{root_dir}/libffmpeg.so", b"\x7fELFshared", 0o644),
            (f"{root_dir}/resources/app.asar", b"asar-payload", 0o644),
            (f"{root_dir}/resources/{app_name}.png", b"\x89PNG\r\n\x1a\nfakeicon", 0o644),
        ]
        for name, data, mode in files:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            tf.addfile(info, io.BytesIO(data))


class TestSelfUpdateAndDesktopFix(unittest.TestCase):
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
                "ORBO_APPLICATIONS_DIR",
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
        os.environ["ORBO_APPLICATIONS_DIR"] = str(self.root / "applications")
        os.environ["NO_COLOR"] = "1"
        self.paths = get_paths()
        self.paths.ensure_dirs()
        self.cfg = Config(auto_add_path=False)
        self.reg = Registry(self.paths.db_file)

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_self_update_standalone_and_git_checkout(self) -> None:
        # 1. Offline skips cleanly
        off = self_update_orbo(self.paths, self.cfg, offline=True)
        self.assertEqual(off.status, "skipped_local")

        # 2. Up-to-date release against wakeleyresearch/orbo
        up = self_update_orbo(
            self.paths,
            self.cfg,
            use_source_dir=False,
            json_fetcher=lambda _u: {"tag_name": f"v{__version__}"},
        )
        self.assertEqual(up.status, "up_to_date")

        # 3. Newer release -> dry-run and real upgrade via uv
        ran_cmds: list[list[str]] = []

        def _fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            ran_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="Installed orbo\n", stderr="")

        dry = self_update_orbo(
            self.paths,
            self.cfg,
            dry_run=True,
            use_source_dir=False,
            json_fetcher=lambda _u: {"tag_name": "v9.9.9"},
            which_fn=lambda b: "/usr/bin/uv" if b == "uv" else None,
        )
        self.assertEqual(dry.status, "updated")
        self.assertEqual(dry.new_version, "9.9.9")
        self.assertIn(ORBO_UPSTREAM_GIT_URL, dry.message)

        real = self_update_orbo(
            self.paths,
            self.cfg,
            dry_run=False,
            use_source_dir=False,
            json_fetcher=lambda _u: {"tag_name": "v9.9.9"},
            cmd_runner=_fake_runner,
            which_fn=lambda b: "/usr/bin/uv" if b == "uv" else None,
        )
        self.assertEqual(real.status, "updated")
        self.assertEqual(real.new_version, "9.9.9")
        self.assertTrue(any(f"git+{ORBO_UPSTREAM_GIT_URL}" in c for c in ran_cmds))

        # 4. Dirty local git checkout refuses without --force
        fake_repo = self.root / "orbo-repo"
        (fake_repo / ".git").mkdir(parents=True)

        def _dirty_git(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            if "status" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=" M README.md\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        dirty = self_update_orbo(
            self.paths,
            self.cfg,
            source_dir_override=fake_repo,
            json_fetcher=lambda _u: {"tag_name": "v9.9.9"},
            cmd_runner=_dirty_git,
            which_fn=lambda b: "/usr/bin/git" if b == "git" else None,
        )
        self.assertEqual(dirty.status, "failed")
        self.assertIn("uncommitted changes", (dirty.reason or "").lower())

        # 5. CLI `orbo update self --offline --json`
        env = os.environ.copy()
        env["PYTHONPATH"] = PROJECT_SRC
        proc = subprocess.run(
            [sys.executable, "-m", "orbo", "update", "self", "--offline", "--json"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["self_update"])
        self.assertEqual(payload["items"][0]["status"], "skipped_local")

    def test_no_fuse2_prefers_linux_tarball_over_appimage_in_github_releases(self) -> None:
        marktext_rel = {
            "tag_name": "v0.24.0",
            "assets": [
                {
                    "name": "marktext-linux-0.24.0.AppImage",
                    "browser_download_url": "https://github.com/marktext/marktext/releases/download/v0.24.0/marktext-linux-0.24.0.AppImage",
                },
                {
                    "name": "marktext-linux-0.24.0.tar.gz",
                    "browser_download_url": "https://github.com/marktext/marktext/releases/download/v0.24.0/marktext-linux-0.24.0.tar.gz",
                },
                {
                    "name": "marktext-linux-arm64-0.24.0.tar.gz",
                    "browser_download_url": "https://github.com/marktext/marktext/releases/download/v0.24.0/marktext-linux-arm64-0.24.0.tar.gz",
                },
            ],
        }
        # Without libfuse.so.2 -> Linux tarball outscores AppImage (no FUSE2 or sudo)
        with mock.patch("orbo.detect.has_libfuse2", return_value=False):
            cands, _ = analyze_url_routes(
                "https://github.com/marktext/marktext",
                self.cfg,
                json_fetcher=lambda _u: marktext_rel,
                enabled_override={"appimage", "archive"},
            )
        self.assertEqual(cands[0].manager, "archive")
        self.assertIn("marktext-linux-0.24.0.tar.gz", cands[0].target)
        self.assertEqual(cands[1].manager, "appimage")
        self.assertTrue(cands[1].metadata.get("needs_fuse2"))

        # With libfuse.so.2 -> AppImage keeps higher score (90 vs 75)
        with mock.patch("orbo.detect.has_libfuse2", return_value=True):
            cands_fuse, _ = analyze_url_routes(
                "https://github.com/marktext/marktext",
                self.cfg,
                json_fetcher=lambda _u: marktext_rel,
                enabled_override={"appimage", "archive"},
            )
        self.assertEqual(cands_fuse[0].manager, "appimage")

    def test_electron_tarball_filters_helpers_and_installs_desktop_launcher(self) -> None:
        tb = self.root / "marktext-linux-0.24.0.tar.gz"
        _make_electron_tarball(tb, app_name="marktext", version="0.24.0")

        res = install_local_path(tb, self.paths, self.cfg, self.reg)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.name, "marktext")
        self.assertEqual(res.version, "0.24.0")

        # Main CLI command symlinked; internal Electron helpers excluded from bin_dir
        self.assertTrue((self.paths.bin_dir / "marktext").is_symlink())
        self.assertFalse((self.paths.bin_dir / "chrome-sandbox").exists())
        self.assertFalse((self.paths.bin_dir / "chrome_crashpad_handler").exists())

        # FreeDesktop .desktop launcher created (KDE/GNOME app menu) with resolved icon
        desktop_file = self.paths.applications_dir / "orbo-marktext.desktop"
        self.assertTrue(desktop_file.is_file())
        desktop_txt = desktop_file.read_text(encoding="utf-8")
        self.assertIn("Type=Application", desktop_txt)
        self.assertIn(f"Exec={self.paths.bin_dir / 'marktext'} %U", desktop_txt)
        self.assertIn("marktext.png", desktop_txt)

        # Integrity verification passes on tracked binary, symlink, and .desktop launcher
        ver = verify_all(self.reg, self.cfg)
        self.assertTrue(ver.ok)

        # Removal cleans up CLI symlink, extracted app dir, and .desktop launcher
        rec = self.reg.get_install(res.install_id or "")
        assert rec is not None
        rm = remove_tracked_install(rec, self.reg)
        self.assertTrue(rm.ok)
        self.assertFalse((self.paths.bin_dir / "marktext").exists())
        self.assertFalse(desktop_file.exists())
        self.assertFalse(Path(res.install_path or "").exists())

    def test_appimage_no_fuse2_extracts_and_update_migrates_to_tarball(self) -> None:
        # Part 1: AppImage extraction fallback when libfuse.so.2 is absent
        fake_ai = self.root / "Editor-1.0.0-x86_64.AppImage"
        fake_ai.write_bytes(_make_elf(appimage=True, extra=b"x" * 5000))

        def _fake_extract(appimage_file: Path, dest_dir: Path) -> Path:
            dest_dir.mkdir(parents=True, exist_ok=True)
            app_run = dest_dir / "AppRun"
            app_run.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
            os.chmod(app_run, 0o755)
            (dest_dir / "editor.desktop").write_text(
                "[Desktop Entry]\nType=Application\nName=Editor\nCategories=Office;TextEditor;\n",
                encoding="utf-8",
            )
            (dest_dir / "editor.png").write_bytes(b"\x89PNGicon")
            return app_run

        with mock.patch("orbo.installers.has_libfuse2", return_value=False), \
             mock.patch("orbo.installers._extract_appimage_no_fuse", side_effect=_fake_extract):
            res = install_local_path(fake_ai, self.paths, self.cfg, self.reg)
        self.assertTrue(res.ok, res.reason)
        link = self.paths.bin_dir / "editor"
        self.assertTrue(link.is_symlink())
        self.assertTrue(os.readlink(link).endswith("/AppRun"))
        desktop = self.paths.applications_dir / "orbo-editor.desktop"
        self.assertTrue(desktop.is_file())
        self.assertIn("Categories=Office;TextEditor;", desktop.read_text(encoding="utf-8"))

        # Remove cleans up AppImage, extracted_dir, symlink, and .desktop launcher
        rec = self.reg.get_install(res.install_id or "")
        assert rec is not None
        ext_dir = Path(rec.metadata["extracted_dir"])
        self.assertTrue(ext_dir.is_dir())
        rm = remove_tracked_install(rec, self.reg)
        self.assertTrue(rm.ok)
        self.assertFalse(ext_dir.exists())
        self.assertFalse(desktop.exists())

        # Part 2: Updating an older AppImage on a no-FUSE2 host migrates to latest Linux tarball
        serve_dir = self.root / "srv"
        serve_dir.mkdir()
        old_ai = serve_dir / "marktext-linux-0.17.1.AppImage"
        old_ai.write_bytes(_make_elf(appimage=True))
        new_tb = serve_dir / "marktext-linux-0.24.0.tar.gz"
        _make_electron_tarball(new_tb, app_name="marktext", version="0.24.0")

        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            self.cfg.allow_http_download = True
            rel_old = {
                "tag_name": "v0.17.1",
                "assets": [{"name": old_ai.name, "browser_download_url": f"http://127.0.0.1:{port}/{old_ai.name}", "digest": "sha256:" + sha256_file(old_ai)}],
            }
            rel_new = {
                "tag_name": "v0.24.0",
                "assets": [
                    {"name": "marktext-linux-0.24.0.AppImage", "browser_download_url": f"http://127.0.0.1:{port}/{old_ai.name}"},
                    {"name": new_tb.name, "browser_download_url": f"http://127.0.0.1:{port}/{new_tb.name}", "digest": "sha256:" + sha256_file(new_tb)},
                ],
            }
            with mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}):
                with mock.patch("orbo.detect.has_libfuse2", return_value=False), \
                     mock.patch("orbo.installers.has_libfuse2", return_value=False), \
                     mock.patch("orbo.updater.has_libfuse2", return_value=False):
                    with mock.patch("orbo.detect.default_json_fetcher", return_value=rel_old):
                        inst = install_from_url("https://github.com/marktext/marktext", self.paths, self.cfg, self.reg, prefer="appimage")
                        self.assertTrue(inst.ok, inst.reason)
                    with mock.patch("orbo.detect.default_json_fetcher", return_value=rel_new):
                        upd = update_installs(self.reg.list_installs(), self.paths, self.cfg, self.reg)
                    self.assertEqual(len(upd), 1)
                    self.assertEqual(upd[0].status, "updated")
                    self.assertEqual(upd[0].manager, "archive")
                    self.assertEqual(upd[0].new_version, "0.24.0")
                    self.assertTrue((self.paths.applications_dir / "orbo-marktext.desktop").is_file())
                    self.assertTrue((self.paths.bin_dir / "marktext").is_symlink())
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
