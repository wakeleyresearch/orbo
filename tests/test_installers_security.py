from __future__ import annotations

import functools
import http.server
import io
import os
import stat
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbo.config import Config, get_paths
from orbo.installers import install_from_url, install_local_path, remove_tracked_install
from orbo.registry import Registry
from orbo.security import SecurityError, safe_extract_tar, safe_extract_zip, sha256_file


def make_elf(machine: int = 0x3E, appimage: bool = False) -> bytes:
    buf = bytearray(64)
    buf[0:4] = b"\x7fELF"
    buf[4] = 2
    buf[5] = 1
    if appimage:
        buf[8:11] = b"AI\x02"
    buf[18:20] = machine.to_bytes(2, "little")
    return bytes(buf)


class TestInstallersAndSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_env = {k: os.environ.get(k) for k in ("ORBO_CONFIG_DIR", "ORBO_DATA_DIR", "ORBO_STATE_DIR", "ORBO_CACHE_DIR", "ORBO_BIN_DIR", "ORBO_APPS_DIR")}
        os.environ["ORBO_CONFIG_DIR"] = str(self.root / "cfg")
        os.environ["ORBO_DATA_DIR"] = str(self.root / "data")
        os.environ["ORBO_STATE_DIR"] = str(self.root / "state")
        os.environ["ORBO_CACHE_DIR"] = str(self.root / "cache")
        os.environ["ORBO_BIN_DIR"] = str(self.root / "bin")
        os.environ["ORBO_APPS_DIR"] = str(self.root / "apps")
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

    def test_tar_slip_and_symlink_escape_blocked(self) -> None:
        evil_tar = self.root / "evil.tar.gz"
        with tarfile.open(evil_tar, "w:gz") as tf:
            info = tarfile.TarInfo("../escape.txt")
            data = b"pwn"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        with self.assertRaises(SecurityError):
            safe_extract_tar(evil_tar, self.root / "out1")

        evil_sym = self.root / "evilsym.tar.gz"
        with tarfile.open(evil_sym, "w:gz") as tf:
            info = tarfile.TarInfo("link")
            info.type = tarfile.SYMTYPE
            info.linkname = "../../etc/passwd"
            tf.addfile(info)
        with self.assertRaises(SecurityError):
            safe_extract_tar(evil_sym, self.root / "out2")

        evil_zip = self.root / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../../escape.txt", "pwn")
        with self.assertRaises(SecurityError):
            safe_extract_zip(evil_zip, self.root / "out3")

    def test_setuid_stripped_on_tar_extract(self) -> None:
        suid_tar = self.root / "suid.tar.gz"
        with tarfile.open(suid_tar, "w:gz") as tf:
            info = tarfile.TarInfo("tool/bin/mycli")
            data = make_elf()
            info.size = len(data)
            info.mode = 0o4755
            tf.addfile(info, io.BytesIO(data))
        dest = self.root / "suid_out"
        safe_extract_tar(suid_tar, dest)
        extracted_mode = stat.S_IMODE((dest / "tool/bin/mycli").stat().st_mode)
        self.assertEqual(extracted_mode & 0o6000, 0)
        self.assertEqual(extracted_mode, 0o0755)

    def test_install_appimage_and_remove(self) -> None:
        src = self.root / "DemoApp-1.2.3-x86_64.AppImage"
        src.write_bytes(make_elf(appimage=True))
        res = install_local_path(src, self.paths, self.cfg, self.reg)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.name, "demoapp")
        self.assertEqual(res.version, "1.2.3")
        link = self.paths.bin_dir / "demoapp"
        self.assertTrue(link.is_symlink())
        self.assertTrue((self.paths.apps_dir / src.name).exists())

        rec = self.reg.get_install(res.install_id or "")
        self.assertIsNotNone(rec)
        rm = remove_tracked_install(rec, self.reg)
        self.assertTrue(rm.ok)
        self.assertFalse(link.exists())
        self.assertFalse((self.paths.apps_dir / src.name).exists())

    def test_install_binary_and_arch_mismatch(self) -> None:
        arm_bin = self.root / "wrongarch"
        arm_bin.write_bytes(make_elf(machine=0xB7))
        bad = install_local_path(arm_bin, self.paths, self.cfg, self.reg)
        self.assertFalse(bad.ok)
        self.assertIn("Architecture mismatch", bad.reason or "")

        good_bin = self.root / "myscript"
        good_bin.write_text("#!/bin/sh\necho hello\n", encoding="utf-8")
        # Name doesn't contain install/setup and no .sh -> executable binary
        ok_res = install_local_path(good_bin, self.paths, self.cfg, self.reg)
        self.assertTrue(ok_res.ok, ok_res.reason)
        self.assertTrue((self.paths.bin_dir / "myscript").is_symlink())

    def test_install_archive_unwraps_single_dir(self) -> None:
        arc = self.root / "fastcli-3.4.5-linux-x86_64.tar.gz"
        with tarfile.open(arc, "w:gz") as tf:
            data = make_elf()
            info = tarfile.TarInfo("fastcli-3.4.5/bin/fastcli")
            info.size = len(data)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(data))
        res = install_local_path(arc, self.paths, self.cfg, self.reg)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.name, "fastcli")
        self.assertIn(str(self.paths.bin_dir / "fastcli"), res.bin_paths)

    def test_shell_script_requires_consent(self) -> None:
        marker = self.root / "script_ran.txt"
        script = self.root / "install-demo.sh"
        script.write_text(f"#!/bin/sh\n# sudo echo test\necho ok > {marker}\n", encoding="utf-8")

        blocked = install_local_path(script, self.paths, self.cfg, self.reg, allow_scripts=False)
        self.assertFalse(blocked.ok)
        self.assertFalse(marker.exists())
        self.assertTrue(any("sudo" in w for w in blocked.warnings))

        allowed = install_local_path(script, self.paths, self.cfg, self.reg, allow_scripts=True)
        self.assertTrue(allowed.ok, allowed.reason)
        self.assertTrue(marker.exists())

    def test_url_tie_prompt_and_no_prompt_and_fail(self) -> None:
        self.cfg.prompt_on_tie = True
        with mock.patch("orbo.installers._run_cmd") as run_mock:
            run_mock.return_value.returncode = 0
            run_mock.return_value.stdout = "ok"
            run_mock.return_value.stderr = ""
            with mock.patch("orbo.installers.enabled_manager_names", return_value={"uv", "pipx"}):
                with mock.patch("orbo.detect.enabled_manager_names", return_value={"uv", "pipx"}):
                    picked_calls = []

                    def _pick(tied):
                        picked_calls.append([t.manager for t in tied])
                        return next(t for t in tied if t.manager == "pipx")

                    res_prompt = install_from_url("https://pypi.org/project/ruff/", self.paths, self.cfg, self.reg, tie_prompter=_pick)
                    self.assertTrue(res_prompt.ok, res_prompt.reason)
                    self.assertEqual(res_prompt.manager, "pipx")
                    self.assertEqual(len(picked_calls), 1)

                    res_noprompt = install_from_url("https://pypi.org/project/black/", self.paths, self.cfg, self.reg, prompt_on_tie=False)
                    self.assertTrue(res_noprompt.ok)
                    self.assertTrue(res_noprompt.tie_auto_resolved)
                    self.assertEqual(res_noprompt.manager, "uv")

                    res_fail = install_from_url("https://pypi.org/project/pytest/", self.paths, self.cfg, self.reg, on_tie="fail")
                    self.assertFalse(res_fail.ok)
                    self.assertIn("Multiple equal", res_fail.reason or "")

    def test_download_sha256_check_over_local_http(self) -> None:
        serve_dir = self.root / "srv"
        serve_dir.mkdir()
        app = serve_dir / "Sample-1.0.0-x86_64.AppImage"
        app.write_bytes(make_elf(appimage=True))
        good_hash = sha256_file(app)
        (serve_dir / "SHA256SUMS").write_text(f"{'0' * 64}  {app.name}\n", encoding="utf-8")

        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            self.cfg.allow_http_download = True
            url = f"http://127.0.0.1:{port}/{app.name}"
            with mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}):
                res_ok = install_from_url(url, self.paths, self.cfg, self.reg)
                self.assertTrue(res_ok.ok, res_ok.reason)
                self.assertEqual(self.reg.get_install(res_ok.install_id or "").source_sha256, good_hash)

                # Verify checksum mismatch blocks download
                bad_route_json = {
                    "tag_name": "v1.0.0",
                    "assets": [
                        {
                            "name": app.name,
                            "browser_download_url": url,
                            "digest": "sha256:" + "f" * 64,
                        }
                    ],
                }
                with mock.patch("orbo.detect.default_json_fetcher", return_value=bad_route_json):
                    res_bad = install_from_url("https://github.com/org/sample", self.paths, self.cfg, self.reg, prefer="appimage")
                    self.assertFalse(res_bad.ok)
                    self.assertIn("SHA-256 verification failed", res_bad.reason or "")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
