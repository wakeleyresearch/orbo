from __future__ import annotations

import functools
import http.server
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbo.config import Config, get_paths
from orbo.installers import install_from_url, install_local_path
from orbo.integrity import verify_all
from orbo.registry import Registry
from orbo.security import sha256_file
from orbo.updater import resolve_update_target, update_installs


def make_elf(appimage: bool = True, tag: bytes = b"v1") -> bytes:
    buf = bytearray(64)
    buf[0:4] = b"\x7fELF"
    buf[4] = 2
    buf[5] = 1
    if appimage:
        buf[8:11] = b"AI\x02"
    buf[18:20] = (0x3E).to_bytes(2, "little")
    return bytes(buf) + tag


class TestIntegrityAndUpdater(unittest.TestCase):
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

    def test_verify_detects_tampering_permissions_symlink_and_missing(self) -> None:
        app = self.root / "Alpha-1.0.0-x86_64.AppImage"
        app.write_bytes(make_elf(tag=b"alpha-v1"))
        res = install_local_path(app, self.paths, self.cfg, self.reg)
        self.assertTrue(res.ok)
        installed_path = Path(res.install_path or "")
        link_path = Path(res.bin_paths[0])

        # Clean baseline passes
        rep_ok = verify_all(self.reg, self.cfg)
        self.assertTrue(rep_ok.ok)
        self.assertEqual(rep_ok.items[0].status, "OK")

        # Tamper file contents -> FAIL
        installed_path.write_bytes(make_elf(tag=b"EVIL!!"))
        rep_tamper = verify_all(self.reg, self.cfg)
        self.assertFalse(rep_tamper.ok)
        self.assertEqual(rep_tamper.items[0].status, "FAIL")
        self.assertTrue(any(f.code == "sha256_mismatch" for f in rep_tamper.items[0].findings))

        # Restore contents, then make world-writable -> FAIL
        installed_path.write_bytes(make_elf(tag=b"alpha-v1"))
        os.chmod(installed_path, 0o777)
        rep_perm = verify_all(self.reg, self.cfg)
        self.assertEqual(rep_perm.items[0].status, "FAIL")
        self.assertTrue(any(f.code == "unsafe_permissions" for f in rep_perm.items[0].findings))

        # Fix permissions, then hijack symlink -> FAIL
        os.chmod(installed_path, 0o755)
        link_path.unlink()
        os.symlink("/bin/false", link_path)
        rep_sym = verify_all(self.reg, self.cfg)
        self.assertEqual(rep_sym.items[0].status, "FAIL")
        self.assertTrue(any(f.code == "symlink_target_changed" for f in rep_sym.items[0].findings))

        # Restore symlink, delete binary -> MISSING
        link_path.unlink()
        os.symlink(str(installed_path), link_path)
        installed_path.unlink()
        rep_miss = verify_all(self.reg, self.cfg)
        self.assertEqual(rep_miss.items[0].status, "MISSING")

    def test_update_blocks_on_integrity_failure_and_upgrades_healthy(self) -> None:
        serve_dir = self.root / "srv"
        serve_dir.mkdir()
        v1 = serve_dir / "CoolTool-1.0.0-x86_64.AppImage"
        v2 = serve_dir / "CoolTool-2.0.0-x86_64.AppImage"
        v1.write_bytes(make_elf(tag=b"v1"))
        v2.write_bytes(make_elf(tag=b"v2-newer"))

        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            self.cfg.allow_http_download = True
            rel_v1 = {
                "tag_name": "v1.0.0",
                "assets": [{"name": v1.name, "browser_download_url": f"http://127.0.0.1:{port}/{v1.name}", "digest": "sha256:" + sha256_file(v1)}],
            }
            rel_v2 = {
                "tag_name": "v2.0.0",
                "assets": [{"name": v2.name, "browser_download_url": f"http://127.0.0.1:{port}/{v2.name}", "digest": "sha256:" + sha256_file(v2)}],
            }

            with mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}):
                with mock.patch("orbo.detect.default_json_fetcher", return_value=rel_v1):
                    inst = install_from_url("https://github.com/org/cooltool", self.paths, self.cfg, self.reg, prefer="appimage")
                    self.assertTrue(inst.ok, inst.reason)

                # Tamper the installed file -> update MUST refuse
                installed = Path(inst.install_path or "")
                installed.write_bytes(make_elf(tag=b"tampered"))
                with mock.patch("orbo.detect.default_json_fetcher", return_value=rel_v2):
                    blocked = update_installs(self.reg.list_installs(), self.paths, self.cfg, self.reg)
                    self.assertEqual(blocked[0].status, "skipped_integrity")
                    self.assertEqual(blocked[0].verification_status, "FAIL")

                # Restore file -> fuzzy individual match and update succeeds
                installed.write_bytes(make_elf(tag=b"v1"))
                resolved = resolve_update_target(self.reg, "coltool")
                self.assertEqual(len(resolved.selected), 1)
                self.assertIsNotNone(resolved.match_note)
                with mock.patch("orbo.detect.default_json_fetcher", return_value=rel_v2):
                    updated = update_installs(resolved.selected, self.paths, self.cfg, self.reg)
                    self.assertEqual(updated[0].status, "updated")
                    self.assertEqual(updated[0].new_version, "2.0.0")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
