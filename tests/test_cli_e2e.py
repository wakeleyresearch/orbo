from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_SRC = str(Path(__file__).resolve().parents[1] / "src")


class TestCliEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        fake_home = self.root / "home"
        fake_home.mkdir()
        self.env = os.environ.copy()
        self.env["HOME"] = str(fake_home)
        self.env["PYTHONPATH"] = PROJECT_SRC
        self.env["ORBO_CONFIG_DIR"] = str(self.root / "cfg")
        self.env["ORBO_DATA_DIR"] = str(self.root / "data")
        self.env["ORBO_STATE_DIR"] = str(self.root / "state")
        self.env["ORBO_CACHE_DIR"] = str(self.root / "cache")
        self.env["ORBO_BIN_DIR"] = str(self.root / "bin")
        self.env["ORBO_APPS_DIR"] = str(self.root / "apps")
        self.env["NO_COLOR"] = "1"
        self.env.pop("GEMINI_API_KEY", None)
        self.env.pop("GOOGLE_API_KEY", None)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "orbo", *args],
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_full_cli_lifecycle(self) -> None:
        # 1. Doctor & managers list
        doc = self.run_cli("doctor", "--json")
        self.assertEqual(doc.returncode, 0, doc.stderr)
        doc_json = json.loads(doc.stdout)
        self.assertIn("appimage", doc_json["enabled_managers"])
        self.assertIn("apt", doc_json["enabled_managers"])

        # Toggle manager
        dis = self.run_cli("managers", "disable", "snap")
        self.assertEqual(dis.returncode, 0)
        en = self.run_cli("managers", "enable", "snap")
        self.assertEqual(en.returncode, 0)

        # Toggle prompting config
        self.assertEqual(self.run_cli("config", "prompt", "off").returncode, 0)
        cfg_val = json.loads(self.run_cli("config", "get", "prompt_on_tie").stdout)
        self.assertFalse(cfg_val)
        self.assertEqual(self.run_cli("config", "prompt", "on").returncode, 0)

        # 2. Direct `orbo <path> --dry-run` and real install
        app = self.root / "DemoCli-1.5.0-x86_64.AppImage"
        buf = bytearray(64)
        buf[0:4] = b"\x7fELF"
        buf[4] = 2
        buf[5] = 1
        buf[8:11] = b"AI\x02"
        buf[18:20] = (0x3E).to_bytes(2, "little")
        app.write_bytes(bytes(buf))

        dry = self.run_cli(str(app), "--dry-run")
        self.assertEqual(dry.returncode, 0, dry.stdout)
        self.assertIn("[DRY-RUN]", dry.stdout)

        inst = self.run_cli(str(app), "--json")
        self.assertEqual(inst.returncode, 0, inst.stdout)
        inst_json = json.loads(inst.stdout)
        self.assertTrue(inst_json["ok"])
        self.assertEqual(inst_json["name"], "democli")

        # 3. List, info, verify OK
        ls = json.loads(self.run_cli("list", "--json").stdout)
        self.assertEqual(len(ls), 1)
        ver_ok = self.run_cli("verify", "--json")
        self.assertEqual(ver_ok.returncode, 0)
        self.assertTrue(json.loads(ver_ok.stdout)["ok"])

        # 4. Tamper and verify fails with exit code 2, update blocked with exit code 1
        Path(inst_json["install_path"]).write_bytes(bytes(buf) + b"corrupt")
        ver_bad = self.run_cli("verify")
        self.assertEqual(ver_bad.returncode, 2)
        upd_blocked = self.run_cli("update", "democl")
        self.assertEqual(upd_blocked.returncode, 1)
        self.assertIn("BLOCKED:INTEGRITY", upd_blocked.stdout)

        # 5. Unsupported filetype returns reason and suggestion
        win = self.root / "foo.exe"
        win.write_bytes(b"MZ")
        bad = self.run_cli(str(win))
        self.assertEqual(bad.returncode, 1)
        self.assertIn("Reason:", bad.stdout)
        self.assertIn("Suggestion:", bad.stdout)

        # 6. `orbo remove` cleans up
        rm = self.run_cli("remove", "democli")
        self.assertEqual(rm.returncode, 0)
        self.assertEqual(json.loads(self.run_cli("list", "--json").stdout), [])

        # 7. `orbo ask` with no auth fails cleanly with instructions
        ask = self.run_cli("ask", "fast terminal markdown viewer")
        self.assertEqual(ask.returncode, 1)
        self.assertIn("GEMINI_API_KEY", ask.stdout)


if __name__ == "__main__":
    unittest.main()
