from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_SRC = str(Path(__file__).resolve().parents[1] / "src")
if PROJECT_SRC not in sys.path:
    sys.path.insert(0, PROJECT_SRC)

from orbo import __version__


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

    def test_v201_e2e_multi_install_logs_debug_hooks_self_install_and_update_self(self) -> None:
        # 1. Version check
        ver = self.run_cli("--version")
        self.assertEqual(ver.returncode, 0)
        self.assertEqual(__version__, "2.1.0")
        self.assertIn(f"orbo {__version__}", ver.stdout)

        # 2. Enable retain_logs via config and verify in doctor --json
        self.assertEqual(self.run_cli("config", "set", "retain_logs", "on").returncode, 0)
        doc = json.loads(self.run_cli("doctor", "--json").stdout)
        self.assertTrue(doc["retain_logs"])

        # 3. Multi-target `orbo install file1 file2 --json` + retained log created
        a1 = self.root / "ToolOne-1.0.0-x86_64.AppImage"
        a2 = self.root / "ToolTwo-2.0.0-x86_64.AppImage"
        buf = bytearray(64)
        buf[0:4] = b"\x7fELF"
        buf[4] = 2
        buf[5] = 1
        buf[8:11] = b"AI\x02"
        buf[18:20] = (0x3E).to_bytes(2, "little")
        a1.write_bytes(bytes(buf) + b"one")
        a2.write_bytes(bytes(buf) + b"two")

        multi = self.run_cli("install", str(a1), str(a2), "--json")
        self.assertEqual(multi.returncode, 0, multi.stderr + multi.stdout)
        mj = json.loads(multi.stdout)
        self.assertTrue(mj["ok"])
        self.assertTrue(mj["multi"])
        self.assertEqual(len(mj["results"]), 2)
        self.assertEqual({r["name"] for r in mj["results"]}, {"toolone", "tooltwo"})

        # 4. Verify retained log exists and can be listed, shown, and cleared via `orbo debug`
        logs_res = self.run_cli("debug", "--list-logs", "--json")
        self.assertEqual(logs_res.returncode, 0, logs_res.stderr)
        logs_j = json.loads(logs_res.stdout)
        self.assertTrue(logs_j["retain_logs"])
        self.assertGreaterEqual(len(logs_j["logs"]), 1)

        show_res = self.run_cli("debug", "--show", "--json")
        self.assertEqual(show_res.returncode, 0, show_res.stderr)
        self.assertIn("toolone", json.loads(show_res.stdout)["content"].lower())

        # Trigger a failure and confirm last_failure.log is saved & debug without auth reports clean instructions
        bad_file = self.root / "broken.exe"
        bad_file.write_bytes(b"MZ")
        fail_run = self.run_cli(str(bad_file))
        self.assertEqual(fail_run.returncode, 1)
        self.assertIn("orbo debug", fail_run.stdout)
        self.assertTrue((self.root / "state" / "last_failure.log").is_file())

        dbg_no_auth = self.run_cli("debug", "--json")
        self.assertEqual(dbg_no_auth.returncode, 1)
        dbg_j = json.loads(dbg_no_auth.stdout)
        self.assertFalse(dbg_j["ok"])
        self.assertTrue(
            (dbg_j["log_path"] or "").endswith(("broken.exe-fail.log", "last_failure.log")),
            dbg_j["log_path"],
        )

        clr = self.run_cli("debug", "--clear-logs", "--json")
        self.assertEqual(clr.returncode, 0)
        self.assertGreaterEqual(json.loads(clr.stdout)["removed"], 2)

        # 5. Multi-ask without auth runs all split queries cleanly and returns structured multi JSON
        m_ask = self.run_cli("ask", "markdown", "editor", "/", "pdf", "viewer", "/", "git", "tui", "--json")
        self.assertEqual(m_ask.returncode, 1)
        m_ask_j = json.loads(m_ask.stdout)
        self.assertTrue(m_ask_j["multi"])
        self.assertEqual(m_ask_j["queries"], ["markdown editor", "pdf viewer", "git tui"])
        self.assertEqual(len(m_ask_j["results"]), 3)

        # 6. `orbo self-install --dry-run --json`, `orbo update self --offline --json`, `orbo hooks status --json`, `orbo containers status --json`
        si = self.run_cli("self-install", "--dry-run", "--json")
        self.assertEqual(si.returncode, 0, si.stderr)
        self.assertTrue(json.loads(si.stdout)["dry_run"])

        upd_self = self.run_cli("update", "self", "--offline", "--json")
        self.assertEqual(upd_self.returncode, 0, upd_self.stderr)
        self.assertTrue(json.loads(upd_self.stdout)["self_update"])

        hk = self.run_cli("hooks", "status", "--json")
        self.assertEqual(hk.returncode, 0, hk.stderr)
        hk_j = json.loads(hk.stdout)
        self.assertTrue(all(v is False for v in hk_j["hooks"].values()))
        self.assertEqual(hk_j["custom_hooks"], [])

        cnt = self.run_cli("containers", "status", "--json")
        self.assertEqual(cnt.returncode, 0, cnt.stderr)
        self.assertFalse(json.loads(cnt.stdout)["offer_containers"])

        # 7. Cleanly verify & remove both multi-installed apps
        self.assertEqual(self.run_cli("verify", "--json").returncode, 0)
        self.assertEqual(self.run_cli("remove", "toolone").returncode, 0)
        self.assertEqual(self.run_cli("remove", "tooltwo").returncode, 0)
        self.assertEqual(json.loads(self.run_cli("list", "--json").stdout), [])


if __name__ == "__main__":
    unittest.main()
