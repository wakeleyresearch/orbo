from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, PROJECT_SRC)

from orbo import cli
from orbo.config import Config, get_paths
from orbo.models import InstallResult
from orbo.progress import InstallSession, clear_active_inline, run_logged_subprocess
from orbo.search import search_packages


class _FakeTtyStream(io.StringIO):
    def isatty(self) -> bool:
        return True


class TestV202Fixes(unittest.TestCase):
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
        self.cfg = Config()

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_split_get_queries_multiword_and_delimiters(self) -> None:
        self.assertEqual(cli.split_get_queries(["google", "chrome"]), ["google chrome"])
        self.assertEqual(cli.split_get_queries(["visual", "studio", "code"]), ["visual studio code"])
        self.assertEqual(cli.split_get_queries(["google", "chrome", "/", "ripgrep"]), ["google chrome", "ripgrep"])
        self.assertEqual(cli.split_get_queries(["google", "chrome,", "ripgrep"]), ["google chrome", "ripgrep"])
        self.assertEqual(cli.split_get_queries(["ripgrep", "bat", "fd"]), ["ripgrep", "bat", "fd"])
        self.assertEqual(cli.split_get_queries(["@scope/cli", "prettier"]), ["@scope/cli", "prettier"])

    def test_google_chrome_official_and_apt_outrank_npm_prerelease_wrapper(self) -> None:
        def _fake_cmd(cmd: list[str], _timeout: int) -> subprocess.CompletedProcess[str]:
            if Path(cmd[0]).name == "apt-cache":
                # Verify multi-word query is hyphenated for apt-cache regex search
                self.assertEqual(cmd[-1], "google-chrome")
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="google-chrome-stable - The web browser from Google\n", stderr=""
                )
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

        def _fake_json(url: str):
            if "registry.npmjs.org/-/v1/search" in url:
                return {
                    "objects": [
                        {
                            "package": {
                                "name": "google-chrome",
                                "version": "0.0.0-pre.5",
                                "description": "npm packaged google-chrome including google puppeteer mainly used to install google-chrome-stable",
                            }
                        }
                    ]
                }
            if "registry.npmjs.org/google-chrome/latest" in url:
                return {"name": "google-chrome", "version": "0.0.0-pre.5", "bin": {"google-chrome": "index.js"}}
            return {}

        with mock.patch("orbo.search.shutil.which", side_effect=lambda b: f"/usr/bin/{b}" if b == "apt-cache" else None), \
             mock.patch("orbo.search.normalize_host_arch", return_value="x86_64"):
            matches, _ = search_packages(
                "google chrome",
                self.cfg,
                enabled_override={"deb", "apt", "npm", "flatpak"},
                cmd_runner=_fake_cmd,
                json_fetcher=_fake_json,
            )

        self.assertGreaterEqual(len(matches), 3)
        self.assertEqual(matches[0].route.manager, "deb")
        self.assertEqual(
            matches[0].route.target,
            "https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb",
        )
        self.assertTrue(matches[0].verified)
        self.assertEqual(matches[1].route.manager, "apt")
        self.assertEqual(matches[1].route.target, "google-chrome-stable")
        npm_match = next(m for m in matches if m.route.manager == "npm")
        self.assertLess(npm_match.match_score, matches[1].match_score)
        self.assertTrue(npm_match.route.metadata.get("non_app_warning"))

    def test_bare_package_name_install_delegates_to_get(self) -> None:
        self.assertTrue(cli._looks_like_bare_package_name("google-chrome"))
        self.assertTrue(cli._looks_like_bare_package_name("ripgrep"))
        self.assertFalse(cli._looks_like_bare_package_name("https://example.com/app.deb"))
        self.assertFalse(cli._looks_like_bare_package_name("./local-file"))
        self.assertFalse(cli._looks_like_bare_package_name("/tmp/missing.deb"))
        self.assertFalse(cli._looks_like_bare_package_name("foo.exe"))
        self.assertFalse(cli._looks_like_bare_package_name("Dockerfile"))

        # Existing file in cwd must NOT be treated as a bare package name
        existing = self.root / "mytool"
        existing.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        old_cwd = os.getcwd()
        try:
            os.chdir(self.root)
            self.assertFalse(cli._looks_like_bare_package_name("mytool"))
        finally:
            os.chdir(old_cwd)

        # `orbo install google-chrome --dry-run --no-hooks --json` routes cleanly to package search
        fake_res = InstallResult(
            ok=True, dry_run=True, name="google-chrome", manager="deb",
            message="Would download https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb",
        )
        with mock.patch("orbo.search.enabled_manager_names", return_value={"deb"}), \
             mock.patch("orbo.search.normalize_host_arch", return_value="x86_64"), \
             mock.patch("orbo.detect.default_json_fetcher", return_value={}), \
             mock.patch("orbo.cli.install_route", return_value=fake_res) as inst_mock:
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["install", "google-chrome", "--dry-run", "--no-hooks", "--json"])
        self.assertEqual(rc, 0, buf.getvalue())
        inst_mock.assert_called_once()
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["query"], "google-chrome")
        self.assertEqual(
            payload["selected"]["target"],
            "https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb",
        )

    def test_progress_bar_clears_before_output_and_sudo_uses_tty(self) -> None:
        stream = _FakeTtyStream()
        with InstallSession(action="install", label="google-chrome", paths=self.paths, config=self.cfg, stream=stream) as sess:
            sess.start_item(1, 1, "google-chrome")
            self.assertTrue(sess._inline_active)
            clear_active_inline()
            self.assertFalse(sess._inline_active)
            # Confirm clearing wrote carriage return + spaces + carriage return
            self.assertIn("\r", stream.getvalue())

            with mock.patch("orbo.progress.sys.stdin.isatty", return_value=True), \
                 mock.patch("orbo.progress.subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as run_mock, \
                 mock.patch("orbo.progress.subprocess.Popen") as popen_mock:
                proc = run_logged_subprocess(["/usr/bin/sudo", "apt-get", "install", "-y", "demo"])
            self.assertEqual(proc.returncode, 0)
            run_mock.assert_called_once()
            popen_mock.assert_not_called()
            self.assertFalse(sess._inline_active)


if __name__ == "__main__":
    unittest.main()
