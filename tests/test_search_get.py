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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbo import cli
from orbo.config import Config, get_paths
from orbo.interactive import pick_package_match
from orbo.models import InstallResult, RouteCandidate
from orbo.search import PackageMatch, search_packages


def _proc(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


class TestSearchAndGet(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_env = {
            k: os.environ.get(k)
            for k in (
                "ORBO_CONFIG_DIR",
                "ORBO_DATA_DIR",
                "ORBO_STATE_DIR",
                "ORBO_CACHE_DIR",
                "ORBO_BIN_DIR",
                "ORBO_APPS_DIR",
                "NO_COLOR",
            )
        }
        os.environ["ORBO_CONFIG_DIR"] = str(self.root / "cfg")
        os.environ["ORBO_DATA_DIR"] = str(self.root / "data")
        os.environ["ORBO_STATE_DIR"] = str(self.root / "state")
        os.environ["ORBO_CACHE_DIR"] = str(self.root / "cache")
        os.environ["ORBO_BIN_DIR"] = str(self.root / "bin")
        os.environ["ORBO_APPS_DIR"] = str(self.root / "apps")
        os.environ["NO_COLOR"] = "1"
        self.cfg = Config()

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_search_packages_parses_cli_and_github_releases(self) -> None:
        def _fake_cmd(cmd: list[str], _timeout: int) -> subprocess.CompletedProcess[str]:
            exe = Path(cmd[0]).name
            if exe == "flatpak":
                return _proc("md.obsidian.Obsidian\tObsidian\tMarkdown knowledge base\t1.7.7\n")
            if exe == "snap":
                return _proc(
                    "Name       Version  Publisher   Notes    Summary\n"
                    "obsidian   1.7.7    obsidian**  classic  Knowledge base on local Markdown files\n"
                )
            if exe == "apt-cache":
                return _proc("obsidian-icon-theme - Obsidian icon theme\n")
            return _proc("", returncode=1)

        def _fake_json(url: str):
            if "api.github.com/search/repositories" in url:
                return {
                    "items": [
                        {
                            "full_name": "obsidianmd/obsidian-releases",
                            "name": "obsidian-releases",
                            "stargazers_count": 21000,
                            "description": "Community plugins and releases for Obsidian",
                            "html_url": "https://github.com/obsidianmd/obsidian-releases",
                        },
                        {
                            "full_name": "random/obsidian-notes-fork",
                            "name": "obsidian-notes-fork",
                            "stargazers_count": 5,
                            "description": "Unrelated fork",
                            "html_url": "https://github.com/random/obsidian-notes-fork",
                        },
                    ]
                }
            if "api.github.com/repos/obsidianmd/obsidian-releases/releases/latest" in url:
                return {
                    "tag_name": "v1.7.7",
                    "assets": [
                        {
                            "name": "Obsidian-1.7.7.AppImage",
                            "browser_download_url": "https://github.com/obsidianmd/obsidian-releases/releases/download/v1.7.7/Obsidian-1.7.7.AppImage",
                        },
                        {
                            "name": "obsidian_1.7.7_amd64.deb",
                            "browser_download_url": "https://github.com/obsidianmd/obsidian-releases/releases/download/v1.7.7/obsidian_1.7.7_amd64.deb",
                        },
                        {
                            "name": "Obsidian-1.7.7.exe",
                            "browser_download_url": "https://github.com/obsidianmd/obsidian-releases/releases/download/v1.7.7/Obsidian-1.7.7.exe",
                        },
                    ],
                }
            if "pypi.org" in url:
                return {}
            if "registry.npmjs.org" in url:
                return {"objects": []}
            return {}

        with mock.patch("orbo.search.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"):
            matches, warnings = search_packages(
                "obsidian",
                self.cfg,
                enabled_override={"flatpak", "snap", "apt", "appimage", "deb", "uv", "npm"},
                cmd_runner=_fake_cmd,
                json_fetcher=_fake_json,
            )

        self.assertEqual(warnings, [])
        managers = {m.route.manager for m in matches}
        self.assertTrue({"flatpak", "snap", "deb", "appimage"}.issubset(managers))
        # Official exact / base-name matches float ahead of weak theme/fork matches
        top_managers = [m.route.manager for m in matches[:4]]
        self.assertIn("flatpak", top_managers)
        self.assertIn("snap", top_managers)
        self.assertTrue(all("exe" not in m.route.label.lower() for m in matches))

        # --prefer filters to matching manager only
        with mock.patch("orbo.search.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"):
            only_ai, _ = search_packages(
                "obsidian",
                self.cfg,
                prefer="appimage",
                enabled_override={"flatpak", "snap", "appimage", "deb"},
                cmd_runner=_fake_cmd,
                json_fetcher=_fake_json,
            )
        self.assertEqual(len(only_ai), 1)
        self.assertEqual(only_ai[0].route.manager, "appimage")

    def test_search_skips_disabled_managers_and_offline(self) -> None:
        called_urls: list[str] = []

        def _fake_json(url: str):
            called_urls.append(url)
            return {}

        def _fake_cmd(cmd: list[str], _timeout: int) -> subprocess.CompletedProcess[str]:
            return _proc("ruff - Python linter\n")

        with mock.patch("orbo.search.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"):
            matches, _ = search_packages(
                "ruff",
                self.cfg,
                offline=True,
                enabled_override={"apt"},
                cmd_runner=_fake_cmd,
                json_fetcher=_fake_json,
            )
        self.assertEqual(called_urls, [])
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].route.manager, "apt")

    def test_search_pypi_npm_and_crates(self) -> None:
        def _fake_json(url: str):
            if "pypi.org/pypi/ruff/json" in url:
                return {"info": {"name": "ruff", "version": "0.9.0", "summary": "Fast Python linter"}}
            if "registry.npmjs.org" in url:
                return {"objects": [{"package": {"name": "ruff", "version": "0.1.0", "description": "Wrapper"}}]}
            if "crates.io" in url:
                return {"crates": [{"name": "ruff", "max_stable_version": "0.0.1", "description": "Stub", "downloads": 50}]}
            return {}

        matches, _ = search_packages(
            "ruff",
            self.cfg,
            enabled_override={"uv", "npm", "cargo"},
            json_fetcher=_fake_json,
        )
        self.assertEqual({m.route.manager for m in matches}, {"uv", "npm", "cargo"})

    def test_npm_type_definitions_and_no_bin_penalized(self) -> None:
        def _fake_cmd(cmd: list[str], _timeout: int) -> subprocess.CompletedProcess[str]:
            if Path(cmd[0]).name == "flatpak":
                return _proc("md.obsidian.Obsidian\tObsidian\tMarkdown knowledge base\t1.16.2\n")
            return _proc("", returncode=1)

        def _fake_json(url: str):
            if "api.github.com" in url:
                raise urllib.error.HTTPError(url, 403, "rate limit exceeded", None, io.BytesIO(b"rate limit"))  # type: ignore[arg-type]
            if "registry.npmjs.org/-/v1/search" in url:
                return {"objects": [{"package": {"name": "obsidian", "version": "1.16.0", "description": "Type definitions for the latest Obsidian API"}}]}
            if "registry.npmjs.org/obsidian/latest" in url:
                return {"name": "obsidian", "version": "1.16.0"}
            if "pypi.org/pypi/obsidian/json" in url:
                return {"info": {"name": "Obsidian", "version": "1.2", "summary": "Obsidian make web crawl easier", "classifiers": []}}
            return {}

        import urllib.error
        with mock.patch("orbo.search.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"):
            matches, warnings = search_packages(
                "obsidian",
                self.cfg,
                enabled_override={"flatpak", "npm", "uv", "appimage"},
                cmd_runner=_fake_cmd,
                json_fetcher=_fake_json,
            )

        self.assertEqual(matches[0].route.manager, "flatpak")
        npm_match = next(m for m in matches if m.route.manager == "npm")
        self.assertLess(npm_match.match_score, matches[0].match_score)
        self.assertIn("type definitions", npm_match.route.metadata.get("non_app_warning", "").lower())
        self.assertTrue(any("GITHUB_TOKEN" in w for w in warnings))

    def test_pick_package_match_select_and_cancel(self) -> None:
        m1 = PackageMatch(
            route=RouteCandidate(manager="flatpak", kind="manager_pkg", target="md.obsidian.Obsidian", score=100, label="Flatpak (md.obsidian.Obsidian)", reason="exact", version="1.7.7"),
            display_name="Obsidian",
            description="Markdown notes",
            source="flatpak",
            match_score=100,
        )
        m2 = PackageMatch(
            route=RouteCandidate(manager="snap", kind="manager_pkg", target="obsidian", score=99, label="Snap (obsidian)", reason="exact", version="1.7.7"),
            display_name="obsidian",
            description="Markdown notes",
            source="snap",
            match_score=99,
        )
        out = io.StringIO()
        keys = iter(["DOWN", "ENTER"])
        picked = pick_package_match([m1, m2], "obsidian", key_reader=lambda: next(keys), out=out)
        self.assertIs(picked, m2)

        cancel_keys = iter(["ESC"])
        cancelled = pick_package_match([m1, m2], "obsidian", key_reader=lambda: next(cancel_keys), out=io.StringIO())
        self.assertIsNone(cancelled)

    def test_cli_get_confirmation_gates(self) -> None:
        sample_match = PackageMatch(
            route=RouteCandidate(
                manager="flatpak",
                kind="manager_pkg",
                target="md.obsidian.Obsidian",
                score=100,
                label="Flatpak (md.obsidian.Obsidian)",
                reason="exact",
                package_name="md.obsidian.Obsidian",
                version="1.7.7",
            ),
            display_name="Obsidian",
            description="Markdown knowledge base",
            source="flatpak",
            match_score=100,
            source_url="https://flathub.org/apps/md.obsidian.Obsidian",
        )
        ok_res = InstallResult(
            ok=True,
            name="obsidian",
            version="1.7.7",
            manager="flatpak",
            message="Installed 'md.obsidian.Obsidian' via flatpak.",
        )

        # 1. Non-interactive without --yes must NOT install
        with mock.patch("orbo.cli.search_packages", return_value=([sample_match], [])), \
             mock.patch("orbo.cli.is_interactive", return_value=False), \
             mock.patch("orbo.cli.install_route") as inst_mock:
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["get", "obsidian"])
            self.assertEqual(rc, 1)
            inst_mock.assert_not_called()
            self.assertIn("--yes", buf.getvalue())

        # 2. Non-interactive with --yes installs top match
        with mock.patch("orbo.cli.search_packages", return_value=([sample_match], [])), \
             mock.patch("orbo.cli.is_interactive", return_value=False), \
             mock.patch("orbo.cli.install_route", return_value=ok_res) as inst_mock:
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["get", "obsidian", "--yes", "--json"])
            self.assertEqual(rc, 0)
            inst_mock.assert_called_once()
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["selected"]["target"], "md.obsidian.Obsidian")

        # 3. Interactive single match declined -> exit 0, no install
        with mock.patch("orbo.cli.search_packages", return_value=([sample_match], [])), \
             mock.patch("orbo.cli.is_interactive", return_value=True), \
             mock.patch("orbo.cli.prompt_confirm_choice", return_value=False), \
             mock.patch("orbo.cli.install_route") as inst_mock:
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["get", "obsidian"])
            self.assertEqual(rc, 0)
            inst_mock.assert_not_called()
            self.assertIn("Cancelled", buf.getvalue())

        # 4. Interactive single match accepted -> installs
        with mock.patch("orbo.cli.search_packages", return_value=([sample_match], [])), \
             mock.patch("orbo.cli.is_interactive", return_value=True), \
             mock.patch("orbo.cli.prompt_confirm_choice", return_value=True), \
             mock.patch("orbo.cli.install_route", return_value=ok_res) as inst_mock:
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["get", "obsidian"])
            self.assertEqual(rc, 0)
            inst_mock.assert_called_once()

        # 5. --dry-run previews without prompting or installing
        dry_res = InstallResult(ok=True, dry_run=True, name="obsidian", manager="flatpak", message="Would run flatpak install md.obsidian.Obsidian")
        with mock.patch("orbo.cli.search_packages", return_value=([sample_match], [])), \
             mock.patch("orbo.cli.is_interactive", return_value=True), \
             mock.patch("orbo.cli.prompt_confirm_choice") as prompt_mock, \
             mock.patch("orbo.cli.install_route", return_value=dry_res) as inst_mock:
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["get", "obsidian", "--dry-run"])
            self.assertEqual(rc, 0)
            prompt_mock.assert_not_called()
            self.assertTrue(inst_mock.call_args.kwargs["dry_run"])

        # 6. No matches returns failure with orbo ask suggestion
        with mock.patch("orbo.cli.search_packages", return_value=([], [])):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["get", "nonexistentpkgxyz"])
            self.assertEqual(rc, 1)
            self.assertIn("orbo ask", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
