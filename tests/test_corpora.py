from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SRC = str(REPO_ROOT / "src")
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
sys.path.insert(0, PROJECT_SRC)

from orbo.config import Config
from orbo.detect import analyze_url_routes
from orbo.hooks import inspect_command_risks
from orbo.search import search_packages


def _load_fixture(filename: str) -> dict:
    return json.loads((FIXTURES_DIR / filename).read_text(encoding="utf-8"))


def _make_json_fetcher(table: dict[str, object]):
    def _fetch(url: str):
        if url in table:
            return table[url]
        raise urllib.error.URLError("mock 404: not in fixture")

    return _fetch


class TestCorpora(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_env = {
            k: os.environ.get(k)
            for k in ("ORBO_CONFIG_DIR", "ORBO_DATA_DIR", "ORBO_STATE_DIR", "ORBO_CACHE_DIR", "ORBO_BIN_DIR", "ORBO_APPS_DIR", "NO_COLOR")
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

    def test_deep_analyzer_golden_corpus(self) -> None:
        corpus = _load_fixture("analyzer_corpus.json")
        self.assertEqual(corpus["schema_version"], 1)

        seen_ids: set[str] = set()
        for case in corpus["url_route_cases"]:
            cid = case["id"]
            self.assertNotIn(cid, seen_ids)
            seen_ids.add(cid)
            with self.subTest(url_case=cid):
                jfetch = _make_json_fetcher(case.get("mock_json") or {})
                with (
                    mock.patch("orbo.detect.has_libfuse2", return_value=bool(case["has_libfuse2"])),
                    mock.patch("orbo.detect.normalize_host_arch", return_value="x86_64"),
                ):
                    routes, warnings = analyze_url_routes(
                        case["url"],
                        self.cfg,
                        exact_version=bool(case["exact_version"]),
                        json_fetcher=jfetch,
                        enabled_override=set(case["enabled"]),
                    )
                self.assertTrue(routes, f"No routes returned for {cid}: {warnings}")
                top = routes[0]
                self.assertEqual(top.manager, case["expected_top_manager"])
                self.assertEqual(top.package_name, case["expected_package"])
                if case["expected_version"] is not None:
                    self.assertEqual(top.version, case["expected_version"])
                if case["expected_warning_contains"] is not None:
                    joined = " ".join(warnings)
                    self.assertIn(case["expected_warning_contains"], joined)

        for case in corpus["command_risk_cases"]:
            cid = case["id"]
            self.assertNotIn(cid, seen_ids)
            seen_ids.add(cid)
            with self.subTest(risk_case=cid):
                findings = inspect_command_risks(case["command"])
                self.assertEqual(bool(findings), bool(case["expect_flagged"]), findings)
                if case["expected_substring"] is not None:
                    self.assertTrue(
                        any(case["expected_substring"].lower() in f.lower() for f in findings),
                        findings,
                    )

    def test_ranking_evaluator_golden_corpus(self) -> None:
        corpus = _load_fixture("ranking_corpus.json")
        self.assertEqual(corpus["schema_version"], 1)

        seen_ids: set[str] = set()
        for case in corpus["cases"]:
            cid = case["id"]
            self.assertNotIn(cid, seen_ids)
            seen_ids.add(cid)
            with self.subTest(ranking_case=cid):
                mock_cmds: dict[str, str] = case.get("mock_cmds") or {}
                jfetch = _make_json_fetcher(case.get("mock_json") or {})

                def _cmd_runner(cmd: list[str], _timeout: int, cmds=mock_cmds) -> subprocess.CompletedProcess[str]:
                    exe = Path(cmd[0]).name
                    if exe in cmds:
                        return subprocess.CompletedProcess(cmd, 0, stdout=cmds[exe], stderr="")
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

                with mock.patch("orbo.search.shutil.which", side_effect=lambda b: f"/usr/bin/{b}"), \
                     mock.patch("orbo.detect.has_libfuse2", return_value=bool(case["has_libfuse2"])):
                    matches, _warnings = search_packages(
                        case["query"],
                        self.cfg,
                        prefer=case.get("prefer"),
                        enabled_override=set(case["enabled"]),
                        cmd_runner=_cmd_runner,
                        json_fetcher=jfetch,
                    )
                self.assertTrue(matches, f"No matches returned for {cid}")
                self.assertEqual(matches[0].route.manager, case["expected_first_manager"])
                if "expected_exact_count" in case:
                    self.assertEqual(len(matches), case["expected_exact_count"])

                actual_order = [m.route.manager for m in matches]
                subset = case["expected_manager_order_subset"]
                positions = [actual_order.index(mgr) for mgr in subset]
                self.assertEqual(positions, sorted(positions), f"Unexpected order {actual_order} for {subset}")

                for pen_mgr in case.get("expected_penalized_managers") or []:
                    m = next(x for x in matches if x.route.manager == pen_mgr)
                    self.assertTrue(
                        isinstance(m.route.metadata, dict) and bool(m.route.metadata.get("non_app_warning")),
                        f"Expected non_app_warning on {pen_mgr}",
                    )

    def test_ci_pr_discussion_and_harness_reference_corpora(self) -> None:
        # 1. CI failure-mode corpus
        ci_doc = _load_fixture("ci_failure_modes.json")
        self.assertEqual(ci_doc["schema_version"], 1)
        self.assertTrue((REPO_ROOT / ci_doc["doc"]).is_file())
        ci_ids = [c["id"] for c in ci_doc["cases"]]
        self.assertEqual(len(ci_ids), len(set(ci_ids)))
        self.assertGreaterEqual(len(ci_ids), 5)
        for c in ci_doc["cases"]:
            for key in ("id", "workflow", "symptom", "category", "root_cause", "remediation"):
                self.assertTrue(str(c.get(key) or "").strip(), f"Missing {key} in {c}")

        # 2. PR triage reference corpus
        pr_doc = _load_fixture("pr_triage_corpus.json")
        self.assertEqual(pr_doc["schema_version"], 1)
        allowed_pr_actions = {"approve", "needs_changes", "salvage", "close", "reopen"}
        pr_ids = [c["id"] for c in pr_doc["cases"]]
        self.assertEqual(len(pr_ids), len(set(pr_ids)))
        for c in pr_doc["cases"]:
            self.assertIn(c["expected_action"], allowed_pr_actions)
            self.assertTrue(c.get("signals"))
            self.assertTrue(c.get("rationale"))

        # 3. Discussion triage reference corpus
        disc_doc = _load_fixture("discussion_triage_corpus.json")
        self.assertEqual(disc_doc["schema_version"], 1)
        allowed_disc = set(disc_doc["allowed_classifications"])
        self.assertEqual(allowed_disc, {"informational", "answered", "no-response"})
        disc_ids = [c["id"] for c in disc_doc["cases"]]
        self.assertEqual(len(disc_ids), len(set(disc_ids)))
        for c in disc_doc["cases"]:
            self.assertIn(c["expected_classification"], allowed_disc)
            self.assertTrue(c.get("summary"))

        # 4. Harness compatibility matrix matches repo policies
        harness_doc = _load_fixture("harness_compatibility.json")
        self.assertEqual(harness_doc["schema_version"], 1)
        self.assertTrue((REPO_ROOT / harness_doc["doc"]).is_file())
        self.assertEqual(harness_doc["default_ai_provider"], "gemini")

        example_cfg = json.loads((REPO_ROOT / "config.example.json").read_text(encoding="utf-8"))
        self.assertTrue(example_cfg["default_model"].startswith(harness_doc["default_model_prefix"]))

        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject["project"]["dependencies"], [])
        self.assertFalse(harness_doc["requires_third_party_runtime_deps"])

        surfaces = {s["id"]: s for s in harness_doc["surfaces"]}
        self.assertTrue(surfaces["gemini"]["is_default_provider"])
        self.assertTrue(surfaces["gemini"]["adapter_bundled"])
        for ext_id in ("claude", "codex", "opencode", "zed", "dmux"):
            self.assertIn(ext_id, surfaces)
            self.assertFalse(surfaces[ext_id]["adapter_bundled"])
            self.assertFalse(surfaces[ext_id]["is_default_provider"])
            self.assertTrue(surfaces[ext_id]["cli_compatible"])


if __name__ == "__main__":
    unittest.main()
