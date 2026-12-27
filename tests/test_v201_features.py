from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, PROJECT_SRC)

from orbo import cli
from orbo.ai import (
    AskRecommendation,
    AskResult,
    debug_with_gemini,
    save_api_key,
    split_ask_queries,
)
from orbo.config import Config, get_paths, load_config, save_config
from orbo.hooks import GetAutoSelectResult
from orbo.interactive import run_interactive_config, run_interactive_debug_menu
from orbo.models import InstallResult, ManagerStatus, RouteCandidate
from orbo.progress import (
    InstallSession,
    clear_retained_logs,
    format_bytes,
    format_duration,
    list_retained_logs,
    parse_subprocess_progress,
    read_log_tail,
    redact_secrets,
    run_logged_subprocess,
)
from orbo.registry import Registry
from orbo.search import PackageMatch


def _keys(*seq: str):
    it = iter(seq)
    return lambda: next(it)


def _inputs(*seq: str):
    it = iter(seq)
    return lambda _p="": next(it)


def _gemini_payload(obj: dict) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(obj)}]}}]}


class TestV201Features(unittest.TestCase):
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
                "ORBO_QUIET",
                "GEMINI_API_KEY",
                "GOOGLE_API_KEY",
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
        os.environ.pop("ORBO_QUIET", None)
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("GOOGLE_API_KEY", None)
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

    def test_progress_eta_redaction_subprocess_logging_and_log_retention(self) -> None:
        # Helpers
        self.assertEqual(format_duration(5), "00:05")
        self.assertEqual(format_duration(125), "02:05")
        self.assertEqual(format_duration(3720), "1h02m")
        self.assertEqual(format_bytes(512), "512 B")
        self.assertEqual(format_bytes(2 * 1024 * 1024), "2.0 MB")
        self.assertAlmostEqual(parse_subprocess_progress("Downloading 45% complete") or 0.0, 0.45)
        self.assertAlmostEqual(parse_subprocess_progress("[3/10] Installing crate") or 0.0, 0.30)
        self.assertIsNone(parse_subprocess_progress("plain output line"))

        # Secret redaction scrubs Gemini keys, OAuth tokens, GitHub tokens, auth headers
        dirty = (
            "key=AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz123456 "
            "Authorization: Bearer ya29.a0AbCdEfGhIjKlMnOp "
            "ghp_1234567890abcdefghij1234567890abcd"
        )
        scrubbed = redact_secrets(dirty)
        self.assertNotIn("AIzaSy", scrubbed)
        self.assertNotIn("ya29.", scrubbed)
        self.assertNotIn("ghp_", scrubbed)
        self.assertIn("[REDACTED_GEMINI_KEY]", scrubbed)
        self.assertIn("[REDACTED_GH_TOKEN]", scrubbed)

        # Default retain_logs=False: success does NOT write retained log; failure writes last_failure.log
        cfg_off = Config(retain_logs=False)
        buf = io.StringIO()
        with InstallSession(action="install", label="okapp", paths=self.paths, config=cfg_off, stream=buf) as sess:
            sess.start_item(1, 1, "okapp")
            sess.update_download(512 * 1024, 1024 * 1024, label="okapp.tar.gz")
            proc = run_logged_subprocess([sys.executable, "-c", "print('Step 50%'); print('AIzaSyFakeKey1234567890123456')"])
            self.assertEqual(proc.returncode, 0)
            sess.finish_item("okapp", ok=True, summary="done")
            sess.finalize(ok=True)
        self.assertIsNone(sess.saved_log_path)
        self.assertEqual(list_retained_logs(self.paths), [])
        self.assertIn("completed", buf.getvalue())
        self.assertNotIn("AIzaSyFakeKey", buf.getvalue())

        # Failure always writes last_failure.log (mode 0600, redacted)
        buf_fail = io.StringIO()
        with InstallSession(action="install", label="badapp", paths=self.paths, config=cfg_off, stream=buf_fail) as sess_f:
            sess_f.start_item(1, 1, "badapp")
            sess_f.log("Error with AIzaSySuperSecretKey999999999999", level="ERROR")
            sess_f.finish_item("badapp", ok=False, summary="boom")
            sess_f.finalize(ok=False, summary="boom")
        self.assertTrue(self.paths.last_failure_log.is_file())
        mode = stat.S_IMODE(self.paths.last_failure_log.stat().st_mode)
        self.assertEqual(mode, 0o600)
        fail_text = read_log_tail(self.paths.last_failure_log)
        self.assertNotIn("AIzaSySuperSecretKey", fail_text)
        self.assertIn("[REDACTED_GEMINI_KEY]", fail_text)

        # retain_logs=True writes timestamped retained log (mode 0600)
        cfg_on = Config(retain_logs=True)
        with InstallSession(action="get", label="ripgrep", paths=self.paths, config=cfg_on, stream=io.StringIO()) as sess_r:
            sess_r.start_item(1, 1, "ripgrep")
            sess_r.log("Installed ripgrep cleanly")
            sess_r.finish_item("ripgrep", ok=True)
            saved = sess_r.finalize(ok=True)
        self.assertIsNotNone(saved)
        assert saved is not None
        self.assertTrue(saved.is_file())
        self.assertEqual(stat.S_IMODE(saved.stat().st_mode), 0o600)
        logs = list_retained_logs(self.paths)
        self.assertEqual(len(logs), 2)  # 1 retained + 1 last_failure
        self.assertEqual(clear_retained_logs(self.paths), 2)
        self.assertEqual(list_retained_logs(self.paths), [])

    def test_debug_with_gemini_and_interactive_debug_menu(self) -> None:
        cfg = Config(retain_logs=True)
        # Seed a failure log containing a secret to verify redaction before sending to Gemini
        with InstallSession(action="install", label="marktext", paths=self.paths, config=cfg, stream=io.StringIO()) as sess:
            sess.log("dlopen(): error loading libfuse.so.2 (key=AIzaSyNeverLeakThisKey1234567890)", level="ERROR")
            sess.finalize(ok=False, summary="AppImage mount failed")

        # Without auth -> clear actionable failure
        unauth = debug_with_gemini("", self.paths, cfg, registry=self.reg)
        self.assertFalse(unauth.ok)
        self.assertIn("No Gemini authentication", unauth.reason or "")

        save_api_key(self.paths, "test-debug-key")
        sent_payloads: list[dict] = []

        def _fake_post(_url: str, payload: dict, _headers: dict) -> dict:
            sent_payloads.append(payload)
            return _gemini_payload({
                "summary": "AppImage failed because libfuse.so.2 is missing on Ubuntu.",
                "root_cause": "Missing libfuse.so.2 library.",
                "likely_causes": ["Host uses fuse3 without libfuse2t64."],
                "fix_steps": ["Install the Linux .tar.gz release instead of AppImage.", "Or run `orbo update marktext` to migrate automatically."],
                "orbo_commands": ["orbo get marktext --prefer archive"],
                "warnings": [],
            })

        diag = debug_with_gemini("MarkText won't launch", self.paths, cfg, registry=self.reg, post_json=_fake_post)
        self.assertTrue(diag.ok, diag.reason)
        self.assertIn("libfuse.so.2", diag.root_cause)
        self.assertEqual(diag.orbo_commands, ["orbo get marktext --prefer archive"])
        self.assertIsNotNone(diag.log_path)
        # Confirm secret was scrubbed BEFORE sending payload to Gemini!
        sent_str = json.dumps(sent_payloads)
        self.assertNotIn("AIzaSyNeverLeakThisKey", sent_str)
        self.assertIn("[REDACTED_GEMINI_KEY]", sent_str)

        # Interactive debug menu toggles retain_logs and runs debug_fn
        cfg_menu = Config(retain_logs=False)
        out = io.StringIO()
        # 1 (toggle retain_logs ON), 2 (Debug with Gemini -> enter empty problem), 5 (Done)
        changed = run_interactive_debug_menu(
            self.paths,
            cfg_menu,
            registry=self.reg,
            key_reader=_keys("1", "2", "5"),
            input_fn=_inputs(""),
            out=out,
            debug_fn=lambda prob, p, c, registry=None: diag,
        )
        self.assertTrue(changed)
        self.assertTrue(load_config(self.paths).retain_logs)
        self.assertIn("Missing libfuse.so.2", out.getvalue())

        # Accessible from `orbo config` interactive wizard (option 10: Debug with Gemini & log retention)
        cfg_wiz = Config(retain_logs=False)
        fake_mgrs = [
            ManagerStatus(
                name="apt", category="system", description="apt",
                installed=True, enabled=True, binary_path="/usr/bin/apt-get",
                baseline=True, install_supported=False, install_hint="",
            )
        ]
        # Down x9 reaches option 10 (debug_logs), Enter -> 1 (toggle retain_logs ON) -> 5 (Back) -> END, UP, ENTER (Save & exit)
        with mock.patch("orbo.interactive.list_managers", return_value=fake_mgrs):
            saved = run_interactive_config(
                self.paths,
                cfg_wiz,
                key_reader=_keys(*(["DOWN"] * 9), "ENTER", "1", "5", "END", "UP", "ENTER"),
                out=io.StringIO(),
            )
        self.assertTrue(saved)
        self.assertTrue(load_config(self.paths).retain_logs)

    def test_split_queries_and_multi_get_per_page_vs_gemini_autoselect(self) -> None:
        # split_get_queries keeps scoped npm packages and quoted multi-word names intact
        self.assertEqual(cli.split_get_queries(["ripgrep", "bat", "fd"]), ["ripgrep", "bat", "fd"])
        self.assertEqual(cli.split_get_queries(["ripgrep,", "bat,", "fd"]), ["ripgrep", "bat", "fd"])
        self.assertEqual(cli.split_get_queries(["visual studio code"]), ["visual studio code"])
        self.assertEqual(cli.split_get_queries(["@cloudflare/cf", "prettier"]), ["@cloudflare/cf", "prettier"])

        def _make_matches(pkg: str) -> list[PackageMatch]:
            return [
                PackageMatch(
                    route=RouteCandidate(manager="apt", kind="manager_pkg", target=pkg, score=90, label=f"apt ({pkg})", reason="apt", package_name=pkg),
                    display_name=pkg,
                    source="apt",
                    match_score=90,
                ),
                PackageMatch(
                    route=RouteCandidate(manager="cargo", kind="manager_pkg", target=pkg, score=85, label=f"cargo ({pkg})", reason="crates.io", package_name=pkg),
                    display_name=pkg,
                    source="crates.io",
                    match_score=85,
                ),
            ]

        installed_targets: list[tuple[str, str]] = []

        def _fake_install_route(route, paths, config, registry, **kwargs):
            installed_targets.append((route.manager, route.target))
            return InstallResult(ok=True, name=route.target, manager=route.manager, message=f"Installed {route.target} via {route.manager}.")

        # 1. Interactive multi-get (autoselect OFF): each program gets its own selection page!
        #    ripgrep -> picks cargo (idx 1), bat -> skipped (None), fd -> picks apt (idx 0)
        page_calls: list[tuple[str, str | None, bool]] = []

        def _fake_pick(matches, query, *, page_label=None, allow_skip=False, **kwargs):
            page_calls.append((query, page_label, allow_skip))
            if query == "ripgrep":
                return matches[1]  # cargo
            if query == "bat":
                return None  # skipped
            return matches[0]  # apt

        with mock.patch("orbo.cli.search_packages", side_effect=lambda q, *a, **kw: (_make_matches(q), [])), \
             mock.patch("orbo.cli.is_interactive", return_value=True), \
             mock.patch("orbo.cli.pick_package_match", side_effect=_fake_pick), \
             mock.patch("orbo.cli.install_route", side_effect=_fake_install_route):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["get", "ripgrep", "bat", "fd"])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertEqual(page_calls, [("ripgrep", "[1/3]", True), ("bat", "[2/3]", True), ("fd", "[3/3]", True)])
        self.assertEqual(installed_targets, [("cargo", "ripgrep"), ("apt", "fd")])

        # 2. Multi-get with Gemini `get_auto_select` ON: auto-selects without opening per-program pages!
        installed_targets.clear()
        cfg = load_config(self.paths)
        cfg.hooks["get_auto_select"] = True
        save_config(self.paths, cfg)

        def _fake_auto_select(q, matches, paths, config):
            return GetAutoSelectResult(ok=True, model="gemini-3.5-flash-lite", selected_index=1, confidence="high", official=True, reason="Official latest crates.io build")

        with mock.patch("orbo.cli.search_packages", side_effect=lambda q, *a, **kw: (_make_matches(q), [])), \
             mock.patch("orbo.cli.is_interactive", return_value=True), \
             mock.patch("orbo.cli.run_hook_get_auto_select", side_effect=_fake_auto_select), \
             mock.patch("orbo.cli.pick_package_match") as pick_mock, \
             mock.patch("orbo.cli.install_route", side_effect=_fake_install_route):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["get", "ripgrep", "bat", "fd", "--json"])
        self.assertEqual(rc, 0, buf.getvalue())
        pick_mock.assert_not_called()
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["multi"])
        self.assertEqual(len(payload["results"]), 3)
        self.assertEqual(installed_targets, [("cargo", "ripgrep"), ("cargo", "bat"), ("cargo", "fd")])

        # 3. Non-interactive multi-get without --yes and without autoselect refuses cleanly
        cfg.hooks["get_auto_select"] = False
        save_config(self.paths, cfg)
        with mock.patch("orbo.cli.search_packages", side_effect=lambda q, *a, **kw: (_make_matches(q), [])), \
             mock.patch("orbo.cli.is_interactive", return_value=False), \
             mock.patch("orbo.cli.install_route") as inst_mock:
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["get", "ripgrep", "bat", "--json"])
        self.assertEqual(rc, 1)
        inst_mock.assert_not_called()
        p_guard = json.loads(buf.getvalue())
        self.assertTrue(p_guard["needs_confirmation"])
        self.assertEqual(p_guard["queries"], ["ripgrep", "bat"])

    def test_split_ask_queries_and_multi_ask_workflow(self) -> None:
        # Delimiter parsing preserves URLs, paths, and CLI/TUI while splitting spaced / // :: ; |
        self.assertEqual(
            split_ask_queries(["markdown", "editor", "/", "pdf", "viewer", "/", "git", "tui"]),
            ["markdown editor", "pdf viewer", "git tui"],
        )
        self.assertEqual(
            split_ask_queries(["program1 / program 2 / program 3"]),
            ["program1", "program 2", "program 3"],
        )
        self.assertEqual(
            split_ask_queries(["fast", "CLI/TUI", "viewer", "//", "https://example.com/a/b", "alternative"]),
            ["fast CLI/TUI viewer", "https://example.com/a/b alternative"],
        )
        self.assertEqual(
            split_ask_queries(["fast", "terminal", "markdown", "viewer"]),
            ["fast terminal markdown viewer"],
        )

        # Multi-ask JSON preserves order and runs one Gemini query per program
        asked: list[str] = []

        def _fake_ask(q, paths, config, model_override=None):
            asked.append(q)
            return AskResult(
                ok=True,
                query=q,
                model="gemini-3.5-flash-lite",
                auth_mode="api_key",
                answer_summary=f"Best option for {q}",
                recommendations=[
                    AskRecommendation(
                        name=f"{q.split()[0]}-app",
                        summary=f"Tool for {q}",
                        install_route="github",
                        command=f"orbo https://github.com/org/{q.split()[0]}",
                        url=f"https://github.com/org/{q.split()[0]}",
                        installable=True,
                    )
                ],
            )

        with mock.patch("orbo.cli.ask_gemini", side_effect=_fake_ask):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["ask", "markdown", "editor", "/", "pdf", "viewer", "/", "git", "tui", "--json"])
        self.assertEqual(rc, 0, buf.getvalue())
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["multi"])
        self.assertEqual(payload["queries"], ["markdown editor", "pdf viewer", "git tui"])
        self.assertEqual([r["query"] for r in payload["results"]], ["markdown editor", "pdf viewer", "git tui"])

        # Interactive multi-ask presents one picker page per query and installs all selected recommendations
        picked_titles: list[str | None] = []
        installed_urls: list[str] = []

        def _fake_pick_recs(recs, *, title=None, **kwargs):
            picked_titles.append(title)
            return [(recs[0], recs[0].url)]

        def _fake_inst_target(target, *a, **kw):
            installed_urls.append(target)
            return InstallResult(ok=True, name=target.rsplit("/", 1)[-1], manager="archive", message=f"Installed {target}")

        with mock.patch("orbo.cli.ask_gemini", side_effect=_fake_ask), \
             mock.patch("orbo.cli.is_interactive", return_value=True), \
             mock.patch("orbo.cli.prompt_confirm_choice", return_value=True), \
             mock.patch("orbo.cli.pick_ask_recommendations", side_effect=_fake_pick_recs), \
             mock.patch("orbo.cli.install_target", side_effect=_fake_inst_target):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["ask", "markdown", "editor", "/", "pdf", "viewer"])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertEqual(len(picked_titles), 2)
        self.assertIn("[1/2]", picked_titles[0] or "")
        self.assertIn("[2/2]", picked_titles[1] or "")
        self.assertEqual(installed_urls, ["https://github.com/org/markdown", "https://github.com/org/pdf"])


if __name__ == "__main__":
    unittest.main()
