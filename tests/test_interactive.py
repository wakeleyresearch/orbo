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

from orbo.ai import AskRecommendation
from orbo.config import Config, DEFAULT_TIE_BREAK_ORDER, get_paths, load_config, save_config
from orbo.interactive import (
    extract_install_target_from_rec,
    pick_ask_recommendations,
    pick_installs,
    run_interactive_auth_setup,
    run_interactive_config,
    run_interactive_managers_install,
    run_interactive_managers_select,
)
from orbo.models import ManagerStatus, TrackedInstall
from orbo.tui import (
    CheckItem,
    SelectOption,
    prompt_confirm_choice,
    prompt_text,
    reorder_list,
    select_one,
    toggle_many,
)


def _keys(*seq: str):
    it = iter(seq)
    return lambda: next(it)


def _inputs(*seq: str):
    it = iter(seq)
    return lambda _prompt="": next(it)


def _fake_manager(name: str, *, category: str = "system", installed: bool = True, enabled: bool = True, install_supported: bool = False) -> ManagerStatus:
    return ManagerStatus(
        name=name,
        category=category,
        description=f"{name} desc",
        installed=installed,
        enabled=enabled,
        binary_path=f"/usr/bin/{name}" if installed else None,
        baseline=installed,
        install_supported=install_supported,
        install_hint=f"install {name}",
    )


def _fake_install(install_id: str, name: str, manager: str = "appimage") -> TrackedInstall:
    return TrackedInstall(
        id=install_id,
        name=name,
        version="1.0.0",
        manager=manager,
        install_kind=manager,
        source=f"/tmp/{name}",
        source_url=None,
        package_name=name,
        install_path=f"/tmp/apps/{name}",
        bin_paths=[f"/tmp/bin/{name}"],
        aliases=[name],
        source_sha256="a" * 64,
        installed_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        last_verify_status="OK",
    )


class TestTuiWidgets(unittest.TestCase):
    def test_select_one_arrows_skip_disabled_and_cancel(self) -> None:
        opts = [
            SelectOption("a", "Alpha"),
            SelectOption("b", "Beta", disabled=True),
            SelectOption("c", "Gamma"),
        ]
        out = io.StringIO()
        # Down skips disabled Beta -> Gamma, Enter selects Gamma.
        val = select_one("Pick one", opts, key_reader=_keys("DOWN", "ENTER"), out=out)
        self.assertEqual(val, "c")

        # Quick numeric pick 3 selects Gamma; 2 (disabled) is ignored, then q cancels.
        self.assertEqual(select_one("Pick one", opts, key_reader=_keys("3"), out=io.StringIO()), "c")
        self.assertIsNone(select_one("Pick one", opts, key_reader=_keys("2", "q"), out=io.StringIO()))

    def test_select_one_fallback(self) -> None:
        opts = [SelectOption("x", "X"), SelectOption("y", "Y")]
        out = io.StringIO()
        val = select_one("Pick", opts, default_index=0, input_fn=_inputs("bad", "2"), out=out)
        self.assertEqual(val, "y")

    def test_toggle_many_space_all_none_and_disabled(self) -> None:
        items = [
            CheckItem("a", "Alpha", checked=True),
            CheckItem("b", "Beta", checked=False, disabled=True),
            CheckItem("c", "Gamma", checked=False),
        ]
        out = io.StringIO()
        # Toggle a off, move to b (disabled, space ignored), move to c, toggle on, enter.
        res = toggle_many("Checks", items, key_reader=_keys("SPACE", "DOWN", "SPACE", "DOWN", "SPACE", "ENTER"), out=out)
        self.assertEqual(res, ["c"])

        # Select all skips disabled b.
        self.assertEqual(toggle_many("Checks", items, key_reader=_keys("a", "ENTER"), out=io.StringIO()), ["a", "c"])
        # Select none returns [].
        self.assertEqual(toggle_many("Checks", items, key_reader=_keys("n", "ENTER"), out=io.StringIO()), [])
        # Cancel returns None.
        self.assertIsNone(toggle_many("Checks", items, key_reader=_keys("ESC"), out=io.StringIO()))

    def test_toggle_many_fallback(self) -> None:
        items = [CheckItem("a", "Alpha", checked=False), CheckItem("b", "Beta", checked=True)]
        res = toggle_many("Checks", items, input_fn=_inputs("1 2", ""), out=io.StringIO())
        self.assertEqual(res, ["a"])

    def test_reorder_list_grab_shift_and_reset(self) -> None:
        items = ["first", "second", "third"]
        # Move down to 'second', grab with Space, move up -> ['second', 'first', 'third'], drop, Enter.
        res = reorder_list(
            "Order",
            items,
            defaults=["first", "second", "third"],
            key_reader=_keys("DOWN", "SPACE", "UP", "SPACE", "ENTER"),
            out=io.StringIO(),
        )
        self.assertEqual(res, ["second", "first", "third"])

        # Shift with '-' then reset with 'r'.
        res2 = reorder_list(
            "Order",
            items,
            defaults=["third", "second", "first"],
            key_reader=_keys("-", "r", "ENTER"),
            out=io.StringIO(),
        )
        self.assertEqual(res2, ["third", "second", "first"])
        self.assertIsNone(reorder_list("Order", items, key_reader=_keys("q"), out=io.StringIO()))

    def test_prompt_text_validation_secret_and_confirm(self) -> None:
        out = io.StringIO()
        val = prompt_text(
            "Port",
            default="80",
            allow_empty=False,
            validator=lambda s: None if s.isdigit() else "digits only",
            input_fn=_inputs("abc", "443"),
            out=out,
        )
        self.assertEqual(val, "443")
        self.assertEqual(
            prompt_text("Secret", secret=True, allow_empty=False, secret_fn=lambda _p: "shh", out=io.StringIO()),
            "shh",
        )
        self.assertTrue(prompt_confirm_choice("Continue?", default=True, input_fn=_inputs(""), out=io.StringIO()))
        self.assertFalse(prompt_confirm_choice("Continue?", default=False, input_fn=_inputs("n"), out=io.StringIO()))


class TestInteractiveFlows(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_env = {k: os.environ.get(k) for k in ("ORBO_CONFIG_DIR", "ORBO_DATA_DIR", "ORBO_STATE_DIR", "ORBO_CACHE_DIR", "ORBO_BIN_DIR", "ORBO_APPS_DIR", "NO_COLOR")}
        os.environ["ORBO_CONFIG_DIR"] = str(self.root / "cfg")
        os.environ["ORBO_DATA_DIR"] = str(self.root / "data")
        os.environ["ORBO_STATE_DIR"] = str(self.root / "state")
        os.environ["ORBO_CACHE_DIR"] = str(self.root / "cache")
        os.environ["ORBO_BIN_DIR"] = str(self.root / "bin")
        os.environ["ORBO_APPS_DIR"] = str(self.root / "apps")
        os.environ["NO_COLOR"] = "1"
        self.paths = get_paths()
        self.paths.ensure_dirs()

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_interactive_config_edits_and_save(self) -> None:
        cfg = Config()
        fake_mgrs = [
            _fake_manager("apt", installed=True, enabled=True),
            _fake_manager("snap", installed=True, enabled=True),
            _fake_manager("pipx", category="ecosystem", installed=False, enabled=False, install_supported=True),
        ]
        # Sequence via fallback input_fn? key_reader is even cleaner!
        # Main menu:
        #   1: booleans -> SPACE (turn prompt_on_tie off), DOWN x4, SPACE (allow_http on), ENTER
        #   2: on_tie -> DOWN x2 (fail), ENTER
        #   3: managers -> DOWN (snap), SPACE (disable snap), ENTER
        #   4: tie_order -> DOWN, SPACE, UP, SPACE, ENTER (swap first two routes)
        #   5: ai -> model (1) -> custom (last) -> handled via input_fn? Better test ai separately!
        #   6: paths -> max_download_mb -> skipped here, tested below.
        #   10: save -> ENTER (cursor stays at 0; quick-pick '2' for on_tie, etc.)
        keys = [
            # booleans (option 1)
            "1",
            "SPACE", "DOWN", "DOWN", "DOWN", "DOWN", "SPACE", "ENTER",
            # on_tie (option 2): currently 'first' (synced from prompt_on_tie=False), DOWN -> 'fail'
            "2",
            "DOWN", "ENTER",
            # managers (option 3): apt=0, snap=1 -> disable snap
            "3",
            "DOWN", "SPACE", "ENTER",
            # tie_order (option 4): swap index 0 and 1
            "4",
            "DOWN", "SPACE", "UP", "SPACE", "ENTER",
            # save & exit (10th menu item -> navigate with END then UP to save, since discard is 11th when dirty!)
            "END", "UP", "ENTER",
        ]
        with mock.patch("orbo.interactive.list_managers", return_value=fake_mgrs):
            saved = run_interactive_config(self.paths, cfg, key_reader=_keys(*keys), out=io.StringIO())

        self.assertTrue(saved)
        reloaded = load_config(self.paths)
        self.assertFalse(reloaded.prompt_on_tie)
        self.assertEqual(reloaded.on_tie, "fail")
        self.assertTrue(reloaded.allow_http_download)
        self.assertEqual(reloaded.enabled_managers, {"apt": True, "snap": False})
        self.assertEqual(reloaded.tie_break_order[0], DEFAULT_TIE_BREAK_ORDER[1])
        self.assertEqual(reloaded.tie_break_order[1], DEFAULT_TIE_BREAK_ORDER[0])

    def test_interactive_config_discard_preserves_disk(self) -> None:
        cfg = Config(on_tie="first", prompt_on_tie=False)
        save_config(self.paths, cfg)
        fake_mgrs = [_fake_manager("apt")]
        keys = [
            "2", "UP", "ENTER",  # change on_tie to prompt (dirty=True)
            "END", "ENTER",      # select 'Exit without saving' (last item when dirty)
        ]
        with mock.patch("orbo.interactive.list_managers", return_value=fake_mgrs):
            saved = run_interactive_config(self.paths, cfg, key_reader=_keys(*keys), out=io.StringIO())
        self.assertFalse(saved)
        self.assertEqual(load_config(self.paths).on_tie, "first")

    def test_interactive_auth_and_model_custom(self) -> None:
        cfg = Config()
        keys = [
            "1",            # Default Gemini model
            "END", "ENTER", # Custom model ID...
            "2",            # Auth mode
            "DOWN", "ENTER",# api_key
            "7",            # Back
        ]
        saved_out = io.StringIO()
        changed = run_interactive_auth_setup(
            self.paths,
            cfg,
            key_reader=_keys(*keys),
            input_fn=_inputs("gemini-helium"),
            out=saved_out,
        )
        self.assertTrue(changed)
        reloaded = load_config(self.paths)
        self.assertEqual(reloaded.default_model, "gemini-helium")
        self.assertEqual(reloaded.auth_mode, "api_key")

    def test_interactive_managers_select_and_install(self) -> None:
        cfg = Config()
        fake_mgrs = [
            _fake_manager("apt", installed=True, enabled=True),
            _fake_manager("snap", installed=True, enabled=True),
            _fake_manager("pipx", category="ecosystem", installed=False, enabled=False, install_supported=True),
            _fake_manager("nix", category="system", installed=False, enabled=False, install_supported=False),
        ]
        with mock.patch("orbo.interactive.list_managers", return_value=fake_mgrs):
            chosen = run_interactive_managers_select(
                self.paths,
                cfg,
                key_reader=_keys("DOWN", "SPACE", "ENTER"),
                out=io.StringIO(),
            )
        self.assertEqual(chosen, ["apt"])
        self.assertFalse(load_config(self.paths).enabled_managers["snap"])

        calls: list[str] = []

        def _fake_install(name: str, *, dry_run: bool = False):
            calls.append(name)
            return True, f"Installed {name}", None

        with mock.patch("orbo.interactive.list_managers", return_value=fake_mgrs):
            installed = run_interactive_managers_install(
                self.paths,
                cfg,
                key_reader=_keys("SPACE", "ENTER"),
                input_fn=_inputs("y"),
                installer_fn=_fake_install,
                out=io.StringIO(),
            )
        self.assertEqual(installed, ["pipx"])
        self.assertEqual(calls, ["pipx"])
        self.assertTrue(load_config(self.paths).enabled_managers["pipx"])

    def test_pick_installs_and_ask_recommendation_extraction(self) -> None:
        r1 = _fake_install("1", "ripgrep", "archive")
        r2 = _fake_install("2", "fd", "deb")
        self.assertEqual(pick_installs([r1, r2], title="Pick", multi=False, key_reader=_keys("2"), out=io.StringIO()), [r2])
        self.assertEqual(pick_installs([r1, r2], title="Pick", multi=True, key_reader=_keys("SPACE", "ENTER"), out=io.StringIO()), [r1])

        rec_with_flag = AskRecommendation(
            name="glow",
            summary="Markdown viewer",
            install_route="appimage",
            command="orbo install --prefer appimage https://github.com/charmbracelet/glow",
            url="https://example.com/fallback",
        )
        rec_manual = AskRecommendation(name="manual-app", summary="Build from source")
        rec_portal = AskRecommendation(
            name="CrowdStrike Falcon Sensor",
            summary="Enterprise EDR agent",
            install_route="deb",
            command="orbo https://falcon.crowdstrike.com",
            url="https://www.crowdstrike.com",
            installable=True,
        )
        rec_non_installable = AskRecommendation(
            name="Vendor Portal App",
            summary="Login required",
            install_route="manual",
            command="orbo https://github.com/org/private",
            installable=False,
        )
        self.assertEqual(extract_install_target_from_rec(rec_with_flag), "https://github.com/charmbracelet/glow")
        self.assertIsNone(extract_install_target_from_rec(rec_manual))
        self.assertIsNone(extract_install_target_from_rec(rec_portal))
        self.assertIsNone(extract_install_target_from_rec(rec_non_installable))

        picked = pick_ask_recommendations(
            [rec_with_flag, rec_manual],
            key_reader=_keys("SPACE", "ENTER"),
            out=io.StringIO(),
        )
        self.assertEqual(len(picked), 1)
        self.assertEqual(picked[0][1], "https://github.com/charmbracelet/glow")

    def test_cli_non_tty_interactive_guards(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = PROJECT_SRC
        # Bare `orbo config` non-TTY prints valid JSON.
        res_cfg = subprocess.run([sys.executable, "-m", "orbo", "config"], env=env, capture_output=True, text=True)
        self.assertEqual(res_cfg.returncode, 0, res_cfg.stderr)
        parsed = json.loads(res_cfg.stdout)
        self.assertIn("on_tie", parsed)

        # Explicit interactive subcommands fail cleanly on non-TTY.
        for args in (
            ("config", "interactive"),
            ("managers", "select"),
            ("managers", "install"),
            ("auth", "setup"),
            ("update", "--select"),
            ("verify", "--select"),
            ("info", "--select"),
            ("remove", "--select"),
        ):
            res = subprocess.run([sys.executable, "-m", "orbo", *args], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 1, f"{args}: {res.stdout} {res.stderr}")


if __name__ == "__main__":
    unittest.main()
