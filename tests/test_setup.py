"""Tests for `orbo setup` hardware/inventory probing, Gemini planning, wheel routing, and CLI flows."""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from orbo import cli
from orbo.completions import generate_completions
from orbo.config import Config, get_paths
from orbo.installers import install_route
from orbo.interactive import (
    SetupPickerOutcome,
    choose_setup_none_followup_interactive,
    choose_setup_profile_interactive,
    pick_setup_suggestions,
)
from orbo.models import InstallResult, RouteCandidate, TrackedInstall
from orbo.output import format_setup_plan
from orbo.registry import Registry
from orbo.setup import (
    HardwareAndEnvSpecs,
    SETUP_PRESETS,
    SetupGroup,
    SetupPlanResult,
    SetupSuggestion,
    generate_setup_plan,
    paginate_setup_groups,
    probe_setup_environment,
    resolve_setup_candidates,
)


def _isolated_env(tmp_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["HOME"] = str(tmp_home)
    env["XDG_CONFIG_HOME"] = str(tmp_home / ".config")
    env["XDG_DATA_HOME"] = str(tmp_home / ".local/share")
    env["XDG_STATE_HOME"] = str(tmp_home / ".local/state")
    env["XDG_CACHE_HOME"] = str(tmp_home / ".cache")
    env["ORBO_BIN_DIR"] = str(tmp_home / ".local/bin")
    env["ORBO_APPS_DIR"] = str(tmp_home / ".local/share/orbo/apps")
    env["ORBO_CONFIG_DIR"] = str(tmp_home / ".config/orbo")
    env["ORBO_DATA_DIR"] = str(tmp_home / ".local/share/orbo")
    env["ORBO_STATE_DIR"] = str(tmp_home / ".local/state/orbo")
    env["ORBO_CACHE_DIR"] = str(tmp_home / ".cache/orbo")
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["NO_COLOR"] = "1"
    env.pop("GEMINI_API_KEY", None)
    env.pop("GOOGLE_API_KEY", None)
    return env


def _sample_specs(*, cuda: bool = False, rocm: bool = False, tracked: list[dict[str, str]] | None = None) -> HardwareAndEnvSpecs:
    return HardwareAndEnvSpecs(
        os_name="Ubuntu 26.04 LTS",
        distro_id="ubuntu",
        kernel="6.14.0",
        arch="x86_64",
        cpu_model="AMD Ryzen 9 7950X",
        cpu_cores=16,
        ram_total_gb=64.0,
        ram_available_gb=48.0,
        disk_free_gb=250.0,
        gpu_vendor="nvidia" if cuda else ("amd" if rocm else "none"),
        gpu_name="NVIDIA GeForce RTX 4090" if cuda else ("AMD Radeon RX 7900 XTX" if rocm else None),
        gpu_vram_mb=24576 if cuda else (24576 if rocm else None),
        cuda_available=cuda,
        rocm_available=rocm,
        is_vm_or_container=False,
        desktop="KDE",
        session_type="wayland",
        has_gui=True,
        has_libfuse2=False,
        enabled_managers=["apt", "deb", "flatpak", "uv", "wheel"],
        available_managers=["apt", "deb", "uv", "wheel"],
        present_runtimes={"python3": "Python 3.14.0", "uv": "uv 0.7.0"},
        tracked_installs=tracked or [],
        installed_by_source={"apt": ["git", "curl"]},
        total_discovered_packages=3,
        installed_names_lower={"git", "curl", "python3", "uv"},
    )


class TestSetupPlanningAndWheels(unittest.TestCase):
    def test_probe_setup_environment_and_noise_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with mock.patch.dict(os.environ, _isolated_env(home), clear=True):
                paths = get_paths()
                paths.ensure_dirs()
                cfg = Config()
                reg = Registry(paths.db_file)
                from orbo.hooks import SystemPackage

                fake_pkgs = [
                    SystemPackage(name="ripgrep", source="orbo", version="14.1", manager="apt", install_kind="apt"),
                    SystemPackage(name="libssl3", source="apt", version="3.0", manager="apt", install_kind="apt"),
                    SystemPackage(name="python3-dev", source="apt", version="3.14", manager="apt", install_kind="apt"),
                    SystemPackage(name="zsh", source="apt", version="5.9", manager="apt", install_kind="apt"),
                ]
                with mock.patch("orbo.setup.gather_system_packages", return_value=fake_pkgs), \
                     mock.patch("orbo.setup._detect_gpu_info", return_value=("nvidia", "RTX 4070", 12288, True, False)):
                    specs = probe_setup_environment(paths, cfg, reg)

                self.assertEqual(specs.gpu_vendor, "nvidia")
                self.assertTrue(specs.cuda_available)
                self.assertEqual(specs.gpu_vram_mb, 12288)
                self.assertIn("zsh", specs.installed_by_source.get("apt", []))
                # Shared libraries / -dev noise omitted from apt summary for prompt brevity
                self.assertNotIn("libssl3", specs.installed_by_source.get("apt", []))
                self.assertNotIn("python3-dev", specs.installed_by_source.get("apt", []))
                # Exact lookup set still tracks all discovered package names
                self.assertIn("libssl3", specs.installed_names_lower)

    def test_generate_setup_plan_grounding_variety_history_and_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            env = _isolated_env(home)
            env["GEMINI_API_KEY"] = "AIzaSyTestFakeKey1234567890"
            with mock.patch.dict(os.environ, env, clear=True):
                paths = get_paths()
                paths.ensure_dirs()
                cfg = Config()
                reg = Registry(paths.db_file)
                reg.upsert_install(
                    TrackedInstall(
                        id="obs-1",
                        name="obsidian",
                        version="1.8.0",
                        manager="flatpak",
                        install_kind="manager_pkg",
                        source="md.obsidian.Obsidian",
                        source_url=None,
                        package_name="md.obsidian.Obsidian",
                        install_path=None,
                        bin_paths=[],
                        aliases=["obsidian"],
                        source_sha256=None,
                        installed_at="2026-01-01T00:00:00+00:00",
                        updated_at="2026-01-01T00:00:00+00:00",
                    )
                )

                captured_payloads: list[dict] = []

                def _fake_post(_endpoint: str, payload: dict, _headers: dict) -> dict:
                    captured_payloads.append(payload)
                    plan_obj = {
                        "overview": "Tailored workspace options avoiding already-installed software.",
                        "groups": [
                            {
                                "title": "Knowledge & Notes",
                                "description": "Peer Markdown & note tools",
                                "suggestions": [
                                    {
                                        "name": "Obsidian",
                                        "package_query": "obsidian",
                                        "summary": "Markdown vault app",
                                        "why_for_system": "Flatpak avoids FUSE2 issue",
                                        "mandatory": False,
                                        "preferred_route": "flatpak",
                                        "direct_url": "file:///etc/passwd",
                                    },
                                    {
                                        "name": "Logseq",
                                        "package_query": "logseq",
                                        "summary": "Local-first outliner knowledge base",
                                        "why_for_system": "Runs well with 64GB RAM on Wayland",
                                        "mandatory": False,
                                        "preferred_route": "flatpak",
                                        "direct_url": "https://flathub.org/apps/com.logseq.Logseq",
                                    },
                                    {
                                        "name": "Zed",
                                        "package_query": "zed",
                                        "summary": "GPU-accelerated modern editor",
                                        "why_for_system": "Uses GPU smoothly under KDE Wayland",
                                        "mandatory": False,
                                        "preferred_route": "archive",
                                        "direct_url": None,
                                    },
                                ],
                            }
                        ],
                    }
                    return {"candidates": [{"content": {"parts": [{"text": json.dumps(plan_obj)}]}}]}

                specs = _sample_specs(cuda=True, tracked=[{"name": "obsidian", "manager": "flatpak", "version": "1.8.0"}])
                plan1 = generate_setup_plan("workspace", paths, cfg, reg, specs=specs, post_json=_fake_post)
                self.assertTrue(plan1.ok)
                self.assertEqual(len(plan1.groups), 1)
                obs, logseq, zed = plan1.groups[0].suggestions
                # Unsafe direct_url dropped with warning
                self.assertIsNone(obs.direct_url)
                self.assertTrue(any("unsafe" in w.lower() for w in plan1.warnings))
                # Locally detected as already installed!
                self.assertTrue(obs.already_installed)
                self.assertFalse(logseq.already_installed)
                self.assertFalse(zed.already_installed)

                # Rendered text includes system context & badges
                rendered = format_setup_plan(plan1)
                self.assertIn("NVIDIA GeForce RTX 4090 (CUDA)", rendered)
                self.assertIn("no libfuse2", rendered)
                self.assertIn("installed:", rendered)

                # Second invocation for same profile carries first run's optional picks in deprioritize_recent_optional!
                plan2 = generate_setup_plan("workspace", paths, cfg, reg, specs=specs, post_json=_fake_post)
                self.assertTrue(plan2.ok)
                self.assertEqual(len(captured_payloads), 2)
                second_user_json = json.loads(captured_payloads[1]["contents"][0]["parts"][0]["text"])
                recent = second_user_json["deprioritize_recent_optional"]
                self.assertIn("Logseq", recent)
                self.assertIn("Zed", recent)
                self.assertGreater(captured_payloads[0]["generationConfig"]["temperature"], 0.4)

    def test_pytorch_hardware_wheel_resolution_and_python_lib_install(self) -> None:
        torch_sug = SetupSuggestion(
            name="PyTorch",
            package_query="torch",
            group="Core ML Runtimes",
            summary="Deep learning tensor framework",
            why_for_system="Matches NVIDIA RTX 4090 GPU with CUDA support",
            mandatory=True,
            mandatory_reason="Required ML backbone for AI tools",
            preferred_route="wheel",
        )
        cfg = Config()
        cuda_specs = _sample_specs(cuda=True)
        resolved = resolve_setup_candidates(
            [torch_sug],
            cfg,
            cuda_specs,
            search_fn=lambda *_a, **_k: ([], []),
        )
        _sug, matches, _warns = resolved[0]
        self.assertGreaterEqual(len(matches), 1)
        top = matches[0]
        self.assertEqual(top.route.manager, "wheel")
        self.assertEqual(top.route.kind, "python_lib")
        self.assertEqual(top.route.metadata["index_url"], "https://download.pytorch.org/whl/cu126")

        # CPU fallback
        cpu_res = resolve_setup_candidates([torch_sug], cfg, _sample_specs(cuda=False, rocm=False), search_fn=lambda *_a, **_k: ([], []))
        self.assertEqual(cpu_res[0][1][0].route.metadata["index_url"], "https://download.pytorch.org/whl/cpu")

        # AMD ROCm fallback
        rocm_res = resolve_setup_candidates([torch_sug], cfg, _sample_specs(rocm=True), search_fn=lambda *_a, **_k: ([], []))
        self.assertEqual(rocm_res[0][1][0].route.metadata["index_url"], "https://download.pytorch.org/whl/rocm6.3")

        # Install route test (dry-run + real mocked uv pip install)
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with mock.patch.dict(os.environ, _isolated_env(home), clear=True):
                paths = get_paths()
                paths.ensure_dirs()
                reg = Registry(paths.db_file)
                dry_r = install_route(top.route, paths, cfg, reg, dry_run=True)
                self.assertTrue(dry_r.ok)
                self.assertTrue(dry_r.dry_run)
                self.assertIn("https://download.pytorch.org/whl/cu126", dry_r.message)

                with mock.patch("orbo.installers.shutil.which", side_effect=lambda b: "/usr/bin/uv" if b == "uv" else None), \
                     mock.patch("orbo.installers._run_cmd", return_value=subprocess.CompletedProcess([], 0, stdout="ok", stderr="")) as cmd_mock:
                    real_r = install_route(top.route, paths, cfg, reg, dry_run=False)
                self.assertTrue(real_r.ok)
                self.assertEqual(real_r.manager, "wheel")
                self.assertTrue(
                    any(
                        "--index-url" in c and any("cu126" in tok for tok in c)
                        for c in [call.args[0] for call in cmd_mock.call_args_list]
                    )
                )
                rec = reg.get_install(real_r.install_id or "")
                self.assertIsNotNone(rec)
                assert rec is not None
                self.assertEqual(rec.metadata.get("index_url"), "https://download.pytorch.org/whl/cu126")

    def test_pairing_group_clustering_rich_categories_and_max_4_pages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            env = _isolated_env(home)
            env["GEMINI_API_KEY"] = "AIzaSyTestFakeKey1234567890"
            with mock.patch.dict(os.environ, env, clear=True):
                paths = get_paths()
                paths.ensure_dirs()
                cfg = Config()
                reg = Registry(paths.db_file)
                specs = _sample_specs(cuda=True)

                # 6 categories including >=6 options in one category + required pairing scattered
                raw_plan = {
                    "overview": "Rich un-capped categories with required ML pairing.",
                    "groups": [
                        {
                            "title": "Optional CLI Comfort",
                            "description": "6 peer CLI options",
                            "suggestions": [
                                {"name": f"Tool{i}", "package_query": f"tool{i}", "summary": "peer", "why_for_system": "fast", "mandatory": False, "preferred_route": "cargo"}
                                for i in range(1, 7)
                            ],
                        },
                        {
                            "title": "Core ML Stack",
                            "description": "Required GPU ML pairing",
                            "suggestions": [
                                {"name": "ExtraHelper", "package_query": "extrahelper", "summary": "optional", "why_for_system": "nice", "mandatory": False, "preferred_route": "uv"},
                                {"name": "TorchVision", "package_query": "torchvision", "summary": "vision pair", "why_for_system": "pairs with torch", "mandatory": True, "pairing_group": "PyTorch Stack", "preferred_route": "wheel"},
                                {"name": "PyTorch", "package_query": "torch", "summary": "core ML", "why_for_system": "CUDA 4090", "mandatory": True, "pairing_group": "PyTorch Stack", "preferred_route": "wheel"},
                            ],
                        },
                        {"title": "Coding Agents", "description": "Agents", "suggestions": [{"name": "Aider", "package_query": "aider", "summary": "AI coding", "why_for_system": "fast", "mandatory": False, "preferred_route": "uv"}]},
                        {"title": "Eval & Tracing", "description": "Eval", "suggestions": [{"name": "Promptfoo", "package_query": "promptfoo", "summary": "evals", "why_for_system": "nodejs", "mandatory": False, "preferred_route": "npm"}]},
                        {"title": "Vector DBs", "description": "Vectors", "suggestions": [{"name": "Qdrant", "package_query": "qdrant", "summary": "vectors", "why_for_system": "64GB RAM", "mandatory": False, "preferred_route": "archive"}]},
                        {"title": "Notebooks", "description": "UI", "suggestions": [{"name": "Marimo", "package_query": "marimo", "summary": "reactive notebooks", "why_for_system": "clean", "mandatory": False, "preferred_route": "uv"}]},
                    ],
                }

                called_endpoints: list[str] = []

                def _fake_post(endpoint: str, _payload: dict, _headers: dict) -> dict:
                    called_endpoints.append(endpoint)
                    return {"candidates": [{"content": {"parts": [{"text": json.dumps(raw_plan)}]}}]}

                plan = generate_setup_plan(
                    "ai tools",
                    paths,
                    cfg,
                    reg,
                    specs=specs,
                    model_override="gemini-4-hydrogen",
                    post_json=_fake_post,
                )
                self.assertTrue(plan.ok)
                self.assertIn("gemini-4-hydrogen", called_endpoints[0])
                # Mandatory group promoted first & required pairing clustered ahead of optional item
                self.assertEqual(plan.groups[0].title, "Core ML Stack")
                self.assertEqual([s.name for s in plan.groups[0].suggestions], ["TorchVision", "PyTorch", "ExtraHelper"])
                # Uncapped category retains all 6 options
                self.assertEqual(len(plan.groups[1].suggestions), 6)
                # Paginated cleanly into <= 4 pages without splitting any category
                pages = plan.pages(max_pages=4)
                self.assertEqual(len(pages), 4)
                self.assertEqual(sum(len(pg) for pg in pages), 6)
                self.assertEqual(len(paginate_setup_groups([], max_pages=4)), 0)


class TestSetupInteractiveAndCli(unittest.TestCase):
    def test_pick_setup_suggestions_prechecks_only_missing_mandatory_and_custom_profile(self) -> None:
        buf = io.StringIO()
        # Choose custom focus option (last index = len(SETUP_PRESETS) + 1) then enter prompt
        answers = iter([str(len(SETUP_PRESETS) + 1), "quantum simulation python"])
        picked_prof = choose_setup_profile_interactive(
            SETUP_PRESETS,
            input_fn=lambda _p: next(answers),
            out=buf,
        )
        self.assertEqual(picked_prof, "quantum simulation python")

        plan = SetupPlanResult(
            ok=True,
            profile="ai tools",
            model="gemini-3.5-flash-lite",
            groups=[
                SetupGroup(
                    title="Core Runtimes",
                    description="Base ML",
                    suggestions=[
                        SetupSuggestion("PyTorch", "torch", "Core Runtimes", "Tensor library", mandatory=True, preferred_route="wheel", already_installed=False),
                        SetupSuggestion("CUDA Toolkit", "cuda", "Core Runtimes", "Already installed", mandatory=True, already_installed=True, installed_source="apt"),
                        SetupSuggestion("Ollama", "ollama", "Core Runtimes", "Local LLM server", mandatory=False, already_installed=False),
                    ],
                )
            ],
        )
        # Press Enter immediately -> should accept ONLY uninstalled mandatory PyTorch (not CUDA, not optional Ollama!)
        pbuf = io.StringIO()
        picked = pick_setup_suggestions(plan, input_fn=lambda _p: "", out=pbuf)
        self.assertEqual([s.name for s in picked], ["PyTorch"])

    def test_paged_picker_keypresses_all_none_refresh_refine_and_followup(self) -> None:
        # 5 categories -> packed into 4 pages; pre-checked only uninstalled mandatory PyTorch
        groups = [
            SetupGroup(
                title="ML Core Pairing",
                description="Required",
                suggestions=[
                    SetupSuggestion("PyTorch", "torch", "ML Core Pairing", "Core", mandatory=True, pairing_group="PyTorch", preferred_route="wheel"),
                    SetupSuggestion("TorchVision", "torchvision", "ML Core Pairing", "Vision", mandatory=True, pairing_group="PyTorch", preferred_route="wheel"),
                    SetupSuggestion("AlreadyGit", "git", "ML Core Pairing", "Present", mandatory=False, already_installed=True, installed_source="apt"),
                ],
            ),
            SetupGroup(title="Runners", description="LLM", suggestions=[SetupSuggestion("Ollama", "ollama", "Runners", "Runner")]),
            SetupGroup(title="Coding", description="Agent", suggestions=[SetupSuggestion("Aider", "aider", "Coding", "Agent")]),
            SetupGroup(title="Eval", description="Eval", suggestions=[SetupSuggestion("Promptfoo", "promptfoo", "Eval", "Eval")]),
            SetupGroup(title="Vectors", description="RAG", suggestions=[SetupSuggestion("Qdrant", "qdrant", "Vectors", "DB")]),
        ]
        plan = SetupPlanResult(ok=True, profile="ai tools", model="gemini-4-hydrogen", groups=groups)

        # 1. Raw keypresses: flip page right, press 'a' (select all net-new across all 4 pages), Enter
        keys_all = iter(["RIGHT", "a", "ENTER"])
        out_all = pick_setup_suggestions(plan, return_outcome=True, key_reader=lambda: next(keys_all), out=io.StringIO())
        self.assertEqual(out_all.action, "confirm")
        self.assertEqual(
            [s.name for s in out_all.selections],
            ["PyTorch", "TorchVision", "Ollama", "Aider", "Promptfoo", "Qdrant"],
        )

        # 2. Keypress 'r' triggers refresh immediately
        keys_r = iter(["r"])
        self.assertEqual(
            pick_setup_suggestions(plan, return_outcome=True, key_reader=lambda: next(keys_r), out=io.StringIO()).action,
            "refresh",
        )

        # 3. Keypress 'f' triggers refine immediately
        keys_f = iter(["f"])
        self.assertEqual(
            pick_setup_suggestions(plan, return_outcome=True, key_reader=lambda: next(keys_f), out=io.StringIO()).action,
            "refine",
        )

        # 4. Keypress 'n' (select none) + Enter -> outcome "none" -> follow-up menu offers refresh/refine/cancel
        keys_n = iter(["n", "ENTER"])
        out_n = pick_setup_suggestions(plan, return_outcome=True, key_reader=lambda: next(keys_n), out=io.StringIO())
        self.assertEqual(out_n.action, "none")
        self.assertEqual(out_n.selections, [])

        fbuf = io.StringIO()
        self.assertEqual(choose_setup_none_followup_interactive("ai tools", input_fn=lambda _p: "2", out=fbuf), "refine")
        self.assertEqual(choose_setup_none_followup_interactive("ai tools", input_fn=lambda _p: "1", out=io.StringIO()), "refresh")
        self.assertEqual(choose_setup_none_followup_interactive("ai tools", input_fn=lambda _p: "3", out=io.StringIO()), "cancel")

    def test_cli_setup_interactive_yes_all_dry_run_offline_and_completions(self) -> None:
        sample_plan = SetupPlanResult(
            ok=True,
            profile="statistics R/julia",
            model="gemini-3.5-flash-lite",
            auth_mode="api_key",
            overview="R and Julia core runtimes marked mandatory; IDEs left balanced.",
            specs=_sample_specs(),
            groups=[
                SetupGroup(
                    title="Core Statistical Runtimes",
                    description="Mandatory languages",
                    suggestions=[
                        SetupSuggestion("R", "r-base", "Core Statistical Runtimes", "R statistical computing", mandatory=True, preferred_route="apt"),
                        SetupSuggestion("Julia", "julia", "Core Statistical Runtimes", "Julia technical computing", mandatory=True, preferred_route="archive"),
                    ],
                ),
                SetupGroup(
                    title="IDEs & Notebooks",
                    description="Competing peer choices",
                    suggestions=[
                        SetupSuggestion("Positron", "positron", "IDEs & Notebooks", "Polyglot R/Python IDE", mandatory=False, preferred_route="deb"),
                        SetupSuggestion("JupyterLab", "jupyterlab", "IDEs & Notebooks", "Web notebooks", mandatory=False, preferred_route="uv"),
                    ],
                ),
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with mock.patch.dict(os.environ, _isolated_env(home), clear=True):
                # 1. Offline guard
                out_off = io.StringIO()
                with mock.patch("sys.stdout", out_off):
                    rc_off = cli.main(["setup", "workspace", "--offline", "--json"])
                self.assertEqual(rc_off, 1)
                self.assertIn("Offline mode", out_off.getvalue())

                # 2. Non-interactive without --yes returns needs_confirmation
                out_nc = io.StringIO()
                with mock.patch("orbo.cli.generate_setup_plan", return_value=sample_plan), \
                     mock.patch("orbo.cli.is_interactive", return_value=False), \
                     mock.patch("sys.stdout", out_nc):
                    rc_nc = cli.main(["setup", "statistics", "R/julia", "--json"])
                self.assertEqual(rc_nc, 1)
                self.assertTrue(json.loads(out_nc.getvalue())["needs_confirmation"])

                # 3. Non-interactive with --yes installs ONLY mandatory R & Julia unless --all passed
                seen_queries: list[str] = []

                def _fake_resolve(sugs, _cfg, _specs, **_kw):
                    out = []
                    for s in sugs:
                        r = RouteCandidate(manager="apt", kind="manager_pkg", target=s.package_query, score=95, label=f"apt ({s.package_query})", reason="test match", package_name=s.package_query)
                        from orbo.search import PackageMatch
                        out.append((s, [PackageMatch(route=r, display_name=s.name, source="apt", match_score=95)], []))
                    return out

                def _fake_install(route, *_a, **_kw):
                    seen_queries.append(route.package_name or route.target)
                    return InstallResult(ok=True, name=route.package_name or route.target, manager=route.manager, chosen_route=route, message=f"Installed {route.package_name}")

                out_yes = io.StringIO()
                with mock.patch("orbo.cli.generate_setup_plan", return_value=sample_plan), \
                     mock.patch("orbo.cli.resolve_setup_candidates", side_effect=_fake_resolve), \
                     mock.patch("orbo.cli.install_route", side_effect=_fake_install), \
                     mock.patch("orbo.cli.is_interactive", return_value=False), \
                     mock.patch("sys.stdout", out_yes):
                    rc_yes = cli.main(["setup", "statistics", "R/julia", "--yes", "--json"])
                self.assertEqual(rc_yes, 0, out_yes.getvalue())
                self.assertEqual(seen_queries, ["r-base", "julia"])

                # 4. --yes without mandatory items prints helpful note rather than favoring anything
                opt_only_plan = SetupPlanResult(
                    ok=True,
                    profile="workspace",
                    model="gemini-3.5-flash-lite",
                    groups=[sample_plan.groups[1]],
                )
                out_opt = io.StringIO()
                with mock.patch("orbo.cli.generate_setup_plan", return_value=opt_only_plan), \
                     mock.patch("orbo.cli.is_interactive", return_value=False), \
                     mock.patch("sys.stdout", out_opt):
                    rc_opt = cli.main(["setup", "workspace", "--yes", "--json"])
                self.assertEqual(rc_opt, 0)
                self.assertIn("Pass `--all`", json.loads(out_opt.getvalue())["note"])

                # 5. Interactive flow: bare `orbo setup` -> preset -> pick_setup_suggestions -> pick_package_match -> install_route
                picked_from_menu: list[str] = []
                with mock.patch("orbo.cli.is_interactive", return_value=True), \
                     mock.patch("orbo.cli.choose_setup_profile_interactive", return_value="workspace"), \
                     mock.patch("orbo.cli.generate_setup_plan", return_value=sample_plan), \
                     mock.patch("orbo.cli.pick_setup_suggestions", return_value=[sample_plan.groups[1].suggestions[0]]), \
                     mock.patch("orbo.cli.resolve_setup_candidates", side_effect=_fake_resolve), \
                     mock.patch("orbo.cli.prompt_confirm_choice", return_value=True), \
                     mock.patch("orbo.cli.install_route", side_effect=lambda r, *a, **kw: (picked_from_menu.append(r.target), _fake_install(r, *a, **kw))[1]), \
                     mock.patch("sys.stdout", io.StringIO()):
                    rc_int = cli.main(["setup"])
                self.assertEqual(rc_int, 0)
                self.assertEqual(picked_from_menu, ["positron"])

                # 5b. Interactive refresh + refine + select-none follow-up loop
                gen_profiles: list[str] = []

                def _fake_gen_loop(prof, *_a, **_kw):
                    gen_profiles.append(prof)
                    return sample_plan

                picker_outcomes = iter([
                    SetupPickerOutcome(action="none", selections=[]),      # Turn 1 -> select none -> follow-up "refresh"
                    SetupPickerOutcome(action="refine", selections=[]),    # Turn 2 -> press 'f' -> refine prompt
                    SetupPickerOutcome(action="confirm", selections=[sample_plan.groups[1].suggestions[1]]),  # Turn 3 -> confirm JupyterLab
                ])
                installed_loop: list[str] = []
                with mock.patch("orbo.cli.is_interactive", return_value=True), \
                     mock.patch("orbo.cli.generate_setup_plan", side_effect=_fake_gen_loop), \
                     mock.patch("orbo.cli.pick_setup_suggestions", side_effect=lambda *_a, **_k: next(picker_outcomes)), \
                     mock.patch("orbo.cli.choose_setup_none_followup_interactive", return_value="refresh"), \
                     mock.patch("orbo.cli.prompt_refine_setup_argument", return_value="stats notebooks only"), \
                     mock.patch("orbo.cli.resolve_setup_candidates", side_effect=_fake_resolve), \
                     mock.patch("orbo.cli.prompt_confirm_choice", return_value=True), \
                     mock.patch("orbo.cli.install_route", side_effect=lambda r, *a, **kw: (installed_loop.append(r.target), _fake_install(r, *a, **kw))[1]), \
                     mock.patch("sys.stdout", io.StringIO()):
                    rc_loop = cli.main(["setup", "statistics", "R/julia"])
                self.assertEqual(rc_loop, 0)
                self.assertEqual(gen_profiles, ["statistics R/julia", "statistics R/julia", "stats notebooks only"])
                self.assertEqual(installed_loop, ["jupyterlab"])

        # 6. Shell completions automatically include `setup`
        parser = cli.build_parser()
        for shell in ("bash", "zsh", "fish"):
            self.assertIn("setup", generate_completions(parser, shell))


if __name__ == "__main__":
    unittest.main()
