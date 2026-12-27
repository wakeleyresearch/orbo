from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, PROJECT_SRC)

from orbo.config import Config, get_paths, load_config, save_config
from orbo.interactive import run_interactive_config, run_interactive_self_install
from orbo.managers import (
    FLATHUB_REPO_URL,
    MANAGER_SPECS,
    ManagerInstallPlan,
    SelfInstallCandidate,
    SelfInstallOverview,
    _install_github_release_binary,
    _install_kubectl_binary,
    _install_official_script,
    ensure_orbo_self_installed,
    execute_self_install,
    get_self_install_overview,
    install_manager,
    plan_manager_install,
)
from orbo.models import ManagerStatus
from orbo.pathmgr import MARKER_START


def _keys(*seq: str):
    it = iter(seq)
    return lambda: next(it)


def _inputs(*seq: str):
    it = iter(seq)
    return lambda _prompt="": next(it)


def _make_status(
    name: str,
    *,
    category: str = "ecosystem",
    installed: bool = False,
    enabled: bool = False,
    install_supported: bool = True,
    install_method: str = "native",
    requires_sudo: bool = False,
    requires_script_consent: bool = False,
    distro_native: bool = False,
) -> ManagerStatus:
    return ManagerStatus(
        name=name,
        category=category,
        description=f"{name} description",
        installed=installed,
        enabled=enabled,
        binary_path=f"/usr/bin/{name}" if installed else None,
        baseline=installed,
        install_supported=install_supported,
        install_hint=f"install {name}",
        install_method=install_method,
        requires_sudo=requires_sudo,
        requires_script_consent=requires_script_consent,
        distro_native=distro_native,
    )


def _make_tar_gz_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_path, content in members.items():
            info = tarfile.TarInfo(name=rel_path)
            info.size = len(content)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


class TestSelfInstallAndManagers(unittest.TestCase):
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
        self.paths = get_paths()
        self.paths.ensure_dirs()

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_plan_manager_install_covers_binaries_scripts_native_and_foreign(self) -> None:
        cfg = Config()

        # Verified binaries (user-scope, zero sudo)
        for name in ("uv", "pixi", "kubernetes"):
            plan = plan_manager_install(name, paths=self.paths, config=cfg)
            self.assertEqual(plan.method, "binary", name)
            self.assertFalse(plan.requires_sudo, name)
            self.assertIn(str(self.paths.bin_dir), plan.summary)

        # Brew: consent-gated official script (requires sudo on Linux)
        brew_plan = plan_manager_install("brew", paths=self.paths, config=cfg)
        self.assertEqual(brew_plan.method, "script")
        self.assertTrue(brew_plan.requires_script_consent)
        self.assertTrue(brew_plan.requires_sudo)
        brew_nosudo = plan_manager_install("brew", paths=self.paths, config=cfg, no_sudo=True)
        self.assertEqual(brew_nosudo.method, "manual")

        # Nix: prefers native apt package when available, falls back to consent-gated script
        with mock.patch("orbo.managers.shutil.which", side_effect=lambda b: "/usr/bin/" + b if b in {"apt-get", "sudo"} else None), \
             mock.patch("orbo.managers._apt_package_available", return_value=True):
            nix_native = plan_manager_install("nix", paths=self.paths, config=cfg)
            self.assertEqual(nix_native.method, "native")
            self.assertIn("nix-setup-systemd", nix_native.summary)

        with mock.patch("orbo.managers.shutil.which", side_effect=lambda b: "/usr/bin/" + b if b in {"apt-get", "sudo"} else None), \
             mock.patch("orbo.managers._apt_package_available", return_value=False):
            nix_script = plan_manager_install("nix", paths=self.paths, config=cfg)
            self.assertEqual(nix_script.method, "script")
            self.assertTrue(nix_script.requires_script_consent)
            self.assertEqual(nix_script.script_args, ("--daemon",))

            nix_nosudo = plan_manager_install("nix", paths=self.paths, config=cfg, no_sudo=True)
            self.assertEqual(nix_nosudo.method, "script")
            self.assertEqual(nix_nosudo.script_args, ("--no-daemon",))
            self.assertFalse(nix_nosudo.requires_sudo)

        # pipx prefers user-scoped uv tool install when uv is available
        with mock.patch("orbo.managers.shutil.which", side_effect=lambda b: "/usr/bin/uv" if b == "uv" else None):
            pipx_plan = plan_manager_install("pipx", paths=self.paths, config=cfg, no_sudo=True)
            self.assertEqual(pipx_plan.method, "native")
            self.assertFalse(pipx_plan.requires_sudo)
            self.assertEqual(pipx_plan.cmd, ("/usr/bin/uv", "tool", "install", "pipx"))

        # Foreign distro manager when binary missing
        with mock.patch("orbo.managers._find_binary", return_value=None):
            pacman_plan = plan_manager_install("pacman", paths=self.paths, config=cfg)
            self.assertEqual(pacman_plan.method, "foreign_distro")

    def test_github_release_binary_sha256_verification(self) -> None:
        archive_bytes = _make_tar_gz_bytes({"uv-x86_64-unknown-linux-gnu/uv": b"#!/bin/sh\necho uv\n"})
        good_sha = hashlib.sha256(archive_bytes).hexdigest()
        release_json = json.dumps({
            "tag_name": "v0.9.0",
            "assets": [
                {
                    "name": "uv-x86_64-unknown-linux-gnu.tar.gz",
                    "browser_download_url": "https://github.com/astral-sh/uv/releases/download/v0.9.0/uv-x86_64-unknown-linux-gnu.tar.gz",
                    "digest": f"sha256:{good_sha}",
                }
            ],
        }).encode("utf-8")

        def _fake_dl(_url: str, dest: Path, **_kw) -> str:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive_bytes)
            return good_sha

        with mock.patch("orbo.managers.normalize_host_arch", return_value="x86_64"), \
             mock.patch("orbo.managers._fetch_bytes", return_value=release_json), \
             mock.patch("orbo.managers._download_to_file", side_effect=_fake_dl):
            ok, msg, _sug = _install_github_release_binary(
                name="uv",
                repo="astral-sh/uv",
                arch_asset_candidates={"x86_64": ("uv-x86_64-unknown-linux-gnu.tar.gz",)},
                bin_names=("uv",),
                target_bin_dir=self.paths.bin_dir,
            )
        self.assertTrue(ok, msg)
        uv_dest = self.paths.bin_dir / "uv"
        self.assertTrue(uv_dest.is_file())
        self.assertEqual(stat.S_IMODE(uv_dest.stat().st_mode) & 0o111, 0o111)

        # Tampered checksum must fail and not overwrite
        uv_dest.unlink()
        with mock.patch("orbo.managers.normalize_host_arch", return_value="x86_64"), \
             mock.patch("orbo.managers._fetch_bytes", return_value=release_json), \
             mock.patch("orbo.managers._download_to_file", return_value="0" * 64):
            ok_bad, msg_bad, _ = _install_github_release_binary(
                name="uv",
                repo="astral-sh/uv",
                arch_asset_candidates={"x86_64": ("uv-x86_64-unknown-linux-gnu.tar.gz",)},
                bin_names=("uv",),
                target_bin_dir=self.paths.bin_dir,
            )
        self.assertFalse(ok_bad)
        self.assertIn("SHA-256 mismatch", msg_bad)
        self.assertFalse(uv_dest.exists())

    def test_kubectl_binary_install_and_checksum_gate(self) -> None:
        fake_bin = b"\x7fELFkubectl"
        good_sha = hashlib.sha256(fake_bin).hexdigest()

        def _fake_fetch(url: str, **_kw) -> bytes:
            if url.endswith("stable.txt"):
                return b"v1.33.1\n"
            if url.endswith(".sha256"):
                return good_sha.encode("utf-8")
            raise AssertionError(f"unexpected url: {url}")

        def _fake_dl(_url: str, dest: Path, **_kw) -> str:
            dest.write_bytes(fake_bin)
            return good_sha

        with mock.patch("orbo.managers.normalize_host_arch", return_value="x86_64"), \
             mock.patch("orbo.managers._fetch_bytes", side_effect=_fake_fetch), \
             mock.patch("orbo.managers._download_to_file", side_effect=_fake_dl):
            ok, msg, _ = _install_kubectl_binary(self.paths.bin_dir)
        self.assertTrue(ok, msg)
        self.assertTrue((self.paths.bin_dir / "kubectl").is_file())

    def test_official_script_consent_gate(self) -> None:
        plan = ManagerInstallPlan(
            name="brew",
            method="script",
            summary="Official Homebrew installer",
            requires_sudo=True,
            requires_script_consent=True,
            script_url="https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh",
            hint="https://brew.sh/",
        )

        # Non-interactive without --allow-scripts refuses immediately
        ok_refuse, msg_refuse, sug = _install_official_script(plan, allow_scripts=False, confirm_prompter=None)
        self.assertFalse(ok_refuse)
        self.assertIn("--allow-scripts", sug or "")

        # Interactive decline refuses before execution
        def _fake_dl(_url: str, dest: Path, **_kw) -> str:
            dest.write_text("#!/usr/bin/env bash\necho installing brew\n", encoding="utf-8")
            return "a" * 64

        prompts: list[str] = []
        with mock.patch("orbo.managers._download_to_file", side_effect=_fake_dl), \
             mock.patch("orbo.managers._run_installer_cmd") as run_mock:
            ok_declined, _, _ = _install_official_script(
                plan,
                allow_scripts=False,
                confirm_prompter=lambda m: (prompts.append(m), False)[1],
            )
            self.assertFalse(ok_declined)
            self.assertEqual(len(prompts), 1)
            self.assertIn("https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh", prompts[0])
            run_mock.assert_not_called()

        # Explicit allow_scripts executes cleanly
        with mock.patch("orbo.managers._download_to_file", side_effect=_fake_dl), \
             mock.patch("orbo.managers._run_installer_cmd", return_value=subprocess.CompletedProcess([], 0, stdout="ok", stderr="")) as run_mock:
            ok_allowed, msg_ok, _ = _install_official_script(plan, allow_scripts=True)
            self.assertTrue(ok_allowed, msg_ok)
            run_mock.assert_called_once()

    def test_flatpak_install_configures_flathub_remote(self) -> None:
        cfg = Config(prefer_user_scope=True)
        calls: list[list[str]] = []

        def _fake_run(cmd, **_kw):
            calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        with mock.patch("orbo.managers._find_binary", return_value=None), \
             mock.patch("orbo.managers.shutil.which", side_effect=lambda b: f"/usr/bin/{b}" if b in {"apt-get", "sudo", "flatpak"} else None), \
             mock.patch("orbo.managers.has_flathub_remote", return_value=False), \
             mock.patch("orbo.managers._run_installer_cmd", side_effect=_fake_run), \
             mock.patch("orbo.managers.subprocess.run", side_effect=_fake_run):
            ok, msg, _ = install_manager("flatpak", paths=self.paths, config=cfg)

        self.assertTrue(ok, msg)
        self.assertIn("Flathub", msg)
        self.assertEqual(len(calls), 2)
        self.assertIn("flatpak", calls[0])
        self.assertEqual(calls[1][-2:], ["flathub", FLATHUB_REPO_URL])

    def test_ensure_orbo_self_installed_creates_launcher_and_updates_path(self) -> None:
        bashrc = self.fake_home / ".bashrc"
        bashrc.write_text("# test bashrc\n", encoding="utf-8")
        old_shell = os.environ.get("SHELL")
        os.environ["SHELL"] = "/bin/bash"
        try:
            # Dry-run leaves disk untouched
            dry_actions = ensure_orbo_self_installed(
                self.paths,
                dry_run=True,
                home=self.fake_home,
                path_env="/usr/bin:/bin",
            )
            self.assertEqual([a.status for a in dry_actions], ["dry_run", "dry_run"])
            self.assertFalse((self.paths.bin_dir / "orbo").exists())
            self.assertNotIn(MARKER_START, bashrc.read_text(encoding="utf-8"))

            # Real run writes executable wrapper and updates .bashrc
            real_actions = ensure_orbo_self_installed(
                self.paths,
                dry_run=False,
                home=self.fake_home,
                path_env="/usr/bin:/bin",
            )
            self.assertEqual([a.status for a in real_actions], ["ok", "ok"])
            launcher = self.paths.bin_dir / "orbo"
            self.assertTrue(launcher.is_file())
            self.assertTrue(os.access(launcher, os.X_OK))
            self.assertIn(MARKER_START, bashrc.read_text(encoding="utf-8"))

            # Re-run with bin_dir on PATH reports already_ready
            second_actions = ensure_orbo_self_installed(
                self.paths,
                dry_run=False,
                home=self.fake_home,
                path_env=f"{self.paths.bin_dir}:/usr/bin:/bin",
            )
            self.assertEqual([a.status for a in second_actions], ["already_ready", "already_ready"])
        finally:
            if old_shell is None:
                os.environ.pop("SHELL", None)
            else:
                os.environ["SHELL"] = old_shell

    def test_self_install_overview_respects_config_and_container_opt_in(self) -> None:
        cfg = Config(enabled_managers={"brew": False}, offer_containers=False)
        fake_statuses = [
            _make_status("apt", category="system", installed=True, enabled=True),
            _make_status("dnf", category="system", installed=False, enabled=False, install_supported=False, install_method="foreign_distro", distro_native=True),
            _make_status("uv", category="ecosystem", installed=False, enabled=False, install_method="binary"),
            _make_status("pipx", category="ecosystem", installed=True, enabled=False, install_method="native"),
            _make_status("brew", category="ecosystem", installed=False, enabled=False, install_method="script", requires_script_consent=True),
            _make_status("podman", category="container", installed=False, enabled=False, install_method="native", requires_sudo=True),
            _make_status("kubernetes", category="container", installed=False, enabled=False, install_method="binary"),
        ]

        def _fake_plan(name: str, **_kw) -> ManagerInstallPlan:
            if name == "dnf":
                return ManagerInstallPlan(name=name, method="foreign_distro", summary="foreign")
            if name in {"uv", "kubernetes"}:
                return ManagerInstallPlan(name=name, method="binary", summary=f"binary {name}")
            if name == "brew":
                return ManagerInstallPlan(name=name, method="script", summary="brew script", requires_script_consent=True, requires_sudo=True)
            return ManagerInstallPlan(name=name, method="native", summary=f"native {name}", requires_sudo=(name == "podman"))

        with mock.patch("orbo.managers.list_managers", return_value=fake_statuses), \
             mock.patch("orbo.managers.plan_manager_install", side_effect=_fake_plan):
            ov = get_self_install_overview(cfg, paths=self.paths)
            by_name = {c.status.name: c for c in ov.candidates}
            self.assertEqual([m.name for m in ov.already_ready], ["apt"])
            self.assertEqual([m.name for m in ov.foreign_distro], ["dnf"])
            self.assertTrue(by_name["uv"].default_selected)
            self.assertEqual(by_name["uv"].action, "install")
            self.assertTrue(by_name["pipx"].default_selected)
            self.assertEqual(by_name["pipx"].action, "enable")
            # Respects explicit brew=False in config
            self.assertFalse(by_name["brew"].default_selected)
            # Containers toggleable but unchecked by default when offer_containers=False
            self.assertFalse(by_name["podman"].default_selected)
            self.assertFalse(by_name["kubernetes"].default_selected)

            # With include_containers=True, containers become pre-selected
            ov_inc = get_self_install_overview(cfg, paths=self.paths, include_containers=True)
            by_name_inc = {c.status.name: c for c in ov_inc.candidates}
            self.assertTrue(by_name_inc["podman"].default_selected)
            self.assertTrue(by_name_inc["kubernetes"].default_selected)

            # With exclude_containers=True, containers are omitted
            ov_exc = get_self_install_overview(cfg, paths=self.paths, exclude_containers=True)
            self.assertNotIn("podman", [c.status.name for c in ov_exc.candidates])
            self.assertNotIn("kubernetes", [c.status.name for c in ov_exc.candidates])

    def test_interactive_self_install_flow_and_config_wizard_integration(self) -> None:
        cfg = Config()
        fake_overview = SelfInstallOverview(
            candidates=[
                SelfInstallCandidate(
                    status=_make_status("pixi", category="ecosystem", installed=False, enabled=False, install_method="binary"),
                    plan=ManagerInstallPlan(name="pixi", method="binary", summary="binary pixi"),
                    action="install",
                    default_selected=True,
                ),
                SelfInstallCandidate(
                    status=_make_status("cargo", category="ecosystem", installed=True, enabled=False, install_method="native"),
                    plan=ManagerInstallPlan(name="cargo", method="native", summary="native cargo"),
                    action="enable",
                    default_selected=True,
                ),
                SelfInstallCandidate(
                    status=_make_status("kubernetes", category="container", installed=False, enabled=False, install_method="binary"),
                    plan=ManagerInstallPlan(name="kubernetes", method="binary", summary="binary kubectl"),
                    action="install",
                    default_selected=False,
                ),
            ],
            already_ready=[_make_status("apt", category="system", installed=True, enabled=True)],
            foreign_distro=[_make_status("dnf", category="system", installed=False, enabled=False, distro_native=True)],
            manual_only=[],
        )

        installed_calls: list[str] = []

        def _fake_installer(name: str, *, dry_run: bool = False):
            installed_calls.append(name)
            return True, f"Installed {name}", None

        # Toggle item 3 (kubernetes) ON, press Enter, confirm 'y'
        out = io.StringIO()
        actions, changed = run_interactive_self_install(
            self.paths,
            cfg,
            skip_self=True,
            key_reader=_keys("DOWN", "DOWN", "SPACE", "ENTER"),
            input_fn=_inputs("y"),
            out=out,
            installer_fn=_fake_installer,
            overview_fn=lambda *_a, **_kw: fake_overview,
        )
        self.assertTrue(changed)
        self.assertEqual(installed_calls, ["pixi", "kubernetes"])
        self.assertTrue(all(a.status == "ok" for a in actions))
        reloaded = load_config(self.paths)
        self.assertTrue(reloaded.enabled_managers["pixi"])
        self.assertTrue(reloaded.enabled_managers["cargo"])
        self.assertTrue(reloaded.enabled_managers["kubernetes"])
        self.assertTrue(reloaded.offer_containers)

        # Cancel leaves config untouched
        cfg2 = Config()
        save_config(self.paths, cfg2)
        actions_cancel, changed_cancel = run_interactive_self_install(
            self.paths,
            cfg2,
            skip_self=True,
            key_reader=_keys("q"),
            out=io.StringIO(),
            installer_fn=_fake_installer,
            overview_fn=lambda *_a, **_kw: fake_overview,
        )
        self.assertEqual(actions_cancel, [])
        self.assertFalse(changed_cancel)
        self.assertEqual(load_config(self.paths).enabled_managers, {})

        # Reachable inside `orbo config` interactive wizard (option 8: Self-install offered installers)
        cfg3 = Config()
        fake_mgrs = [
            _make_status("apt", category="system", installed=True, enabled=True),
            _make_status("pixi", category="ecosystem", installed=False, enabled=False, install_method="binary"),
        ]
        # Inside `orbo config`:
        #   "8" -> Self-install offered installers -> inside mocked run_interactive_self_install modifies working config
        #   "END", "UP", "ENTER" -> Save & exit
        def _fake_self_install_in_wizard(paths, working_cfg, **_kw):
            working_cfg.enabled_managers["pixi"] = True
            return [], True

        with mock.patch("orbo.interactive.list_managers", return_value=fake_mgrs), \
             mock.patch("orbo.interactive.run_interactive_self_install", side_effect=_fake_self_install_in_wizard):
            saved = run_interactive_config(
                self.paths,
                cfg3,
                key_reader=_keys("8", "END", "UP", "ENTER"),
                out=io.StringIO(),
            )
        self.assertTrue(saved)
        self.assertTrue(load_config(self.paths).enabled_managers["pixi"])

    def test_cli_self_install_dry_run_json_and_non_tty_guard(self) -> None:
        env = os.environ.copy()
        env["HOME"] = str(self.fake_home)
        env["PYTHONPATH"] = PROJECT_SRC

        # Dry-run JSON succeeds and lists offered installers
        dry = subprocess.run(
            [sys.executable, "-m", "orbo", "self-install", "--dry-run", "--json"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        payload = json.loads(dry.stdout)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["dry_run"])
        self.assertTrue(any(a["action"] == "self_bin" for a in payload["actions"]))
        self.assertTrue(any(a["action"] == "path" for a in payload["actions"]))

        # Include-containers adds missing container runtimes to selected
        dry_cnt = subprocess.run(
            [sys.executable, "-m", "orbo", "self-install", "--dry-run", "--include-containers", "--json"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry_cnt.returncode, 0, dry_cnt.stderr)
        cnt_payload = json.loads(dry_cnt.stdout)
        # At least one container manager should appear in selected or already_ready
        all_known = set(cnt_payload["selected"]) | set(cnt_payload["already_ready"])
        self.assertTrue({"podman", "docker", "kubernetes"} & all_known)

        # Conflicting container flags fail cleanly
        conflict = subprocess.run(
            [sys.executable, "-m", "orbo", "self-install", "--include-containers", "--no-containers"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(conflict.returncode, 1)

        # Non-TTY without --yes or --dry-run refuses safely with needs_confirmation
        guard = subprocess.run(
            [sys.executable, "-m", "orbo", "self-install", "--json"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(guard.returncode, 1)
        guard_json = json.loads(guard.stdout)
        self.assertFalse(guard_json["ok"])
        self.assertTrue(guard_json["needs_confirmation"])
        self.assertIn("--yes", guard_json["suggestion"])


if __name__ == "__main__":
    unittest.main()
