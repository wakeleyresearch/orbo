"""Package manager & installer registry, detection, toggle, installation, and self-install."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import AppPaths, Config, get_paths
from .models import ManagerStatus, SelfInstallAction
from .pathmgr import (
    ensure_bin_dir_in_path,
    ensure_manager_shell_env,
    is_in_path,
    prepend_process_path,
)
from .progress import get_active_session, run_logged_subprocess
from .security import (
    SecurityError,
    inspect_script_preview,
    normalize_host_arch,
    safe_extract_tar,
    sha256_file,
    validate_url,
)

USER_AGENT = "orbo/2.0 (+https://github.com/wakeleyresearch/orbo)"

FLATHUB_REPO_URL = "https://dl.flathub.org/repo/flathub.flatpakrepo"
BREW_INSTALL_SCRIPT_URL = "https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh"
NIX_INSTALL_SCRIPT_URL = "https://nixos.org/nix/install"
KUBECTL_STABLE_URL = "https://dl.k8s.io/release/stable.txt"

CONTAINER_MANAGERS = frozenset({"podman", "docker", "kubernetes"})

# Ordering ensures dependencies install first (e.g., uv before pipx, npm before node_pkg).
SELF_INSTALL_ORDER: tuple[str, ...] = (
    "uv",
    "npm",
    "flatpak",
    "snap",
    "pipx",
    "pixi",
    "cargo",
    "rpm",
    "node_pkg",
    "nix",
    "brew",
    "podman",
    "docker",
    "kubernetes",
)

EXTRA_BINARY_LOCATIONS: dict[str, tuple[str, ...]] = {
    "brew": ("/home/linuxbrew/.linuxbrew/bin/brew", "~/.linuxbrew/bin/brew"),
    "nix": ("/nix/var/nix/profiles/default/bin/nix", "~/.nix-profile/bin/nix"),
    "cargo": ("~/.cargo/bin/cargo",),
    "uv": ("~/.local/bin/uv", "~/.cargo/bin/uv"),
    "pixi": ("~/.pixi/bin/pixi", "~/.local/bin/pixi"),
    "kubectl": ("~/.local/bin/kubectl",),
}

ConfirmPrompter = Callable[[str], bool]


@dataclass(frozen=True, slots=True)
class ManagerInstallPlan:
    """Resolved installation plan for a single manager on the current host."""

    name: str
    method: str  # native | binary | script | builtin | foreign_distro | manual
    summary: str
    requires_sudo: bool = False
    requires_script_consent: bool = False
    cmd: tuple[str, ...] | None = None
    script_url: str | None = None
    script_args: tuple[str, ...] = ()
    hint: str = ""


@dataclass(frozen=True, slots=True)
class SelfInstallCandidate:
    """An offered installer surfaced in `orbo self-install`."""

    status: ManagerStatus
    plan: ManagerInstallPlan
    action: str  # install | enable
    default_selected: bool


@dataclass(frozen=True, slots=True)
class SelfInstallOverview:
    """Categorized snapshot of all offered installers for `orbo self-install`."""

    candidates: list[SelfInstallCandidate]
    already_ready: list[ManagerStatus]
    foreign_distro: list[ManagerStatus]
    manual_only: list[ManagerStatus]


@dataclass(frozen=True, slots=True)
class ManagerSpec:
    name: str
    category: str  # system | ecosystem | file | container
    description: str
    binaries: tuple[str, ...]
    baseline_when_present: bool
    install_cmd_builder: Callable[[], list[str] | None] | None = None
    install_hint: str = ""
    version_args: tuple[str, ...] = ("--version",)
    notes: str = ""
    distro_native: bool = False
    native_packages: tuple[tuple[str, tuple[str, ...]], ...] = ()
    binary_installer: str | None = None  # "uv" | "pixi" | "kubectl"
    script_url: str | None = None


def _sudo_prefix(*, no_sudo: bool = False) -> list[str] | None:
    if os.geteuid() == 0:
        return []
    if no_sudo:
        return None
    sudo = shutil.which("sudo")
    return [sudo] if sudo else None


def _apt_package_available(pkg: str) -> bool:
    """Return True if an apt package candidate exists in the local apt cache."""
    apt_cache = shutil.which("apt-cache")
    if not apt_cache:
        return False
    try:
        proc = subprocess.run(
            [apt_cache, "policy", pkg],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("Candidate:"):
            cand = stripped.split(":", 1)[1].strip().lower()
            return bool(cand and cand != "(none)")
    return False


def _native_pkg_cmd(
    packages: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    no_sudo: bool = False,
) -> tuple[list[str] | None, bool, str | None]:
    """Return (cmd, requires_sudo, manual_cmd_hint) for the host's native package manager."""
    pkg_map = dict(packages)
    requires_sudo = os.geteuid() != 0
    prefix = _sudo_prefix(no_sudo=no_sudo)

    def _wrap(base: list[str]) -> tuple[list[str] | None, bool, str]:
        hint = ("sudo " if requires_sudo else "") + " ".join(base)
        if prefix is None:
            return None, requires_sudo, hint
        return [*prefix, *base], requires_sudo, hint

    if "apt" in pkg_map and shutil.which("apt-get"):
        apt = shutil.which("apt-get") or "apt-get"
        return _wrap([apt, "install", "-y", *pkg_map["apt"]])
    if "dnf" in pkg_map and shutil.which("dnf"):
        dnf = shutil.which("dnf") or "dnf"
        return _wrap([dnf, "install", "-y", *pkg_map["dnf"]])
    if "pacman" in pkg_map and shutil.which("pacman"):
        pacman = shutil.which("pacman") or "pacman"
        return _wrap([pacman, "-S", "--noconfirm", *pkg_map["pacman"]])
    if "zypper" in pkg_map and shutil.which("zypper"):
        zypper = shutil.which("zypper") or "zypper"
        return _wrap([zypper, "--non-interactive", "install", *pkg_map["zypper"]])
    return None, False, None


def _apt_install_cmd(*pkgs: str) -> Callable[[], list[str] | None]:
    def _build() -> list[str] | None:
        cmd, _sudo, _hint = _native_pkg_cmd((("apt", pkgs),))
        return cmd

    return _build


def _uv_or_apt_pipx() -> list[str] | None:
    if shutil.which("uv"):
        return ["uv", "tool", "install", "pipx"]
    cmd, _sudo, _hint = _native_pkg_cmd(
        (
            ("apt", ("pipx",)),
            ("dnf", ("pipx",)),
            ("pacman", ("python-pipx",)),
            ("zypper", ("python3-pipx",)),
        )
    )
    return cmd


def _is_ubuntu_or_debian() -> bool:
    return shutil.which("apt-get") is not None and shutil.which("dpkg") is not None


MANAGER_SPECS: dict[str, ManagerSpec] = {
    # System package managers
    "apt": ManagerSpec(
        name="apt",
        category="system",
        description="Debian/Ubuntu native package manager (apt / dpkg)",
        binaries=("apt-get", "dpkg"),
        baseline_when_present=True,
        install_hint="Pre-installed on Debian/Ubuntu systems.",
        version_args=("--version",),
        distro_native=True,
    ),
    "snap": ManagerSpec(
        name="snap",
        category="system",
        description="Canonical Snap package manager",
        binaries=("snap",),
        baseline_when_present=True,
        install_cmd_builder=_apt_install_cmd("snapd"),
        install_hint="sudo apt-get install -y snapd",
        version_args=("--version",),
        native_packages=(
            ("apt", ("snapd",)),
            ("dnf", ("snapd",)),
            ("zypper", ("snapd",)),
        ),
    ),
    "flatpak": ManagerSpec(
        name="flatpak",
        category="system",
        description="Sandboxed desktop application manager (Flathub/bundles)",
        binaries=("flatpak",),
        baseline_when_present=True,
        install_cmd_builder=_apt_install_cmd("flatpak"),
        install_hint="sudo apt-get install -y flatpak && flatpak remote-add --user --if-not-exists flathub https://dl.flathub.org/repo/flathub.flatpakrepo",
        version_args=("--version",),
        native_packages=(
            ("apt", ("flatpak",)),
            ("dnf", ("flatpak",)),
            ("pacman", ("flatpak",)),
            ("zypper", ("flatpak",)),
        ),
    ),
    "dnf": ManagerSpec(
        name="dnf",
        category="system",
        description="Fedora/RHEL RPM package manager",
        binaries=("dnf",),
        baseline_when_present=True,
        install_hint="Native on Fedora/RHEL/CentOS systems.",
        version_args=("--version",),
        distro_native=True,
    ),
    "pacman": ManagerSpec(
        name="pacman",
        category="system",
        description="Arch Linux package manager",
        binaries=("pacman",),
        baseline_when_present=True,
        install_hint="Native on Arch Linux systems.",
        version_args=("--version",),
        distro_native=True,
    ),
    "zypper": ManagerSpec(
        name="zypper",
        category="system",
        description="openSUSE package manager",
        binaries=("zypper",),
        baseline_when_present=True,
        install_hint="Native on openSUSE systems.",
        version_args=("--version",),
        distro_native=True,
    ),
    "nix": ManagerSpec(
        name="nix",
        category="system",
        description="Declarative Nix package manager",
        binaries=("nix",),
        baseline_when_present=False,
        install_hint="sudo apt-get install -y nix-setup-systemd  (or official installer: https://nixos.org/download/)",
        version_args=("--version",),
        native_packages=(
            ("apt", ("nix-setup-systemd",)),
            ("pacman", ("nix",)),
        ),
        script_url=NIX_INSTALL_SCRIPT_URL,
    ),
    # Ecosystem package managers
    "uv": ManagerSpec(
        name="uv",
        category="ecosystem",
        description="Fast Python tool & package manager (astral-sh/uv)",
        binaries=("uv",),
        baseline_when_present=True,
        install_hint="Verified official GitHub release binary (astral-sh/uv) or https://docs.astral.sh/uv/getting-started/installation/",
        version_args=("--version",),
        binary_installer="uv",
    ),
    "pipx": ManagerSpec(
        name="pipx",
        category="ecosystem",
        description="Isolated Python CLI installer",
        binaries=("pipx",),
        baseline_when_present=False,
        install_cmd_builder=_uv_or_apt_pipx,
        install_hint="uv tool install pipx  (or: sudo apt-get install -y pipx)",
        version_args=("--version",),
        native_packages=(
            ("apt", ("pipx",)),
            ("dnf", ("pipx",)),
            ("pacman", ("python-pipx",)),
            ("zypper", ("python3-pipx",)),
        ),
    ),
    "npm": ManagerSpec(
        name="npm",
        category="ecosystem",
        description="Node.js & npm package manager (latest stable official Node.js, user-scoped prefix)",
        binaries=("npm",),
        baseline_when_present=True,
        install_cmd_builder=_apt_install_cmd("npm"),
        install_hint="Verified latest stable Node.js + npm from https://nodejs.org/dist/latest/ (or: sudo apt-get install -y npm)",
        version_args=("--version",),
        native_packages=(
            ("apt", ("npm",)),
            ("dnf", ("npm",)),
            ("pacman", ("npm",)),
            ("zypper", ("npm",)),
        ),
        binary_installer="node",
    ),
    "pixi": ManagerSpec(
        name="pixi",
        category="ecosystem",
        description="Cross-platform Conda/PyPI global tool manager",
        binaries=("pixi",),
        baseline_when_present=True,
        install_hint="Verified official GitHub release binary (prefix-dev/pixi) or https://pixi.sh/",
        version_args=("--version",),
        binary_installer="pixi",
    ),
    "cargo": ManagerSpec(
        name="cargo",
        category="ecosystem",
        description="Rust crate/binary installer",
        binaries=("cargo",),
        baseline_when_present=False,
        install_cmd_builder=_apt_install_cmd("cargo"),
        install_hint="sudo apt-get install -y cargo  (or install rustup: https://rustup.rs/)",
        version_args=("--version",),
        native_packages=(
            ("apt", ("cargo",)),
            ("dnf", ("cargo",)),
            ("pacman", ("cargo",)),
            ("zypper", ("cargo",)),
        ),
    ),
    "brew": ManagerSpec(
        name="brew",
        category="ecosystem",
        description="Homebrew package manager for Linux/macOS",
        binaries=("brew",),
        baseline_when_present=False,
        install_hint="Official Homebrew installer (consent-gated): https://brew.sh/",
        version_args=("--version",),
        script_url=BREW_INSTALL_SCRIPT_URL,
    ),
    # Built-in file/artifact installers
    "appimage": ManagerSpec(
        name="appimage",
        category="file",
        description="AppImage desktop applications (stored in ~/Applications + symlinked)",
        binaries=(),
        baseline_when_present=True,
        install_hint="Built-in to orbo.",
        notes="Uses fusermount3 if available; falls back to --appimage-extract-and-run hint otherwise.",
    ),
    "deb": ManagerSpec(
        name="deb",
        category="file",
        description="Local Debian .deb packages via apt/dpkg",
        binaries=("dpkg",),
        baseline_when_present=True,
        install_hint="Pre-installed on Debian/Ubuntu.",
        distro_native=True,
    ),
    "rpm": ManagerSpec(
        name="rpm",
        category="file",
        description="RPM packages (native via dnf/rpm, or safe extraction via rpm2cpio/7z)",
        binaries=("rpm2cpio", "7z", "rpm", "dnf"),
        baseline_when_present=True,
        install_cmd_builder=_apt_install_cmd("rpm2cpio"),
        install_hint="sudo apt-get install -y rpm2cpio",
        notes="On Debian/Ubuntu, extracts safely into ~/.local/share/orbo/apps/ or suggests alien.",
        native_packages=(
            ("apt", ("rpm2cpio",)),
            ("pacman", ("rpm-tools",)),
        ),
    ),
    "archive": ManagerSpec(
        name="archive",
        category="file",
        description="Tarballs (.tar.*, .tgz), .zip, and .7z binary archives",
        binaries=(),
        baseline_when_present=True,
        install_hint="Built-in (tar/zip via stdlib; .7z requires 7z binary).",
    ),
    "binary": ManagerSpec(
        name="binary",
        category="file",
        description="Standalone ELF executables and executable scripts",
        binaries=(),
        baseline_when_present=True,
        install_hint="Built-in to orbo.",
    ),
    "wheel": ManagerSpec(
        name="wheel",
        category="file",
        description="Python wheels (.whl), zipapps (.pyz), and pyproject.toml projects",
        binaries=(),
        baseline_when_present=True,
        install_hint="Built-in (prefers uv/pipx, falls back to isolated venv).",
    ),
    "node_pkg": ManagerSpec(
        name="node_pkg",
        category="file",
        description="Node.js tarballs and package.json directories",
        binaries=("npm",),
        baseline_when_present=True,
        install_cmd_builder=_apt_install_cmd("npm"),
        install_hint="Verified latest stable Node.js + npm from https://nodejs.org/dist/latest/ (or: sudo apt-get install -y npm)",
        native_packages=(
            ("apt", ("npm",)),
            ("dnf", ("npm",)),
            ("pacman", ("npm",)),
            ("zypper", ("npm",)),
        ),
        binary_installer="node",
    ),
    "shell_script": ManagerSpec(
        name="shell_script",
        category="file",
        description="Shell installer scripts (.sh) with security inspection & consent",
        binaries=("sh",),
        baseline_when_present=True,
        install_hint="Built-in; requires interactive confirmation or --allow-scripts.",
    ),
    # Optional container runtimes / orchestrators (opt-in via offer_containers or explicit enable)
    "podman": ManagerSpec(
        name="podman",
        category="container",
        description="Rootless OCI container builder & runtime (Containerfile/Dockerfile/Compose)",
        binaries=("podman",),
        baseline_when_present=False,
        install_cmd_builder=_apt_install_cmd("podman"),
        install_hint="sudo apt-get install -y podman",
        notes="Opt-in container support. Enable with `orbo config set offer_containers on` or `orbo managers enable podman`.",
        native_packages=(
            ("apt", ("podman",)),
            ("dnf", ("podman",)),
            ("pacman", ("podman",)),
            ("zypper", ("podman",)),
        ),
    ),
    "docker": ManagerSpec(
        name="docker",
        category="container",
        description="Docker Engine & Buildx container builder/runtime",
        binaries=("docker",),
        baseline_when_present=False,
        install_cmd_builder=_apt_install_cmd("docker.io", "docker-buildx"),
        install_hint="sudo apt-get install -y docker.io docker-buildx",
        notes="Opt-in container support. Enable with `orbo config set offer_containers on` or `orbo managers enable docker`.",
        native_packages=(
            ("apt", ("docker.io", "docker-buildx")),
            ("dnf", ("docker",)),
            ("pacman", ("docker", "docker-buildx")),
            ("zypper", ("docker",)),
        ),
    ),
    "kubernetes": ManagerSpec(
        name="kubernetes",
        category="container",
        description="Kubernetes CLI (kubectl) for manifests, Kustomize, and Helm charts",
        binaries=("kubectl",),
        baseline_when_present=False,
        install_hint="Verified official kubectl binary from dl.k8s.io (install helm/kind/minikube separately if needed)",
        version_args=("version", "--client"),
        notes="Opt-in container support. Shows cluster context and confirms before applying manifests.",
        binary_installer="kubectl",
    ),
}


def _find_binary(spec: ManagerSpec, *, bin_dir: Path | None = None) -> str | None:
    if not spec.binaries:
        return "builtin"
    for binary in spec.binaries:
        found = shutil.which(binary)
        if found:
            return found
        if bin_dir is not None:
            cand = bin_dir / binary
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        for raw_extra in EXTRA_BINARY_LOCATIONS.get(binary, ()):
            extra = Path(raw_extra).expanduser()
            if extra.is_file() and os.access(extra, os.X_OK):
                return str(extra)
    return None


def _get_version(binary_path: str | None, args: tuple[str, ...]) -> str | None:
    if not binary_path or binary_path == "builtin":
        return None
    try:
        proc = subprocess.run(
            [binary_path, *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        out = (proc.stdout or proc.stderr).strip().splitlines()
        return out[0][:80] if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def plan_manager_install(
    name: str,
    *,
    paths: AppPaths | None = None,
    config: Config | None = None,
    no_sudo: bool = False,
) -> ManagerInstallPlan:
    """Resolve the safest supported installation plan for `name` on this host."""
    canonical = resolve_manager_alias(name)
    if canonical not in MANAGER_SPECS:
        return ManagerInstallPlan(
            name=name,
            method="manual",
            summary=f"Unknown manager '{name}'",
            hint="Run `orbo managers list` to see supported managers.",
        )

    spec = MANAGER_SPECS[canonical]
    effective_paths = paths or get_paths()
    effective_cfg = config or Config()

    if not spec.binaries:
        return ManagerInstallPlan(
            name=canonical,
            method="builtin",
            summary="Built-in to orbo",
            hint=spec.install_hint,
        )

    if spec.distro_native and _find_binary(spec, bin_dir=effective_paths.bin_dir) is None:
        return ManagerInstallPlan(
            name=canonical,
            method="foreign_distro",
            summary=f"Native system manager for another Linux distribution ({spec.install_hint})",
            hint=spec.install_hint,
        )

    # Special case: pipx prefers user-scoped `uv tool install pipx` when uv is available
    # (or whenever `--no-sudo` is requested and uv is present).
    if canonical == "pipx":
        uv_bin = shutil.which("uv") or (
            str(effective_paths.bin_dir / "uv")
            if (effective_paths.bin_dir / "uv").is_file() and os.access(effective_paths.bin_dir / "uv", os.X_OK)
            else None
        )
        if uv_bin and (effective_cfg.prefer_user_scope or no_sudo):
            cmd = (uv_bin, "tool", "install", "pipx")
            return ManagerInstallPlan(
                name=canonical,
                method="native",
                summary=f"Install via `{' '.join(cmd)}` (user-scope)",
                requires_sudo=False,
                cmd=cmd,
                hint=" ".join(cmd),
            )

    # Verified official binary installers (user-scope, HTTPS + SHA-256 verified, no sudo)
    if spec.binary_installer == "uv":
        return ManagerInstallPlan(
            name=canonical,
            method="binary",
            summary=f"Download verified official uv release (astral-sh/uv) into {effective_paths.bin_dir}",
            requires_sudo=False,
            hint=spec.install_hint,
        )
    if spec.binary_installer == "pixi":
        return ManagerInstallPlan(
            name=canonical,
            method="binary",
            summary=f"Download verified official pixi release (prefix-dev/pixi) into {effective_paths.bin_dir}",
            requires_sudo=False,
            hint=spec.install_hint,
        )
    if spec.binary_installer == "kubectl":
        return ManagerInstallPlan(
            name=canonical,
            method="binary",
            summary=f"Download verified official kubectl release (dl.k8s.io) into {effective_paths.bin_dir}",
            requires_sudo=False,
            hint=spec.install_hint,
        )
    if spec.binary_installer == "node":
        return ManagerInstallPlan(
            name=canonical,
            method="binary",
            summary=f"Download verified latest stable Node.js + npm (nodejs.org) into {effective_paths.bin_dir}",
            requires_sudo=False,
            hint=spec.install_hint,
        )

    # Special case: nix prefers native apt package when available & sudo allowed,
    # otherwise falls back to the consent-gated official Nix installer script.
    if canonical == "nix":
        if shutil.which("apt-get") and _apt_package_available("nix-setup-systemd") and not no_sudo:
            cmd, req_sudo, hint = _native_pkg_cmd((("apt", ("nix-setup-systemd",)),), no_sudo=no_sudo)
            if cmd:
                return ManagerInstallPlan(
                    name=canonical,
                    method="native",
                    summary=f"Install via `{' '.join(cmd)}`",
                    requires_sudo=req_sudo,
                    cmd=tuple(cmd),
                    hint=hint or spec.install_hint,
                )
        if shutil.which("pacman") and not no_sudo:
            cmd, req_sudo, hint = _native_pkg_cmd((("pacman", ("nix",)),), no_sudo=no_sudo)
            if cmd:
                return ManagerInstallPlan(
                    name=canonical,
                    method="native",
                    summary=f"Install via `{' '.join(cmd)}`",
                    requires_sudo=req_sudo,
                    cmd=tuple(cmd),
                    hint=hint or spec.install_hint,
                )
        nix_args = ("--no-daemon",) if no_sudo else ("--daemon",)
        return ManagerInstallPlan(
            name=canonical,
            method="script",
            summary=f"Download & review official Nix installer ({NIX_INSTALL_SCRIPT_URL}) [{nix_args[0]}]",
            requires_sudo=not no_sudo,
            requires_script_consent=True,
            script_url=NIX_INSTALL_SCRIPT_URL,
            script_args=nix_args,
            hint=f"Consent-gated official Nix installer: {NIX_INSTALL_SCRIPT_URL}",
        )

    # Native distro package managers
    if spec.native_packages:
        cmd, req_sudo, manual_hint = _native_pkg_cmd(spec.native_packages, no_sudo=no_sudo)
        if cmd:
            extra = " + configure Flathub remote" if canonical == "flatpak" else ""
            return ManagerInstallPlan(
                name=canonical,
                method="native",
                summary=f"Install via `{' '.join(cmd)}`{extra}",
                requires_sudo=req_sudo,
                cmd=tuple(cmd),
                hint=manual_hint or spec.install_hint,
            )
        if manual_hint and no_sudo:
            return ManagerInstallPlan(
                name=canonical,
                method="manual",
                summary=f"Requires sudo (skipped under --no-sudo): {manual_hint}",
                requires_sudo=True,
                hint=manual_hint,
            )

    # Consent-gated official installer script (e.g. Homebrew)
    if spec.script_url:
        needs_sudo = canonical == "brew"
        if needs_sudo and no_sudo:
            return ManagerInstallPlan(
                name=canonical,
                method="manual",
                summary=f"Requires sudo on Linux (skipped under --no-sudo): {spec.install_hint}",
                requires_sudo=True,
                hint=spec.install_hint,
            )
        return ManagerInstallPlan(
            name=canonical,
            method="script",
            summary=f"Download & review official {canonical} installer ({spec.script_url})",
            requires_sudo=needs_sudo,
            requires_script_consent=True,
            script_url=spec.script_url,
            hint=spec.install_hint,
        )

    return ManagerInstallPlan(
        name=canonical,
        method="manual",
        summary=spec.install_hint or "Manual installation required.",
        hint=spec.install_hint,
    )


def get_manager_status(
    name: str,
    config: Config,
    *,
    probe_version: bool = False,
    paths: AppPaths | None = None,
) -> ManagerStatus:
    """Return current runtime status for a single manager/installer."""
    spec = MANAGER_SPECS[name]
    effective_paths = paths or get_paths()
    bin_path = _find_binary(spec, bin_dir=effective_paths.bin_dir)
    installed = bin_path is not None

    if name in config.enabled_managers:
        enabled = bool(config.enabled_managers[name]) and installed
        if config.enabled_managers[name] and not installed:
            enabled = False
    else:
        enabled = installed and spec.baseline_when_present

    plan = plan_manager_install(name, paths=effective_paths, config=config)
    install_supported = plan.method in {"native", "binary", "script"}
    version = _get_version(bin_path, spec.version_args) if probe_version else None
    notes = spec.notes
    if name in config.enabled_managers and config.enabled_managers[name] and not installed:
        notes = f"Marked enabled in config, but binary not found. {spec.install_hint}".strip()

    return ManagerStatus(
        name=spec.name,
        category=spec.category,
        description=spec.description,
        installed=installed,
        enabled=enabled,
        binary_path=None if bin_path == "builtin" else bin_path,
        baseline=spec.baseline_when_present,
        install_supported=install_supported,
        install_hint=spec.install_hint,
        version=version,
        notes=notes,
        install_method=plan.method,
        requires_sudo=plan.requires_sudo,
        requires_script_consent=plan.requires_script_consent,
        distro_native=spec.distro_native,
    )


def list_managers(
    config: Config,
    *,
    probe_versions: bool = False,
    paths: AppPaths | None = None,
) -> list[ManagerStatus]:
    """List all supported managers/installers with detected and configured status."""
    statuses = [
        get_manager_status(name, config, probe_version=probe_versions, paths=paths)
        for name in MANAGER_SPECS
    ]
    cat_order = {"system": 0, "ecosystem": 1, "file": 2, "container": 3}
    statuses.sort(key=lambda s: (cat_order.get(s.category, 9), not s.enabled, not s.installed, s.name))
    return statuses


def enabled_manager_names(config: Config) -> set[str]:
    """Return set of currently installed and enabled manager/installer names."""
    return {
        name
        for name in MANAGER_SPECS
        if get_manager_status(name, config, probe_version=False).enabled
    }


def resolve_manager_alias(name: str) -> str:
    lowered = name.strip().lower().replace("-", "_")
    aliases = {
        "apt_get": "apt",
        "dpkg": "apt",
        "flatpak_file": "flatpak",
        "snap_file": "snap",
        "sh": "shell_script",
        "script": "shell_script",
        "tar": "archive",
        "zip": "archive",
        "7z": "archive",
        "node": "npm",
        "python": "wheel",
        "homebrew": "brew",
        "rust": "cargo",
        "k8s": "kubernetes",
        "kubectl": "kubernetes",
        "helm": "kubernetes",
        "buildah": "podman",
    }
    return aliases.get(lowered, lowered)


# --- Safe download & verification helpers for official binary / script installers ---


def _github_headers() -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def _fetch_bytes(url: str, *, max_bytes: int = 16 * 1024 * 1024, timeout: int = 30, headers: dict[str, str] | None = None) -> bytes:
    validate_url(url, allow_http=False)
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise SecurityError(f"Download from {url} exceeded limit of {max_bytes} bytes.")
    return data


def _download_to_file(url: str, dest: Path, *, max_bytes: int = 256 * 1024 * 1024, timeout: int = 60) -> str:
    validate_url(url, allow_http=False)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = get_active_session()
    dl_start = time.monotonic()
    total = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        content_length: int | None = None
        raw_cl = resp.headers.get("Content-Length")
        if raw_cl:
            try:
                parsed_cl = int(raw_cl)
                if parsed_cl > 0:
                    content_length = parsed_cl
            except ValueError:
                pass
        while chunk := resp.read(256 * 1024):
            total += len(chunk)
            if total > max_bytes:
                dest.unlink(missing_ok=True)
                raise SecurityError(f"Download from {url} exceeded safety cap.")
            out.write(chunk)
            if session is not None:
                session.update_download(total, content_length, label=dest.name, started_at=dl_start)
    return sha256_file(dest)


def _atomic_install_binary(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, src.open("rb") as inp:
            shutil.copyfileobj(inp, out)
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _parse_sha256_for_asset(text: str, asset_name: str) -> str | None:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            fname = parts[-1].lstrip("*")
            if Path(fname).name == asset_name:
                return parts[0].lower()
    if len(lines) == 1:
        m = re.search(r"\b([0-9a-fA-F]{64})\b", lines[0])
        if m:
            return m.group(1).lower()
    return None


def _install_github_release_binary(
    *,
    name: str,
    repo: str,
    arch_asset_candidates: dict[str, tuple[str, ...]],
    bin_names: tuple[str, ...],
    target_bin_dir: Path,
    dry_run: bool = False,
) -> tuple[bool, str, str | None]:
    host_arch = normalize_host_arch()
    wanted = arch_asset_candidates.get(host_arch)
    if not wanted:
        return (
            False,
            f"No prebuilt {name} Linux release mapping for architecture '{host_arch}'.",
            MANAGER_SPECS[name].install_hint,
        )

    if dry_run:
        return (
            True,
            f"[dry-run] Would fetch latest {repo} release ({wanted[0]}), verify SHA-256, and install {', '.join(bin_names)} to {target_bin_dir}.",
            None,
        )

    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    try:
        release = json.loads(_fetch_bytes(api_url, max_bytes=4 * 1024 * 1024, headers=_github_headers()).decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, SecurityError, OSError) as exc:
        return (
            False,
            f"Failed to query {repo} release metadata: {exc}",
            f"Check network access or install '{name}' manually: {MANAGER_SPECS[name].install_hint}",
        )

    assets = release.get("assets") if isinstance(release, dict) else None
    if not isinstance(assets, list):
        return False, f"No release assets returned by GitHub for {repo}.", MANAGER_SPECS[name].install_hint

    by_name = {a.get("name"): a for a in assets if isinstance(a, dict) and a.get("name")}
    chosen_asset: dict[str, Any] | None = None
    for candidate_name in wanted:
        if candidate_name in by_name:
            chosen_asset = by_name[candidate_name]
            break
    if chosen_asset is None:
        return (
            False,
            f"Could not find a matching Linux {host_arch} archive in latest {repo} release.",
            MANAGER_SPECS[name].install_hint,
        )

    asset_name = str(chosen_asset["name"])
    download_url = str(chosen_asset.get("browser_download_url") or "")
    tag = str(release.get("tag_name") or "latest")

    # Resolve expected SHA-256 from GitHub digest field or checksum sidecar asset.
    expected_sha: str | None = None
    raw_digest = chosen_asset.get("digest")
    if isinstance(raw_digest, str) and raw_digest.lower().startswith("sha256:"):
        cand_hex = raw_digest.split(":", 1)[1].strip().lower()
        if re.fullmatch(r"[0-9a-f]{64}", cand_hex):
            expected_sha = cand_hex

    if not expected_sha:
        sidecar = by_name.get(f"{asset_name}.sha256") or by_name.get("SHA256SUMS") or by_name.get("sha256sums.txt")
        if sidecar and sidecar.get("browser_download_url"):
            try:
                sums_text = _fetch_bytes(str(sidecar["browser_download_url"]), max_bytes=1024 * 1024).decode("utf-8", errors="replace")
                expected_sha = _parse_sha256_for_asset(sums_text, asset_name)
            except (urllib.error.URLError, TimeoutError, SecurityError, OSError):
                expected_sha = None

    if not expected_sha:
        return (
            False,
            f"Refusing to install '{name}' ({asset_name}): no SHA-256 checksum available in release.",
            MANAGER_SPECS[name].install_hint,
        )

    with tempfile.TemporaryDirectory(prefix=f"orbo-{name}-") as tmp:
        tmp_dir = Path(tmp)
        archive_path = tmp_dir / asset_name
        try:
            actual_sha = _download_to_file(download_url, archive_path)
            if actual_sha != expected_sha:
                return (
                    False,
                    f"SHA-256 mismatch for {asset_name}: expected {expected_sha[:16]}..., got {actual_sha[:16]}...",
                    "Retry later or verify upstream release checksums.",
                )
            extract_dir = tmp_dir / "extracted"
            safe_extract_tar(archive_path, extract_dir)
        except (urllib.error.URLError, TimeoutError, SecurityError, OSError) as exc:
            return False, f"Failed to download or verify '{name}': {exc}", MANAGER_SPECS[name].install_hint

        installed_bins: list[str] = []
        for bin_name in bin_names:
            matches = [p for p in extract_dir.rglob(bin_name) if p.is_file() and not p.is_symlink()]
            if not matches:
                continue
            dest = target_bin_dir / bin_name
            _atomic_install_binary(matches[0], dest)
            installed_bins.append(str(dest))

        if not installed_bins:
            return (
                False,
                f"Downloaded {asset_name} did not contain expected binary '{bin_names[0]}'.",
                MANAGER_SPECS[name].install_hint,
            )

    return (
        True,
        f"Installed '{name}' ({tag}) to {', '.join(installed_bins)} (SHA-256 verified).",
        None,
    )


def _install_kubectl_binary(target_bin_dir: Path, *, dry_run: bool = False) -> tuple[bool, str, str | None]:
    k8s_arch_map = {
        "x86_64": "amd64",
        "aarch64": "arm64",
        "arm": "arm",
        "i386": "386",
    }
    host_arch = normalize_host_arch()
    k8s_arch = k8s_arch_map.get(host_arch)
    if not k8s_arch:
        return (
            False,
            f"No official kubectl Linux binary mapping for architecture '{host_arch}'.",
            MANAGER_SPECS["kubernetes"].install_hint,
        )

    if dry_run:
        return (
            True,
            f"[dry-run] Would fetch latest stable kubectl (linux/{k8s_arch}) from dl.k8s.io, verify SHA-256, and install to {target_bin_dir / 'kubectl'}.",
            None,
        )

    try:
        ver = _fetch_bytes(KUBECTL_STABLE_URL, max_bytes=128).decode("utf-8").strip()
        if not re.fullmatch(r"v\d+\.\d+\.\d+", ver):
            return False, f"Unexpected kubectl release version string: {ver!r}", MANAGER_SPECS["kubernetes"].install_hint
        bin_url = f"https://dl.k8s.io/release/{ver}/bin/linux/{k8s_arch}/kubectl"
        sha_url = f"{bin_url}.sha256"
        expected_sha = _fetch_bytes(sha_url, max_bytes=256).decode("utf-8").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            return False, "Could not parse valid SHA-256 checksum for kubectl.", MANAGER_SPECS["kubernetes"].install_hint
        with tempfile.TemporaryDirectory(prefix="orbo-kubectl-") as tmp:
            dl_path = Path(tmp) / "kubectl"
            actual_sha = _download_to_file(bin_url, dl_path)
            if actual_sha != expected_sha:
                return (
                    False,
                    f"SHA-256 mismatch for kubectl {ver}: expected {expected_sha[:16]}..., got {actual_sha[:16]}...",
                    "Retry later or verify https://kubernetes.io/docs/tasks/tools/",
                )
            dest = target_bin_dir / "kubectl"
            _atomic_install_binary(dl_path, dest)
    except (urllib.error.URLError, TimeoutError, SecurityError, OSError) as exc:
        return False, f"Failed to download or verify kubectl: {exc}", MANAGER_SPECS["kubernetes"].install_hint

    return True, f"Installed 'kubectl' ({ver}) to {target_bin_dir / 'kubectl'} (SHA-256 verified).", None


def _install_nodejs_latest(
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool = False,
) -> tuple[bool, str, str | None]:
    if dry_run:
        return (
            True,
            f"[dry-run] Would fetch latest stable Node.js + npm from https://nodejs.org/dist/index.json, verify SHASUMS256.txt, and link node/npm/npx into {paths.bin_dir}.",
            None,
        )
    from .installers import install_from_url
    from .registry import Registry

    paths.ensure_dirs()
    reg = Registry(paths.db_file)
    res = install_from_url(
        "https://nodejs.org/dist/latest/",
        paths,
        config,
        reg,
        name_override="node",
        prefer="archive",
        prompt_on_tie=False,
        exact_version=False,
        no_auto_update=True,
    )
    if not res.ok:
        return False, res.reason or "Failed to install latest Node.js.", res.suggestion
    return True, f"Installed latest Node.js ({res.version or 'latest'}) with npm/npx into {paths.bin_dir} (SHA-256 verified).", None


def _run_installer_cmd(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    interactive_io: bool = False,
) -> subprocess.CompletedProcess[str]:
    return run_logged_subprocess(cmd, env=env, interactive_io=interactive_io)


def _install_official_script(
    plan: ManagerInstallPlan,
    *,
    dry_run: bool = False,
    allow_scripts: bool = False,
    confirm_prompter: ConfirmPrompter | None = None,
    interactive_io: bool = False,
) -> tuple[bool, str, str | None]:
    assert plan.script_url is not None
    if dry_run:
        args_note = f" {' '.join(plan.script_args)}" if plan.script_args else ""
        return (
            True,
            f"[dry-run] Would download official {plan.name} installer from {plan.script_url}, inspect preview, and execute with consent{args_note}.",
            None,
        )

    if not allow_scripts and confirm_prompter is None:
        return (
            False,
            f"Refusing to execute official installer script for '{plan.name}' ({plan.script_url}) without explicit consent.",
            f"Review {plan.script_url} and re-run interactively or with `--allow-scripts`.",
        )

    with tempfile.TemporaryDirectory(prefix=f"orbo-script-{plan.name}-") as tmp:
        script_path = Path(tmp) / f"install-{plan.name}.sh"
        try:
            _download_to_file(plan.script_url, script_path, max_bytes=4 * 1024 * 1024)
            os.chmod(script_path, 0o700)
        except (urllib.error.URLError, TimeoutError, SecurityError, OSError) as exc:
            return False, f"Failed to download official '{plan.name}' installer: {exc}", plan.hint

        if not allow_scripts:
            assert confirm_prompter is not None
            preview, findings = inspect_script_preview(script_path, max_lines=12)
            lines = [
                f"Official installer script for '{plan.name}':",
                f"  URL: {plan.script_url}",
            ]
            if findings:
                lines.append("  Detected patterns: " + "; ".join(findings))
            if preview:
                lines.append("  Preview:")
                lines.extend(f"    {ln}" for ln in preview[:8])
            if not confirm_prompter("\n".join(lines)):
                return (
                    False,
                    f"Cancelled execution of official '{plan.name}' installer script.",
                    f"Install manually whenever ready: {plan.hint}",
                )

        interp = (shutil.which("bash") or "/bin/bash") if plan.name == "brew" else (shutil.which("sh") or "/bin/sh")
        cmd = [interp, str(script_path), *plan.script_args]
        env = os.environ.copy()
        if plan.name == "brew" and not interactive_io:
            env["NONINTERACTIVE"] = "1"
        proc = _run_installer_cmd(cmd, env=env, interactive_io=interactive_io)
        if proc.returncode != 0:
            err = ((proc.stderr or proc.stdout) or "").strip().splitlines()
            detail = err[-1] if err else f"exit code {proc.returncode}"
            return False, f"Official '{plan.name}' installer failed: {detail}", plan.hint

    return True, f"Installed '{plan.name}' via official installer ({plan.script_url}).", None


# --- Flatpak / Flathub helper ---


def has_flathub_remote() -> bool:
    """Return True if Flatpak already has the `flathub` remote configured."""
    flatpak = shutil.which("flatpak")
    if not flatpak:
        return False
    try:
        proc = subprocess.run(
            [flatpak, "remotes", "--columns=name"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    return any(line.strip().lower() == "flathub" for line in proc.stdout.splitlines())


def ensure_flathub_remote(
    *,
    prefer_user_scope: bool = True,
    dry_run: bool = False,
    no_sudo: bool = False,
) -> tuple[bool, str, str | None]:
    """Configure the Flathub remote for Flatpak if not already present."""
    flatpak = shutil.which("flatpak")
    if not flatpak and not dry_run:
        return False, "flatpak binary not found; cannot add Flathub remote.", "Install flatpak first."
    if flatpak and has_flathub_remote():
        return True, "Flathub remote is already configured.", None

    flatpak_bin = flatpak or "flatpak"
    if prefer_user_scope:
        cmd = [flatpak_bin, "remote-add", "--user", "--if-not-exists", "flathub", FLATHUB_REPO_URL]
    else:
        prefix = _sudo_prefix(no_sudo=no_sudo)
        if prefix is None:
            cmd = [flatpak_bin, "remote-add", "--user", "--if-not-exists", "flathub", FLATHUB_REPO_URL]
        else:
            cmd = [*prefix, flatpak_bin, "remote-add", "--system", "--if-not-exists", "flathub", FLATHUB_REPO_URL]

    cmd_str = " ".join(cmd)
    if dry_run:
        return True, f"[dry-run] Would run: {cmd_str}", None
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        detail = err[-1] if err else f"exit code {proc.returncode}"
        return False, f"Failed to add Flathub remote: {detail}", f"Try running manually: {cmd_str}"
    return True, "Configured Flathub remote for Flatpak.", None


def _finalize_manager_shell_env(
    canonical: str,
    msg: str,
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool,
) -> str:
    """Automatically configure PATH / shell rc for `canonical` if the installer didn't."""
    res = ensure_manager_shell_env(canonical, paths, config, dry_run=dry_run)
    if res.already_in_path or not res.instructions:
        return msg
    if dry_run:
        if not res.configured_entries:
            return msg
        cleaned = "; ".join(inst.removeprefix("[dry-run] ") for inst in res.instructions)
        return f"{msg} ({cleaned})"
    if res.modified_files or not config.auto_add_path:
        return f"{msg} {' '.join(res.instructions)}"
    return msg


def install_manager(
    name: str,
    *,
    paths: AppPaths | None = None,
    config: Config | None = None,
    dry_run: bool = False,
    no_sudo: bool = False,
    allow_scripts: bool = False,
    confirm_prompter: ConfirmPrompter | None = None,
    interactive_io: bool = False,
) -> tuple[bool, str, str | None]:
    """Attempt to install a package manager using a safe native, verified-binary, or consent-gated method."""
    canonical = resolve_manager_alias(name)
    if canonical not in MANAGER_SPECS:
        return False, f"Unknown package manager: {name!r}", "Run `orbo managers list` to see supported managers."
    spec = MANAGER_SPECS[canonical]
    effective_paths = paths or get_paths()
    effective_cfg = config or Config()

    if _find_binary(spec, bin_dir=effective_paths.bin_dir) is not None:
        if canonical == "flatpak" and not has_flathub_remote():
            fh_ok, fh_msg, fh_sug = ensure_flathub_remote(
                prefer_user_scope=effective_cfg.prefer_user_scope,
                dry_run=dry_run,
                no_sudo=no_sudo,
            )
            base_msg = f"flatpak is already installed. {fh_msg}" if fh_ok else f"flatpak is already installed (note: {fh_msg})."
            return True, _finalize_manager_shell_env(canonical, base_msg, effective_paths, effective_cfg, dry_run=dry_run), (None if fh_ok else fh_sug)
        base_msg = f"{canonical} is already installed."
        return True, _finalize_manager_shell_env(canonical, base_msg, effective_paths, effective_cfg, dry_run=dry_run), None

    plan = plan_manager_install(
        canonical,
        paths=effective_paths,
        config=effective_cfg,
        no_sudo=no_sudo,
    )

    if plan.method == "binary":
        if spec.binary_installer == "uv":
            ok, msg, sug = _install_github_release_binary(
                name="uv",
                repo="astral-sh/uv",
                arch_asset_candidates={
                    "x86_64": ("uv-x86_64-unknown-linux-gnu.tar.gz", "uv-x86_64-unknown-linux-musl.tar.gz"),
                    "aarch64": ("uv-aarch64-unknown-linux-gnu.tar.gz", "uv-aarch64-unknown-linux-musl.tar.gz"),
                },
                bin_names=("uv", "uvx"),
                target_bin_dir=effective_paths.bin_dir,
                dry_run=dry_run,
            )
            if ok:
                msg = _finalize_manager_shell_env(canonical, msg, effective_paths, effective_cfg, dry_run=dry_run)
            return ok, msg, sug
        if spec.binary_installer == "pixi":
            ok, msg, sug = _install_github_release_binary(
                name="pixi",
                repo="prefix-dev/pixi",
                arch_asset_candidates={
                    "x86_64": ("pixi-x86_64-unknown-linux-musl.tar.gz", "pixi-x86_64-unknown-linux-gnu.tar.gz"),
                    "aarch64": ("pixi-aarch64-unknown-linux-musl.tar.gz", "pixi-aarch64-unknown-linux-gnu.tar.gz"),
                },
                bin_names=("pixi",),
                target_bin_dir=effective_paths.bin_dir,
                dry_run=dry_run,
            )
            if ok:
                msg = _finalize_manager_shell_env(canonical, msg, effective_paths, effective_cfg, dry_run=dry_run)
            return ok, msg, sug
        if spec.binary_installer == "kubectl":
            ok, msg, sug = _install_kubectl_binary(effective_paths.bin_dir, dry_run=dry_run)
            if ok:
                msg = _finalize_manager_shell_env(canonical, msg, effective_paths, effective_cfg, dry_run=dry_run)
            return ok, msg, sug
        if spec.binary_installer == "node":
            ok, msg, sug = _install_nodejs_latest(effective_paths, effective_cfg, dry_run=dry_run)
            if ok:
                msg = _finalize_manager_shell_env(canonical, msg, effective_paths, effective_cfg, dry_run=dry_run)
            return ok, msg, sug

    if plan.method == "script":
        ok, msg, sug = _install_official_script(
            plan,
            dry_run=dry_run,
            allow_scripts=allow_scripts,
            confirm_prompter=confirm_prompter,
            interactive_io=interactive_io,
        )
        if ok:
            msg = _finalize_manager_shell_env(canonical, msg, effective_paths, effective_cfg, dry_run=dry_run)
        return ok, msg, sug

    if plan.method == "native" and plan.cmd:
        cmd = list(plan.cmd)
        cmd_str = " ".join(cmd)
        if dry_run:
            if canonical == "flatpak":
                _, fh_msg, _ = ensure_flathub_remote(
                    prefer_user_scope=effective_cfg.prefer_user_scope,
                    dry_run=True,
                    no_sudo=no_sudo,
                )
                fh_clean = fh_msg.removeprefix("[dry-run] ").removeprefix("Would run: ")
                base_msg = f"[dry-run] Would run: {cmd_str}; then {fh_clean}"
            else:
                base_msg = f"[dry-run] Would run: {cmd_str}"
            return True, _finalize_manager_shell_env(canonical, base_msg, effective_paths, effective_cfg, dry_run=True), None
        proc = _run_installer_cmd(cmd, interactive_io=interactive_io)
        if proc.returncode != 0:
            err = ((proc.stderr or proc.stdout) or "").strip().splitlines()
            detail = err[-1] if err else f"exit code {proc.returncode}"
            return False, f"Failed to install '{canonical}': {detail}", f"Try running manually: {cmd_str}"
        if canonical == "flatpak":
            fh_ok, fh_msg, fh_sug = ensure_flathub_remote(
                prefer_user_scope=effective_cfg.prefer_user_scope,
                dry_run=False,
                no_sudo=no_sudo,
            )
            base_msg = (
                f"Installed 'flatpak' via `{cmd_str}` and configured Flathub remote."
                if fh_ok
                else f"Installed 'flatpak' via `{cmd_str}` (Flathub remote skipped: {fh_msg})."
            )
            return True, _finalize_manager_shell_env(canonical, base_msg, effective_paths, effective_cfg, dry_run=False), (None if fh_ok else fh_sug)
        base_msg = f"Installed '{canonical}' successfully via `{cmd_str}`."
        return True, _finalize_manager_shell_env(canonical, base_msg, effective_paths, effective_cfg, dry_run=False), None

    return (
        False,
        f"Automatic installation for '{canonical}' is not available on this system ({plan.summary}).",
        plan.hint or spec.install_hint or "Install it manually using the vendor's official docs.",
    )


# --- Self-install helpers (orbo CLI + PATH + offered installers) ---


def _detect_orbo_source_dir() -> Path | None:
    """Return the local orbo repository root when running from a source checkout."""
    candidate = Path(__file__).resolve().parents[2]
    pyproject = candidate / "pyproject.toml"
    if not pyproject.is_file() or not (candidate / "src" / "orbo" / "__init__.py").is_file():
        return None
    try:
        text = pyproject.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    return candidate if 'name = "orbo"' in text else None


def _write_orbo_launcher(bin_dir: Path, source_dir: Path | None) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    launcher = bin_dir / "orbo"
    py = shlex.quote(sys.executable)
    if source_dir is not None:
        src_path = shlex.quote(str(source_dir / "src"))
        body = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f'PYTHONPATH={src_path}"${{PYTHONPATH:+:$PYTHONPATH}}" exec {py} -m orbo "$@"\n'
        )
    else:
        body = f"#!/usr/bin/env bash\nset -euo pipefail\nexec {py} -m orbo \"$@\"\n"
    launcher.write_text(body, encoding="utf-8")
    os.chmod(launcher, 0o755)
    return launcher


def ensure_orbo_self_installed(
    paths: AppPaths,
    *,
    dry_run: bool = False,
    home: Path | None = None,
    path_env: str | None = None,
) -> list[SelfInstallAction]:
    """Ensure the `orbo` executable is installed and `paths.bin_dir` is on PATH."""
    actions: list[SelfInstallAction] = []

    bin_target = paths.bin_dir / "orbo"
    existing_on_path = shutil.which("orbo", path=path_env)
    if bin_target.is_file() and os.access(bin_target, os.X_OK):
        actions.append(
            SelfInstallAction(
                name="orbo",
                action="self_bin",
                status="already_ready",
                message=f"orbo command already installed at {bin_target}.",
                method="self",
            )
        )
    elif existing_on_path:
        actions.append(
            SelfInstallAction(
                name="orbo",
                action="self_bin",
                status="already_ready",
                message=f"orbo command already available on PATH at {existing_on_path}.",
                method="self",
            )
        )
    else:
        source_dir = _detect_orbo_source_dir()
        default_local_bin = (home or Path.home()) / ".local" / "bin"
        using_default_bin = paths.bin_dir.expanduser().resolve() == default_local_bin.expanduser().resolve()
        uv_bin = shutil.which("uv") if using_default_bin else None
        pipx_bin = shutil.which("pipx") if using_default_bin else None

        if source_dir is not None and uv_bin:
            cmd = [uv_bin, "tool", "install", "--editable", str(source_dir), "--force"]
            if dry_run:
                actions.append(
                    SelfInstallAction(
                        name="orbo",
                        action="self_bin",
                        status="dry_run",
                        message=f"[dry-run] Would install orbo via `{' '.join(cmd)}`.",
                        method="uv",
                    )
                )
            else:
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                if proc.returncode == 0:
                    actions.append(
                        SelfInstallAction(
                            name="orbo",
                            action="self_bin",
                            status="ok",
                            message=f"Installed orbo via `{' '.join(cmd)}`.",
                            method="uv",
                        )
                    )
                else:
                    launcher = _write_orbo_launcher(paths.bin_dir, source_dir)
                    actions.append(
                        SelfInstallAction(
                            name="orbo",
                            action="self_bin",
                            status="ok",
                            message=f"Installed orbo launcher wrapper to {launcher} (uv tool install fallback).",
                            method="wrapper",
                        )
                    )
        elif source_dir is not None and pipx_bin:
            cmd = [pipx_bin, "install", "--editable", str(source_dir), "--force"]
            if dry_run:
                actions.append(
                    SelfInstallAction(
                        name="orbo",
                        action="self_bin",
                        status="dry_run",
                        message=f"[dry-run] Would install orbo via `{' '.join(cmd)}`.",
                        method="pipx",
                    )
                )
            else:
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                if proc.returncode == 0:
                    actions.append(
                        SelfInstallAction(
                            name="orbo",
                            action="self_bin",
                            status="ok",
                            message=f"Installed orbo via `{' '.join(cmd)}`.",
                            method="pipx",
                        )
                    )
                else:
                    launcher = _write_orbo_launcher(paths.bin_dir, source_dir)
                    actions.append(
                        SelfInstallAction(
                            name="orbo",
                            action="self_bin",
                            status="ok",
                            message=f"Installed orbo launcher wrapper to {launcher} (pipx install fallback).",
                            method="wrapper",
                        )
                    )
        else:
            if dry_run:
                actions.append(
                    SelfInstallAction(
                        name="orbo",
                        action="self_bin",
                        status="dry_run",
                        message=f"[dry-run] Would write executable orbo launcher to {bin_target}.",
                        method="wrapper",
                    )
                )
            else:
                launcher = _write_orbo_launcher(paths.bin_dir, source_dir)
                actions.append(
                    SelfInstallAction(
                        name="orbo",
                        action="self_bin",
                        status="ok",
                        message=f"Installed executable orbo launcher to {launcher}.",
                        method="wrapper",
                    )
                )

    # Ensure bin_dir is on PATH (and prepend to current process PATH so newly
    # installed user-scope tools like uv/pixi/kubectl are immediately discoverable).
    path_res = ensure_bin_dir_in_path(
        paths.bin_dir,
        dry_run=dry_run,
        auto_modify=True,
        home=home,
        path_env=path_env,
    )
    if path_res.already_in_path:
        actions.append(
            SelfInstallAction(
                name="PATH",
                action="path",
                status="already_ready",
                message=f"{paths.bin_dir} is already on PATH.",
                method="path",
            )
        )
    elif dry_run:
        actions.append(
            SelfInstallAction(
                name="PATH",
                action="path",
                status="dry_run",
                message=" ".join(path_res.instructions) or f"[dry-run] Would add {paths.bin_dir} to PATH.",
                method="path",
            )
        )
    else:
        if path_env is None:
            prepend_process_path(paths.bin_dir)
        actions.append(
            SelfInstallAction(
                name="PATH",
                action="path",
                status="ok",
                message=" ".join(path_res.instructions) or f"Added {paths.bin_dir} to PATH.",
                method="path",
            )
        )
    return actions


def get_self_install_overview(
    config: Config,
    *,
    paths: AppPaths | None = None,
    include_containers: bool = False,
    exclude_containers: bool = False,
    no_sudo: bool = False,
) -> SelfInstallOverview:
    """Inspect all offered installers and build the ordered self-install plan."""
    effective_paths = paths or get_paths()
    statuses = list_managers(config, probe_versions=False, paths=effective_paths)

    candidates: list[SelfInstallCandidate] = []
    already_ready: list[ManagerStatus] = []
    foreign_distro: list[ManagerStatus] = []
    manual_only: list[ManagerStatus] = []

    order_index = {name: idx for idx, name in enumerate(SELF_INSTALL_ORDER)}
    ordered_statuses = sorted(
        statuses,
        key=lambda st: (order_index.get(st.name, 999), st.category, st.name),
    )

    for st in ordered_statuses:
        if st.installed and st.enabled:
            already_ready.append(st)
            continue

        is_container = st.category == "container" or st.name in CONTAINER_MANAGERS
        if is_container and exclude_containers:
            continue

        explicitly_disabled = config.enabled_managers.get(st.name) is False

        if st.installed and not st.enabled:
            plan = plan_manager_install(st.name, paths=effective_paths, config=config, no_sudo=no_sudo)
            default_sel = (
                (not explicitly_disabled)
                and ((include_containers or config.offer_containers) if is_container else True)
            )
            candidates.append(
                SelfInstallCandidate(
                    status=st,
                    plan=plan,
                    action="enable",
                    default_selected=default_sel,
                )
            )
            continue

        # Not installed
        plan = plan_manager_install(st.name, paths=effective_paths, config=config, no_sudo=no_sudo)
        if plan.method == "foreign_distro" or st.distro_native:
            foreign_distro.append(st)
            continue
        if plan.method not in {"native", "binary", "script"}:
            if not is_container or include_containers or config.offer_containers:
                manual_only.append(st)
            continue

        default_sel = (
            (not explicitly_disabled)
            and ((include_containers or config.offer_containers) if is_container else True)
        )
        candidates.append(
            SelfInstallCandidate(
                status=st,
                plan=plan,
                action="install",
                default_selected=default_sel,
            )
        )

    # Keep consistent display ordering for informational buckets.
    already_ready.sort(key=lambda s: s.name)
    foreign_distro.sort(key=lambda s: s.name)
    manual_only.sort(key=lambda s: s.name)
    return SelfInstallOverview(
        candidates=candidates,
        already_ready=already_ready,
        foreign_distro=foreign_distro,
        manual_only=manual_only,
    )


def execute_self_install(
    selected_names: list[str],
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool = False,
    no_sudo: bool = False,
    allow_scripts: bool = False,
    skip_self: bool = False,
    persist: bool = True,
    confirm_prompter: ConfirmPrompter | None = None,
    interactive_io: bool = False,
    installer_fn: Callable[..., tuple[bool, str, str | None]] = install_manager,
    action_map: dict[str, str] | None = None,
    on_action: Callable[[SelfInstallAction], None] | None = None,
) -> tuple[list[SelfInstallAction], bool]:
    """Execute self-installation of `orbo` (launcher + PATH) and selected offered installers.

    Returns `(actions, config_changed)`.
    """
    actions: list[SelfInstallAction] = []
    config_changed = False

    def _emit(act: SelfInstallAction) -> None:
        actions.append(act)
        if on_action is not None:
            on_action(act)

    if not skip_self:
        for act in ensure_orbo_self_installed(paths, dry_run=dry_run):
            _emit(act)
    elif not dry_run:
        prepend_process_path(paths.bin_dir)

    order_index = {name: idx for idx, name in enumerate(SELF_INSTALL_ORDER)}
    ordered_names = sorted(
        dict.fromkeys(resolve_manager_alias(n) for n in selected_names),
        key=lambda n: (order_index.get(n, 999), n),
    )

    session = get_active_session()
    total_steps = len(ordered_names)
    for idx, name in enumerate(ordered_names, start=1):
        if session is not None:
            session.start_item(idx, total_steps, name)
        if name not in MANAGER_SPECS:
            _emit(
                SelfInstallAction(
                    name=name,
                    action="install",
                    status="failed",
                    message=f"Unknown installer '{name}'.",
                    suggestion="Run `orbo managers list` to inspect supported installers.",
                )
            )
            if session is not None:
                session.finish_item(name, ok=False, summary="unknown installer")
            continue

        spec = MANAGER_SPECS[name]
        if installer_fn is install_manager:
            already_installed = _find_binary(spec, bin_dir=paths.bin_dir) is not None
        else:
            already_installed = (action_map or {}).get(name) == "enable"
        if already_installed:
            if not dry_run:
                if config.enabled_managers.get(name) is not True:
                    config.enabled_managers[name] = True
                    config_changed = True
                if name in CONTAINER_MANAGERS and not config.offer_containers:
                    config.offer_containers = True
                    config_changed = True
            msg = (
                f"[dry-run] Would enable already-installed '{name}' in config."
                if dry_run
                else f"Enabled already-installed '{name}'."
            )
            if installer_fn is install_manager:
                msg = _finalize_manager_shell_env(name, msg, paths, config, dry_run=dry_run)
            _emit(
                SelfInstallAction(
                    name=name,
                    action="enable",
                    status="dry_run" if dry_run else "ok",
                    message=msg,
                    method="enable",
                )
            )
            if name == "flatpak" and not has_flathub_remote():
                fh_ok, fh_msg, fh_sug = ensure_flathub_remote(
                    prefer_user_scope=config.prefer_user_scope,
                    dry_run=dry_run,
                    no_sudo=no_sudo,
                )
                _emit(
                    SelfInstallAction(
                        name="flathub",
                        action="flathub",
                        status=("dry_run" if dry_run else "ok") if fh_ok else "failed",
                        message=fh_msg,
                        method="flatpak",
                        suggestion=fh_sug,
                    )
                )
            if session is not None:
                session.finish_item(name, ok=True, summary="enabled")
            continue

        plan = plan_manager_install(name, paths=paths, config=config, no_sudo=no_sudo)
        if installer_fn is install_manager:
            ok, msg, suggestion = install_manager(
                name,
                paths=paths,
                config=config,
                dry_run=dry_run,
                no_sudo=no_sudo,
                allow_scripts=allow_scripts,
                confirm_prompter=confirm_prompter,
                interactive_io=interactive_io,
            )
        else:
            ok, msg, suggestion = installer_fn(name, dry_run=dry_run)

        if ok:
            if not dry_run:
                if config.enabled_managers.get(name) is not True:
                    config.enabled_managers[name] = True
                    config_changed = True
                if name in CONTAINER_MANAGERS and not config.offer_containers:
                    config.offer_containers = True
                    config_changed = True
            _emit(
                SelfInstallAction(
                    name=name,
                    action="install",
                    status="dry_run" if dry_run else "ok",
                    message=msg,
                    method=plan.method,
                    suggestion=suggestion,
                )
            )
            if session is not None:
                session.finish_item(name, ok=True, summary="installed")
        else:
            _emit(
                SelfInstallAction(
                    name=name,
                    action="install",
                    status="failed",
                    message=msg,
                    method=plan.method,
                    suggestion=suggestion,
                )
            )
            if session is not None:
                session.finish_item(name, ok=False, summary=msg[:60])

    # Also ensure Flathub remote if flatpak is already installed & enabled on host
    # even when not in selected_names.
    if (
        "flatpak" not in ordered_names
        and get_manager_status("flatpak", config, paths=paths).enabled
        and not has_flathub_remote()
    ):
        fh_ok, fh_msg, fh_sug = ensure_flathub_remote(
            prefer_user_scope=config.prefer_user_scope,
            dry_run=dry_run,
            no_sudo=no_sudo,
        )
        _emit(
            SelfInstallAction(
                name="flathub",
                action="flathub",
                status=("dry_run" if dry_run else "ok") if fh_ok else "failed",
                message=fh_msg,
                method="flatpak",
                suggestion=fh_sug,
            )
        )

    if config_changed and not dry_run and persist:
        from .config import save_config

        save_config(paths, config)

    return actions, config_changed


def system_summary_for_ai(config: Config) -> dict[str, object]:
    """Compact system snapshot passed as grounding context to Gemini `orbo ask`."""
    os_name = "Linux"
    try:
        os_release = {}
        with open("/etc/os-release", encoding="utf-8") as fh:
            for line in fh:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    os_release[k] = v.strip('"')
        os_name = os_release.get("PRETTY_NAME") or os_release.get("NAME") or os_name
    except OSError:
        pass
    from .security import normalize_host_arch

    enabled = sorted(enabled_manager_names(config))
    return {
        "os": os_name,
        "arch": normalize_host_arch(),
        "debian_like": _is_ubuntu_or_debian(),
        "enabled_managers": enabled,
    }
