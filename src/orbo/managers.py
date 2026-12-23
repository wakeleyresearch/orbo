"""Package manager & installer registry, detection, toggle, and installation."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable

from .config import Config
from .models import ManagerStatus


@dataclass(frozen=True, slots=True)
class ManagerSpec:
    name: str
    category: str  # system | ecosystem | file
    description: str
    binaries: tuple[str, ...]
    baseline_when_present: bool
    install_cmd_builder: Callable[[], list[str] | None] | None = None
    install_hint: str = ""
    version_args: tuple[str, ...] = ("--version",)
    notes: str = ""


def _apt_install_cmd(*pkgs: str) -> Callable[[], list[str] | None]:
    def _build() -> list[str] | None:
        apt = shutil.which("apt-get")
        if not apt:
            return None
        prefix = [] if os.geteuid() == 0 else (["sudo"] if shutil.which("sudo") else None)
        if prefix is None:
            return None
        return [*prefix, apt, "install", "-y", *pkgs]

    return _build


def _uv_or_apt_pipx() -> list[str] | None:
    if shutil.which("apt-get"):
        prefix = [] if os.geteuid() == 0 else (["sudo"] if shutil.which("sudo") else None)
        if prefix is not None:
            return [*prefix, "apt-get", "install", "-y", "pipx"]
    if shutil.which("uv"):
        return ["uv", "tool", "install", "pipx"]
    return None


def _brew_install_cmd() -> list[str] | None:
    # Intentionally returns None for blind curl|bash; surfaced cleanly as an explicit instruction.
    return None


def _cargo_install_cmd() -> list[str] | None:
    if shutil.which("apt-get"):
        prefix = [] if os.geteuid() == 0 else (["sudo"] if shutil.which("sudo") else None)
        if prefix is not None:
            return [*prefix, "apt-get", "install", "-y", "cargo"]
    return None


def _npm_install_cmd() -> list[str] | None:
    if shutil.which("apt-get"):
        prefix = [] if os.geteuid() == 0 else (["sudo"] if shutil.which("sudo") else None)
        if prefix is not None:
            return [*prefix, "apt-get", "install", "-y", "npm"]
    return None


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
    ),
    "dnf": ManagerSpec(
        name="dnf",
        category="system",
        description="Fedora/RHEL RPM package manager",
        binaries=("dnf",),
        baseline_when_present=True,
        install_hint="Native on Fedora/RHEL/CentOS systems.",
        version_args=("--version",),
    ),
    "pacman": ManagerSpec(
        name="pacman",
        category="system",
        description="Arch Linux package manager",
        binaries=("pacman",),
        baseline_when_present=True,
        install_hint="Native on Arch Linux systems.",
        version_args=("--version",),
    ),
    "zypper": ManagerSpec(
        name="zypper",
        category="system",
        description="openSUSE package manager",
        binaries=("zypper",),
        baseline_when_present=True,
        install_hint="Native on openSUSE systems.",
        version_args=("--version",),
    ),
    "nix": ManagerSpec(
        name="nix",
        category="system",
        description="Declarative Nix package manager",
        binaries=("nix",),
        baseline_when_present=False,
        install_hint="Install via official Nix installer: https://nixos.org/download/",
        version_args=("--version",),
    ),
    # Ecosystem package managers
    "uv": ManagerSpec(
        name="uv",
        category="ecosystem",
        description="Fast Python tool & package manager (astral-sh/uv)",
        binaries=("uv",),
        baseline_when_present=True,
        install_hint="Install via https://docs.astral.sh/uv/getting-started/installation/",
        version_args=("--version",),
    ),
    "pipx": ManagerSpec(
        name="pipx",
        category="ecosystem",
        description="Isolated Python CLI installer",
        binaries=("pipx",),
        baseline_when_present=False,
        install_cmd_builder=_uv_or_apt_pipx,
        install_hint="sudo apt-get install -y pipx  (or: uv tool install pipx)",
        version_args=("--version",),
    ),
    "npm": ManagerSpec(
        name="npm",
        category="ecosystem",
        description="Node.js package manager (user-scoped prefix)",
        binaries=("npm",),
        baseline_when_present=True,
        install_cmd_builder=_npm_install_cmd,
        install_hint="sudo apt-get install -y npm",
        version_args=("--version",),
    ),
    "pixi": ManagerSpec(
        name="pixi",
        category="ecosystem",
        description="Cross-platform Conda/PyPI global tool manager",
        binaries=("pixi",),
        baseline_when_present=True,
        install_hint="Install via https://pixi.sh/",
        version_args=("--version",),
    ),
    "cargo": ManagerSpec(
        name="cargo",
        category="ecosystem",
        description="Rust crate/binary installer",
        binaries=("cargo",),
        baseline_when_present=False,
        install_cmd_builder=_cargo_install_cmd,
        install_hint="sudo apt-get install -y cargo  (or install rustup: https://rustup.rs/)",
        version_args=("--version",),
    ),
    "brew": ManagerSpec(
        name="brew",
        category="ecosystem",
        description="Homebrew package manager for Linux/macOS",
        binaries=("brew",),
        baseline_when_present=False,
        install_cmd_builder=_brew_install_cmd,
        install_hint="Install Homebrew manually from https://brew.sh/ (requires reviewing official installer script).",
        version_args=("--version",),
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
        install_cmd_builder=_npm_install_cmd,
        install_hint="Requires npm (sudo apt-get install -y npm).",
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
    ),
    "kubernetes": ManagerSpec(
        name="kubernetes",
        category="container",
        description="Kubernetes CLI (kubectl) for manifests, Kustomize, and Helm charts",
        binaries=("kubectl",),
        baseline_when_present=False,
        install_cmd_builder=_apt_install_cmd("kubectl"),
        install_hint="sudo apt-get install -y kubectl  (install helm/kind/minikube separately if needed)",
        version_args=("version", "--client"),
        notes="Opt-in container support. Shows cluster context and confirms before applying manifests.",
    ),
}


def _find_binary(spec: ManagerSpec) -> str | None:
    if not spec.binaries:
        return "builtin"
    for binary in spec.binaries:
        found = shutil.which(binary)
        if found:
            return found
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


def get_manager_status(name: str, config: Config, *, probe_version: bool = False) -> ManagerStatus:
    """Return current runtime status for a single manager/installer."""
    spec = MANAGER_SPECS[name]
    bin_path = _find_binary(spec)
    installed = bin_path is not None

    if name in config.enabled_managers:
        enabled = bool(config.enabled_managers[name]) and installed
        if config.enabled_managers[name] and not installed:
            enabled = False
    else:
        enabled = installed and spec.baseline_when_present

    install_supported = bool(spec.install_cmd_builder and spec.install_cmd_builder() is not None)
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
    )


def list_managers(config: Config, *, probe_versions: bool = False) -> list[ManagerStatus]:
    """List all supported managers/installers with detected and configured status."""
    statuses = [
        get_manager_status(name, config, probe_version=probe_versions)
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


def install_manager(name: str, *, dry_run: bool = False) -> tuple[bool, str, str | None]:
    """Attempt to install a package manager using a safe local system command."""
    canonical = resolve_manager_alias(name)
    if canonical not in MANAGER_SPECS:
        return False, f"Unknown package manager: {name!r}", "Run `orbo managers list` to see supported managers."
    spec = MANAGER_SPECS[canonical]
    if _find_binary(spec) is not None:
        return True, f"{canonical} is already installed.", None
    cmd = spec.install_cmd_builder() if spec.install_cmd_builder else None
    if not cmd:
        return (
            False,
            f"Automatic installation for '{canonical}' is not performed automatically on this system.",
            spec.install_hint or "Install it manually using the vendor's official docs.",
        )
    cmd_str = " ".join(cmd)
    if dry_run:
        return True, f"[dry-run] Would run: {cmd_str}", None
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        detail = err[-1] if err else f"exit code {proc.returncode}"
        return False, f"Failed to install '{canonical}': {detail}", f"Try running manually: {cmd_str}"
    return True, f"Installed '{canonical}' successfully via `{cmd_str}`.", None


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
