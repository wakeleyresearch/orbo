"""Optional Gemini Lite hooks, system-wide package inventory, and safe repair engine."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .ai import HttpPostJson, call_gemini_json, resolve_auth
from .config import (
    AppPaths,
    CUSTOM_HOOK_EVENTS,
    CUSTOM_HOOK_KINDS,
    CUSTOM_HOOK_ON_FAILURE,
    Config,
    CustomHook,
    HOOK_SPECS,
)
from .managers import (
    MANAGER_SPECS,
    ensure_flathub_remote,
    has_flathub_remote,
    install_manager,
    list_managers,
    resolve_manager_alias,
    system_summary_for_ai,
)
from .models import DetectedFile, RouteCandidate, TrackedInstall
from .pathmgr import (
    ensure_manager_shell_env,
    ensure_path_entries,
    is_in_path,
    shell_env_for_manager,
)
from .registry import Registry
from .security import SCRIPT_RISK_PATTERNS, SecurityError, has_libfuse2, inspect_script_preview, safe_name, validate_url

CmdRunner = Callable[[list[str], int], subprocess.CompletedProcess[str]]

ALLOWED_REPAIR_ACTIONS = frozenset({
    "update_source_url",
    "reinstall_via_route",
    "repair_symlinks",
    "repair_manager",
    "repair_path_hook",
    "remove_broken",
    "manual_advice",
})
SAFE_AUTO_REPAIR_ACTIONS = frozenset({
    "update_source_url",
    "repair_symlinks",
    "repair_path_hook",
    "repair_manager",
})


@dataclass(slots=True)
class GetAutoSelectResult:
    """Result from the `get_auto_select` Gemini Lite hook on `orbo get <pkg>`."""

    ok: bool
    model: str
    selected_index: int | None = None  # 0-based index into matches
    confidence: str = "low"  # high | medium | low
    official: bool = False
    reason: str = ""
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TrustCheckResult:
    """Result from the `warn_untrusted` Gemini Lite install-guard hook."""

    ok: bool
    model: str
    trust_level: str = "caution"  # trusted | caution | untrusted
    score: int = 3  # 1 (worst) .. 5 (best)
    summary: str = ""
    reasons: list[str] = field(default_factory=list)
    safer_alternative: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SystemPackage:
    """One installed package gathered from orbo or any system/ecosystem source."""

    name: str
    source: str  # orbo | apt | snap | flatpak | uv | pipx | npm | cargo | brew | pixi | nix | rpm | pacman | appimage | local_bin
    version: str | None = None
    manager: str = ""
    install_kind: str = ""
    source_url: str | None = None
    install_path: str | None = None
    orbo_id: str | None = None
    verify_status: str | None = None
    broken_updater: bool = False
    broken_reason: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RepairProposal:
    """A validated, allowlisted repair action proposed by local diagnostics or Gemini Lite."""

    id: str
    target: str
    action: str
    value: str = ""
    orbo_id: str | None = None
    prefer_manager: str | None = None
    reason: str = ""
    source: str = "gemini-lite"  # gemini-lite | local-diagnostic
    safe_auto: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PackageAuditEntry:
    """Method & trustworthiness rating (1-5, 1 worst) for one installed package."""

    name: str
    source: str
    orbo_id: str | None = None
    method_rating: int = 3  # 1..5
    method_suggestion: str = ""
    trust_score: int = 3  # 1..5 (1 = worst, 5 = best)
    flags: list[str] = field(default_factory=list)
    better_alternative: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PackageAuditReport:
    """Complete Gemini Lite + local audit report for `orbo update` or `orbo list`."""

    ok: bool
    model: str
    summary: str = ""
    entries: list[PackageAuditEntry] = field(default_factory=list)
    repairs: list[RepairProposal] = field(default_factory=list)
    system_suggestions: list[str] = field(default_factory=list)
    audited_count: int = 0
    total_count: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "model": self.model,
            "summary": self.summary,
            "audited_count": self.audited_count,
            "total_count": self.total_count,
            "system_suggestions": list(self.system_suggestions),
            "entries": [e.to_dict() for e in self.entries],
            "repairs": [r.to_dict() for r in self.repairs],
            "error": self.error,
        }


@dataclass(slots=True)
class RepairOutcome:
    """Outcome of executing one RepairProposal."""

    proposal: RepairProposal
    status: str  # ok | dry_run | skipped | failed
    message: str
    suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal": self.proposal.to_dict(),
            "status": self.status,
            "message": self.message,
            "suggestion": self.suggestion,
        }


def _default_cmd_runner(cmd: list[str], timeout: int = 6) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)


def _clamp_score(raw: Any, default: int = 3) -> int:
    try:
        val = int(round(float(raw)))
    except (TypeError, ValueError):
        return default
    return max(1, min(5, val))


# --- Local diagnostics & system-wide package gathering ---


def _diagnose_tracked_record(rec: TrackedInstall) -> tuple[bool, str | None]:
    """Fast local check for broken updaters, broken symlinks, or missing artifacts."""
    reasons: list[str] = []
    if rec.last_verify_status in {"FAIL", "MISSING"}:
        reasons.append(f"integrity status is {rec.last_verify_status}")
    if rec.install_path and not Path(rec.install_path).exists():
        reasons.append(f"install_path missing ({rec.install_path})")

    broken_links = [bp for bp in rec.bin_paths if Path(bp).is_symlink() and not Path(bp).exists()]
    if broken_links:
        reasons.append(f"{len(broken_links)} dangling symlink(s) in bin_dir")

    # Detect suspicious archive installs that linked dozens of test/script files
    if rec.install_kind == "archive" and len(rec.bin_paths) > 15:
        test_like = sum(1 for bp in rec.bin_paths if Path(bp).name.startswith("test-") or bp.endswith((".sh", ".cmd")))
        if test_like >= 5:
            reasons.append(f"archive linked {len(rec.bin_paths)} files ({test_like} test/script files — likely source tarball)")

    if rec.manager in {"apt", "flatpak", "snap", "uv", "pipx", "npm", "cargo", "brew", "pixi", "nix"}:
        spec = MANAGER_SPECS.get(rec.manager)
        if spec and spec.binaries and not any(shutil.which(b) for b in spec.binaries):
            reasons.append(f"backing manager '{rec.manager}' binary not found on PATH")
    if rec.manager == "flatpak" and shutil.which("flatpak") and not has_flathub_remote():
        reasons.append("flathub remote not configured")

    if rec.install_kind == "appimage" and not rec.metadata.get("extracted_dir") and not has_libfuse2():
        reasons.append("AppImage requires libfuse.so.2 (not installed); migrate to Linux tarball or re-extract")

    if rec.install_kind in {"archive", "appimage", "binary"} and not rec.source_url:
        reasons.append("no remote source_url recorded for automatic updates")

    if reasons:
        return True, "; ".join(reasons)
    return False, None


def record_to_system_package(rec: TrackedInstall) -> SystemPackage:
    broken, reason = _diagnose_tracked_record(rec)
    notes_parts: list[str] = []
    if rec.metadata.get("pinned_version"):
        notes_parts.append(f"pinned={rec.metadata['pinned_version']}")
    if rec.bin_paths:
        notes_parts.append(f"{len(rec.bin_paths)} bin(s)")
    return SystemPackage(
        name=rec.name,
        source="orbo",
        version=rec.version,
        manager=rec.manager,
        install_kind=rec.install_kind,
        source_url=rec.source_url,
        install_path=rec.install_path,
        orbo_id=rec.id,
        verify_status=rec.last_verify_status,
        broken_updater=broken,
        broken_reason=reason,
        notes=", ".join(notes_parts),
    )


def _probe_apt_manual(runner: CmdRunner) -> list[SystemPackage]:
    dpkg_q = shutil.which("dpkg-query")
    if not dpkg_q:
        return []
    manual_set: set[str] | None = None
    apt_mark = shutil.which("apt-mark")
    if apt_mark:
        try:
            mp = runner([apt_mark, "showmanual"], 5)
            if mp.returncode == 0:
                manual_set = {ln.strip() for ln in mp.stdout.splitlines() if ln.strip()}
        except (OSError, subprocess.SubprocessError):
            manual_set = None
    try:
        dp = runner([dpkg_q, "-W", "-f=${Package}\t${Version}\t${Status}\n"], 6)
    except (OSError, subprocess.SubprocessError):
        return []
    if dp.returncode != 0:
        return []
    pkgs: list[SystemPackage] = []
    for line in dp.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 3 or "install ok installed" not in parts[2]:
            continue
        name, ver = parts[0].strip(), parts[1].strip()
        if manual_set is not None and name not in manual_set:
            continue
        pkgs.append(SystemPackage(name=name, source="apt", version=ver, manager="apt", install_kind="apt", notes="manual"))
    return pkgs


def _probe_snap(runner: CmdRunner) -> list[SystemPackage]:
    snap = shutil.which("snap")
    if not snap:
        return []
    try:
        proc = runner([snap, "list"], 6)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    pkgs: list[SystemPackage] = []
    for idx, line in enumerate(proc.stdout.splitlines()):
        if idx == 0 or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name, ver = parts[0], parts[1]
        pub = parts[4] if len(parts) > 4 else ""
        pkgs.append(SystemPackage(name=name, source="snap", version=ver, manager="snap", install_kind="snap", notes=f"publisher={pub}" if pub else ""))
    return pkgs


def _probe_flatpak(runner: CmdRunner) -> list[SystemPackage]:
    fp = shutil.which("flatpak")
    if not fp:
        return []
    try:
        proc = runner([fp, "list", "--app", "--columns=application,name,version,origin,installation"], 6)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    pkgs: list[SystemPackage] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if not parts or not parts[0].strip():
            continue
        app_id = parts[0].strip()
        ver = parts[2].strip() if len(parts) > 2 and parts[2].strip() else None
        origin = parts[3].strip() if len(parts) > 3 else ""
        scope = parts[4].strip() if len(parts) > 4 else ""
        pkgs.append(
            SystemPackage(
                name=app_id,
                source="flatpak",
                version=ver,
                manager="flatpak",
                install_kind="flatpak",
                notes=", ".join(x for x in (origin, scope) if x),
            )
        )
    return pkgs


def _probe_uv(runner: CmdRunner) -> list[SystemPackage]:
    uv = shutil.which("uv")
    if not uv:
        return []
    try:
        proc = runner([uv, "tool", "list"], 5)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    pkgs: list[SystemPackage] = []
    for line in proc.stdout.splitlines():
        if not line.strip() or line.startswith((" ", "-", "\t")):
            continue
        parts = line.strip().split()
        if parts:
            name = parts[0]
            ver = parts[1].lstrip("v") if len(parts) > 1 and parts[1].startswith("v") else None
            pkgs.append(SystemPackage(name=name, source="uv", version=ver, manager="uv", install_kind="uv"))
    return pkgs


def _probe_pipx(runner: CmdRunner) -> list[SystemPackage]:
    pipx = shutil.which("pipx")
    if not pipx:
        return []
    try:
        proc = runner([pipx, "list", "--json"], 6)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    venvs = data.get("venvs") if isinstance(data, dict) else None
    if not isinstance(venvs, dict):
        return []
    pkgs: list[SystemPackage] = []
    for pkg_name, info in venvs.items():
        ver = None
        if isinstance(info, dict):
            meta = info.get("metadata", {}).get("main_package", {})
            if isinstance(meta, dict):
                ver = meta.get("package_version")
        pkgs.append(SystemPackage(name=str(pkg_name), source="pipx", version=str(ver) if ver else None, manager="pipx", install_kind="pipx"))
    return pkgs


def _probe_npm(runner: CmdRunner, paths: AppPaths, config: Config) -> list[SystemPackage]:
    npm = shutil.which("npm")
    if not npm:
        return []
    prefixes: list[str | None] = [None]
    custom = config.npm_prefix or str(paths.bin_dir.parent)
    if custom:
        prefixes.append(custom)
    seen: set[str] = set()
    pkgs: list[SystemPackage] = []
    for pref in prefixes:
        cmd = [npm, "list", "-g", "--depth=0", "--json"]
        if pref:
            cmd.extend(["--prefix", pref])
        try:
            proc = runner(cmd, 6)
        except (OSError, subprocess.SubprocessError):
            continue
        if not proc.stdout.strip().startswith("{"):
            continue
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            continue
        deps = data.get("dependencies") if isinstance(data, dict) else None
        if not isinstance(deps, dict):
            continue
        for pkg_name, info in deps.items():
            if pkg_name in seen:
                continue
            seen.add(pkg_name)
            ver = info.get("version") if isinstance(info, dict) else None
            pkgs.append(SystemPackage(name=str(pkg_name), source="npm", version=str(ver) if ver else None, manager="npm", install_kind="npm"))
    return pkgs


def _probe_cargo(runner: CmdRunner) -> list[SystemPackage]:
    cargo = shutil.which("cargo")
    if not cargo:
        return []
    try:
        proc = runner([cargo, "install", "--list"], 6)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    pkgs: list[SystemPackage] = []
    for line in proc.stdout.splitlines():
        if not line or line.startswith((" ", "\t")):
            continue
        m = re.match(r"^([A-Za-z0-9._-]+)\s+v([0-9A-Za-z._+-]+):", line.strip())
        if m:
            pkgs.append(SystemPackage(name=m.group(1), source="cargo", version=m.group(2), manager="cargo", install_kind="cargo"))
    return pkgs


def _probe_brew(runner: CmdRunner) -> list[SystemPackage]:
    brew = shutil.which("brew")
    if not brew:
        return []
    try:
        proc = runner([brew, "list", "--versions"], 6)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    pkgs: list[SystemPackage] = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if parts:
            pkgs.append(SystemPackage(name=parts[0], source="brew", version=parts[1] if len(parts) > 1 else None, manager="brew", install_kind="brew"))
    return pkgs


def _probe_pixi(runner: CmdRunner) -> list[SystemPackage]:
    pixi = shutil.which("pixi")
    if not pixi:
        return []
    try:
        proc = runner([pixi, "global", "list"], 6)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    pkgs: list[SystemPackage] = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^[-*]?\s*([A-Za-z0-9._-]+)(?:\s+([0-9][^\s]*))?", line.strip())
        if m and m.group(1).lower() not in {"global", "environments", "environment", "no"}:
            pkgs.append(SystemPackage(name=m.group(1), source="pixi", version=m.group(2), manager="pixi", install_kind="pixi"))
    return pkgs


def _probe_nix(runner: CmdRunner) -> list[SystemPackage]:
    nix = shutil.which("nix")
    if not nix:
        return []
    try:
        proc = runner([nix, "profile", "list", "--json"], 6)
        if proc.returncode == 0:
            data = json.loads(proc.stdout)
            elems = data.get("elements") if isinstance(data, dict) else None
            if isinstance(elems, dict):
                return [
                    SystemPackage(name=str(k), source="nix", manager="nix", install_kind="nix")
                    for k in elems
                ]
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        pass
    return []


def _probe_rpm_or_pacman(runner: CmdRunner) -> list[SystemPackage]:
    pacman = shutil.which("pacman")
    if pacman:
        try:
            proc = runner([pacman, "-Qe"], 6)
            if proc.returncode == 0:
                out: list[SystemPackage] = []
                for line in proc.stdout.splitlines():
                    parts = line.strip().split()
                    if parts:
                        out.append(SystemPackage(name=parts[0], source="pacman", version=parts[1] if len(parts) > 1 else None, manager="pacman", install_kind="pacman"))
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    if shutil.which("rpm") and not shutil.which("dpkg-query"):
        try:
            proc = runner(["rpm", "-qa", "--qf", "%{NAME}\t%{VERSION}\n"], 6)
            if proc.returncode == 0:
                out = []
                for line in proc.stdout.splitlines():
                    parts = line.split("\t")
                    if parts and parts[0].strip():
                        out.append(SystemPackage(name=parts[0].strip(), source="rpm", version=parts[1].strip() if len(parts) > 1 else None, manager="dnf", install_kind="rpm"))
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    return []


def _probe_user_bins_and_appimages(paths: AppPaths, tracked_records: Sequence[TrackedInstall]) -> list[SystemPackage]:
    tracked_paths: set[str] = set()
    for rec in tracked_records:
        if rec.install_path:
            tracked_paths.add(str(Path(rec.install_path).expanduser()))
        for bp in rec.bin_paths:
            tracked_paths.add(str(Path(bp).expanduser()))

    pkgs: list[SystemPackage] = []
    if paths.apps_dir.is_dir():
        for entry in sorted(paths.apps_dir.iterdir()):
            if entry.is_file() and entry.name.lower().endswith(".appimage") and str(entry) not in tracked_paths:
                pkgs.append(
                    SystemPackage(
                        name=entry.stem,
                        source="appimage",
                        manager="appimage",
                        install_kind="appimage",
                        install_path=str(entry),
                        notes="untracked AppImage",
                    )
                )
    if paths.bin_dir.is_dir():
        for entry in sorted(paths.bin_dir.iterdir()):
            if str(entry) in tracked_paths:
                continue
            if entry.is_symlink() and not entry.exists():
                pkgs.append(
                    SystemPackage(
                        name=entry.name,
                        source="local_bin",
                        manager="binary",
                        install_kind="binary",
                        install_path=str(entry),
                        broken_updater=True,
                        broken_reason=f"dangling symlink -> {os.readlink(entry)}",
                    )
                )
            elif entry.is_file() and os.access(entry, os.X_OK):
                pkgs.append(
                    SystemPackage(
                        name=entry.name,
                        source="local_bin",
                        manager="binary",
                        install_kind="binary",
                        install_path=str(entry),
                        notes="untracked local bin",
                    )
                )
    return pkgs


def gather_system_packages(
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    cmd_runner: CmdRunner | None = None,
) -> list[SystemPackage]:
    """Gather installed packages across orbo and every available system/ecosystem source in parallel."""
    runner = cmd_runner or _default_cmd_runner
    tracked = registry.list_installs()
    results: list[SystemPackage] = [record_to_system_package(r) for r in tracked]

    probes: list[Callable[[], list[SystemPackage]]] = [
        lambda: _probe_apt_manual(runner),
        lambda: _probe_snap(runner),
        lambda: _probe_flatpak(runner),
        lambda: _probe_uv(runner),
        lambda: _probe_pipx(runner),
        lambda: _probe_npm(runner, paths, config),
        lambda: _probe_cargo(runner),
        lambda: _probe_brew(runner),
        lambda: _probe_pixi(runner),
        lambda: _probe_nix(runner),
        lambda: _probe_rpm_or_pacman(runner),
        lambda: _probe_user_bins_and_appimages(paths, tracked),
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(fn) for fn in probes]
        for fut in futs:
            try:
                results.extend(fut.result(timeout=10))
            except Exception:
                continue

    return results


def diagnose_local_repairs(
    paths: AppPaths,
    config: Config,
    registry: Registry,
    packages: Sequence[SystemPackage] | None = None,
) -> list[RepairProposal]:
    """Deterministic local scan for broken updaters, dangling symlinks, and missing PATH/shell hooks."""
    proposals: list[RepairProposal] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add(prop: RepairProposal) -> None:
        key = (prop.target.lower(), prop.action, prop.value)
        if key not in seen_keys:
            seen_keys.add(key)
            proposals.append(prop)

    records = registry.list_installs()
    for idx, rec in enumerate(records, start=1):
        broken_links = [bp for bp in rec.bin_paths if Path(bp).is_symlink() and not Path(bp).exists()]
        if broken_links:
            _add(
                RepairProposal(
                    id=f"local-sym-{idx}",
                    target=rec.name,
                    orbo_id=rec.id,
                    action="repair_symlinks",
                    value=rec.id,
                    reason=f"Remove {len(broken_links)} dangling symlink(s) for '{rec.name}'.",
                    source="local-diagnostic",
                    safe_auto=True,
                )
            )
        if rec.source_url:
            low = rec.source_url.lower()
            if "nodejs.org/dist/v" in low and rec.metadata.get("upstream_kind") != "nodejs" and not rec.metadata.get("pinned_version"):
                _add(
                    RepairProposal(
                        id=f"local-node-{idx}",
                        target=rec.name,
                        orbo_id=rec.id,
                        action="update_source_url",
                        value="https://nodejs.org/dist/latest/",
                        reason="Switch pinned nodejs.org tarball URL to floating latest stable URL.",
                        source="local-diagnostic",
                        safe_auto=True,
                    )
                )
            m_gh = re.match(r"^https?://(?:www\.)?github\.com/([^/]+)/([^/]+)/releases/(?:tag|download)/", rec.source_url, re.IGNORECASE)
            if m_gh and not rec.metadata.get("repo") and not rec.metadata.get("pinned_version"):
                floating = f"https://github.com/{m_gh.group(1)}/{m_gh.group(2)}"
                _add(
                    RepairProposal(
                        id=f"local-gh-{idx}",
                        target=rec.name,
                        orbo_id=rec.id,
                        action="update_source_url",
                        value=floating,
                        reason=f"Switch versioned GitHub release URL to floating repo URL ({floating}).",
                        source="local-diagnostic",
                        safe_auto=True,
                    )
                )
        if rec.install_kind == "appimage" and not rec.metadata.get("extracted_dir") and not has_libfuse2() and rec.source_url:
            _add(
                RepairProposal(
                    id=f"local-appimage-fuse2-{idx}",
                    target=rec.name,
                    orbo_id=rec.id,
                    action="reinstall_via_route",
                    value=rec.source_url,
                    reason="AppImage cannot mount without libfuse.so.2; reinstall latest Linux tarball or extract without FUSE2.",
                    source="local-diagnostic",
                    safe_auto=False,
                )
            )
        if rec.manager == "flatpak" and shutil.which("flatpak") and not has_flathub_remote():
            _add(
                RepairProposal(
                    id=f"local-flathub-{idx}",
                    target="flatpak",
                    action="repair_manager",
                    value="flathub",
                    reason="Flathub remote is missing for Flatpak updates.",
                    source="local-diagnostic",
                    safe_auto=True,
                )
            )

    # Check untracked dangling symlinks in bin_dir pointing into orbo dirs
    if paths.bin_dir.is_dir():
        dangling_orbo = []
        for entry in paths.bin_dir.iterdir():
            if entry.is_symlink() and not entry.exists():
                try:
                    tgt = os.readlink(entry)
                except OSError:
                    continue
                if str(paths.data_dir) in tgt or str(paths.apps_dir) in tgt:
                    dangling_orbo.append(entry.name)
        if dangling_orbo:
            _add(
                RepairProposal(
                    id="local-bin-dangling",
                    target="bin_dir",
                    action="repair_symlinks",
                    value="bin_dir",
                    reason=f"Clean {len(dangling_orbo)} dangling orbo symlink(s) in {paths.bin_dir}: {', '.join(dangling_orbo[:5])}.",
                    source="local-diagnostic",
                    safe_auto=True,
                )
            )

    # Check missing PATH / shell hooks for enabled managers
    for st in list_managers(config, probe_versions=False, paths=paths):
        if not st.enabled:
            continue
        m_dirs, _m_hooks = shell_env_for_manager(st.name, paths, config)
        missing = [str(d) for d in m_dirs if not is_in_path(d)]
        if missing:
            _add(
                RepairProposal(
                    id=f"local-path-{st.name}",
                    target=st.name,
                    action="repair_path_hook",
                    value=st.name,
                    reason=f"Add missing PATH/shell config for enabled manager '{st.name}' ({', '.join(missing)}).",
                    source="local-diagnostic",
                    safe_auto=True,
                )
            )

    _ = packages
    return proposals


# --- Gemini Lite hook runners ---


def run_hook_get_auto_select(
    query: str,
    matches: Sequence[Any],
    paths: AppPaths,
    config: Config,
    *,
    post_json: HttpPostJson | None = None,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> GetAutoSelectResult:
    """Use lite Gemini to confirm & automatically select the latest/most secure/official `orbo get` match."""
    if not matches:
        return GetAutoSelectResult(ok=False, model=config.hooks_model, error="No candidates to evaluate.")

    sys_info = system_summary_for_ai(config)
    compact_matches = []
    for idx, m in enumerate(matches, start=1):
        meta = m.route.metadata if isinstance(m.route.metadata, dict) else {}
        compact_matches.append({
            "index": idx,
            "manager": m.route.manager,
            "label": m.route.label,
            "package_name": m.route.package_name or m.display_name,
            "version": m.route.version,
            "verified": bool(m.verified),
            "requires_sudo": bool(m.route.requires_sudo),
            "popularity": int(m.popularity or 0),
            "source_url": m.source_url,
            "description": (m.description or "")[:180],
            "non_app_warning": meta.get("non_app_warning"),
        })

    system_instruction = (
        "You are orbo's lightweight security & release-source selector for `orbo get`. "
        f"Host system: {sys_info['os']} ({sys_info['arch']}). "
        "Given a user query and ranked candidate packages, select the SINGLE best candidate that is the "
        "LATEST, MOST SECURE, and OFFICIAL source for the requested application/tool. "
        "Reject typosquats, unofficial mirrors, type-definition/theme stubs, or outdated distro forks when an official newer source exists. "
        "If none of the candidates looks official or trustworthy, set selected_index to null. "
        "Respond ONLY with valid JSON: "
        '{"selected_index": <1-based integer or null>, "confidence": "high|medium|low", '
        '"official": true|false, "reason": "concise rationale", "warnings": ["optional warnings"]}.'
    )
    user_prompt = json.dumps({"query": query, "candidates": compact_matches}, indent=2)

    resp = call_gemini_json(
        system_instruction,
        user_prompt,
        paths,
        config,
        model_override=config.hooks_model,
        temperature=0.0,
        post_json=post_json,
        post_form=post_form,
    )
    if not resp.ok or not isinstance(resp.data, dict):
        return GetAutoSelectResult(ok=False, model=resp.model, error=resp.reason or "Gemini hook failed.")

    data = resp.data
    raw_idx = data.get("selected_index")
    zero_idx: int | None = None
    if isinstance(raw_idx, int) and 1 <= raw_idx <= len(matches):
        zero_idx = raw_idx - 1
    conf = str(data.get("confidence") or "low").lower()
    if conf not in {"high", "medium", "low"}:
        conf = "low"
    warnings = [str(w) for w in (data.get("warnings") or []) if str(w).strip()]
    return GetAutoSelectResult(
        ok=True,
        model=resp.model,
        selected_index=zero_idx,
        confidence=conf,
        official=bool(data.get("official", False)),
        reason=str(data.get("reason") or "").strip(),
        warnings=warnings,
    )


def build_install_target_summary(
    target: str,
    *,
    detected: DetectedFile | None = None,
    route: RouteCandidate | None = None,
    source_url: str | None = None,
    description: str = "",
    verified: bool | None = None,
) -> dict[str, Any]:
    """Assemble safe, compact metadata about an upcoming install for `warn_untrusted`."""
    info: dict[str, Any] = {"target": target}
    if source_url:
        info["source_url"] = source_url
    if description:
        info["description"] = description[:240]
    if verified is not None:
        info["verified"] = verified
    if route is not None:
        info["manager"] = route.manager
        info["kind"] = route.kind
        info["label"] = route.label
        info["package_name"] = route.package_name
        info["version"] = route.version
        info["requires_sudo"] = route.requires_sudo
        info["requires_script_consent"] = route.requires_script_consent
        info["has_checksum"] = bool(route.checksum_sha256 or route.checksum_url)
        if isinstance(route.metadata, dict) and route.metadata.get("non_app_warning"):
            info["non_app_warning"] = route.metadata["non_app_warning"]
    if detected is not None:
        info["local_kind"] = detected.kind
        info["inferred_name"] = detected.inferred_name
        info["version"] = detected.version
        info["arch"] = detected.arch
        if detected.kind == "script":
            preview, risks = inspect_script_preview(Path(detected.path), max_lines=10)
            info["script_risks"] = risks
            info["script_preview"] = preview[:6]
    return info


def run_hook_warn_untrusted(
    target_summary: dict[str, Any],
    paths: AppPaths,
    config: Config,
    *,
    post_json: HttpPostJson | None = None,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> TrustCheckResult:
    """Use lite Gemini to warn on questionable or untrusted installs."""
    sys_info = system_summary_for_ai(config)
    system_instruction = (
        "You are orbo's lightweight software supply-chain & trust reviewer. "
        f"Host system: {sys_info['os']} ({sys_info['arch']}). "
        "Assess whether the proposed installation target looks official & trustworthy, questionable/caution, or untrusted/risky. "
        "Watch for: typosquatted package names, unofficial third-party mirrors/repacks, unverified publishers, plain http:// URLs, "
        "risky shell scripts (`curl|sh`, `eval`, `base64 -d`, `sudo rm`), stub/type-definition packages mistaken for apps, or suspicious domains. "
        "Rate score from 1 to 5 (1 = worst/untrusted, 3 = caution/unverified, 5 = official & verified). "
        "Respond ONLY with valid JSON: "
        '{"trust_level": "trusted|caution|untrusted", "score": 1..5, "summary": "one-line verdict", '
        '"reasons": ["concise reasons"], "safer_alternative": "official URL or command, or null"}.'
    )
    user_prompt = json.dumps(target_summary, indent=2)

    resp = call_gemini_json(
        system_instruction,
        user_prompt,
        paths,
        config,
        model_override=config.hooks_model,
        temperature=0.0,
        post_json=post_json,
        post_form=post_form,
    )
    if not resp.ok or not isinstance(resp.data, dict):
        return TrustCheckResult(ok=False, model=resp.model, error=resp.reason or "Gemini trust hook failed.")

    data = resp.data
    score = _clamp_score(data.get("score"), default=3)
    level = str(data.get("trust_level") or "").lower()
    if level not in {"trusted", "caution", "untrusted"}:
        level = "trusted" if score >= 4 else ("caution" if score == 3 else "untrusted")
    reasons = [str(r) for r in (data.get("reasons") or []) if str(r).strip()]
    alt = data.get("safer_alternative")
    safer_alt = str(alt).strip() if isinstance(alt, str) and alt.strip() else None
    return TrustCheckResult(
        ok=True,
        model=resp.model,
        trust_level=level,
        score=score,
        summary=str(data.get("summary") or "").strip(),
        reasons=reasons,
        safer_alternative=safer_alt,
    )


def _validate_gemini_repair(
    raw: dict[str, Any],
    idx: int,
    records_by_name: dict[str, TrackedInstall],
    records_by_id: dict[str, TrackedInstall],
) -> RepairProposal | None:
    action = str(raw.get("action") or "").strip()
    if action not in ALLOWED_REPAIR_ACTIONS:
        return None
    target = str(raw.get("target") or "").strip()
    if not target:
        return None
    value = str(raw.get("value") or "").strip()
    raw_id = str(raw.get("orbo_id") or "").strip() or None
    rec = records_by_id.get(raw_id) if raw_id else records_by_name.get(target.lower())
    orbo_id = rec.id if rec else raw_id
    prefer_mgr_raw = raw.get("prefer_manager")
    prefer_mgr = resolve_manager_alias(str(prefer_mgr_raw)) if isinstance(prefer_mgr_raw, str) and prefer_mgr_raw.strip() else None
    if prefer_mgr and prefer_mgr not in MANAGER_SPECS:
        prefer_mgr = None

    # Strict validation per repair action
    if action == "update_source_url":
        if not orbo_id or not value:
            return None
        try:
            validate_url(value, allow_http=False)
        except SecurityError:
            return None
    elif action == "reinstall_via_route":
        if not value:
            return None
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
            try:
                validate_url(value, allow_http=False)
            except SecurityError:
                return None
    elif action == "repair_manager":
        norm_val = resolve_manager_alias(value or target)
        if norm_val != "flathub" and norm_val not in MANAGER_SPECS:
            return None
        value = norm_val
    elif action == "repair_path_hook":
        norm_val = resolve_manager_alias(value or target)
        if norm_val not in MANAGER_SPECS and norm_val != "orbo":
            return None
        value = norm_val
    elif action == "remove_broken":
        if not orbo_id:
            return None

    return RepairProposal(
        id=f"gemini-repair-{idx}",
        target=target,
        orbo_id=orbo_id,
        action=action,
        value=value,
        prefer_manager=prefer_mgr,
        reason=str(raw.get("reason") or "").strip() or f"{action} for {target}",
        source="gemini-lite",
        safe_auto=action in SAFE_AUTO_REPAIR_ACTIONS,
    )


def run_hook_package_audit(
    packages: Sequence[SystemPackage],
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    mode: str = "update",  # "update" | "list"
    include_repairs: bool = True,
    max_packages: int = 80,
    post_json: HttpPostJson | None = None,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> PackageAuditReport:
    """Run lite Gemini audit rating install methods, trustworthiness (1-5), and broken-updater repairs."""
    local_repairs = diagnose_local_repairs(paths, config, registry, packages) if include_repairs else []
    if not packages:
        return PackageAuditReport(
            ok=True,
            model=config.hooks_model,
            summary="No packages to audit.",
            repairs=local_repairs,
            audited_count=0,
            total_count=0,
        )

    # Prioritize orbo-tracked, broken, and non-apt user packages before capping manual apt packages
    def _priority(p: SystemPackage) -> tuple[int, int, str]:
        src_prio = 0 if p.source == "orbo" else (1 if p.source != "apt" else 2)
        broken_prio = 0 if p.broken_updater else 1
        return (broken_prio, src_prio, p.name.lower())

    prioritized = sorted(packages, key=_priority)
    selected_pkgs = prioritized[:max_packages]

    sys_info = system_summary_for_ai(config)
    all_mgrs = list_managers(config, probe_versions=False, paths=paths)
    available_mgrs = [m.name for m in all_mgrs if m.installed]
    installable_mgrs = [m.name for m in all_mgrs if not m.installed and m.install_supported]

    compact_pkgs = [
        {
            "name": p.name,
            "source": p.source,
            "manager": p.manager,
            "install_kind": p.install_kind,
            "version": p.version,
            "source_url": p.source_url,
            "orbo_id": p.orbo_id,
            "verify_status": p.verify_status,
            "broken_updater": p.broken_updater,
            "broken_reason": p.broken_reason,
            "notes": p.notes,
        }
        for p in selected_pkgs
    ]

    repair_guidance = (
        "3) Propose safe structured repairs for any broken updaters, broken symlinks, or missing shell/PATH hooks using ONLY these allowed action types: "
        '"update_source_url" (value = floating https:// URL like https://github.com/owner/repo or https://nodejs.org/dist/latest/), '
        '"reinstall_via_route" (value = package name or https:// URL, prefer_manager = e.g. apt/flatpak/uv/npm/archive), '
        '"repair_symlinks", "repair_manager" (value = manager name or "flathub"), "repair_path_hook" (value = manager name), '
        '"remove_broken" (only for broken orbo-tracked records), or "manual_advice". '
        if include_repairs
        else "3) Set repairs to []. "
    )

    system_instruction = (
        f"You are orbo's lightweight package auditor for `orbo {mode}`. "
        f"Host OS: {sys_info['os']} ({sys_info['arch']}). "
        f"Enabled managers: {', '.join(sys_info['enabled_managers'])}. "
        f"Installed managers: {', '.join(available_mgrs)}. "
        f"Installable managers: {', '.join(installable_mgrs)}. "
        "For the provided installed packages, produce:\n"
        "1) Installation method rating (1-5, 1 = worst, 5 = best) and system-aware change suggestions based on this host OS and available update offers "
        "(e.g., flag source-archive installs that should use native apt/flatpak, outdated/unmaintained methods, etc.).\n"
        "2) Trustworthiness rating (1-5, 1 = worst, 5 = best) evaluating security, better alternatives, unused/bloat packages, and broken status.\n"
        f"{repair_guidance}\n"
        "Respond ONLY with valid JSON matching:\n"
        '{"summary": "concise overall assessment", '
        '"system_suggestions": ["system-wide suggestions"], '
        '"entries": [{"name": "pkg", "source": "orbo|apt|...", "orbo_id": "id or null", '
        '"method_rating": 1..5, "method_suggestion": "concise advice or empty", '
        '"trust_score": 1..5, "flags": ["ok|security_risk|better_alternative|unused|broken|outdated_method"], '
        '"better_alternative": "alt or null", "reason": "concise rationale"}], '
        '"repairs": [{"target": "pkg", "orbo_id": "id or null", "action": "<allowed_action>", '
        '"value": "...", "prefer_manager": "mgr or null", "reason": "why this fixes it"}]}'
    )
    user_prompt = json.dumps(
        {
            "mode": mode,
            "total_installed_count": len(packages),
            "audited_packages": compact_pkgs,
            "local_diagnostics": [r.to_dict() for r in local_repairs],
        },
        indent=2,
    )

    resp = call_gemini_json(
        system_instruction,
        user_prompt,
        paths,
        config,
        model_override=config.hooks_model,
        temperature=0.1,
        post_json=post_json,
        post_form=post_form,
    )
    if not resp.ok or not isinstance(resp.data, dict):
        return PackageAuditReport(
            ok=False,
            model=resp.model,
            summary="Gemini Lite audit unavailable; showing local diagnostics only.",
            repairs=local_repairs,
            audited_count=0,
            total_count=len(packages),
            error=resp.reason or "Gemini audit hook failed.",
        )

    data = resp.data
    entries: list[PackageAuditEntry] = []
    for raw_entry in data.get("entries") or []:
        if not isinstance(raw_entry, dict) or not raw_entry.get("name"):
            continue
        flags = [str(f) for f in (raw_entry.get("flags") or []) if str(f).strip()]
        alt = raw_entry.get("better_alternative")
        entries.append(
            PackageAuditEntry(
                name=str(raw_entry["name"]),
                source=str(raw_entry.get("source") or "orbo"),
                orbo_id=str(raw_entry["orbo_id"]) if raw_entry.get("orbo_id") else None,
                method_rating=_clamp_score(raw_entry.get("method_rating"), default=3),
                method_suggestion=str(raw_entry.get("method_suggestion") or "").strip(),
                trust_score=_clamp_score(raw_entry.get("trust_score"), default=3),
                flags=flags,
                better_alternative=str(alt).strip() if isinstance(alt, str) and alt.strip() else None,
                reason=str(raw_entry.get("reason") or "").strip(),
            )
        )
    # Sort lowest trust_score / lowest method_rating first so problems surface immediately!
    entries.sort(key=lambda e: (e.trust_score, e.method_rating, e.name.lower()))

    records = registry.list_installs()
    records_by_name = {r.name.lower(): r for r in records}
    records_by_id = {r.id: r for r in records}

    merged_repairs: list[RepairProposal] = list(local_repairs)
    seen_repairs = {(r.target.lower(), r.action, r.value) for r in merged_repairs}
    if include_repairs:
        for idx, raw_rep in enumerate(data.get("repairs") or [], start=1):
            if not isinstance(raw_rep, dict):
                continue
            prop = _validate_gemini_repair(raw_rep, idx, records_by_name, records_by_id)
            if prop is None:
                continue
            key = (prop.target.lower(), prop.action, prop.value)
            if key not in seen_repairs:
                seen_repairs.add(key)
                merged_repairs.append(prop)

    sys_suggestions = [str(s).strip() for s in (data.get("system_suggestions") or []) if str(s).strip()]
    return PackageAuditReport(
        ok=True,
        model=resp.model,
        summary=str(data.get("summary") or "").strip(),
        entries=entries,
        repairs=merged_repairs,
        system_suggestions=sys_suggestions,
        audited_count=len(selected_pkgs),
        total_count=len(packages),
    )


# --- Safe allowlisted repair executor ---


def apply_repair_actions(
    proposals: Sequence[RepairProposal],
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    dry_run: bool = False,
    no_sudo: bool = False,
) -> list[RepairOutcome]:
    """Safely execute selected RepairProposals using orbo's own validated primitives."""
    from .installers import install_from_url, install_route, remove_tracked_install

    outcomes: list[RepairOutcome] = []

    for prop in proposals:
        if prop.action == "manual_advice":
            outcomes.append(
                RepairOutcome(
                    proposal=prop,
                    status="skipped",
                    message=f"Manual advice for '{prop.target}': {prop.reason}",
                    suggestion=prop.value or None,
                )
            )
            continue

        if prop.action == "update_source_url":
            rec = registry.get_install(prop.orbo_id) if prop.orbo_id else None
            if rec is None:
                outcomes.append(RepairOutcome(proposal=prop, status="failed", message=f"Tracked record '{prop.target}' not found."))
                continue
            try:
                validate_url(prop.value, allow_http=False)
            except SecurityError as exc:
                outcomes.append(RepairOutcome(proposal=prop, status="failed", message=f"Rejected unsafe URL: {exc}"))
                continue
            if dry_run:
                outcomes.append(
                    RepairOutcome(
                        proposal=prop,
                        status="dry_run",
                        message=f"Would update source_url of '{rec.name}' to {prop.value}.",
                    )
                )
                continue
            rec.source_url = prop.value
            rec.metadata.pop("pinned_version", None)
            if "nodejs.org" in prop.value.lower():
                rec.metadata["upstream_kind"] = "nodejs"
            m_gh = re.match(r"^https://(?:www\.)?github\.com/([^/]+)/([^/]+?)(?:\.git)?(?:/.*)?$", prop.value, re.IGNORECASE)
            if m_gh:
                rec.metadata["repo"] = f"github:{m_gh.group(1)}/{m_gh.group(2)}"
            registry.upsert_install(rec)
            outcomes.append(
                RepairOutcome(
                    proposal=prop,
                    status="ok",
                    message=f"Repaired updater URL for '{rec.name}' -> {prop.value}.",
                )
            )
            continue

        if prop.action == "repair_symlinks":
            removed: list[str] = []
            if prop.orbo_id:
                rec = registry.get_install(prop.orbo_id)
                if rec:
                    kept: list[str] = []
                    for bp in rec.bin_paths:
                        p = Path(bp)
                        if p.is_symlink() and not p.exists():
                            removed.append(bp)
                            if not dry_run:
                                p.unlink(missing_ok=True)
                        else:
                            kept.append(bp)
                    if removed and not dry_run:
                        rec.bin_paths = kept
                        registry.upsert_install(rec)
            elif paths.bin_dir.is_dir():
                for entry in sorted(paths.bin_dir.iterdir()):
                    if entry.is_symlink() and not entry.exists():
                        try:
                            tgt = os.readlink(entry)
                        except OSError:
                            continue
                        if str(paths.data_dir) in tgt or str(paths.apps_dir) in tgt:
                            removed.append(str(entry))
                            if not dry_run:
                                entry.unlink(missing_ok=True)
            if not removed:
                outcomes.append(RepairOutcome(proposal=prop, status="ok", message=f"No dangling symlinks needed cleanup for '{prop.target}'."))
            elif dry_run:
                outcomes.append(RepairOutcome(proposal=prop, status="dry_run", message=f"Would remove {len(removed)} dangling symlink(s): {', '.join(Path(x).name for x in removed[:6])}."))
            else:
                outcomes.append(RepairOutcome(proposal=prop, status="ok", message=f"Removed {len(removed)} dangling symlink(s): {', '.join(Path(x).name for x in removed[:6])}."))
            continue

        if prop.action == "repair_manager":
            mgr = resolve_manager_alias(prop.value or prop.target)
            if mgr == "flathub":
                ok, msg, sug = ensure_flathub_remote(prefer_user_scope=config.prefer_user_scope, dry_run=dry_run, no_sudo=no_sudo)
                outcomes.append(
                    RepairOutcome(
                        proposal=prop,
                        status=("dry_run" if dry_run else "ok") if ok else "failed",
                        message=msg,
                        suggestion=sug,
                    )
                )
            else:
                ok, msg, sug = install_manager(mgr, paths=paths, config=config, dry_run=dry_run, no_sudo=no_sudo)
                if ok and not dry_run:
                    config.enabled_managers[mgr] = True
                outcomes.append(
                    RepairOutcome(
                        proposal=prop,
                        status=("dry_run" if dry_run else "ok") if ok else "failed",
                        message=msg,
                        suggestion=sug,
                    )
                )
            continue

        if prop.action == "repair_path_hook":
            mgr = resolve_manager_alias(prop.value or prop.target)
            res = ensure_manager_shell_env(mgr, paths, config, dry_run=dry_run, auto_modify=True)
            if res.already_in_path:
                outcomes.append(RepairOutcome(proposal=prop, status="ok", message=f"PATH/shell hook for '{mgr}' is already configured."))
            elif dry_run:
                outcomes.append(RepairOutcome(proposal=prop, status="dry_run", message=" ".join(res.instructions) or f"Would repair PATH hook for '{mgr}'."))
            else:
                outcomes.append(RepairOutcome(proposal=prop, status="ok", message=" ".join(res.instructions) or f"Configured PATH/shell hook for '{mgr}'."))
            continue

        if prop.action == "remove_broken":
            rec = registry.get_install(prop.orbo_id) if prop.orbo_id else None
            if rec is None:
                outcomes.append(RepairOutcome(proposal=prop, status="failed", message=f"Tracked record '{prop.target}' not found."))
                continue
            rm_res = remove_tracked_install(rec, registry, dry_run=dry_run, no_sudo=no_sudo)
            outcomes.append(
                RepairOutcome(
                    proposal=prop,
                    status=("dry_run" if dry_run else "ok") if rm_res.ok else "failed",
                    message=rm_res.message or (rm_res.reason or "Removal failed."),
                    suggestion=rm_res.suggestion,
                )
            )
            continue

        if prop.action == "reinstall_via_route":
            old_rec = registry.get_install(prop.orbo_id) if prop.orbo_id else None
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", prop.value):
                inst = install_from_url(
                    prop.value,
                    paths,
                    config,
                    registry,
                    name_override=old_rec.name if old_rec else None,
                    prefer=prop.prefer_manager,
                    prompt_on_tie=False,
                    dry_run=dry_run,
                    no_sudo=no_sudo,
                    no_auto_update=True,
                )
            elif prop.prefer_manager:
                route = RouteCandidate(
                    manager=prop.prefer_manager,
                    kind="manager_pkg",
                    target=prop.value,
                    score=95,
                    label=f"{prop.prefer_manager} ({prop.value})",
                    reason=prop.reason,
                    package_name=prop.value,
                )
                inst = install_route(
                    route,
                    paths,
                    config,
                    registry,
                    source_url=prop.value,
                    name_override=old_rec.name if old_rec else None,
                    dry_run=dry_run,
                    no_sudo=no_sudo,
                    no_auto_update=True,
                )
            else:
                outcomes.append(
                    RepairOutcome(
                        proposal=prop,
                        status="failed",
                        message=f"Reinstall proposal for '{prop.target}' missing manager or HTTPS URL.",
                    )
                )
                continue

            # If migrating from a broken old install under a different manager, clean up old broken files
            if inst.ok and not dry_run and old_rec and inst.install_id and inst.install_id != old_rec.id:
                new_rec = registry.get_install(inst.install_id)
                protected: set[str] = set(inst.bin_paths)
                if inst.install_path:
                    protected.add(inst.install_path)
                if new_rec:
                    protected.update(tf.path for tf in new_rec.files)
                remove_tracked_install(old_rec, registry, dry_run=False, no_sudo=no_sudo, skip_paths=protected)
            outcomes.append(
                RepairOutcome(
                    proposal=prop,
                    status=("dry_run" if dry_run else "ok") if inst.ok else "failed",
                    message=inst.message or (inst.reason or "Reinstall failed."),
                    suggestion=inst.suggestion,
                )
            )
            continue

        outcomes.append(RepairOutcome(proposal=prop, status="failed", message=f"Unsupported repair action: {prop.action}"))

    return outcomes


# --- Gemini-authored custom hooks (create, validate, execute) ---


@dataclass(slots=True)
class GeneratedHookDraft:
    """Result from asking authenticated Gemini to design a custom orbo hook."""

    ok: bool
    model: str
    hook: CustomHook | None = None
    explanation: str = ""
    security_notes: list[str] = field(default_factory=list)
    error: str | None = None
    suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "model": self.model,
            "hook": self.hook.to_dict() if self.hook else None,
            "explanation": self.explanation,
            "security_notes": list(self.security_notes),
            "error": self.error,
            "suggestion": self.suggestion,
        }


@dataclass(slots=True)
class CustomHookExecutionResult:
    """Outcome of running one enabled user-defined CustomHook on a lifecycle event."""

    hook_id: str
    hook_name: str
    event: str
    kind: str
    status: str  # ok | warn | confirm | block | dry_run | error
    message: str
    details: list[str] = field(default_factory=list)
    on_failure: str = "warn"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_command_risks(command: str) -> list[str]:
    """Check a shell command string against orbo's risky script patterns."""
    findings: list[str] = []
    seen: set[str] = set()
    for regex, description in SCRIPT_RISK_PATTERNS:
        if regex.search(command) and description not in seen:
            findings.append(description)
            seen.add(description)
    return findings


def generate_custom_hook_with_gemini(
    request_text: str,
    paths: AppPaths,
    config: Config,
    *,
    previous_draft: CustomHook | None = None,
    feedback: str | None = None,
    model_override: str | None = None,
    post_json: HttpPostJson | None = None,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> GeneratedHookDraft:
    """Ask an authenticated Gemini model to draft a safe, structured CustomHook for orbo."""
    req_clean = request_text.strip()
    model = (model_override or config.hooks_model or config.default_model).strip()
    if not req_clean:
        return GeneratedHookDraft(
            ok=False,
            model=model,
            error="Hook description cannot be empty.",
            suggestion='Describe what the hook should do, e.g.: "Warn me before installing proprietary apps" or "Log every install to ~/orbo.log".',
        )

    auth = resolve_auth(paths, config, post_form=post_form)
    if auth is None:
        return GeneratedHookDraft(
            ok=False,
            model=model,
            error="Authenticated Gemini credentials are required to create a custom hook with Gemini.",
            suggestion="Authenticate first with `orbo auth` (Gemini API key, Google OAuth login, or gcloud ADC).",
        )

    sys_info = system_summary_for_ai(config)
    builtin_ids = {k for k, _, _ in HOOK_SPECS}
    existing_ids = sorted(builtin_ids | {hk.id.lower() for hk in config.custom_hooks})

    system_instruction = (
        "You design safe, concise custom hooks for the `orbo` Linux CLI package installer. "
        f"Host OS: {sys_info['os']} ({sys_info['arch']}). "
        f"Enabled orbo managers: {', '.join(sys_info['enabled_managers'])}.\n"
        "Supported hook events:\n"
        "  - pre_get: before `orbo get <pkg>` installs (context has query, selected candidate, matches)\n"
        "  - post_get: after `orbo get <pkg>` finishes (context has query, selected, result)\n"
        "  - pre_install: before `orbo <path|url>` installs (context has target, local_kind/source_url)\n"
        "  - post_install: after `orbo <path|url>` finishes (context has target, result)\n"
        "  - pre_update: before `orbo update` runs (context has packages list)\n"
        "  - post_update: after `orbo update` finishes (context has items results)\n"
        "  - post_list: after `orbo list` displays packages (context has packages list)\n"
        "Supported hook kinds:\n"
        '  - "gemini_prompt" (STRONGLY PREFERRED for policy/security/license checks, duplicate detection, advice, summaries; runs on lite Gemini with ZERO shell execution)\n'
        '  - "shell_command" (ONLY when the user needs local side effects or local checks like logging, notify-send, df, or running a local CLI; receives JSON on stdin and env vars ORBO_HOOK_EVENT, ORBO_HOOK_ID, ORBO_HOOK_TARGET, ORBO_HOOK_MANAGER, ORBO_HOOK_VERSION, ORBO_HOOK_OK; must be safe POSIX sh, NEVER curl|sh or destructive rm -rf)\n'
        'Supported on_failure policies (used on pre_* events): "warn" (default), "confirm" (prompt user), or "block" (abort).\n'
        f"Avoid colliding with existing IDs: {', '.join(existing_ids)}.\n"
        "Respond ONLY with valid JSON:\n"
        '{"id": "short-kebab-slug", "name": "Readable Title", "description": "One-sentence description", '
        '"event": "<event>", "kind": "gemini_prompt|shell_command", '
        '"prompt": "<instructions for gemini_prompt hook, or empty string>", '
        '"command": "<safe POSIX sh command for shell_command hook, or empty string>", '
        '"on_failure": "warn|confirm|block", "timeout_seconds": 30, '
        '"explanation": "Why this hook design fits the request", '
        '"security_notes": ["any safety considerations"]}'
    )

    payload: dict[str, Any] = {"user_request": req_clean}
    if previous_draft is not None:
        payload["previous_draft"] = previous_draft.to_dict()
    if feedback:
        payload["revision_feedback"] = feedback.strip()

    resp = call_gemini_json(
        system_instruction,
        json.dumps(payload, indent=2),
        paths,
        config,
        model_override=model,
        temperature=0.2,
        post_json=post_json,
        post_form=post_form,
    )
    if not resp.ok or not isinstance(resp.data, dict):
        return GeneratedHookDraft(
            ok=False,
            model=resp.model,
            error=resp.reason or "Gemini failed to generate custom hook.",
            suggestion=resp.suggestion,
        )

    data = resp.data
    raw_id = safe_name(str(data.get("id") or data.get("name") or "custom-hook"), fallback="custom-hook")
    if raw_id in builtin_ids:
        raw_id = f"custom-{raw_id}"
    # Ensure uniqueness if creating a brand-new hook (when revising previous_draft, allow keeping its ID)
    existing_custom_ids = {hk.id.lower() for hk in config.custom_hooks}
    if previous_draft is not None:
        existing_custom_ids.discard(previous_draft.id.lower())
    candidate_id = raw_id
    suffix = 2
    while candidate_id.lower() in existing_custom_ids or candidate_id.lower() in builtin_ids:
        candidate_id = f"{raw_id}-{suffix}"
        suffix += 1

    event = str(data.get("event") or "").strip().lower()
    kind = str(data.get("kind") or "").strip().lower()
    on_failure = str(data.get("on_failure") or "warn").strip().lower()
    if on_failure not in CUSTOM_HOOK_ON_FAILURE:
        on_failure = "warn"
    prompt = str(data.get("prompt") or "").strip()
    command = str(data.get("command") or "").strip()

    if event not in CUSTOM_HOOK_EVENTS:
        return GeneratedHookDraft(
            ok=False,
            model=resp.model,
            error=f"Gemini returned unsupported hook event {event!r}.",
            suggestion=f"Supported events are: {', '.join(CUSTOM_HOOK_EVENTS)}. Try rephrasing your hook request.",
        )
    if kind not in CUSTOM_HOOK_KINDS:
        return GeneratedHookDraft(
            ok=False,
            model=resp.model,
            error=f"Gemini returned unsupported hook kind {kind!r}.",
            suggestion="Try specifying whether you want a Gemini check or a local shell command.",
        )
    if kind == "gemini_prompt" and not prompt:
        return GeneratedHookDraft(
            ok=False,
            model=resp.model,
            error="Gemini generated a `gemini_prompt` hook with an empty prompt.",
            suggestion="Try describing the check or rule in slightly more detail.",
        )
    if kind == "shell_command" and not command:
        return GeneratedHookDraft(
            ok=False,
            model=resp.model,
            error="Gemini generated a `shell_command` hook with an empty command.",
            suggestion="Try describing what command or local action the hook should perform.",
        )

    try:
        timeout_sec = max(1, min(300, int(data.get("timeout_seconds", 30))))
    except (TypeError, ValueError):
        timeout_sec = 30

    hook = CustomHook(
        id=candidate_id,
        name=str(data.get("name") or candidate_id).strip()[:80],
        description=str(data.get("description") or req_clean).strip()[:240],
        event=event,
        kind=kind,
        enabled=False,
        prompt=prompt if kind == "gemini_prompt" else "",
        command=command if kind == "shell_command" else "",
        on_failure=on_failure,
        model=None,
        timeout_seconds=timeout_sec,
        created_by="gemini",
    )

    notes = [str(n).strip() for n in (data.get("security_notes") or []) if str(n).strip()]
    if kind == "shell_command":
        for risk in inspect_command_risks(command):
            risk_msg = f"Risk detected in shell command: {risk}"
            if risk_msg not in notes:
                notes.append(risk_msg)

    return GeneratedHookDraft(
        ok=True,
        model=resp.model,
        hook=hook,
        explanation=str(data.get("explanation") or "").strip(),
        security_notes=notes,
    )


def run_custom_hooks_for_event(
    event: str,
    context: dict[str, Any],
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool = False,
    offline: bool = False,
    post_json: HttpPostJson | None = None,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> list[CustomHookExecutionResult]:
    """Execute all enabled user-defined CustomHooks subscribed to `event`."""
    matching = [hk for hk in config.custom_hooks if hk.enabled and hk.event == event]
    if not matching:
        return []

    is_pre = event.startswith("pre_")
    outcomes: list[CustomHookExecutionResult] = []

    for hk in matching:
        if hk.kind == "gemini_prompt":
            if dry_run:
                outcomes.append(
                    CustomHookExecutionResult(
                        hook_id=hk.id,
                        hook_name=hk.name,
                        event=event,
                        kind=hk.kind,
                        status="dry_run",
                        message=f"Would evaluate custom Gemini prompt hook '{hk.name}' ({hk.model or config.hooks_model}).",
                        on_failure=hk.on_failure,
                    )
                )
                continue
            if offline:
                outcomes.append(
                    CustomHookExecutionResult(
                        hook_id=hk.id,
                        hook_name=hk.name,
                        event=event,
                        kind=hk.kind,
                        status="warn",
                        message=f"Skipped custom Gemini hook '{hk.id}' in offline mode.",
                        on_failure="warn",
                    )
                )
                continue
            sys_inst = (
                f"You are executing a user-defined orbo hook named '{hk.name}' on event '{event}'. "
                f"Follow the user's hook instruction carefully:\n{hk.prompt}\n\n"
                "Respond ONLY with valid JSON: "
                '{"ok": true|false, "level": "info|warn|block", "message": "concise summary", "details": ["optional bullets"]}.'
            )
            resp = call_gemini_json(
                sys_inst,
                json.dumps(context, indent=2, default=str),
                paths,
                config,
                model_override=hk.model or config.hooks_model,
                temperature=0.1,
                post_json=post_json,
                post_form=post_form,
            )
            if not resp.ok or not isinstance(resp.data, dict):
                outcomes.append(
                    CustomHookExecutionResult(
                        hook_id=hk.id,
                        hook_name=hk.name,
                        event=event,
                        kind=hk.kind,
                        status="error",
                        message=f"Custom Gemini hook '{hk.id}' skipped: {resp.reason or 'call failed'}",
                        on_failure="warn",
                    )
                )
                continue
            data = resp.data
            level = str(data.get("level") or ("info" if data.get("ok", True) else "warn")).lower()
            hook_ok = bool(data.get("ok", level == "info"))
            msg = str(data.get("message") or "").strip() or ("OK" if hook_ok else "Hook triggered warning.")
            details = [str(d).strip() for d in (data.get("details") or []) if str(d).strip()]
            if hook_ok and level == "info":
                status = "ok"
            elif not is_pre:
                status = "warn"
            elif level == "block" or not hook_ok:
                status = hk.on_failure
            else:
                status = "confirm" if hk.on_failure == "confirm" else "warn"
            outcomes.append(
                CustomHookExecutionResult(
                    hook_id=hk.id,
                    hook_name=hk.name,
                    event=event,
                    kind=hk.kind,
                    status=status,
                    message=msg,
                    details=details,
                    on_failure=hk.on_failure,
                )
            )
            continue

        # kind == "shell_command"
        if dry_run:
            outcomes.append(
                CustomHookExecutionResult(
                    hook_id=hk.id,
                    hook_name=hk.name,
                    event=event,
                    kind=hk.kind,
                    status="dry_run",
                    message=f"Would run shell hook: {hk.command}",
                    on_failure=hk.on_failure,
                )
            )
            continue

        env = os.environ.copy()
        env["ORBO_HOOK_EVENT"] = event
        env["ORBO_HOOK_ID"] = hk.id
        env["ORBO_HOOK_TARGET"] = str(context.get("target") or context.get("query") or "")
        env["ORBO_HOOK_MANAGER"] = str(context.get("manager") or "")
        env["ORBO_HOOK_VERSION"] = str(context.get("version") or "")
        env["ORBO_HOOK_OK"] = "1" if context.get("ok", True) else "0"

        try:
            proc = subprocess.run(
                ["/bin/sh", "-c", hk.command],
                input=json.dumps(context, default=str),
                env=env,
                check=False,
                capture_output=True,
                text=True,
                timeout=hk.timeout_seconds,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            outcomes.append(
                CustomHookExecutionResult(
                    hook_id=hk.id,
                    hook_name=hk.name,
                    event=event,
                    kind=hk.kind,
                    status=(hk.on_failure if is_pre else "warn"),
                    message=f"Shell hook '{hk.id}' failed to execute: {exc}",
                    on_failure=hk.on_failure,
                )
            )
            continue

        out_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
        if proc.returncode == 0:
            outcomes.append(
                CustomHookExecutionResult(
                    hook_id=hk.id,
                    hook_name=hk.name,
                    event=event,
                    kind=hk.kind,
                    status="ok",
                    message=out_lines[0] if out_lines else f"Custom hook '{hk.id}' completed.",
                    details=out_lines[1:6],
                    on_failure=hk.on_failure,
                )
            )
        else:
            combined = [*err_lines, *out_lines]
            outcomes.append(
                CustomHookExecutionResult(
                    hook_id=hk.id,
                    hook_name=hk.name,
                    event=event,
                    kind=hk.kind,
                    status=(hk.on_failure if is_pre else "warn"),
                    message=combined[-1] if combined else f"Shell hook '{hk.id}' exited with code {proc.returncode}.",
                    details=combined[:6],
                    on_failure=hk.on_failure,
                )
            )

    return outcomes

