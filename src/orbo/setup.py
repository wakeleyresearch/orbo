"""Adaptive Gemini-guided workstation/domain setup (`orbo setup`).

Inspects local hardware specs (CPU, RAM, disk, NVIDIA/AMD/Intel GPU, display/headless,
libfuse2), enabled/installed package managers, and currently installed software across
every ecosystem so Gemini can propose grouped, non-favoritized recommendations (marking
only strictly required runtimes/wheels as mandatory) and bridge directly into `orbo`
search-and-select installation.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .ai import HttpPostJson, call_gemini_json
from .config import AppPaths, Config, DEFAULT_GEMINI_MODEL, atomic_write_json
from .detect import analyze_url_routes
from .hooks import gather_system_packages
from .managers import enabled_manager_names, list_managers, resolve_manager_alias
from .models import RouteCandidate
from .registry import Registry
from .search import PackageMatch, search_packages
from .security import SecurityError, has_libfuse2, normalize_host_arch, validate_url

SETUP_PRESETS: tuple[tuple[str, str, str], ...] = (
    (
        "workspace",
        "Productivity & Workspace",
        "Notes, knowledge bases, docs, communication, PDF/media & terminal ergonomics",
    ),
    (
        "ai tools",
        "AI Tools & ML Stack",
        "Hardware-matched PyTorch wheel, local LLM runners, coding agents, RAG & eval utilities",
    ),
    (
        "statistics R/julia",
        "Statistics & Scientific Computing (R / Julia)",
        "R & Julia runtimes, IDEs/notebooks, core statistical/SciML tools & visualization",
    ),
    (
        "developer",
        "Software Development Workstation",
        "Editors/IDEs, modern CLI replacements, git/terminal multiplexers & profilers",
    ),
    (
        "creative & media",
        "Creative & Media Studio",
        "Audio, video, image, design & GPU-accelerated creation workflows",
    ),
    (
        "security & networking",
        "Security & Networking Toolkit",
        "Packet analysis, network diagnostics, TLS inspection & hardening tools",
    ),
)

_EXPLORATION_LENSES: tuple[str, ...] = (
    "Highlight modern high-velocity Rust/Go/native CLI tools alongside polished desktop apps.",
    "Include keyboard-driven, lightweight tools alongside full-featured graphical suites.",
    "Balance proven open-source standouts with newer emerging 2025-2026 tools where mature.",
    "Emphasize interoperable composable tools and scriptable workflows alongside integrated UIs.",
    "Mix community-favorite power-user utilities with approachable GUI/menu-driven applications.",
    "Explore cross-ecosystem tools (Flatpak/native deb/Cargo/uv/archive) with minimal runtime overhead.",
)

_APT_NOISE_PREFIXES = (
    "lib",
    "gir1.2-",
    "fonts-",
    "xserver-xorg-",
    "linux-headers-",
    "linux-image-",
    "linux-modules-",
    "python3-",
    "perl-",
    "gstreamer",
    "qt6-",
    "qt5-",
    "qml-",
)

_SETUP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "overview": {"type": "string"},
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "suggestions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "package_query": {"type": "string"},
                                "summary": {"type": "string"},
                                "why_for_system": {"type": "string"},
                                "mandatory": {"type": "boolean"},
                                "mandatory_reason": {"type": "string"},
                                "pairing_group": {"type": "string"},
                                "preferred_route": {"type": "string"},
                                "direct_url": {"type": ["string", "null"]},
                            },
                            "required": ["name", "package_query", "summary", "why_for_system", "mandatory", "preferred_route"],
                        },
                    },
                },
                "required": ["title", "description", "suggestions"],
            },
        },
    },
    "required": ["overview", "groups"],
}


@dataclass(slots=True)
class HardwareAndEnvSpecs:
    """Grounded snapshot of hardware, OS, desktop, runtimes, and installed software."""

    os_name: str
    distro_id: str
    kernel: str
    arch: str
    cpu_model: str
    cpu_cores: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    gpu_vendor: str
    gpu_name: str | None
    gpu_vram_mb: int | None
    cuda_available: bool
    rocm_available: bool
    is_vm_or_container: bool
    desktop: str | None
    session_type: str
    has_gui: bool
    has_libfuse2: bool
    enabled_managers: list[str]
    available_managers: list[str]
    present_runtimes: dict[str, str]
    tracked_installs: list[dict[str, str]]
    installed_by_source: dict[str, list[str]]
    total_discovered_packages: int
    installed_names_lower: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "os": self.os_name,
            "distro_id": self.distro_id,
            "kernel": self.kernel,
            "arch": self.arch,
            "cpu_model": self.cpu_model,
            "cpu_cores": self.cpu_cores,
            "ram_total_gb": self.ram_total_gb,
            "ram_available_gb": self.ram_available_gb,
            "disk_free_gb": self.disk_free_gb,
            "gpu_vendor": self.gpu_vendor,
            "gpu_name": self.gpu_name,
            "gpu_vram_mb": self.gpu_vram_mb,
            "cuda_available": self.cuda_available,
            "rocm_available": self.rocm_available,
            "is_vm_or_container": self.is_vm_or_container,
            "desktop": self.desktop,
            "session_type": self.session_type,
            "has_gui": self.has_gui,
            "has_libfuse2": self.has_libfuse2,
            "enabled_managers": list(self.enabled_managers),
            "available_managers": list(self.available_managers),
            "present_runtimes": dict(self.present_runtimes),
            "tracked_installs": list(self.tracked_installs),
            "installed_by_source": {k: list(v) for k, v in self.installed_by_source.items()},
            "total_discovered_packages": self.total_discovered_packages,
        }


@dataclass(slots=True)
class SetupSuggestion:
    """Single recommended application or runtime within a SetupGroup."""

    name: str
    package_query: str
    group: str
    summary: str
    why_for_system: str = ""
    mandatory: bool = False
    mandatory_reason: str = ""
    pairing_group: str = ""
    preferred_route: str = ""
    direct_url: str | None = None
    already_installed: bool = False
    installed_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "package_query": self.package_query,
            "group": self.group,
            "summary": self.summary,
            "why_for_system": self.why_for_system,
            "mandatory": self.mandatory,
            "mandatory_reason": self.mandatory_reason,
            "pairing_group": self.pairing_group,
            "preferred_route": self.preferred_route,
            "direct_url": self.direct_url,
            "already_installed": self.already_installed,
            "installed_source": self.installed_source,
        }


@dataclass(slots=True)
class SetupGroup:
    """Named functional group of suggested programs."""

    title: str
    description: str
    suggestions: list[SetupSuggestion] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "description": self.description,
            "suggestions": [s.to_dict() for s in self.suggestions],
        }


@dataclass(slots=True)
class SetupPlanResult:
    """Structured setup plan returned by Gemini + local grounding."""

    ok: bool
    profile: str
    model: str
    auth_mode: str | None = None
    overview: str = ""
    specs: HardwareAndEnvSpecs | None = None
    groups: list[SetupGroup] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reason: str | None = None
    suggestion: str | None = None

    def all_suggestions(self) -> list[SetupSuggestion]:
        return [s for g in self.groups for s in g.suggestions]

    def pages(self, max_pages: int = 4) -> list[list[SetupGroup]]:
        """Pack groups contiguously into at most `max_pages` pages without splitting any category."""
        return paginate_setup_groups(self.groups, max_pages=max_pages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "profile": self.profile,
            "model": self.model,
            "auth_mode": self.auth_mode,
            "overview": self.overview,
            "specs": self.specs.to_dict() if self.specs else None,
            "groups": [g.to_dict() for g in self.groups],
            "warnings": list(self.warnings),
            "reason": self.reason,
            "suggestion": self.suggestion,
        }


def _read_os_release() -> tuple[str, str]:
    os_name = "Linux"
    distro_id = "linux"
    try:
        data: dict[str, str] = {}
        with open("/etc/os-release", encoding="utf-8") as fh:
            for line in fh:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    data[k] = v.strip('"')
        os_name = data.get("PRETTY_NAME") or data.get("NAME") or os_name
        distro_id = (data.get("ID") or distro_id).lower()
    except OSError:
        # Non-standard Linux container/initrd without /etc/os-release.
        distro_id = "linux"
    return os_name, distro_id


def _read_cpu_info() -> tuple[str, int]:
    cores = os.cpu_count() or 1
    model = platform.processor() or "unknown CPU"
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.lower().startswith("model name") and ":" in line:
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        # /proc unavailable in restricted environment.
        model = model or "unknown CPU"
    return model, cores


def _read_mem_gb() -> tuple[float, float]:
    total_kb = 0
    avail_kb = 0
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb and avail_kb:
                    break
    except (OSError, ValueError, IndexError):
        return 0.0, 0.0
    if not avail_kb:
        avail_kb = total_kb
    return round(total_kb / (1024 * 1024), 1), round(avail_kb / (1024 * 1024), 1)


def _detect_gpu_info() -> tuple[str, str | None, int | None, bool, bool]:
    """Return `(vendor, name, vram_mb, cuda_available, rocm_available)` using fast local probes."""
    nvidia_smi = shutil.which("nvidia-smi")
    has_nvidia_dev = Path("/proc/driver/nvidia/version").exists() or Path("/dev/nvidia0").exists()
    if nvidia_smi and (has_nvidia_dev or os.environ.get("CUDA_VISIBLE_DEVICES") is not None):
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                check=False,
                capture_output=True,
                text=True,
                timeout=2,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first.split(",", 1)]
                gpu_name = parts[0] if parts else "NVIDIA GPU"
                vram = int(float(parts[1])) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else None
                return "nvidia", gpu_name, vram, True, False
        except (OSError, subprocess.SubprocessError, ValueError):
            # Fallback to device node presence below.
            return "nvidia", "NVIDIA GPU", None, True, False
    if has_nvidia_dev:
        return "nvidia", "NVIDIA GPU", None, True, False

    rocm_dev = Path("/dev/kfd").exists()
    drm_root = Path("/sys/class/drm")
    if drm_root.is_dir():
        for vendor_file in sorted(drm_root.glob("card*/device/vendor")):
            try:
                vid = vendor_file.read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            if vid == "0x10de":
                return "nvidia", "NVIDIA GPU", None, bool(nvidia_smi), False
            if vid == "0x1002":
                return "amd", "AMD Radeon / Instinct GPU", None, False, rocm_dev
            if vid == "0x8086":
                return "intel", "Intel Integrated / Arc GPU", None, False, False

    if rocm_dev:
        return "amd", "AMD GPU (ROCm)", None, False, True
    return "none", None, None, False, False


def _detect_virtualization() -> bool:
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        return True
    virt = shutil.which("systemd-detect-virt")
    if virt:
        try:
            proc = subprocess.run([virt, "-q"], check=False, capture_output=True, text=True, timeout=1)
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    return False


def _probe_key_runtimes() -> dict[str, str]:
    """Quick check for key language/ML runtimes already on PATH."""
    probes = (
        ("python3", ["--version"]),
        ("uv", ["--version"]),
        ("R", ["--version"]),
        ("julia", ["--version"]),
        ("node", ["--version"]),
        ("cargo", ["--version"]),
        ("go", ["version"]),
        ("docker", ["--version"]),
        ("podman", ["--version"]),
        ("nvcc", ["--version"]),
    )
    found: dict[str, str] = {}
    for cmd, args in probes:
        exe = shutil.which(cmd)
        if not exe:
            continue
        try:
            proc = subprocess.run([exe, *args], check=False, capture_output=True, text=True, timeout=2)
            line = (proc.stdout or proc.stderr or "").strip().splitlines()
            found[cmd] = line[0][:60] if line else "installed"
        except (OSError, subprocess.SubprocessError):
            found[cmd] = "installed"
    return found


def _compact_installed_inventory(
    packages: Sequence[Any],
) -> tuple[dict[str, list[str]], set[str]]:
    """Build compact high-signal installed summary by source plus full lowercase lookup set."""
    by_source: dict[str, list[str]] = {}
    apt_bin_hits: list[str] = []
    apt_other: list[str] = []
    all_names: set[str] = set()
    for p in packages:
        name = str(getattr(p, "name", "") or "").strip()
        if not name:
            continue
        low = name.lower()
        all_names.add(low)
        src = str(getattr(p, "source", "other") or "other")
        if src == "apt":
            if low.startswith(_APT_NOISE_PREFIXES) or low.endswith(("-dev", "-doc", "-data", "-common")):
                continue
            if Path("/usr/bin", name).exists():
                if name not in apt_bin_hits:
                    apt_bin_hits.append(name)
            elif name not in apt_other:
                apt_other.append(name)
            continue
        bucket = by_source.setdefault(src, [])
        if name not in bucket and len(bucket) < 50:
            bucket.append(name)

    if apt_bin_hits or apt_other:
        by_source["apt"] = [*apt_bin_hits, *apt_other][:60]

    # Fast local desktop entry scan (~1ms) so GUI apps (e.g., MarkText, GIMP, OBS) are visible too.
    desktop_names: list[str] = []
    for ddir in (Path("/usr/share/applications"), Path.home() / ".local/share/applications"):
        if not ddir.is_dir():
            continue
        try:
            for entry in sorted(ddir.glob("*.desktop")):
                stem = entry.stem.strip()
                if not stem:
                    continue
                low = stem.lower()
                # Ignore reverse-DNS noise prefixes unless short app tail is useful
                tail = stem.split(".")[-1] if "." in stem else stem
                all_names.add(low)
                all_names.add(tail.lower())
                label = tail if "." in stem else stem
                if label not in desktop_names and len(desktop_names) < 40:
                    desktop_names.append(label)
        except OSError:
            continue
    if desktop_names:
        by_source["desktop_entries"] = desktop_names
    return by_source, all_names


def probe_setup_environment(
    paths: AppPaths,
    config: Config,
    registry: Registry,
) -> HardwareAndEnvSpecs:
    """Gather OS, hardware, GPU, desktop, runtimes, and installed packages locally."""
    os_name, distro_id = _read_os_release()
    cpu_model, cpu_cores = _read_cpu_info()
    ram_total_gb, ram_avail_gb = _read_mem_gb()
    try:
        disk_free_gb = round(shutil.disk_usage(Path.home()).free / (1024 ** 3), 1)
    except OSError:
        disk_free_gb = 0.0

    gpu_vendor, gpu_name, gpu_vram_mb, cuda_ok, rocm_ok = _detect_gpu_info()
    is_vm = _detect_virtualization()
    desktop = (os.environ.get("XDG_CURRENT_DESKTOP") or os.environ.get("DESKTOP_SESSION") or "").strip() or None
    has_display = bool(os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY") or desktop)
    sess_type = (os.environ.get("XDG_SESSION_TYPE") or ("wayland" if os.environ.get("WAYLAND_DISPLAY") else ("x11" if os.environ.get("DISPLAY") else "headless"))).strip().lower()
    if not has_display and sess_type in {"", "tty"}:
        sess_type = "headless"

    all_mgrs = list_managers(config, probe_versions=False, paths=paths)
    enabled = [m.name for m in all_mgrs if m.enabled]
    available = [m.name for m in all_mgrs if m.installed]

    runtimes = _probe_key_runtimes()
    tracked = [
        {"name": r.name, "manager": r.manager, "version": r.version or ""}
        for r in registry.list_installs()
    ]
    sys_pkgs = gather_system_packages(paths, config, registry)
    by_source, all_names = _compact_installed_inventory(sys_pkgs)
    for rt_name in runtimes:
        all_names.add(rt_name.lower())

    return HardwareAndEnvSpecs(
        os_name=os_name,
        distro_id=distro_id,
        kernel=platform.release(),
        arch=normalize_host_arch(),
        cpu_model=cpu_model,
        cpu_cores=cpu_cores,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_avail_gb,
        disk_free_gb=disk_free_gb,
        gpu_vendor=gpu_vendor,
        gpu_name=gpu_name,
        gpu_vram_mb=gpu_vram_mb,
        cuda_available=cuda_ok,
        rocm_available=rocm_ok,
        is_vm_or_container=is_vm,
        desktop=desktop,
        session_type=sess_type,
        has_gui=has_display,
        has_libfuse2=has_libfuse2(),
        enabled_managers=enabled,
        available_managers=available,
        present_runtimes=runtimes,
        tracked_installs=tracked,
        installed_by_source=by_source,
        total_discovered_packages=len(sys_pkgs),
        installed_names_lower=all_names,
    )


def _norm_profile_key(profile: str) -> str:
    return re.sub(r"\s+", " ", (profile or "workspace").strip().lower())


def _setup_history_path(paths: AppPaths) -> Path:
    return paths.cache_dir / "setup_history.json"


def _load_recent_setup_picks(paths: AppPaths, profile: str) -> list[str]:
    hist_file = _setup_history_path(paths)
    if not hist_file.is_file():
        return []
    try:
        data = json.loads(hist_file.read_text(encoding="utf-8"))
        entries = data.get(_norm_profile_key(profile)) if isinstance(data, dict) else None
        if isinstance(entries, list):
            return [str(x) for x in entries[:18] if str(x).strip()]
    except (OSError, json.JSONDecodeError):
        return []
    return []


def record_setup_picks(paths: AppPaths, profile: str, optional_names: Sequence[str]) -> None:
    """Remember recently suggested optional apps per profile so future runs surface fresh variety."""
    cleaned = [str(n).strip() for n in optional_names if str(n).strip()]
    if not cleaned:
        return
    hist_file = _setup_history_path(paths)
    data: dict[str, list[str]] = {}
    if hist_file.is_file():
        try:
            raw = json.loads(hist_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = {str(k): [str(x) for x in v if isinstance(v, list)] for k, v in raw.items()}
        except (OSError, json.JSONDecodeError):
            data = {}
    key = _norm_profile_key(profile)
    merged: list[str] = []
    for item in [*cleaned, *(data.get(key) or [])]:
        if item.lower() not in {m.lower() for m in merged}:
            merged.append(item)
    data[key] = merged[:24]
    try:
        atomic_write_json(hist_file, data, mode=0o600)
    except OSError:
        # Cache write is best-effort only.
        return


def _match_installed_source(
    name: str,
    package_query: str,
    specs: HardwareAndEnvSpecs,
    registry: Registry,
) -> tuple[bool, str | None]:
    """Check locally if `name` / `package_query` is already present on the host."""
    candidates = [package_query.strip(), name.strip()]
    # Check orbo registry first
    for cand in candidates:
        if not cand:
            continue
        for score, rec, _reason in registry.match_installs(cand):
            if score >= 0.90:
                ver = f" v{rec.version}" if rec.version else ""
                return True, f"orbo ({rec.manager}{ver})"

    for cand in candidates:
        low = cand.lower()
        norm = re.sub(r"[^a-z0-9+_-]+", "", low)
        if low in specs.installed_names_lower or norm in specs.installed_names_lower:
            for src, items in specs.installed_by_source.items():
                if any(it.lower() in {low, norm} for it in items):
                    return True, src
            if low in {k.lower() for k in specs.present_runtimes}:
                return True, f"runtime ({specs.present_runtimes.get(cand) or cand})"
            return True, "installed on system"

    # Quick PATH check for single-token binary queries
    for cand in candidates:
        tok = cand.strip().split()[0] if cand.strip() else ""
        if tok and re.fullmatch(r"[A-Za-z0-9._+-]{2,40}", tok):
            exe = shutil.which(tok)
            if exe:
                return True, f"PATH ({exe})"
    return False, None


def _pytorch_wheel_route(specs: HardwareAndEnvSpecs) -> RouteCandidate | None:
    """Return a hardware-matched PyTorch isolated-venv wheel route (`cu126`, `rocm6.3`, or `cpu`)."""
    if specs.cuda_available:
        backend = "cu126"
        idx_url = "https://download.pytorch.org/whl/cu126"
        desc = f"Hardware-matched PyTorch CUDA wheel ({specs.gpu_name or 'NVIDIA GPU'}) in isolated venv"
    elif specs.rocm_available:
        backend = "rocm6.3"
        idx_url = "https://download.pytorch.org/whl/rocm6.3"
        desc = "Hardware-matched PyTorch ROCm wheel (AMD GPU) in isolated venv"
    else:
        backend = "cpu"
        idx_url = "https://download.pytorch.org/whl/cpu"
        desc = "PyTorch CPU wheel in isolated venv (no CUDA/ROCm GPU detected)"

    return RouteCandidate(
        manager="wheel",
        kind="python_lib",
        target="torch",
        score=98,
        label=f"PyTorch {backend.upper()} wheel (isolated venv)",
        reason=desc,
        package_name="torch",
        metadata={"index_url": idx_url, "library_wheel": True, "backend": backend},
    )


def _cluster_group_suggestions(suggestions: Sequence[SetupSuggestion]) -> list[SetupSuggestion]:
    """Cluster mandatory items and paired companions together cleanly inside a category."""
    mandatory_pairs = {
        s.pairing_group.strip().lower()
        for s in suggestions
        if s.mandatory and s.pairing_group.strip()
    }
    required_items: list[SetupSuggestion] = []
    optional_items: list[SetupSuggestion] = []
    for s in suggestions:
        pkey = s.pairing_group.strip().lower()
        if s.mandatory or (pkey and pkey in mandatory_pairs):
            required_items.append(s)
        else:
            optional_items.append(s)

    def _keep_pairs_adjacent(seq: list[SetupSuggestion]) -> list[SetupSuggestion]:
        ordered: list[SetupSuggestion] = []
        emitted_pairs: set[str] = set()
        for idx, item in enumerate(seq):
            pkey = item.pairing_group.strip().lower()
            if not pkey:
                ordered.append(item)
                continue
            if pkey in emitted_pairs:
                continue
            emitted_pairs.add(pkey)
            for cand in seq[idx:]:
                if cand.pairing_group.strip().lower() == pkey:
                    ordered.append(cand)
        return ordered

    return [*_keep_pairs_adjacent(required_items), *_keep_pairs_adjacent(optional_items)]


def _cluster_and_order_groups(groups: Sequence[SetupGroup]) -> list[SetupGroup]:
    """Ensure required stacks/pairings cluster together and lead the plan ahead of optional groups."""
    req_groups: list[SetupGroup] = []
    opt_groups: list[SetupGroup] = []
    for grp in groups:
        clustered = _cluster_group_suggestions(grp.suggestions)
        updated = SetupGroup(title=grp.title, description=grp.description, suggestions=clustered)
        if any(s.mandatory for s in clustered):
            req_groups.append(updated)
        else:
            opt_groups.append(updated)
    return [*req_groups, *opt_groups]


def paginate_setup_groups(
    groups: Sequence[SetupGroup],
    *,
    max_pages: int = 4,
) -> list[list[SetupGroup]]:
    """Partition whole groups contiguously across `1..max_pages` balanced pages."""
    non_empty = [g for g in groups if g.suggestions]
    if not non_empty:
        return []
    target_pages = min(len(non_empty), max(1, int(max_pages)))
    if target_pages == len(non_empty):
        return [[g] for g in non_empty]
    if target_pages == 1:
        return [non_empty]

    # Contiguous balanced DP minimizing the heaviest page visual height (items + 2 header rows).
    weights = [len(g.suggestions) + 2 for g in non_empty]
    n = len(non_empty)
    prefix = [0] * (n + 1)
    for idx, w in enumerate(weights):
        prefix[idx + 1] = prefix[idx] + w

    inf = 10**9
    dp = [[(inf, inf)] * (n + 1) for _ in range(target_pages + 1)]
    split = [[0] * (n + 1) for _ in range(target_pages + 1)]
    dp[0][0] = (0, 0)
    for p in range(1, target_pages + 1):
        for i in range(p, n - (target_pages - p) + 1):
            for prev in range(p - 1, i):
                seg = prefix[i] - prefix[prev]
                prev_max, prev_sq = dp[p - 1][prev]
                cand = (max(prev_max, seg), prev_sq + seg * seg)
                if cand < dp[p][i]:
                    dp[p][i] = cand
                    split[p][i] = prev

    pages: list[list[SetupGroup]] = []
    end = n
    for p in range(target_pages, 0, -1):
        start = split[p][end]
        pages.append(non_empty[start:end])
        end = start
    pages.reverse()
    return pages


def generate_setup_plan(
    profile: str,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    specs: HardwareAndEnvSpecs | None = None,
    model_override: str | None = None,
    group_count: int = 0,
    temperature: float = 0.65,
    post_json: HttpPostJson | None = None,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> SetupPlanResult:
    """Ask Gemini for grouped, hardware- and inventory-optimized software setup choices."""
    cleaned_profile = profile.strip() or "general Linux workspace productivity & utilities"
    primary_model = (
        model_override
        or os.environ.get("ORBO_MODEL")
        or config.default_model
        or DEFAULT_GEMINI_MODEL
    ).strip()

    env_specs = specs if specs is not None else probe_setup_environment(paths, config, registry)
    recent_optional = _load_recent_setup_picks(paths, cleaned_profile)
    lens = random.choice(_EXPLORATION_LENSES)
    variation_seed = f"{int(time.time())}-{uuid.uuid4().hex[:6]}"
    requested_groups = max(1, min(8, int(group_count))) if int(group_count or 0) > 0 else 0
    group_rule = (
        f"Organize recommendations into ~{requested_groups} clear functional program categories"
        if requested_groups > 0
        else "Organize recommendations into 3 to 4 clear functional program categories (up to 6 compact categories at most, designed to span up to 4 UI pages total)"
    )

    system_instruction = (
        "You are orbo's neutral, hardware-aware Linux workstation setup architect for `orbo setup`.\n"
        f"Requested setup profile: {cleaned_profile!r}.\n"
        f"Exploration lens for this run: {lens}\n\n"
        "STRICT RULES:\n"
        f"1. CATEGORIES & RICH OPTIONS (NO STRICT CAP, UP TO 4 PAGES): {group_rule}. Inside EACH category, return up to several genuinely distinct, well-matched options with NO strict item limit per category (aim for roughly 4 to 7 options per category — more if the ecosystem has diverse strong choices, fewer only if a category is narrow), while keeping categories organized cleanly to fit within at most 4 interactive pages.\n"
        "2. GROUP REQUIRED PAIRINGS TOGETHER: Whenever genuinely installable tools depend on each other or form a cohesive working stack (e.g., `torch` + `torchvision`; `r-base` + `positron`/`rstudio`; `julia` + `jupyterlab`; `probe-rs` + `openocd`/`gdb-multiarch`), place paired applications/packages together in the SAME category and give them a matching short `pairing_group` string.\n"
        "3. SYSTEM & HARDWARE OPTIMIZATION: Tailor every category and choice to the host specs provided "
        "(CPU cores/RAM, disk space, NVIDIA CUDA vs AMD ROCm vs CPU-only GPU, GUI Wayland/X11 vs headless SSH, "
        "Debian/Ubuntu vs other distros, and missing libfuse2 — prefer native .deb/Flatpak/tarball over FUSE2 AppImage when has_libfuse2=false).\n"
        "4. DO NOT SUGGEST ALREADY-INSTALLED APPS: Before adding any optional suggestion, check `already_installed` and `present_runtimes` case-insensitively — NEVER suggest optional apps that are already installed (only include an already-installed item if strictly mandatory for a required stack pairing).\n"
        "5. MANDATORY ONLY WHEN STRICTLY REQUIRED: Set `mandatory: true` ONLY for runtimes/core libraries/required stack pairings that the requested profile literally cannot function without "
        "(for example, `torch` / PyTorch wheel matching the detected GPU/CPU for `ai tools`/deep learning, or `r-base` and `julia` for `statistics R/julia`). "
        "For broad profiles like `workspace` or `developer`, leave `mandatory: false` on ALL optional tools.\n"
        "6. ZERO FAVORITISM FOR OPTIONAL PICKS: Within optional categories (`mandatory: false`), NEVER declare or bias toward one 'winner' or favorite app. "
        "Present balanced peer alternatives side-by-side with honest trade-offs in `why_for_system` so the user can freely pick and choose.\n"
        "7. FRESH VARIETY ACROSS RUNS: Use `variation_seed` and avoid repeating items in `deprioritize_recent_optional` when strong modern/latest-and-greatest alternatives exist (never suppress mandatory items).\n"
        "8. REAL INSTALLABILITY ONLY: Every `package_query` MUST be a real top-level package, CLI binary, or app directly installable by `orbo` via enabled managers (`apt`, `flatpak`, `snap`, `deb`, `uv`, `wheel`, `npm`, `cargo`, `brew`, `pixi`, `archive`, `appimage`). "
        "NEVER emit config/udev snippets (e.g. `*.rules`, `*.conf`), manual kernel bindings, or language-internal library names that only install inside R/Julia (`IRkernel`, `IJulia`, `Pluto.jl`) unless using their real system/Python package (`r-cran-irkernel`); instead mention those post-install steps in `why_for_system`. "
        "Set `direct_url` to an official floating `https://` URL ONLY when certain (GitHub repo, Flathub app page, PyPI project, etc.) — otherwise `null`.\n"
    )

    user_prompt = json.dumps(
        {
            "requested_profile": cleaned_profile,
            "variation_seed": variation_seed,
            "host_specs": {
                "os": env_specs.os_name,
                "distro_id": env_specs.distro_id,
                "arch": env_specs.arch,
                "cpu": f"{env_specs.cpu_model} ({env_specs.cpu_cores} cores)",
                "ram_total_gb": env_specs.ram_total_gb,
                "ram_available_gb": env_specs.ram_available_gb,
                "disk_free_gb": env_specs.disk_free_gb,
                "gpu_vendor": env_specs.gpu_vendor,
                "gpu_name": env_specs.gpu_name,
                "gpu_vram_mb": env_specs.gpu_vram_mb,
                "cuda_available": env_specs.cuda_available,
                "rocm_available": env_specs.rocm_available,
                "is_vm_or_container": env_specs.is_vm_or_container,
                "desktop": env_specs.desktop,
                "session_type": env_specs.session_type,
                "has_gui": env_specs.has_gui,
                "has_libfuse2": env_specs.has_libfuse2,
            },
            "enabled_managers": env_specs.enabled_managers,
            "available_managers": env_specs.available_managers,
            "present_runtimes": env_specs.present_runtimes,
            "already_installed": {
                "orbo_tracked": env_specs.tracked_installs[:30],
                "by_source": env_specs.installed_by_source,
            },
            "deprioritize_recent_optional": recent_optional,
        },
        indent=2,
    )

    resp = call_gemini_json(
        system_instruction + "\nRespond ONLY with valid JSON matching schema: " + json.dumps(_SETUP_SCHEMA),
        user_prompt,
        paths,
        config,
        model_override=primary_model,
        temperature=temperature,
        timeout=60,
        allow_fallback=(model_override is None),
        post_json=post_json,
        post_form=post_form,
    )
    if not resp.ok or not isinstance(resp.data, dict):
        return SetupPlanResult(
            ok=False,
            profile=cleaned_profile,
            model=resp.model,
            auth_mode=resp.auth_mode,
            specs=env_specs,
            reason=resp.reason or "Gemini setup planning failed.",
            suggestion=resp.suggestion or "Configure Gemini auth via `orbo auth` and retry `orbo setup`.",
        )

    raw_groups = resp.data.get("groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        return SetupPlanResult(
            ok=False,
            profile=cleaned_profile,
            model=resp.model,
            auth_mode=resp.auth_mode,
            specs=env_specs,
            reason="Gemini returned no setup groups for this profile.",
            suggestion="Try rephrasing your setup request, e.g. `orbo setup workspace`.",
        )

    groups: list[SetupGroup] = []
    warnings: list[str] = []
    seen_queries: set[str] = set()
    optional_for_history: list[str] = []

    for g_raw in raw_groups:
        if not isinstance(g_raw, dict):
            continue
        g_title = str(g_raw.get("title") or "").strip() or "Recommended Tools"
        g_desc = str(g_raw.get("description") or "").strip()
        items: list[SetupSuggestion] = []
        for s_raw in g_raw.get("suggestions") or []:
            if not isinstance(s_raw, dict) or not s_raw.get("name"):
                continue
            s_name = str(s_raw["name"]).strip()
            s_query = str(s_raw.get("package_query") or s_name).strip()
            dedup_key = s_query.lower()
            if dedup_key in seen_queries:
                continue
            seen_queries.add(dedup_key)

            raw_url = s_raw.get("direct_url")
            valid_url: str | None = None
            if isinstance(raw_url, str) and raw_url.strip():
                try:
                    validate_url(raw_url.strip(), allow_http=False, allow_file=False)
                    valid_url = raw_url.strip()
                except SecurityError:
                    warnings.append(f"Dropped unsafe or invalid direct_url from suggestion '{s_name}'.")

            is_installed, inst_src = _match_installed_source(s_name, s_query, env_specs, registry)
            is_mandatory = bool(s_raw.get("mandatory", False))
            if not is_mandatory:
                optional_for_history.append(s_name)

            items.append(
                SetupSuggestion(
                    name=s_name,
                    package_query=s_query,
                    group=g_title,
                    summary=str(s_raw.get("summary") or "").strip(),
                    why_for_system=str(s_raw.get("why_for_system") or "").strip(),
                    mandatory=is_mandatory,
                    mandatory_reason=str(s_raw.get("mandatory_reason") or "").strip(),
                    pairing_group=str(s_raw.get("pairing_group") or "").strip(),
                    preferred_route=resolve_manager_alias(str(s_raw.get("preferred_route") or "").strip()) if s_raw.get("preferred_route") else "",
                    direct_url=valid_url,
                    already_installed=is_installed,
                    installed_source=inst_src,
                )
            )
        if items:
            groups.append(SetupGroup(title=g_title, description=g_desc, suggestions=items))

    groups = _cluster_and_order_groups(groups)

    if optional_for_history:
        record_setup_picks(paths, cleaned_profile, optional_for_history)

    return SetupPlanResult(
        ok=True,
        profile=cleaned_profile,
        model=resp.model,
        auth_mode=resp.auth_mode,
        overview=str(resp.data.get("overview") or "").strip(),
        specs=env_specs,
        groups=groups,
        warnings=warnings,
    )


def resolve_setup_candidates(
    suggestions: Sequence[SetupSuggestion],
    config: Config,
    specs: HardwareAndEnvSpecs | None,
    *,
    prefer: str | None = None,
    offline: bool = False,
    limit: int = 8,
    search_fn: Callable[..., tuple[list[PackageMatch], list[str]]] = search_packages,
    url_route_fn: Callable[..., tuple[list[RouteCandidate], list[str]]] = analyze_url_routes,
) -> list[tuple[SetupSuggestion, list[PackageMatch], list[str]]]:
    """Search enabled managers/registries (+ hardware wheel & direct URL routes) in parallel."""
    enabled = enabled_manager_names(config)

    def _resolve_one(sug: SetupSuggestion) -> tuple[list[PackageMatch], list[str]]:
        matches: list[PackageMatch] = []
        warns: list[str] = []

        # 1. Standard package search (local managers + catalog + GitHub/PyPI/npm/crates)
        q = sug.package_query or sug.name
        found, w = search_fn(q, config, prefer=prefer, offline=offline, limit=limit)
        matches.extend(found)
        warns.extend(w)

        # 2. Validated direct_url from Gemini (if provided and not offline)
        if sug.direct_url and not offline:
            with contextlib.suppress(Exception):
                routes, rw = url_route_fn(sug.direct_url, config, offline=False)
                warns.extend(rw)
                for r in routes:
                    if prefer and resolve_manager_alias(r.manager) != resolve_manager_alias(prefer):
                        continue
                    matches.append(
                        PackageMatch(
                            route=r,
                            display_name=sug.name,
                            description=sug.summary,
                            source="url",
                            match_score=max(70, min(97, r.score)),
                            match_reason="recommended URL route",
                            source_url=sug.direct_url,
                        )
                    )

        # 3. Hardware-matched Python library wheel route (e.g., PyTorch CUDA/ROCm/CPU)
        low_tokens = {sug.name.lower(), sug.package_query.lower()}
        if "wheel" in enabled and specs is not None and any(tok in {"torch", "pytorch"} or "pytorch" in tok for tok in low_tokens):
            pt_route = _pytorch_wheel_route(specs)
            if pt_route is not None and (not prefer or resolve_manager_alias(prefer) == "wheel"):
                matches.insert(
                    0,
                    PackageMatch(
                        route=pt_route,
                        display_name=sug.name,
                        description=pt_route.reason,
                        source="pytorch-wheel",
                        match_score=105,
                        match_reason=f"hardware-matched ({pt_route.metadata.get('backend', 'cpu')})",
                        verified=True,
                        source_url=str(pt_route.metadata.get("index_url") or ""),
                    ),
                )
        elif "wheel" in enabled and sug.preferred_route == "wheel" and (not prefer or resolve_manager_alias(prefer) == "wheel"):
            lib_route = RouteCandidate(
                manager="wheel",
                kind="python_lib",
                target=sug.package_query or sug.name,
                score=92,
                label=f"Python wheel in isolated venv ({sug.package_query or sug.name})",
                reason="Isolated Python venv package install (works for both libraries and CLIs).",
                package_name=sug.package_query or sug.name,
                metadata={"library_wheel": True},
            )
            matches.append(
                PackageMatch(
                    route=lib_route,
                    display_name=sug.name,
                    description=sug.summary,
                    source="wheel",
                    match_score=94,
                    match_reason="isolated Python wheel venv",
                    source_url=f"https://pypi.org/project/{sug.package_query or sug.name}/",
                )
            )

        # Deduplicate preserving best match_score per (manager, target)
        deduped: dict[tuple[str, str], PackageMatch] = {}
        for m in matches:
            key = (resolve_manager_alias(m.route.manager), m.route.target)
            prev = deduped.get(key)
            if prev is None or m.match_score > prev.match_score:
                deduped[key] = m
        ordered = sorted(
            deduped.values(),
            key=lambda m: (-m.match_score, -int(m.verified), m.display_name.lower()),
        )
        return ordered[: max(limit, 1)], warns

    out: dict[int, tuple[SetupSuggestion, list[PackageMatch], list[str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, len(suggestions)))) as pool:
        fut_map = {pool.submit(_resolve_one, sug): idx for idx, sug in enumerate(suggestions)}
        for fut in concurrent.futures.as_completed(fut_map):
            idx = fut_map[fut]
            sug = suggestions[idx]
            try:
                m, w = fut.result()
            except Exception as exc:
                m, w = [], [f"Search failed for '{sug.name}': {exc}"]
            out[idx] = (sug, m, w)

    return [out[i] for i in range(len(suggestions))]
