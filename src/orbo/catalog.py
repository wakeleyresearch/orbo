"""Official Linux vendor package catalog with optional SHA-256-verified user overrides."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable

from .config import AppPaths
from .security import SecurityError, normalize_host_arch, sha256_file, validate_url

# Verified official direct-download / Flathub / Snap vendor entries for widely used
# desktop apps absent from stock distro repositories (HTTPS-only, arch-checked).
BUILTIN_OFFICIAL_PACKAGES: tuple[dict[str, Any], ...] = (
    {
        "canonical": "google-chrome",
        "aliases": ("google chrome", "google-chrome", "google-chrome-stable", "chrome browser"),
        "display_name": "Google Chrome",
        "description": "Official Google Chrome web browser (.deb auto-configures Google's apt repository for updates).",
        "source_url": "https://www.google.com/chrome/",
        "deb_urls": {
            "x86_64": "https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb",
        },
        "flatpak_id": "com.google.Chrome",
    },
    {
        "canonical": "google-chrome-beta",
        "aliases": ("google chrome beta", "google-chrome-beta", "chrome beta"),
        "display_name": "Google Chrome Beta",
        "description": "Official Google Chrome Beta web browser (.deb auto-configures Google's apt repository).",
        "source_url": "https://www.google.com/chrome/beta/",
        "deb_urls": {
            "x86_64": "https://dl.google.com/linux/direct/google-chrome-beta_current_amd64.deb",
        },
    },
    {
        "canonical": "google-chrome-unstable",
        "aliases": ("google chrome dev", "google chrome unstable", "google-chrome-unstable", "chrome dev"),
        "display_name": "Google Chrome Dev",
        "description": "Official Google Chrome Dev (unstable) web browser (.deb auto-configures Google's apt repository).",
        "source_url": "https://www.google.com/chrome/dev/",
        "deb_urls": {
            "x86_64": "https://dl.google.com/linux/direct/google-chrome-unstable_current_amd64.deb",
        },
    },
    {
        "canonical": "visual-studio-code",
        "aliases": ("visual studio code", "vs code", "vscode", "visual-studio-code"),
        "display_name": "Visual Studio Code",
        "description": "Official Microsoft Visual Studio Code editor (.deb configures Microsoft's apt repository).",
        "source_url": "https://code.visualstudio.com/",
        "deb_urls": {
            "x86_64": "https://code.visualstudio.com/sha/download?build=stable&os=linux-deb-x64",
            "aarch64": "https://code.visualstudio.com/sha/download?build=stable&os=linux-deb-arm64",
        },
        "flatpak_id": "com.visualstudio.code",
    },
    {
        "canonical": "brave-browser",
        "aliases": ("brave", "brave browser", "brave-browser"),
        "display_name": "Brave Browser",
        "description": "Official Brave privacy-focused web browser.",
        "source_url": "https://brave.com/linux/",
        "flatpak_id": "com.brave.Browser",
        "snap_pkg": "brave",
    },
    {
        "canonical": "signal-desktop",
        "aliases": ("signal", "signal desktop", "signal-desktop"),
        "display_name": "Signal Desktop",
        "description": "Official Signal encrypted messaging desktop client.",
        "source_url": "https://signal.org/download/linux/",
        "flatpak_id": "org.signal.Signal",
    },
    {
        "canonical": "discord",
        "aliases": ("discord", "discord desktop"),
        "display_name": "Discord",
        "description": "Official Discord desktop client.",
        "source_url": "https://discord.com/download",
        "deb_urls": {
            "x86_64": "https://discord.com/api/download?platform=linux&format=deb",
        },
        "flatpak_id": "com.discordapp.Discord",
    },
    {
        "canonical": "slack",
        "aliases": ("slack", "slack desktop"),
        "display_name": "Slack",
        "description": "Official Slack desktop messaging client.",
        "source_url": "https://slack.com/downloads/linux",
        "flatpak_id": "com.slack.Slack",
        "snap_pkg": "slack",
    },
    {
        "canonical": "spotify",
        "aliases": ("spotify", "spotify client"),
        "display_name": "Spotify",
        "description": "Official Spotify desktop music client.",
        "source_url": "https://www.spotify.com/download/linux/",
        "flatpak_id": "com.spotify.Client",
        "snap_pkg": "spotify",
    },
    {
        "canonical": "zoom",
        "aliases": ("zoom", "zoom workplace", "zoom-client"),
        "display_name": "Zoom Workplace",
        "description": "Official Zoom video conferencing desktop client.",
        "source_url": "https://zoom.us/download",
        "deb_urls": {
            "x86_64": "https://zoom.us/client/latest/zoom_amd64.deb",
        },
        "flatpak_id": "us.zoom.Zoom",
    },
    {
        "canonical": "1password",
        "aliases": ("1password", "1password desktop"),
        "display_name": "1Password",
        "description": "Official 1Password desktop password manager (.deb configures 1Password's apt repository).",
        "source_url": "https://1password.com/downloads/linux/",
        "deb_urls": {
            "x86_64": "https://downloads.1password.com/linux/debian/amd64/stable/1password-latest.deb",
        },
    },
    {
        "canonical": "microsoft-edge",
        "aliases": ("microsoft edge", "edge browser", "microsoft-edge"),
        "display_name": "Microsoft Edge",
        "description": "Official Microsoft Edge web browser.",
        "source_url": "https://www.microsoft.com/edge",
        "flatpak_id": "com.microsoft.Edge",
    },
    {
        "canonical": "obs-studio",
        "aliases": ("obs studio", "obs-studio"),
        "display_name": "OBS Studio",
        "description": "Open Broadcaster Software for video recording and live streaming.",
        "source_url": "https://obsproject.com/",
        "flatpak_id": "com.obsproject.Studio",
    },
    {
        "canonical": "marktext",
        "aliases": ("marktext", "mark text"),
        "display_name": "MarkText",
        "description": "Open-source Markdown editor.",
        "source_url": "https://github.com/marktext/marktext",
        "flatpak_id": "com.github.marktext.marktext",
    },
    {
        "canonical": "sublime-text",
        "aliases": ("sublime text", "sublime-text"),
        "display_name": "Sublime Text",
        "description": "Official Sublime Text code editor.",
        "source_url": "https://www.sublimetext.com/",
        "flatpak_id": "com.sublimetext.three",
        "snap_pkg": "sublime-text",
    },
)

_BASE_MULTIWORD_NAMES = (
    "google chrome",
    "chrome browser",
    "visual studio code",
    "vs code",
    "sublime text",
    "brave browser",
    "tor browser",
    "libreoffice writer",
    "libreoffice calc",
    "libreoffice impress",
    "android studio",
    "github desktop",
    "docker desktop",
    "jetbrains toolbox",
    "postman desktop",
    "obs studio",
    "microsoft edge",
)

KNOWN_MULTIWORD_PACKAGES: frozenset[str] = frozenset(
    {
        *_BASE_MULTIWORD_NAMES,
        *(
            alias.lower()
            for entry in BUILTIN_OFFICIAL_PACKAGES
            for alias in entry.get("aliases", ())
            if " " in alias
        ),
    }
)

_NORM_RE = re.compile(r"[^a-z0-9]+")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _norm(text: str) -> str:
    return _NORM_RE.sub("", text.lower())


def is_known_multiword_package(phrase: str) -> bool:
    """Return True if `phrase` matches a known multi-word desktop application name."""
    norm = re.sub(r"\s+", " ", phrase.strip().lower())
    if norm in KNOWN_MULTIWORD_PACKAGES:
        return True
    for entry in BUILTIN_OFFICIAL_PACKAGES:
        if norm in (a.lower() for a in entry.get("aliases", ())):
            return True
    return False


def _validate_catalog_entry(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw, dict):
        return None, "non-object entry skipped"
    canonical = str(raw.get("canonical") or "").strip()
    display_name = str(raw.get("display_name") or canonical).strip()
    if not canonical or not display_name:
        return None, "missing canonical/display_name"

    raw_aliases = raw.get("aliases") or [canonical]
    if not isinstance(raw_aliases, list):
        return None, f"entry '{canonical}': aliases must be a list"
    aliases = tuple(str(a).strip().lower() for a in raw_aliases if str(a).strip())
    if canonical.lower() not in aliases:
        aliases = (canonical.lower(), *aliases)

    source_url = raw.get("source_url")
    if source_url is not None:
        source_url = str(source_url).strip()
        if source_url:
            try:
                validate_url(source_url, allow_http=False, allow_file=False)
            except SecurityError as exc:
                return None, f"entry '{canonical}': rejected source_url ({exc})"
        else:
            source_url = None

    deb_urls: dict[str, str] = {}
    raw_debs = raw.get("deb_urls")
    if raw_debs is not None:
        if not isinstance(raw_debs, dict):
            return None, f"entry '{canonical}': deb_urls must be an object"
        for arch, url in raw_debs.items():
            url_str = str(url).strip()
            try:
                validate_url(url_str, allow_http=False, allow_file=False)
            except SecurityError as exc:
                return None, f"entry '{canonical}': rejected deb_url for {arch} ({exc})"
            deb_urls[str(arch).strip().lower()] = url_str

    entry: dict[str, Any] = {
        "canonical": canonical,
        "aliases": aliases,
        "display_name": display_name,
        "description": str(raw.get("description") or "").strip(),
        "source_url": source_url,
        "deb_urls": deb_urls,
    }
    if raw.get("flatpak_id"):
        entry["flatpak_id"] = str(raw["flatpak_id"]).strip()
    if raw.get("snap_pkg"):
        entry["snap_pkg"] = str(raw["snap_pkg"]).strip()
    return entry, None


def load_user_catalog(paths: AppPaths) -> tuple[list[dict[str, Any]], list[str]]:
    """Load an optional SHA-256 checksummed user catalog from `<config_dir>/catalog.json`."""
    catalog_path = paths.config_dir / "catalog.json"
    checksum_path = paths.config_dir / "catalog.json.sha256"
    if not catalog_path.exists():
        return [], []
    if not checksum_path.exists():
        return [], [
            f"Ignored user catalog {catalog_path}: missing required SHA-256 sidecar {checksum_path.name}."
        ]
    try:
        raw_sum = checksum_path.read_text(encoding="utf-8").strip().split()
    except OSError as exc:
        return [], [f"Ignored user catalog {catalog_path}: could not read checksum file ({exc})."]
    expected_sha = raw_sum[0].lower() if raw_sum else ""
    if not _SHA256_HEX_RE.match(expected_sha):
        return [], [f"Ignored user catalog {catalog_path}: invalid SHA-256 checksum format in {checksum_path.name}."]
    try:
        actual_sha = sha256_file(catalog_path)
    except OSError as exc:
        return [], [f"Ignored user catalog {catalog_path}: could not hash file ({exc})."]
    if actual_sha != expected_sha:
        return [], [
            f"Ignored user catalog {catalog_path}: SHA-256 mismatch (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)."
        ]

    try:
        data = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [], [f"Ignored user catalog {catalog_path}: invalid JSON ({exc})."]

    raw_entries = data.get("packages") if isinstance(data, dict) else data
    if not isinstance(raw_entries, list):
        return [], [f"Ignored user catalog {catalog_path}: expected a JSON array or {{\"packages\": [...]}}."]

    validated: list[dict[str, Any]] = []
    warnings: list[str] = []
    for raw in raw_entries:
        entry, warn = _validate_catalog_entry(raw)
        if warn:
            warnings.append(f"User catalog: {warn}")
        if entry is not None:
            validated.append(entry)
    return validated, warnings


def lookup_official_candidates(
    query: str,
    enabled: set[str],
    *,
    offline: bool = False,
    paths: AppPaths | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return structured official vendor candidate specs matching `query`."""
    norm = re.sub(r"\s+", " ", query.strip().lower())
    norm_compact = _norm(norm)
    host_arch = normalize_host_arch()

    entries: list[dict[str, Any]] = list(BUILTIN_OFFICIAL_PACKAGES)
    warnings: list[str] = []
    if paths is not None:
        user_entries, user_warnings = load_user_catalog(paths)
        entries.extend(user_entries)
        warnings.extend(user_warnings)

    candidates: list[dict[str, Any]] = []
    seen_targets: set[tuple[str, str]] = set()
    for entry in entries:
        aliases = tuple(a.lower() for a in entry.get("aliases", ()))
        alias_norms = {_norm(a) for a in aliases}
        if norm not in aliases and norm_compact not in alias_norms:
            continue

        deb_url = (entry.get("deb_urls") or {}).get(host_arch)
        if deb_url and not offline and "deb" in enabled:
            key = ("deb", deb_url)
            if key not in seen_targets:
                seen_targets.add(key)
                asset_name = deb_url.rsplit("/", 1)[-1].split("?", 1)[0]
                if not asset_name.endswith(".deb"):
                    asset_name = f"{entry['canonical']}.deb"
                candidates.append({
                    "manager": "deb",
                    "kind": "download_file",
                    "target": deb_url,
                    "route_score": 99,
                    "label": f"Official {entry['display_name']} .deb ({asset_name})",
                    "route_reason": "Official vendor Debian package (sets up vendor apt repo for auto-updates).",
                    "package_name": entry["canonical"],
                    "requires_sudo": os.geteuid() != 0,
                    "display_name": entry["display_name"],
                    "description": entry.get("description", ""),
                    "source": "official",
                    "match_score": 102,
                    "match_reason": "official vendor package",
                    "source_url": deb_url,
                    "metadata": {"source_url": entry.get("source_url"), "official_vendor": True},
                })

        fp_id = entry.get("flatpak_id")
        if fp_id and "flatpak" in enabled and which_fn("flatpak"):
            key = ("flatpak", fp_id)
            if key not in seen_targets:
                seen_targets.add(key)
                candidates.append({
                    "manager": "flatpak",
                    "kind": "manager_pkg",
                    "target": fp_id,
                    "route_score": 96,
                    "label": f"Flatpak ({fp_id})",
                    "route_reason": "Official Flathub package (sandboxed user-space install).",
                    "package_name": fp_id,
                    "requires_sudo": False,
                    "display_name": entry["display_name"],
                    "description": entry.get("description", ""),
                    "source": "flatpak",
                    "match_score": 99,
                    "match_reason": "official Flathub package",
                    "source_url": f"https://flathub.org/apps/{fp_id}",
                    "metadata": {"official_vendor": True},
                })

        snap_pkg = entry.get("snap_pkg")
        if snap_pkg and "snap" in enabled and which_fn("snap"):
            key = ("snap", snap_pkg)
            if key not in seen_targets:
                seen_targets.add(key)
                candidates.append({
                    "manager": "snap",
                    "kind": "manager_pkg",
                    "target": snap_pkg,
                    "route_score": 93,
                    "label": f"Snap ({snap_pkg})",
                    "route_reason": "Official Snap package.",
                    "package_name": snap_pkg,
                    "requires_sudo": os.geteuid() != 0,
                    "display_name": entry["display_name"],
                    "description": entry.get("description", ""),
                    "source": "snap",
                    "match_score": 96,
                    "match_reason": "official Snap package",
                    "source_url": f"https://snapcraft.io/{snap_pkg}",
                    "metadata": {"official_vendor": True},
                })
    return candidates, warnings
