"""Best-effort package search across enabled local managers and public registries."""

from __future__ import annotations

import concurrent.futures
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .catalog import (
    BUILTIN_OFFICIAL_PACKAGES as _KNOWN_OFFICIAL_PACKAGES,
    KNOWN_MULTIWORD_PACKAGES,
    is_known_multiword_package,
    lookup_official_candidates,
)
from .config import AppPaths, Config, get_paths
from .detect import USER_AGENT, _github_release_routes, default_json_fetcher
from .managers import enabled_manager_names, resolve_manager_alias
from .models import RouteCandidate
from .security import normalize_host_arch, run_captured_cmd

CmdRunner = Callable[[list[str], int], subprocess.CompletedProcess[str]]
JsonFetcher = Callable[[str], Any]

_NORM_RE = re.compile(r"[^a-z0-9]+")
_SUFFIX_STRIP_RE = re.compile(r"[-_](?:releases|release|desktop|app|cli|bin|linux|client|official|stable|browser)$", re.IGNORECASE)
_SEARCH_CACHE_TTL_SECONDS = 300
_NON_APP_PATTERNS: tuple[tuple[re.Pattern[str], int, str], ...] = (
    (re.compile(r"\b(?:type\s+definitions?|typescript\s+(?:types|definitions)|api\s+definitions?|\.d\.ts)\b", re.IGNORECASE), 45, "type definitions only — not a standalone app"),
    (re.compile(r"\b(?:icon\s+theme|gtk3?\s+theme|cursor\s+theme|color\s+scheme)\b", re.IGNORECASE), 35, "theme package — not the application"),
    (re.compile(r"\b(?:api\s+wrapper|sdk\s+for|client\s+library|bindings?\s+for|placeholder|stub\s+package)\b", re.IGNORECASE), 25, "library/SDK/wrapper package"),
    (re.compile(r"\b(?:npm\s+packaged|mainly\s+used\s+to\s+install|wrapper\s+for\s+installing)\b", re.IGNORECASE), 35, "third-party wrapper/installer package — prefer official/native source"),
)

def _search_known_official(
    query: str,
    enabled: set[str],
    *,
    offline: bool = False,
    paths: AppPaths | None = None,
) -> tuple[list[PackageMatch], list[str]]:
    """Return verified official vendor matches for known apps (including checksummed user catalog)."""
    raw_cands, warns = lookup_official_candidates(
        query,
        enabled,
        offline=offline,
        paths=paths,
        which_fn=shutil.which,
    )
    matches: list[PackageMatch] = []
    for c in raw_cands:
        route = RouteCandidate(
            manager=c["manager"],
            kind=c["kind"],
            target=c["target"],
            score=c["route_score"],
            label=c["label"],
            reason=c["route_reason"],
            package_name=c["package_name"],
            requires_sudo=bool(c.get("requires_sudo", False)),
            metadata=dict(c.get("metadata") or {}),
        )
        matches.append(
            PackageMatch(
                route=route,
                display_name=c["display_name"],
                description=c.get("description", ""),
                source=c.get("source", "official"),
                match_score=int(c["match_score"]),
                match_reason=c.get("match_reason", "official vendor package"),
                verified=True,
                source_url=c.get("source_url"),
                metadata={"official_vendor": True},
            )
        )
    return matches, warns


def _inspect_non_app_penalty(name: str, description: str) -> tuple[int, str | None]:
    """Penalize type-definition, theme, and library-only packages so real apps rank first."""
    low_name = name.lower()
    if low_name.startswith("@types/") or low_name.endswith(("-types", "-icon-theme", "-theme")):
        return 40, "type definitions/theme package — not a standalone app"
    text = f"{name} {description}"
    for pattern, penalty, reason in _NON_APP_PATTERNS:
        if pattern.search(text):
            return penalty, reason
    return 0, None


def _cached_json_fetch(url: str, jfetch: JsonFetcher, cache_dir: Path | None) -> Any:
    """Cache api.github.com GET responses briefly to avoid unauthenticated rate limits."""
    if cache_dir is None or "api.github.com" not in url:
        return jfetch(url)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    cache_file = cache_dir / f"{digest}.json"
    now = time.time()
    try:
        if cache_file.exists():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and now - float(payload.get("ts", 0)) < _SEARCH_CACHE_TTL_SECONDS:
                return payload.get("data")
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    data = jfetch(url)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"ts": now, "data": data}), encoding="utf-8")
    except OSError:
        pass
    return data


@dataclass(slots=True)
class PackageMatch:
    """A single discovered installable package candidate for `orbo get`."""

    route: RouteCandidate
    display_name: str
    description: str = ""
    source: str = ""
    match_score: int = 0
    match_reason: str = ""
    verified: bool = False
    popularity: int = 0
    source_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "display_name": self.display_name,
            "description": self.description,
            "source": self.source,
            "manager": self.route.manager,
            "target": self.route.target,
            "package_name": self.route.package_name,
            "version": self.route.version,
            "label": self.route.label,
            "match_score": self.match_score,
            "match_reason": self.match_reason,
            "verified": self.verified,
            "popularity": self.popularity,
            "source_url": self.source_url,
            "requires_sudo": self.route.requires_sudo,
            "route": self.route.to_dict(),
        }


_default_cmd_runner = run_captured_cmd


def _norm(text: str) -> str:
    return _NORM_RE.sub("", text.lower())


def _score_name_match(query: str, *names: str) -> tuple[int, str]:
    """Compute a 0-100 relevance score comparing `query` against candidate names."""
    q = query.strip().lower()
    q_norm = _norm(q)
    best_score = 0
    best_reason = "weak match"

    for raw in names:
        if not raw:
            continue
        c = raw.strip().lower()
        c_norm = _norm(c)
        c_stripped = _SUFFIX_STRIP_RE.sub("", c).strip("-_")
        c_stripped_norm = _norm(c_stripped)
        if c == q:
            return 100, f"exact match ({raw})"
        if q_norm and c_norm == q_norm:
            score, reason = 96, f"normalized match ({raw})"
        elif c_stripped == q or (q_norm and c_stripped_norm == q_norm):
            score, reason = 93, f"base name match ({raw})"
        elif c.startswith(q) or (q_norm and c_norm.startswith(q_norm)):
            score, reason = 82, f"prefix match ({raw})"
        elif q in c or (q_norm and len(q_norm) >= 3 and q_norm in c_norm):
            score, reason = 70, f"substring match ({raw})"
        else:
            ratio = difflib.SequenceMatcher(None, q_norm or q, c_norm or c).ratio()
            score, reason = int(round(ratio * 72)), f"fuzzy match ({raw})"
        if score > best_score:
            best_score = score
            best_reason = reason
    return best_score, best_reason


def _search_flatpak(query: str, runner: CmdRunner) -> tuple[list[PackageMatch], list[str]]:
    fp = shutil.which("flatpak")
    if not fp:
        return [], []
    try:
        proc = runner([fp, "search", "--columns=application,name,description,version", query], 12)
    except (OSError, subprocess.SubprocessError) as exc:
        return [], [f"flatpak search failed: {exc}"]
    if proc.returncode != 0:
        return [], []
    matches: list[PackageMatch] = []
    for line in proc.stdout.splitlines():
        raw = line.strip()
        if not raw or raw.lower().startswith("no matches"):
            continue
        parts = raw.split("\t")
        if len(parts) < 2:
            continue
        app_id = parts[0].strip()
        display = parts[1].strip() or app_id
        desc = parts[2].strip() if len(parts) > 2 else ""
        ver = parts[3].strip() if len(parts) > 3 and parts[3].strip() else None
        if not app_id or "." not in app_id:
            continue
        tail = app_id.rsplit(".", 1)[-1]
        score, reason = _score_name_match(query, display, tail, app_id)
        penalty, non_app_note = _inspect_non_app_penalty(f"{display} {app_id}", desc)
        score = max(0, score - penalty)
        if score < 42:
            continue
        meta: dict[str, Any] = {"source_url": f"https://flathub.org/apps/{app_id}"}
        if non_app_note:
            meta["non_app_warning"] = non_app_note
        route = RouteCandidate(
            manager="flatpak",
            kind="manager_pkg",
            target=app_id,
            score=score,
            label=f"Flatpak ({app_id})",
            reason=f"Flathub package — {reason}",
            package_name=app_id,
            version=ver,
            metadata=meta,
        )
        matches.append(
            PackageMatch(
                route=route,
                display_name=display,
                description=desc,
                source="flatpak",
                match_score=score,
                match_reason=reason,
                source_url=f"https://flathub.org/apps/{app_id}",
            )
        )
    matches.sort(key=lambda m: (-m.match_score, len(m.display_name), m.display_name.lower()))
    return matches[:6], []


def _search_snap(query: str, runner: CmdRunner) -> tuple[list[PackageMatch], list[str]]:
    snap = shutil.which("snap")
    if not snap:
        return [], []
    try:
        proc = runner([snap, "find", query], 12)
    except (OSError, subprocess.SubprocessError) as exc:
        return [], [f"snap find failed: {exc}"]
    if proc.returncode != 0:
        return [], []
    matches: list[PackageMatch] = []
    lines = proc.stdout.splitlines()
    for line in lines:
        if not line.strip():
            continue
        if line.lstrip().lower().startswith("name ") and "publisher" in line.lower():
            continue
        if line.lstrip().lower().startswith("no matching snaps"):
            break
        parts = re.split(r"\s{2,}", line.strip(), maxsplit=4)
        if len(parts) < 2:
            parts = line.split(None, 4)
        if len(parts) < 2:
            continue
        name = parts[0].strip()
        ver = parts[1].strip() if len(parts) > 1 else None
        publisher = parts[2].strip() if len(parts) > 2 else ""
        summary = parts[4].strip() if len(parts) > 4 else (parts[3].strip() if len(parts) > 3 and parts[3].strip() != "-" else "")
        verified = ("✓" in publisher) or ("**" in publisher)
        score, reason = _score_name_match(query, name)
        if score < 42:
            continue
        route = RouteCandidate(
            manager="snap",
            kind="manager_pkg",
            target=name,
            score=score,
            label=f"Snap ({name})",
            reason=f"Snapcraft package — {reason}",
            package_name=name,
            version=None if ver in {"", "-"} else ver,
            requires_sudo=os.geteuid() != 0,
            metadata={"source_url": f"https://snapcraft.io/{name}"},
        )
        matches.append(
            PackageMatch(
                route=route,
                display_name=name,
                description=summary,
                source="snap",
                match_score=score + (4 if verified else 0),
                match_reason=reason,
                verified=verified,
                source_url=f"https://snapcraft.io/{name}",
            )
        )
    matches.sort(key=lambda m: (-m.match_score, -int(m.verified), len(m.display_name), m.display_name.lower()))
    return matches[:6], []


def _search_apt(query: str, runner: CmdRunner) -> tuple[list[PackageMatch], list[str]]:
    apt_cache = shutil.which("apt-cache")
    if not apt_cache:
        return [], []
    # Restrict search pattern to safe characters for apt-cache regex search.
    # Convert whitespace to hyphen/dash pattern so multi-word queries like
    # "google chrome" match Debian package names like "google-chrome-stable".
    cleaned = re.sub(r"[^a-zA-Z0-9._+\s-]", "", query).strip()
    if not cleaned:
        return [], []
    safe_term = re.sub(r"\s+", "-", cleaned)
    try:
        proc = runner([apt_cache, "search", "--names-only", "--", safe_term], 8)
    except (OSError, subprocess.SubprocessError) as exc:
        return [], [f"apt-cache search failed: {exc}"]
    if proc.returncode != 0:
        return [], []
    matches: list[PackageMatch] = []
    for line in proc.stdout.splitlines():
        if " - " not in line:
            continue
        pkg, summary = line.split(" - ", 1)
        pkg = pkg.strip()
        summary = summary.strip()
        if not pkg:
            continue
        score, reason = _score_name_match(query, pkg)
        penalty, non_app_note = _inspect_non_app_penalty(pkg, summary)
        score = max(0, score - penalty)
        if score < 55:
            continue
        meta = {"non_app_warning": non_app_note} if non_app_note else {}
        route = RouteCandidate(
            manager="apt",
            kind="manager_pkg",
            target=pkg,
            score=score,
            label=f"apt ({pkg})",
            reason=f"Ubuntu/Debian repository package — {reason}",
            package_name=pkg,
            requires_sudo=os.geteuid() != 0,
            metadata=meta,
        )
        matches.append(
            PackageMatch(
                route=route,
                display_name=pkg,
                description=summary,
                source="apt",
                match_score=score,
                match_reason=reason,
            )
        )
    matches.sort(key=lambda m: (-m.match_score, len(m.display_name), m.display_name))
    return matches[:4], []


def _search_brew(query: str, runner: CmdRunner) -> tuple[list[PackageMatch], list[str]]:
    brew = shutil.which("brew")
    if not brew:
        return [], []
    try:
        proc = runner([brew, "search", query], 10)
    except (OSError, subprocess.SubprocessError) as exc:
        return [], [f"brew search failed: {exc}"]
    if proc.returncode != 0:
        return [], []
    matches: list[PackageMatch] = []
    for line in proc.stdout.splitlines():
        tok = line.strip()
        if not tok or tok.startswith("=="):
            continue
        for name in tok.split():
            score, reason = _score_name_match(query, name)
            if score < 55:
                continue
            route = RouteCandidate(
                manager="brew",
                kind="manager_pkg",
                target=name,
                score=score,
                label=f"brew ({name})",
                reason=f"Homebrew package — {reason}",
                package_name=name,
            )
            matches.append(
                PackageMatch(
                    route=route,
                    display_name=name,
                    source="brew",
                    match_score=score,
                    match_reason=reason,
                    source_url=f"https://formulae.brew.sh/formula/{name}",
                )
            )
    return matches[:4], []


def _search_github(
    query: str,
    enabled: set[str],
    jfetch: JsonFetcher,
    cache_dir: Path | None = None,
) -> tuple[list[PackageMatch], list[str]]:
    if not (enabled & {"deb", "appimage", "flatpak", "snap", "archive", "binary", "rpm", "wheel"}):
        return [], []
    url = f"https://api.github.com/search/repositories?q={urllib.parse.quote(query)}&per_page=10"
    try:
        data = _cached_json_fetch(url, jfetch, cache_dir)
    except urllib.error.HTTPError as exc:
        code = exc.code
        try:
            exc.close()
        except Exception:
            pass
        if code == 403 and "rate limit" in str(exc).lower():
            return [], ["GitHub API rate limit reached (set GITHUB_TOKEN or GH_TOKEN to raise limit); showing results from other sources."]
        return [], [f"GitHub search unavailable: HTTP {code}"]
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return [], [f"GitHub search unavailable: {exc}"]
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return [], []

    host_arch = normalize_host_arch()
    # Rank candidate repos before making per-repo release lookups (cap at top 3 to stay fast & polite on API limits).
    scored_repos: list[tuple[int, str, dict[str, Any]]] = []
    for repo in items:
        if not isinstance(repo, dict):
            continue
        full_name = str(repo.get("full_name") or "")
        repo_name = str(repo.get("name") or "")
        owner = full_name.split("/", 1)[0] if "/" in full_name else ""
        if not full_name or not repo_name:
            continue
        s, r = _score_name_match(query, repo_name, owner)
        if s < 65:
            continue
        # Favor explicit release repos (e.g. obsidianmd/obsidian-releases) slightly over generic repos.
        release_bonus = 4 if repo_name.lower().endswith(("-releases", "-release")) else 0
        stars = int(repo.get("stargazers_count") or 0)
        star_bonus = min(6, stars // 5000)
        scored_repos.append((s + release_bonus + star_bonus, r, repo))
    scored_repos.sort(key=lambda item: (-item[0], -(item[2].get("stargazers_count") or 0)))

    matches: list[PackageMatch] = []
    warnings: list[str] = []
    for base_score, reason, repo in scored_repos[:3]:
        full_name = str(repo["full_name"])
        owner, rname = full_name.split("/", 1)
        stars = int(repo.get("stargazers_count") or 0)
        desc = str(repo.get("description") or "").strip()
        html_url = str(repo.get("html_url") or f"https://github.com/{full_name}")
        try:
            routes = _github_release_routes(
                owner,
                rname,
                None,
                host_arch=host_arch,
                json_fetcher=lambda u: _cached_json_fetch(u, jfetch, cache_dir),
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 403 and "rate limit" in str(exc).lower():
                warnings.append("GitHub API rate limit reached while fetching release assets (set GITHUB_TOKEN or GH_TOKEN to raise limit).")
                try:
                    exc.close()
                except Exception:
                    pass
                break
            try:
                exc.close()
            except Exception:
                pass
            continue
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            continue
        for route in routes:
            mgr = resolve_manager_alias(route.manager)
            if mgr not in enabled:
                continue
            route.metadata.setdefault("source_url", html_url)
            if route.manager == "appimage" and route.metadata.get("needs_fuse2"):
                route_bonus = -2 if route.score < 90 else 1
            elif route.manager in {"deb", "appimage", "flatpak"} or (route.manager == "archive" and route.score >= 90):
                route_bonus = 3
            else:
                route_bonus = 0
            matches.append(
                PackageMatch(
                    route=route,
                    display_name=f"{rname} ({route.manager})",
                    description=desc,
                    source="github",
                    match_score=base_score + route_bonus,
                    match_reason=f"GitHub {full_name} — {reason}",
                    popularity=stars,
                    source_url=html_url,
                    metadata={"repo": full_name, "stars": stars},
                )
            )
    return matches, warnings


def _search_pypi(query: str, enabled: set[str], jfetch: JsonFetcher) -> tuple[list[PackageMatch], list[str]]:
    if not (enabled & {"uv", "pipx"}):
        return [], []
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", query.strip()).strip("-")
    if not slug or " " in query.strip():
        return [], []
    url = f"https://pypi.org/pypi/{urllib.parse.quote(slug)}/json"
    try:
        data = jfetch(url)
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        return [], []
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return [], []
    info = data.get("info") if isinstance(data, dict) else None
    if not isinstance(info, dict) or not info.get("name"):
        return [], []
    pkg_name = str(info["name"])
    ver = str(info.get("version") or "") or None
    summary = str(info.get("summary") or "").strip()
    score, reason = _score_name_match(query, pkg_name)
    penalty, non_app_note = _inspect_non_app_penalty(pkg_name, summary)
    # Slightly favor native desktop packages over generic PyPI packages on bare app-name queries.
    classifiers = [str(c).lower() for c in (info.get("classifiers") or [])]
    has_console = any("environment :: console" in c for c in classifiers)
    eff_score = max(0, score - penalty - (0 if has_console else 8))
    if not has_console and not non_app_note:
        non_app_note = "no console entrypoint classifier listed (may be library-only)"
    mgr = "uv" if "uv" in enabled else "pipx"
    meta: dict[str, Any] = {"source_url": f"https://pypi.org/project/{pkg_name}/"}
    if non_app_note:
        meta["non_app_warning"] = non_app_note
    route = RouteCandidate(
        manager=mgr,
        kind="manager_pkg",
        target=pkg_name,
        score=eff_score,
        label=f"{mgr} tool install {pkg_name}",
        reason=f"PyPI package — {reason}",
        package_name=pkg_name,
        version=ver,
        metadata=meta,
    )
    return [
        PackageMatch(
            route=route,
            display_name=pkg_name,
            description=summary,
            source="pypi",
            match_score=eff_score,
            match_reason=reason,
            source_url=f"https://pypi.org/project/{pkg_name}/",
            metadata={"non_app_warning": non_app_note} if non_app_note else {},
        )
    ], []


def _npm_has_bin(pkg_name: str, jfetch: JsonFetcher) -> bool | None:
    """Return True/False whether npm package declares a CLI `bin`, or None if unavailable."""
    url = f"https://registry.npmjs.org/{urllib.parse.quote(pkg_name, safe='@')}/latest"
    try:
        meta = jfetch(url)
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None
    if "bin" in meta:
        return bool(meta.get("bin"))
    # Mock/minimal metadata without `bin` or `version` stays indeterminate.
    return False if "name" in meta else None


def _search_npm(query: str, enabled: set[str], jfetch: JsonFetcher) -> tuple[list[PackageMatch], list[str]]:
    if "npm" not in enabled:
        return [], []
    url = f"https://registry.npmjs.org/-/v1/search?text={urllib.parse.quote(query)}&size=5"
    try:
        data = jfetch(url)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return [], []
    objs = data.get("objects") if isinstance(data, dict) else None
    if not isinstance(objs, list):
        return [], []
    matches: list[PackageMatch] = []
    for obj in objs:
        pkg = obj.get("package") if isinstance(obj, dict) else None
        if not isinstance(pkg, dict) or not pkg.get("name"):
            continue
        name = str(pkg["name"])
        score, reason = _score_name_match(query, name)
        if score < 70:
            continue
        ver = str(pkg.get("version") or "") or None
        desc = str(pkg.get("description") or "").strip()
        penalty, non_app_note = _inspect_non_app_penalty(name, desc)
        if ver and ver.startswith("0.0.0-"):
            penalty = max(penalty, 35)
            if not non_app_note:
                non_app_note = "prerelease 0.0.0-* npm package — prefer official/native source"
        has_bin = _npm_has_bin(name, jfetch)
        if has_bin is False:
            penalty = max(penalty, 40)
            if not non_app_note:
                non_app_note = "no CLI binary ('bin') — library/type-definitions package only"
        eff_score = max(0, score - penalty)
        meta: dict[str, Any] = {"source_url": f"https://www.npmjs.com/package/{name}"}
        if non_app_note:
            meta["non_app_warning"] = non_app_note
        route = RouteCandidate(
            manager="npm",
            kind="manager_pkg",
            target=name,
            score=eff_score,
            label=f"npm install -g {name}",
            reason=f"npm registry package — {reason}",
            package_name=name,
            version=ver,
            metadata=meta,
        )
        matches.append(
            PackageMatch(
                route=route,
                display_name=name,
                description=desc,
                source="npm",
                match_score=eff_score,
                match_reason=reason,
                source_url=f"https://www.npmjs.com/package/{name}",
                metadata={"non_app_warning": non_app_note} if non_app_note else {},
            )
        )
    return matches[:3], []


def _search_crates(query: str, enabled: set[str], jfetch: JsonFetcher) -> tuple[list[PackageMatch], list[str]]:
    if "cargo" not in enabled:
        return [], []
    url = f"https://crates.io/api/v1/crates?q={urllib.parse.quote(query)}&per_page=5"
    try:
        data = jfetch(url)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return [], []
    crates = data.get("crates") if isinstance(data, dict) else None
    if not isinstance(crates, list):
        return [], []
    matches: list[PackageMatch] = []
    for crate in crates:
        if not isinstance(crate, dict) or not crate.get("name"):
            continue
        name = str(crate["name"])
        score, reason = _score_name_match(query, name)
        if score < 70:
            continue
        ver = str(crate.get("max_stable_version") or crate.get("newest_version") or "") or None
        desc = str(crate.get("description") or "").strip()
        route = RouteCandidate(
            manager="cargo",
            kind="manager_pkg",
            target=name,
            score=score,
            label=f"cargo install {name}",
            reason=f"crates.io package — {reason}",
            package_name=name,
            version=ver,
            metadata={"source_url": f"https://crates.io/crates/{name}"},
        )
        matches.append(
            PackageMatch(
                route=route,
                display_name=name,
                description=desc,
                source="cargo",
                match_score=score,
                match_reason=reason,
                popularity=int(crate.get("downloads") or 0),
                source_url=f"https://crates.io/crates/{name}",
            )
        )
    return matches[:3], []


def search_packages(
    query: str,
    config: Config,
    *,
    prefer: str | None = None,
    offline: bool = False,
    limit: int = 8,
    enabled_override: set[str] | None = None,
    cmd_runner: CmdRunner | None = None,
    json_fetcher: JsonFetcher | None = None,
) -> tuple[list[PackageMatch], list[str]]:
    """Search enabled package managers and public registries for `query`."""
    cleaned = query.strip()
    if not cleaned:
        return [], ["Empty package name."]

    enabled = enabled_override if enabled_override is not None else enabled_manager_names(config)
    runner = cmd_runner or _default_cmd_runner
    jfetch = json_fetcher or default_json_fetcher
    pref_mgr = resolve_manager_alias(prefer) if prefer else None
    paths_obj = get_paths()
    cache_dir = (paths_obj.cache_dir / "search_cache") if json_fetcher is None else None

    tasks: list[Callable[[], tuple[list[PackageMatch], list[str]]]] = []
    if "flatpak" in enabled:
        tasks.append(lambda: _search_flatpak(cleaned, runner))
    if "snap" in enabled:
        tasks.append(lambda: _search_snap(cleaned, runner))
    if "apt" in enabled:
        tasks.append(lambda: _search_apt(cleaned, runner))
    if "brew" in enabled:
        tasks.append(lambda: _search_brew(cleaned, runner))
    if not offline:
        tasks.append(lambda: _search_github(cleaned, enabled, jfetch, cache_dir=cache_dir))
        tasks.append(lambda: _search_pypi(cleaned, enabled, jfetch))
        tasks.append(lambda: _search_npm(cleaned, enabled, jfetch))
        tasks.append(lambda: _search_crates(cleaned, enabled, jfetch))

    raw_matches: list[PackageMatch] = []
    warnings: list[str] = []

    cat_matches, cat_warnings = _search_known_official(
        cleaned,
        enabled,
        offline=offline,
        paths=paths_obj,
    )
    raw_matches.extend(cat_matches)
    warnings.extend(cat_warnings)

    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(tasks), 6)) as pool:
            futures = [pool.submit(fn) for fn in tasks]
            for fut in concurrent.futures.as_completed(futures):
                try:
                    found, warns = fut.result()
                    raw_matches.extend(found)
                    warnings.extend(warns)
                except Exception as exc:  # pragma: no cover - defensive guard
                    warnings.append(str(exc))

    # Deduplicate by (manager, target)
    deduped: dict[tuple[str, str], PackageMatch] = {}
    for m in raw_matches:
        if pref_mgr and resolve_manager_alias(m.route.manager) != pref_mgr:
            continue
        key = (resolve_manager_alias(m.route.manager), m.route.target)
        prev = deduped.get(key)
        if prev is None or m.match_score > prev.match_score:
            deduped[key] = m

    order_index = {m: i for i, m in enumerate(config.tie_break_order)}
    results = list(deduped.values())
    results.sort(
        key=lambda m: (
            -m.match_score,
            order_index.get(resolve_manager_alias(m.route.manager), 999),
            -int(m.verified),
            -m.popularity,
            m.display_name.lower(),
        )
    )
    return results[: max(limit, 1)], warnings
