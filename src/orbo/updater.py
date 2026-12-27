"""Group and individual update engine with mandatory pre-update integrity checks."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .config import AppPaths, Config
from .detect import JsonFetcher, analyze_url_routes, default_json_fetcher
from .installers import install_from_url, remove_tracked_install
from .integrity import verify_install
from .managers import _detect_orbo_source_dir
from .models import TrackedInstall, UpdateItem
from .pathmgr import ensure_bin_dir_in_path, ensure_manager_shell_env
from .progress import get_active_session, run_logged_subprocess
from .registry import Registry, utc_now_iso
from .security import has_libfuse2

ORBO_UPSTREAM_REPO = "wakeleyresearch/orbo"
ORBO_UPSTREAM_URL = f"https://github.com/{ORBO_UPSTREAM_REPO}"
ORBO_UPSTREAM_GIT_URL = f"{ORBO_UPSTREAM_URL}.git"

SelfCmdRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


@dataclass(slots=True)
class UpdateResolution:
    selected: list[TrackedInstall]
    ambiguous: list[tuple[float, TrackedInstall, str]]
    match_note: str | None = None
    error: str | None = None
    suggestion: str | None = None


def resolve_update_target(registry: Registry, query: str | None) -> UpdateResolution:
    """Resolve `query` to one tracked installation (best effort), or all if None."""
    all_records = registry.list_installs()
    if not query:
        return UpdateResolution(selected=all_records, ambiguous=[])
    matches = registry.match_installs(query)
    if not matches:
        return UpdateResolution(
            selected=[],
            ambiguous=[],
            error=f"No tracked installation matched '{query}'.",
            suggestion="Run `orbo list` to see installed programs managed by orbo.",
        )
    top_score, top_rec, top_reason = matches[0]
    close = [m for m in matches if top_score - m[0] <= 0.06 and m[1].id != top_rec.id]
    if close and top_score < 0.99:
        return UpdateResolution(
            selected=[],
            ambiguous=matches[:5],
            error=f"Multiple tracked installations closely match '{query}'.",
            suggestion="Specify the exact program name or ID from `orbo list`.",
        )
    note = f"Matched '{query}' -> '{top_rec.name}' ({top_reason})" if top_rec.name.lower() != query.lower() else None
    return UpdateResolution(selected=[top_rec], ambiguous=[], match_note=note)


def _sudo_prefix(no_sudo: bool = False) -> list[str] | None:
    if os.geteuid() == 0:
        return []
    if no_sudo:
        return None
    sudo = shutil.which("sudo")
    return [sudo] if sudo else None


def _run_update_cmd(cmd: list[str]) -> tuple[bool, str]:
    proc = run_logged_subprocess(cmd, timeout=300)
    out = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode != 0:
        last = out.splitlines()[-1] if out else f"exit code {proc.returncode}"
        return False, last
    return True, out


def _update_via_manager(
    record: TrackedInstall,
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool,
    no_sudo: bool,
) -> UpdateItem:
    mgr = record.manager
    pkg = record.package_name or record.name
    prefix = _sudo_prefix(no_sudo=no_sudo)

    if mgr == "apt":
        if prefix is None:
            return UpdateItem(
                install_id=record.id, name=record.name, manager=mgr, status="failed",
                old_version=record.version, reason="apt upgrade requires sudo.",
                suggestion=f"Run manually: sudo apt-get update && sudo apt-get install --only-upgrade -y {pkg}",
            )
        cmd = [*prefix, "apt-get", "install", "--only-upgrade", "-y", pkg]
    elif mgr == "flatpak":
        scope = record.metadata.get("scope", "--user")
        cmd = ["flatpak", "update", scope, "-y", pkg]
    elif mgr == "snap":
        if prefix is None:
            return UpdateItem(
                install_id=record.id, name=record.name, manager=mgr, status="failed",
                old_version=record.version, reason="snap refresh requires sudo.",
                suggestion=f"Run manually: sudo snap refresh {pkg}",
            )
        cmd = [*prefix, "snap", "refresh", pkg]
    elif mgr == "uv":
        cmd = ["uv", "tool", "upgrade", pkg]
    elif mgr == "pipx":
        cmd = ["pipx", "upgrade", pkg]
    elif mgr == "npm":
        npm_prefix = record.metadata.get("npm_prefix") or record.install_path
        # `npm install -g <pkg>@latest` upgrades across major versions (unlike `npm update -g`).
        cmd = ["npm", "install", "-g", *(["--prefix", npm_prefix] if npm_prefix else []), f"{pkg}@latest"]
    elif mgr == "cargo":
        cmd = ["cargo", "install", pkg]
    elif mgr == "brew":
        cmd = ["brew", "upgrade", pkg]
    elif mgr == "pixi":
        cmd = ["pixi", "global", "update", pkg]
    else:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=mgr, status="skipped_local",
            old_version=record.version, message="No automatic manager updater for this install type.",
        )

    if dry_run:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=mgr, status="updated",
            old_version=record.version, message=f"[dry-run] Would run: {' '.join(cmd)}",
        )

    ok, detail = _run_update_cmd(cmd)
    if not ok:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=mgr, status="failed",
            old_version=record.version, reason=detail,
            suggestion=f"Try running manually: {' '.join(cmd)}",
        )

    ensure_manager_shell_env(mgr, paths, config, dry_run=False)
    lower = detail.lower()
    if any(tok in lower for tok in ("already the newest", "nothing to do", "already up to date", "no updates", "nothing to upgrade")):
        return UpdateItem(
            install_id=record.id, name=record.name, manager=mgr, status="up_to_date",
            old_version=record.version, new_version=record.version,
            message=f"'{record.name}' is already up to date.",
        )
    record.updated_at = utc_now_iso()
    return UpdateItem(
        install_id=record.id, name=record.name, manager=mgr, status="updated",
        old_version=record.version, message=f"Updated '{record.name}' via {mgr}.",
    )


def _floating_source_url(record: TrackedInstall) -> str | None:
    """Resolve the canonical latest-checking URL for a tracked remote installation."""
    if record.metadata.get("upstream_kind") == "nodejs":
        return "https://nodejs.org/dist/latest/"
    repo_meta = record.metadata.get("repo")
    if isinstance(repo_meta, str) and repo_meta.startswith("github:"):
        slug = repo_meta[len("github:") :]
        return f"https://github.com/{slug}/releases/latest"
    src = record.source_url
    if not src:
        return None
    low = src.lower()
    if "nodejs.org/dist/" in low or low.rstrip("/") in {"https://nodejs.org", "https://www.nodejs.org"}:
        return "https://nodejs.org/dist/latest/"
    m_gh = re.match(r"^https?://(?:www\.)?github\.com/([^/]+)/([^/]+)/releases/(?:tag|download)/", src, re.IGNORECASE)
    if m_gh:
        return f"https://github.com/{m_gh.group(1)}/{m_gh.group(2)}/releases/latest"
    return src


def _update_from_source_url(
    record: TrackedInstall,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    dry_run: bool,
    offline: bool,
    no_sudo: bool,
) -> UpdateItem:
    if offline:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="skipped_local",
            old_version=record.version, message="Offline mode: skipped remote update check.",
        )
    check_url = _floating_source_url(record)
    if not check_url:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="skipped_local",
            old_version=record.version,
            message="Installed from a local file with no remote source URL.",
            suggestion="Pass the newer file with `orbo <new-path>` to upgrade.",
        )

    routes, warnings = analyze_url_routes(check_url, config, offline=False, exact_version=False)
    route_mgr = "deb" if record.install_kind == "deb" else record.manager
    matching = [r for r in routes if r.manager == route_mgr]
    migrating_from_appimage = False
    if route_mgr == "appimage" and not has_libfuse2():
        archive_routes = [r for r in routes if r.manager == "archive" and r.score >= 90]
        if archive_routes:
            matching = archive_routes
            route_mgr = "archive"
            migrating_from_appimage = True
    if not matching:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="failed",
            old_version=record.version,
            reason=warnings[0] if warnings else f"No matching '{route_mgr}' release asset found at {check_url}.",
            suggestion=f"Install manually via `orbo {check_url}`.",
        )
    candidate = matching[0]
    if not migrating_from_appimage and candidate.version and record.version and candidate.version == record.version:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="up_to_date",
            old_version=record.version, new_version=candidate.version,
            message=f"'{record.name}' is already at latest version ({record.version}).",
        )
    if not migrating_from_appimage and candidate.checksum_sha256 and record.source_sha256 and candidate.checksum_sha256 == record.source_sha256:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="up_to_date",
            old_version=record.version, new_version=candidate.version or record.version,
            message=f"'{record.name}' matches the latest upstream checksum.",
        )
    if dry_run:
        mig_note = " (migrating off FUSE2-dependent AppImage to Linux archive)" if migrating_from_appimage else ""
        return UpdateItem(
            install_id=record.id, name=record.name, manager=route_mgr, status="updated",
            old_version=record.version, new_version=candidate.version,
            message=f"[dry-run] Would upgrade '{record.name}' from {check_url} ({record.version or '?'} -> {candidate.version or 'latest'}){mig_note}.",
        )

    res = install_from_url(
        check_url,
        paths,
        config,
        registry,
        name_override=record.name,
        prefer=route_mgr,
        prompt_on_tie=False,
        no_sudo=no_sudo,
        exact_version=False,
        no_auto_update=True,
    )
    if not res.ok:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=route_mgr, status="failed",
            old_version=record.version, reason=res.reason, suggestion=res.suggestion,
        )
    if migrating_from_appimage and res.install_id and res.install_id != record.id:
        new_rec = registry.get_install(res.install_id)
        protected: set[str] = set(res.bin_paths)
        if res.install_path:
            protected.add(res.install_path)
        if new_rec:
            protected.update(tf.path for tf in new_rec.files)
        remove_tracked_install(record, registry, dry_run=False, no_sudo=no_sudo, skip_paths=protected)
    mig_suffix = " (migrated from AppImage to Linux archive — no FUSE2 needed)" if migrating_from_appimage else ""
    return UpdateItem(
        install_id=res.install_id or record.id, name=record.name, manager=route_mgr, status="updated",
        old_version=record.version, new_version=res.version,
        message=f"Updated '{record.name}' ({record.version or '?'} -> {res.version or 'latest'}){mig_suffix}.",
    )


def update_installs(
    records: list[TrackedInstall],
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    skip_verify: bool = False,
    dry_run: bool = False,
    offline: bool = False,
    no_sudo: bool = False,
    force_unpin: bool = False,
) -> list[UpdateItem]:
    """Run integrity verification (unless skipped) and update each target installation."""
    results: list[UpdateItem] = []
    session = get_active_session()
    total = len(records)

    for idx, rec in enumerate(records, start=1):
        if session is not None:
            session.start_item(idx, total, rec.name)
        ver_status: str | None = None
        if config.verify_before_update and not skip_verify:
            if session is not None:
                session.set_phase("Verifying integrity", 0.2)
            ver = verify_install(rec, config, registry, check_remote=False)
            ver_status = ver.status
            if ver.status in {"FAIL", "MISSING"}:
                first_issue = next((f.message for f in ver.findings if f.severity == "fail"), "Integrity verification failed.")
                item = UpdateItem(
                    install_id=rec.id,
                    name=rec.name,
                    manager=rec.manager,
                    status="skipped_integrity",
                    old_version=rec.version,
                    verification_status=ver_status,
                    message=f"Skipped updating '{rec.name}' because integrity check returned {ver_status}.",
                    reason=first_issue,
                    suggestion=f"Inspect with `orbo verify {rec.name}`. Reinstall from a trusted source, or override with `--skip-verify` only if you know why it changed.",
                )
                if not dry_run:
                    registry.record_update(item)
                if session is not None:
                    session.finish_item(rec.name, ok=False, summary=f"integrity {ver_status}")
                results.append(item)
                continue

        pinned_ver = rec.metadata.get("pinned_version")
        if pinned_ver and not force_unpin:
            item = UpdateItem(
                install_id=rec.id,
                name=rec.name,
                manager=rec.manager,
                status="up_to_date",
                old_version=rec.version,
                new_version=rec.version,
                verification_status=ver_status,
                message=f"'{rec.name}' is pinned at version {pinned_ver} (explicitly requested).",
                suggestion=f"Run `orbo update {rec.name} --force` to unpin and upgrade to latest.",
            )
            if session is not None:
                session.finish_item(rec.name, ok=True, summary="pinned")
            results.append(item)
            continue

        if session is not None:
            session.set_phase(f"Updating via {rec.manager}", 0.5)

        if rec.install_kind in {"apt", "flatpak", "snap", "uv", "pipx", "npm", "cargo", "brew", "pixi", "node_pkg"}:
            item = _update_via_manager(rec, paths, config, dry_run=dry_run, no_sudo=no_sudo)
        elif rec.install_kind == "deb":
            item = _update_from_source_url(rec, paths, config, registry, dry_run=dry_run, offline=offline, no_sudo=no_sudo) if rec.source_url else _update_via_manager(rec, paths, config, dry_run=dry_run, no_sudo=no_sudo)
        elif rec.source_url:
            item = _update_from_source_url(rec, paths, config, registry, dry_run=dry_run, offline=offline, no_sudo=no_sudo)
        else:
            item = UpdateItem(
                install_id=rec.id,
                name=rec.name,
                manager=rec.manager,
                status="skipped_local",
                old_version=rec.version,
                message=f"'{rec.name}' was installed from a local path with no remote URL.",
                suggestion="Pass the newer file with `orbo <new-path>` to upgrade.",
            )

        item.verification_status = ver_status
        if not dry_run:
            if force_unpin and pinned_ver and item.status == "updated":
                rec.metadata.pop("pinned_version", None)
                registry.upsert_install(rec)
            registry.record_update(item)
            if item.status == "updated" and rec.install_kind in {"apt", "flatpak", "snap", "uv", "pipx", "npm", "cargo", "brew", "pixi"}:
                registry.upsert_install(rec)
        if session is not None:
            session.finish_item(rec.name, ok=(item.status != "failed"), summary=item.status)
        results.append(item)
    return results


# --- Self-update (`orbo update self`) ---


def _parse_semver(raw: str) -> tuple[tuple[int, ...], int]:
    """Return ((major, minor, patch, ...), is_final_flag) for semver ordering."""
    cleaned = raw.strip().lstrip("vV")
    base = cleaned.split("+", 1)[0]
    if "-" in base:
        core, _pre = base.split("-", 1)
        is_final = 0
    else:
        core = base
        is_final = 1
    nums = [int(tok) for tok in re.findall(r"\d+", core)]
    return (tuple(nums) if nums else (0,)), is_final


def _is_newer_version(candidate: str, current: str) -> bool:
    cand_nums, cand_final = _parse_semver(candidate)
    curr_nums, curr_final = _parse_semver(current)
    max_len = max(len(cand_nums), len(curr_nums))
    c_pad = cand_nums + (0,) * (max_len - len(cand_nums))
    u_pad = curr_nums + (0,) * (max_len - len(curr_nums))
    if c_pad != u_pad:
        return c_pad > u_pad
    return cand_final > curr_final


def _fetch_orbo_latest_version(json_fetcher: JsonFetcher) -> tuple[str | None, str | None]:
    """Query wakeleyresearch/orbo releases/latest (fallback to tags). Returns (version, error)."""
    rel_url = f"https://api.github.com/repos/{ORBO_UPSTREAM_REPO}/releases/latest"
    try:
        rel = json_fetcher(rel_url)
        if isinstance(rel, dict) and rel.get("tag_name"):
            return str(rel["tag_name"]).lstrip("vV"), None
    except urllib.error.HTTPError as exc:
        code = exc.code
        try:
            exc.close()
        except Exception:
            pass
        if code != 404:
            return None, f"GitHub API returned HTTP {code} while checking {ORBO_UPSTREAM_REPO}."
    except Exception as exc:
        return None, f"Could not reach GitHub for {ORBO_UPSTREAM_REPO}: {exc}"

    tags_url = f"https://api.github.com/repos/{ORBO_UPSTREAM_REPO}/tags?per_page=15"
    try:
        tags = json_fetcher(tags_url)
        if isinstance(tags, list):
            ver_tags = [
                str(t.get("name") or "").lstrip("vV")
                for t in tags
                if isinstance(t, dict) and re.match(r"^v?\d+\.\d+", str(t.get("name") or ""))
            ]
            if ver_tags:
                ver_tags.sort(key=_parse_semver, reverse=True)
                return ver_tags[0], None
    except Exception as exc:
        return None, f"Could not read tags for {ORBO_UPSTREAM_REPO}: {exc}"
    return None, None


def _default_self_cmd_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return run_logged_subprocess(cmd, timeout=180)


def _read_version_from_source_dir(source_dir: Path) -> str | None:
    init_file = source_dir / "src" / "orbo" / "__init__.py"
    try:
        text = init_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    return m.group(1).strip() if m else None


def self_update_orbo(
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool = False,
    offline: bool = False,
    force: bool = False,
    json_fetcher: JsonFetcher | None = None,
    cmd_runner: SelfCmdRunner | None = None,
    source_dir_override: Path | None = None,
    use_source_dir: bool = True,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> UpdateItem:
    """Update orbo itself from https://github.com/wakeleyresearch/orbo."""
    current = __version__
    if offline:
        return UpdateItem(
            install_id="orbo-self",
            name="orbo",
            manager="self",
            status="skipped_local",
            old_version=current,
            message=f"Offline mode: skipped self-update check against {ORBO_UPSTREAM_REPO}.",
        )

    jfetch = json_fetcher or default_json_fetcher
    runner = cmd_runner or _default_self_cmd_runner
    latest_ver, fetch_err = _fetch_orbo_latest_version(jfetch)

    source_dir = source_dir_override if source_dir_override is not None else (_detect_orbo_source_dir() if use_source_dir else None)
    git_bin = which_fn("git")

    # 1. Local git checkout of orbo
    if source_dir is not None and (source_dir / ".git").exists() and git_bin:
        status_proc = runner([git_bin, "-C", str(source_dir), "status", "--porcelain"])
        if status_proc.returncode == 0 and status_proc.stdout.strip() and not force:
            return UpdateItem(
                install_id="orbo-self",
                name="orbo",
                manager="git",
                status="failed",
                old_version=current,
                new_version=latest_ver,
                reason=f"Local orbo git checkout at {source_dir} has uncommitted changes.",
                suggestion="Commit or stash local edits first, or re-run `orbo update self --force` (or pull manually from https://github.com/wakeleyresearch/orbo).",
            )

        if latest_ver and not _is_newer_version(latest_ver, current) and not force:
            # Also check whether remote main has newer commits before concluding up-to-date
            if dry_run:
                return UpdateItem(
                    install_id="orbo-self",
                    name="orbo",
                    manager="git",
                    status="up_to_date",
                    old_version=current,
                    new_version=latest_ver,
                    message=f"orbo {current} is already at the latest release ({latest_ver}) from {ORBO_UPSTREAM_REPO}.",
                )

        if dry_run:
            ver_note = f" ({current} -> {latest_ver})" if (latest_ver and _is_newer_version(latest_ver, current)) else ""
            return UpdateItem(
                install_id="orbo-self",
                name="orbo",
                manager="git",
                status="updated",
                old_version=current,
                new_version=latest_ver,
                message=f"[dry-run] Would pull latest {ORBO_UPSTREAM_REPO} into {source_dir}{ver_note} and refresh CLI launcher.",
            )

        fetch_proc = runner([git_bin, "-C", str(source_dir), "fetch", "origin", "--tags"])
        if fetch_proc.returncode != 0:
            err_line = (fetch_proc.stderr or fetch_proc.stdout or "").strip().splitlines()
            return UpdateItem(
                install_id="orbo-self",
                name="orbo",
                manager="git",
                status="failed",
                old_version=current,
                reason=err_line[-1] if err_line else "git fetch origin failed.",
                suggestion=f"Verify network/remote access to {ORBO_UPSTREAM_URL}.",
            )

        before_rev = runner([git_bin, "-C", str(source_dir), "rev-parse", "HEAD"]).stdout.strip()
        pull_proc = runner([git_bin, "-C", str(source_dir), "pull", "--ff-only", "origin", "main"])
        if pull_proc.returncode != 0:
            err_line = (pull_proc.stderr or pull_proc.stdout or "").strip().splitlines()
            return UpdateItem(
                install_id="orbo-self",
                name="orbo",
                manager="git",
                status="failed",
                old_version=current,
                reason=err_line[-1] if err_line else "git pull --ff-only origin main failed.",
                suggestion=f"Resolve local branch divergence in {source_dir} or reinstall with `uv tool install --force git+{ORBO_UPSTREAM_GIT_URL}`.",
            )

        after_rev = runner([git_bin, "-C", str(source_dir), "rev-parse", "HEAD"]).stdout.strip()
        new_ver = _read_version_from_source_dir(source_dir) or latest_ver or current

        # Refresh editable CLI tool install if uv/pipx is present
        uv_bin = which_fn("uv")
        pipx_bin = which_fn("pipx")
        if uv_bin:
            runner([uv_bin, "tool", "install", "--editable", str(source_dir), "--force"])
        elif pipx_bin:
            runner([pipx_bin, "install", "--editable", str(source_dir), "--force"])
        ensure_bin_dir_in_path(paths.bin_dir, dry_run=False, auto_modify=config.auto_add_path)

        if before_rev and after_rev and before_rev == after_rev and not force:
            return UpdateItem(
                install_id="orbo-self",
                name="orbo",
                manager="git",
                status="up_to_date",
                old_version=current,
                new_version=new_ver,
                message=f"orbo {current} is already up to date with {ORBO_UPSTREAM_REPO} ({after_rev[:7]}).",
            )
        return UpdateItem(
            install_id="orbo-self",
            name="orbo",
            manager="git",
            status="updated",
            old_version=current,
            new_version=new_ver,
            message=f"Updated orbo from {ORBO_UPSTREAM_REPO} ({current} -> {new_ver}).",
        )

    # 2. Standalone package/tool installation (uv tool / pipx / pip --user)
    if fetch_err and not force:
        return UpdateItem(
            install_id="orbo-self",
            name="orbo",
            manager="self",
            status="failed",
            old_version=current,
            reason=fetch_err,
            suggestion=f"Check network access or run `orbo update self --force` to reinstall directly from {ORBO_UPSTREAM_GIT_URL}.",
        )

    if latest_ver and not _is_newer_version(latest_ver, current) and not force:
        return UpdateItem(
            install_id="orbo-self",
            name="orbo",
            manager="self",
            status="up_to_date",
            old_version=current,
            new_version=latest_ver,
            message=f"orbo {current} is already at the latest version ({latest_ver}) from {ORBO_UPSTREAM_REPO}.",
        )

    git_spec = f"git+{ORBO_UPSTREAM_GIT_URL}"
    uv_bin = which_fn("uv")
    pipx_bin = which_fn("pipx")
    if uv_bin:
        mgr = "uv"
        cmd = [uv_bin, "tool", "install", "--force", "--upgrade", git_spec]
    elif pipx_bin:
        mgr = "pipx"
        cmd = [pipx_bin, "install", "--force", git_spec]
    else:
        mgr = "pip"
        cmd = [sys.executable, "-m", "pip", "install", "--user", "--upgrade", git_spec]

    if dry_run:
        return UpdateItem(
            install_id="orbo-self",
            name="orbo",
            manager=mgr,
            status="updated",
            old_version=current,
            new_version=latest_ver or "latest",
            message=f"[dry-run] Would upgrade orbo ({current} -> {latest_ver or 'latest'}) via: {' '.join(cmd)}",
        )

    proc = runner(cmd)
    if proc.returncode != 0:
        err_line = (proc.stderr or proc.stdout or "").strip().splitlines()
        return UpdateItem(
            install_id="orbo-self",
            name="orbo",
            manager=mgr,
            status="failed",
            old_version=current,
            reason=err_line[-1] if err_line else f"exit code {proc.returncode}",
            suggestion=f"Try running manually: {' '.join(cmd)}",
        )

    ensure_bin_dir_in_path(paths.bin_dir, dry_run=False, auto_modify=config.auto_add_path)
    return UpdateItem(
        install_id="orbo-self",
        name="orbo",
        manager=mgr,
        status="updated",
        old_version=current,
        new_version=latest_ver or "latest",
        message=f"Updated orbo ({current} -> {latest_ver or 'latest'}) from {ORBO_UPSTREAM_REPO} via {mgr}.",
    )
