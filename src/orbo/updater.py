"""Group and individual update engine with mandatory pre-update integrity checks."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

from .config import AppPaths, Config
from .detect import analyze_url_routes
from .installers import install_from_url
from .integrity import verify_install
from .models import TrackedInstall, UpdateItem
from .registry import Registry, utc_now_iso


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
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)
    out = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode != 0:
        last = out.splitlines()[-1] if out else f"exit code {proc.returncode}"
        return False, last
    return True, out


def _update_via_manager(
    record: TrackedInstall,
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
        cmd = ["npm", "update", "-g", *(["--prefix", npm_prefix] if npm_prefix else []), pkg]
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
    repo_meta = record.metadata.get("repo")
    check_url = record.source_url
    if isinstance(repo_meta, str) and repo_meta.startswith("github:"):
        slug = repo_meta[len("github:") :]
        check_url = f"https://github.com/{slug}/releases/latest"
    if not check_url:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="skipped_local",
            old_version=record.version,
            message="Installed from a local file with no remote source URL.",
            suggestion="Pass the newer file with `orbo <new-path>` to upgrade.",
        )

    routes, warnings = analyze_url_routes(check_url, config, offline=False)
    route_mgr = "deb" if record.install_kind == "deb" else record.manager
    matching = [r for r in routes if r.manager == route_mgr]
    if not matching:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="failed",
            old_version=record.version,
            reason=warnings[0] if warnings else f"No matching '{route_mgr}' release asset found at {check_url}.",
            suggestion=f"Install manually via `orbo {check_url}`.",
        )
    candidate = matching[0]
    if candidate.version and record.version and candidate.version == record.version:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="up_to_date",
            old_version=record.version, new_version=candidate.version,
            message=f"'{record.name}' is already at latest version ({record.version}).",
        )
    if candidate.checksum_sha256 and record.source_sha256 and candidate.checksum_sha256 == record.source_sha256:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="up_to_date",
            old_version=record.version, new_version=candidate.version or record.version,
            message=f"'{record.name}' matches the latest upstream checksum.",
        )
    if dry_run:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="updated",
            old_version=record.version, new_version=candidate.version,
            message=f"[dry-run] Would upgrade '{record.name}' from {check_url} ({record.version or '?'} -> {candidate.version or 'latest'}).",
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
    )
    if not res.ok:
        return UpdateItem(
            install_id=record.id, name=record.name, manager=record.manager, status="failed",
            old_version=record.version, reason=res.reason, suggestion=res.suggestion,
        )
    return UpdateItem(
        install_id=record.id, name=record.name, manager=record.manager, status="updated",
        old_version=record.version, new_version=res.version,
        message=f"Updated '{record.name}' ({record.version or '?'} -> {res.version or 'latest'}).",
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
) -> list[UpdateItem]:
    """Run integrity verification (unless skipped) and update each target installation."""
    results: list[UpdateItem] = []

    for rec in records:
        ver_status: str | None = None
        if config.verify_before_update and not skip_verify:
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
                results.append(item)
                continue

        if rec.install_kind in {"apt", "flatpak", "snap", "uv", "pipx", "npm", "cargo", "brew", "pixi", "node_pkg"}:
            item = _update_via_manager(rec, dry_run=dry_run, no_sudo=no_sudo)
        elif rec.install_kind == "deb":
            item = _update_from_source_url(rec, paths, config, registry, dry_run=dry_run, offline=offline, no_sudo=no_sudo) if rec.source_url else _update_via_manager(rec, dry_run=dry_run, no_sudo=no_sudo)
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
            registry.record_update(item)
            if item.status == "updated" and rec.install_kind in {"apt", "flatpak", "snap", "uv", "pipx", "npm", "cargo", "brew", "pixi"}:
                registry.upsert_install(rec)
        results.append(item)
    return results
