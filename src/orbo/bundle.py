"""Portable declarative bundle export & import (`orbo export` / `orbo import`)."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .config import AppPaths, Config
from .installers import install_from_url, install_route
from .managers import enabled_manager_names, resolve_manager_alias
from .models import RouteCandidate
from .progress import get_active_session
from .registry import Registry, utc_now_iso
from .security import SecurityError, normalize_host_arch, validate_url

BUNDLE_SCHEMA_VERSION = 1

_MANAGER_PKG_ROUTES = frozenset({"apt", "flatpak", "snap", "uv", "pipx", "npm", "cargo", "brew", "pixi"})
_SAFE_METADATA_KEYS = ("pinned_version", "scope", "official_vendor")


def export_bundle(
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    include_managers: bool = True,
) -> dict[str, Any]:
    """Export tracked installations into a portable JSON lockfile/bundle (no secrets/local paths)."""
    _ = paths
    packages: list[dict[str, Any]] = []
    for rec in registry.list_installs():
        meta = rec.metadata if isinstance(rec.metadata, dict) else {}
        safe_meta = {k: meta[k] for k in _SAFE_METADATA_KEYS if k in meta and meta[k] is not None}
        entry: dict[str, Any] = {
            "name": rec.name,
            "manager": rec.manager,
            "install_kind": rec.install_kind,
            "package_name": rec.package_name or rec.name,
            "version": rec.version,
            "source_url": rec.source_url,
            "metadata": safe_meta,
        }
        if not rec.source_url and rec.manager in _MANAGER_PKG_ROUTES:
            entry["source"] = rec.package_name or rec.name
        packages.append(entry)

    bundle: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "orbo_version": __version__,
        "exported_at": utc_now_iso(),
        "host": {
            "os": f"{platform.system()} {platform.release()}".strip(),
            "arch": normalize_host_arch(),
        },
        "packages": packages,
    }
    if include_managers:
        bundle["enabled_managers"] = sorted(enabled_manager_names(config))
    return bundle


def load_bundle(path: Path, *, allow_http: bool = False) -> tuple[dict[str, Any], list[str]]:
    """Read and validate an exported orbo bundle JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Bundle file must contain a JSON object.")
    schema = data.get("schema_version")
    if schema != BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported bundle schema_version: {schema!r} (expected {BUNDLE_SCHEMA_VERSION})."
        )
    raw_pkgs = data.get("packages")
    if not isinstance(raw_pkgs, list):
        raise ValueError("Bundle file must contain a 'packages' JSON array.")

    warnings: list[str] = []
    valid_pkgs: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_pkgs, start=1):
        if not isinstance(entry, dict) or not entry.get("name"):
            warnings.append(f"Skipping invalid bundle entry #{idx} (missing 'name').")
            continue
        source_url = entry.get("source_url")
        if source_url is not None:
            url_str = str(source_url).strip()
            if url_str:
                try:
                    validate_url(url_str, allow_http=allow_http, allow_file=False)
                except SecurityError as exc:
                    raise SecurityError(
                        f"Bundle entry '{entry['name']}' has disallowed source_url '{url_str}': {exc}"
                    ) from exc
                entry = {**entry, "source_url": url_str}
            else:
                entry = {**entry, "source_url": None}
        valid_pkgs.append(entry)

    return {**data, "packages": valid_pkgs}, warnings


def import_bundle(
    bundle: dict[str, Any],
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    dry_run: bool = False,
    force: bool = False,
    prefer: str | None = None,
    pin_versions: bool = False,
    no_sudo: bool = False,
    allow_scripts: bool = False,
    allow_http: bool = False,
    offline: bool = False,
    confirm_prompter: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Install packages described in a validated bundle dict."""
    if allow_http:
        config.allow_http_download = True

    packages = list(bundle.get("packages") or [])
    total = len(packages)
    session = get_active_session()
    results: list[dict[str, Any]] = []
    installed = 0
    skipped = 0
    failed = 0
    pref_mgr = resolve_manager_alias(prefer) if prefer else None

    for idx, entry in enumerate(packages, start=1):
        name = str(entry.get("name") or "").strip()
        mgr = resolve_manager_alias(str(entry.get("manager") or ""))
        pkg_name = str(entry.get("package_name") or name).strip()
        install_kind = str(entry.get("install_kind") or "")
        version = str(entry["version"]) if entry.get("version") else None
        source_url = entry.get("source_url")
        meta = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}

        if session is not None:
            session.start_item(idx, max(1, total), name)

        if not force and registry.find_existing_by_identity(name=name, manager=mgr, package_name=pkg_name) is not None:
            skipped += 1
            results.append({
                "name": name,
                "manager": mgr,
                "status": "skipped",
                "ok": True,
                "message": f"Already tracked ('{name}' via {mgr}); pass --force to reinstall.",
            })
            if session is not None:
                session.finish_item(name, ok=True, summary="already tracked (skipped)")
            continue

        if install_kind == "shell_script" and not allow_scripts:
            skipped += 1
            results.append({
                "name": name,
                "manager": mgr,
                "status": "skipped",
                "ok": True,
                "message": f"Skipped shell script '{name}' (re-run with --allow-scripts to permit).",
            })
            if session is not None:
                session.finish_item(name, ok=True, summary="shell script skipped")
            continue

        if source_url:
            res = install_from_url(
                str(source_url),
                paths,
                config,
                registry,
                name_override=name,
                prefer=pref_mgr or (mgr if mgr else None),
                prompt_on_tie=False,
                on_tie="first",
                dry_run=dry_run,
                offline=offline,
                allow_scripts=allow_scripts,
                no_sudo=no_sudo,
                exact_version=pin_versions,
                no_auto_update=True,
                confirm_prompter=confirm_prompter,
            )
        elif (pref_mgr or mgr) in _MANAGER_PKG_ROUTES:
            target_mgr = pref_mgr or mgr
            target_spec = pkg_name
            if pin_versions and version and target_mgr == "npm":
                target_spec = f"{pkg_name}@{version}"
            elif pin_versions and version and target_mgr in {"uv", "pipx"}:
                target_spec = f"{pkg_name}=={version}"
            route_meta: dict[str, Any] = dict(meta)
            if pin_versions and version:
                route_meta["pinned_version"] = version
            route = RouteCandidate(
                manager=target_mgr,
                kind="manager_pkg",
                target=target_spec,
                score=90,
                label=f"{target_mgr} ({pkg_name})",
                reason="Imported from orbo bundle",
                package_name=pkg_name,
                version=version if pin_versions else None,
                requires_sudo=target_mgr in {"apt", "snap"},
                metadata=route_meta,
            )
            res = install_route(
                route,
                paths,
                config,
                registry,
                name_override=name,
                dry_run=dry_run,
                allow_scripts=allow_scripts,
                no_sudo=no_sudo,
                exact_version=pin_versions,
                no_auto_update=True,
                offline=offline,
                confirm_prompter=confirm_prompter,
            )
        else:
            skipped += 1
            results.append({
                "name": name,
                "manager": mgr,
                "status": "skipped",
                "ok": True,
                "message": f"Skipped local-only install '{name}' ({install_kind or mgr}) with no remote source_url; install manually from the original artifact.",
            })
            if session is not None:
                session.finish_item(name, ok=True, summary="local-only skipped")
            continue

        if res.ok:
            installed += 1
            status = "dry_run" if dry_run else "installed"
            msg = res.message.removeprefix("[dry-run] ") if dry_run else res.message
            results.append({
                "name": name,
                "manager": res.manager or mgr,
                "status": status,
                "ok": True,
                "message": msg,
                "result": res.to_dict(),
            })
            if session is not None:
                session.finish_item(name, ok=True, summary=msg)
        else:
            failed += 1
            results.append({
                "name": name,
                "manager": res.manager or mgr,
                "status": "failed",
                "ok": False,
                "reason": res.reason,
                "suggestion": res.suggestion,
                "result": res.to_dict(),
            })
            if session is not None:
                session.finish_item(name, ok=False, summary=res.reason or "failed")

    return {
        "ok": failed == 0,
        "dry_run": dry_run,
        "total": total,
        "installed": installed,
        "skipped": skipped,
        "failed": failed,
        "results": results,
    }
