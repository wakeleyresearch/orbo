"""Snapshot backups and safe rollback for orbo-managed local installations."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import AppPaths, atomic_write_json
from .models import InstallResult, TrackedFile, TrackedInstall, UpdateItem
from .registry import Registry, utc_now_iso
from .security import SecurityError, safe_name, safe_remove_managed_dir

SUPPORTED_BACKUP_KINDS = frozenset({"appimage", "binary", "archive", "rpm_extracted", "pyz", "wheel"})


@dataclass(slots=True)
class BackupSnapshot:
    """Metadata for one stored rollback snapshot under `paths.backup_dir`."""

    snapshot_id: str
    install_id: str
    name: str
    manager: str
    install_kind: str
    version: str | None
    created_at: str
    snapshot_dir: Path
    record_dict: dict[str, Any]
    backed_up_paths: dict[str, str] = field(default_factory=dict)  # role -> original path
    symlinks: list[dict[str, str]] = field(default_factory=list)  # [{path, target}]

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "install_id": self.install_id,
            "name": self.name,
            "manager": self.manager,
            "install_kind": self.install_kind,
            "version": self.version,
            "created_at": self.created_at,
            "snapshot_dir": str(self.snapshot_dir),
            "backed_up_paths": dict(self.backed_up_paths),
            "symlinks": [dict(s) for s in self.symlinks],
        }


def _is_within(path: Path, roots: tuple[Path, ...]) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    for root in roots:
        try:
            r_resolved = root.resolve()
            resolved.relative_to(r_resolved)
            return True
        except (OSError, ValueError):
            continue
    return False


def _is_strictly_within(path: Path, root: Path) -> bool:
    try:
        resolved = path.resolve()
        r_resolved = root.resolve()
        if resolved == r_resolved:
            return False
        resolved.relative_to(r_resolved)
        return True
    except (OSError, ValueError):
        return False


def _allowed_roots_for_role(role: str, paths: AppPaths) -> tuple[Path, ...]:
    if role == "desktop_entry":
        return (paths.applications_dir,)
    if role == "extracted_dir":
        return (paths.managed_apps_dir,)
    return (paths.apps_dir, paths.managed_apps_dir, paths.venvs_dir)


def _copy_entry(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir() and not src.is_symlink():
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        shutil.copytree(src, dst, symlinks=True)
    elif src.is_file() or src.is_symlink():
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if src.is_symlink():
            os.symlink(os.readlink(src), dst)
        else:
            shutil.copy2(src, dst)


def _prune_old_snapshots(app_backup_dir: Path, backup_root: Path, *, max_keep: int) -> None:
    if max_keep <= 0 or not app_backup_dir.is_dir():
        return
    snaps = sorted(
        (d for d in app_backup_dir.iterdir() if d.is_dir() and (d / "manifest.json").is_file()),
        key=lambda d: d.name,
        reverse=True,
    )
    for old_dir in snaps[max_keep:]:
        try:
            safe_remove_managed_dir(old_dir, backup_root)
        except (SecurityError, OSError):
            continue


def create_backup_snapshot(
    record: TrackedInstall,
    paths: AppPaths,
    *,
    max_keep: int = 3,
) -> BackupSnapshot | None:
    """Snapshot an existing local/managed installation before overwriting or migrating it."""
    if record.install_kind not in SUPPORTED_BACKUP_KINDS or not record.install_path:
        return None
    install_path = Path(record.install_path)
    if not install_path.exists():
        return None
    allowed_install_roots = (paths.apps_dir, paths.managed_apps_dir, paths.venvs_dir)
    if not _is_within(install_path, allowed_install_roots):
        return None

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snap_id = f"{stamp}-{uuid.uuid4().hex[:6]}"
    app_backup_dir = paths.backup_dir / safe_name(record.id)
    snap_dir = app_backup_dir / snap_id
    payload_dir = snap_dir / "payload"
    payload_dir.mkdir(parents=True, exist_ok=True)

    backed_up_paths: dict[str, str] = {}
    targets: list[tuple[str, Path]] = [("install_path", install_path)]
    ext_meta = record.metadata.get("extracted_dir") if isinstance(record.metadata, dict) else None
    if isinstance(ext_meta, str) and ext_meta:
        ext_path = Path(ext_meta)
        if ext_path.exists() and _is_strictly_within(ext_path, paths.managed_apps_dir):
            targets.append(("extracted_dir", ext_path))
    desk_meta = record.metadata.get("desktop_entry") if isinstance(record.metadata, dict) else None
    if isinstance(desk_meta, str) and desk_meta:
        desk_path = Path(desk_meta)
        if desk_path.exists() and _is_strictly_within(desk_path, paths.applications_dir):
            targets.append(("desktop_entry", desk_path))

    try:
        for role, orig in targets:
            _copy_entry(orig, payload_dir / role)
            backed_up_paths[role] = str(orig)
    except OSError:
        # Best-effort cleanup of partial snapshot directory after copy failure.
        with contextlib.suppress(SecurityError, OSError):
            safe_remove_managed_dir(snap_dir, paths.backup_dir)
        return None

    symlinks: list[dict[str, str]] = []
    for bp in record.bin_paths:
        bp_path = Path(bp)
        if bp_path.is_symlink():
            try:
                symlinks.append({"path": str(bp_path), "target": os.readlink(bp_path)})
            except OSError:
                continue

    created_at = utc_now_iso()
    record_dict = record.to_dict()
    manifest = {
        "snapshot_id": snap_id,
        "install_id": record.id,
        "name": record.name,
        "manager": record.manager,
        "install_kind": record.install_kind,
        "version": record.version,
        "created_at": created_at,
        "backed_up_paths": backed_up_paths,
        "symlinks": symlinks,
        "record": record_dict,
    }
    atomic_write_json(snap_dir / "manifest.json", manifest, mode=0o600)
    _prune_old_snapshots(app_backup_dir, paths.backup_dir, max_keep=max_keep)

    return BackupSnapshot(
        snapshot_id=snap_id,
        install_id=record.id,
        name=record.name,
        manager=record.manager,
        install_kind=record.install_kind,
        version=record.version,
        created_at=created_at,
        snapshot_dir=snap_dir,
        record_dict=record_dict,
        backed_up_paths=backed_up_paths,
        symlinks=symlinks,
    )


def _load_snapshot_manifest(manifest_path: Path) -> BackupSnapshot | None:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not data.get("snapshot_id") or not isinstance(data.get("record"), dict):
        return None
    return BackupSnapshot(
        snapshot_id=str(data["snapshot_id"]),
        install_id=str(data.get("install_id") or data["record"].get("id") or ""),
        name=str(data.get("name") or data["record"].get("name") or ""),
        manager=str(data.get("manager") or data["record"].get("manager") or ""),
        install_kind=str(data.get("install_kind") or data["record"].get("install_kind") or ""),
        version=str(data["version"]) if data.get("version") is not None else None,
        created_at=str(data.get("created_at") or ""),
        snapshot_dir=manifest_path.parent,
        record_dict=dict(data["record"]),
        backed_up_paths={str(k): str(v) for k, v in (data.get("backed_up_paths") or {}).items()},
        symlinks=[
            {"path": str(s["path"]), "target": str(s["target"])}
            for s in (data.get("symlinks") or [])
            if isinstance(s, dict) and s.get("path") and s.get("target")
        ],
    )


def list_backups(
    paths: AppPaths,
    *,
    query: str | None = None,
    registry: Registry | None = None,
) -> list[BackupSnapshot]:
    """List stored rollback snapshots newest-first, optionally filtered by query."""
    if not paths.backup_dir.is_dir():
        return []
    snapshots: list[BackupSnapshot] = []
    for app_dir in paths.backup_dir.iterdir():
        if not app_dir.is_dir() or app_dir.is_symlink():
            continue
        for snap_dir in app_dir.iterdir():
            manifest = snap_dir / "manifest.json"
            if snap_dir.is_symlink() or not manifest.is_file():
                continue
            snap = _load_snapshot_manifest(manifest)
            if snap is not None:
                snapshots.append(snap)
    snapshots.sort(key=lambda s: (s.created_at, s.snapshot_id), reverse=True)

    q = (query or "").strip().lower()
    if not q:
        return snapshots

    matched_ids: set[str] = set()
    if registry is not None:
        for score, rec, _reason in registry.match_installs(query or ""):
            if score >= 0.55:
                matched_ids.add(rec.id)

    return [
        s
        for s in snapshots
        if s.install_id.lower() == q
        or s.snapshot_id.lower() == q
        or s.name.lower() == q
        or q in s.name.lower()
        or s.install_id in matched_ids
    ]


def _tracked_file_from_dict(data: dict[str, Any]) -> TrackedFile:
    return TrackedFile(
        path=str(data["path"]),
        kind=str(data.get("kind") or "binary"),
        sha256=data.get("sha256"),
        size=data.get("size"),
        mode=data.get("mode"),
        symlink_target=data.get("symlink_target"),
    )


def _tracked_install_from_dict(data: dict[str, Any]) -> TrackedInstall:
    return TrackedInstall(
        id=str(data["id"]),
        name=str(data["name"]),
        version=data.get("version"),
        manager=str(data["manager"]),
        install_kind=str(data["install_kind"]),
        source=str(data.get("source") or ""),
        source_url=data.get("source_url"),
        package_name=data.get("package_name"),
        install_path=data.get("install_path"),
        bin_paths=[str(p) for p in (data.get("bin_paths") or [])],
        aliases=[str(a) for a in (data.get("aliases") or [])],
        source_sha256=data.get("source_sha256"),
        installed_at=str(data.get("installed_at") or utc_now_iso()),
        updated_at=utc_now_iso(),
        last_verified_at=None,
        last_verify_status=None,
        metadata=dict(data.get("metadata") or {}),
        files=[_tracked_file_from_dict(f) for f in (data.get("files") or []) if isinstance(f, dict) and f.get("path")],
    )


def restore_backup(
    snapshot: BackupSnapshot,
    paths: AppPaths,
    registry: Registry,
    *,
    dry_run: bool = False,
) -> InstallResult:
    """Safely restore a tracked installation from a stored BackupSnapshot."""
    if not _is_strictly_within(snapshot.snapshot_dir, paths.backup_dir):
        return InstallResult(
            ok=False,
            name=snapshot.name,
            manager=snapshot.manager,
            reason=f"Backup snapshot path escapes backup root: {snapshot.snapshot_dir}",
            suggestion="Refusing to restore an untrusted snapshot location.",
        )
    payload_dir = snapshot.snapshot_dir / "payload"
    if not payload_dir.is_dir():
        return InstallResult(
            ok=False,
            name=snapshot.name,
            manager=snapshot.manager,
            reason=f"Backup snapshot payload directory is missing: {payload_dir}",
            suggestion="Select another snapshot or reinstall the package.",
        )

    # Validate every restore target before modifying the filesystem.
    for role, orig_str in snapshot.backed_up_paths.items():
        orig = Path(orig_str)
        allowed_roots = _allowed_roots_for_role(role, paths)
        if not _is_within(orig, allowed_roots) or any(orig.resolve() == r.resolve() for r in allowed_roots):
            return InstallResult(
                ok=False,
                name=snapshot.name,
                manager=snapshot.manager,
                reason=f"Refusing to restore '{role}' outside allowed directory: {orig}",
                suggestion="Inspect the backup manifest before restoring.",
            )
        if not (payload_dir / role).exists() and not (payload_dir / role).is_symlink():
            return InstallResult(
                ok=False,
                name=snapshot.name,
                manager=snapshot.manager,
                reason=f"Snapshot payload is missing '{role}'.",
                suggestion="Select another snapshot or reinstall the package.",
            )

    for sym in snapshot.symlinks:
        link_path = Path(sym["path"])
        if not _is_strictly_within(link_path.parent, paths.bin_dir) and link_path.parent.resolve() != paths.bin_dir.resolve():
            return InstallResult(
                ok=False,
                name=snapshot.name,
                manager=snapshot.manager,
                reason=f"Refusing to restore symlink outside bin_dir: {link_path}",
                suggestion="Inspect the backup manifest before restoring.",
            )

    install_dest = snapshot.backed_up_paths.get("install_path")
    bin_paths = [s["path"] for s in snapshot.symlinks] or list(snapshot.record_dict.get("bin_paths") or [])
    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=snapshot.name,
            manager=snapshot.manager,
            version=snapshot.version,
            install_id=snapshot.install_id,
            install_path=install_dest,
            bin_paths=bin_paths,
            message=f"Would roll back '{snapshot.name}' to version {snapshot.version or '?'} from snapshot {snapshot.snapshot_id}.",
        )

    existing = registry.get_install(snapshot.install_id)
    old_ver = existing.version if existing else None

    for role, orig_str in snapshot.backed_up_paths.items():
        orig = Path(orig_str)
        src_entry = payload_dir / role
        allowed_roots = _allowed_roots_for_role(role, paths)
        orig.parent.mkdir(parents=True, exist_ok=True)
        if orig.is_symlink():
            orig.unlink()
        elif orig.is_dir():
            matched_root = next((r for r in allowed_roots if _is_strictly_within(orig, r)), None)
            if matched_root is None:
                raise SecurityError(f"Refusing to replace directory outside allowed roots: {orig}")
            safe_remove_managed_dir(orig, matched_root)
        _copy_entry(src_entry, orig)

    for sym in snapshot.symlinks:
        link_path = Path(sym["path"])
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        os.symlink(sym["target"], link_path)

    restored = _tracked_install_from_dict(snapshot.record_dict)
    registry.upsert_install(restored)
    registry.record_update(
        UpdateItem(
            install_id=restored.id,
            name=restored.name,
            manager=restored.manager,
            status="rolled_back",
            old_version=old_ver,
            new_version=restored.version,
            message=f"Rolled back '{restored.name}' ({old_ver or '?'} -> {restored.version or '?'}) from snapshot {snapshot.snapshot_id}.",
        )
    )
    return InstallResult(
        ok=True,
        name=restored.name,
        manager=restored.manager,
        version=restored.version,
        install_id=restored.id,
        install_path=restored.install_path,
        bin_paths=restored.bin_paths,
        message=f"Rolled back '{restored.name}' to version {restored.version or '?'} from snapshot {snapshot.snapshot_id}.",
        instructions=[f"Verify restored files with `orbo verify {restored.name}`."],
    )
