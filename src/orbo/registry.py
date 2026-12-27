"""SQLite installation registry and best-effort name matching for orbo."""

from __future__ import annotations

import contextlib
import difflib
import json
import re
import sqlite3
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import TrackedFile, TrackedInstall, UpdateItem, VerificationItem

SCHEMA_VERSION = 1

_NORM_RE = re.compile(r"[^a-z0-9]+")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_token(value: str) -> str:
    return _NORM_RE.sub("", value.lower())


def tokenize(value: str) -> set[str]:
    return {tok for tok in _NORM_RE.split(value.lower()) if tok}


class Registry:
    """Persistent registry tracking installations, files, verifications, and updates."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS installations (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    version TEXT,
                    manager TEXT NOT NULL,
                    install_kind TEXT NOT NULL,
                    source TEXT NOT NULL,
                    source_url TEXT,
                    package_name TEXT,
                    install_path TEXT,
                    bin_paths_json TEXT NOT NULL DEFAULT '[]',
                    aliases_json TEXT NOT NULL DEFAULT '[]',
                    source_sha256 TEXT,
                    installed_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_verified_at TEXT,
                    last_verify_status TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS tracked_files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    install_id TEXT NOT NULL,
                    path TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    sha256 TEXT,
                    size INTEGER,
                    mode INTEGER,
                    symlink_target TEXT,
                    FOREIGN KEY (install_id) REFERENCES installations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS verification_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    install_id TEXT NOT NULL,
                    checked_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    findings_json TEXT NOT NULL,
                    FOREIGN KEY (install_id) REFERENCES installations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS update_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    install_id TEXT NOT NULL,
                    ran_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    old_version TEXT,
                    new_version TEXT,
                    message TEXT,
                    FOREIGN KEY (install_id) REFERENCES installations(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                ("schema_version", str(SCHEMA_VERSION)),
            )

    @staticmethod
    def generate_id(name: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:24] or "app"
        return f"{slug}-{uuid.uuid4().hex[:6]}"

    def upsert_install(self, record: TrackedInstall) -> None:
        """Insert or replace an installation record and its tracked files."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO installations (
                    id, name, version, manager, install_kind, source, source_url,
                    package_name, install_path, bin_paths_json, aliases_json,
                    source_sha256, installed_at, updated_at, last_verified_at,
                    last_verify_status, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    version=excluded.version,
                    manager=excluded.manager,
                    install_kind=excluded.install_kind,
                    source=excluded.source,
                    source_url=excluded.source_url,
                    package_name=excluded.package_name,
                    install_path=excluded.install_path,
                    bin_paths_json=excluded.bin_paths_json,
                    aliases_json=excluded.aliases_json,
                    source_sha256=excluded.source_sha256,
                    updated_at=excluded.updated_at,
                    last_verified_at=excluded.last_verified_at,
                    last_verify_status=excluded.last_verify_status,
                    metadata_json=excluded.metadata_json
                """,
                (
                    record.id,
                    record.name,
                    record.version,
                    record.manager,
                    record.install_kind,
                    record.source,
                    record.source_url,
                    record.package_name,
                    record.install_path,
                    json.dumps(record.bin_paths),
                    json.dumps(record.aliases),
                    record.source_sha256,
                    record.installed_at,
                    record.updated_at,
                    record.last_verified_at,
                    record.last_verify_status,
                    json.dumps(record.metadata),
                ),
            )
            conn.execute("DELETE FROM tracked_files WHERE install_id = ?", (record.id,))
            conn.executemany(
                """
                INSERT INTO tracked_files (
                    install_id, path, kind, sha256, size, mode, symlink_target
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        record.id,
                        f.path,
                        f.kind,
                        f.sha256,
                        f.size,
                        f.mode,
                        f.symlink_target,
                    )
                    for f in record.files
                ],
            )

    def _row_to_record(self, conn: sqlite3.Connection, row: sqlite3.Row) -> TrackedInstall:
        file_rows = conn.execute(
            "SELECT path, kind, sha256, size, mode, symlink_target FROM tracked_files WHERE install_id = ? ORDER BY id",
            (row["id"],),
        ).fetchall()
        files = [
            TrackedFile(
                path=fr["path"],
                kind=fr["kind"],
                sha256=fr["sha256"],
                size=fr["size"],
                mode=fr["mode"],
                symlink_target=fr["symlink_target"],
            )
            for fr in file_rows
        ]
        return TrackedInstall(
            id=row["id"],
            name=row["name"],
            version=row["version"],
            manager=row["manager"],
            install_kind=row["install_kind"],
            source=row["source"],
            source_url=row["source_url"],
            package_name=row["package_name"],
            install_path=row["install_path"],
            bin_paths=json.loads(row["bin_paths_json"] or "[]"),
            aliases=json.loads(row["aliases_json"] or "[]"),
            source_sha256=row["source_sha256"],
            installed_at=row["installed_at"],
            updated_at=row["updated_at"],
            last_verified_at=row["last_verified_at"],
            last_verify_status=row["last_verify_status"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            files=files,
        )

    def get_install(self, install_id: str) -> TrackedInstall | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM installations WHERE id = ?", (install_id,)).fetchone()
            return self._row_to_record(conn, row) if row else None

    def find_existing_by_identity(
        self,
        *,
        name: str,
        manager: str,
        package_name: str | None = None,
    ) -> TrackedInstall | None:
        """Find an existing record matching manager + (package_name or name)."""
        target_norm = normalize_token(package_name or name)
        for rec in self.list_installs():
            if rec.manager != manager:
                continue
            if package_name and rec.package_name and rec.package_name.lower() == package_name.lower():
                return rec
            if normalize_token(rec.name) == target_norm:
                return rec
        return None

    def list_installs(self) -> list[TrackedInstall]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM installations ORDER BY lower(name), installed_at").fetchall()
            return [self._row_to_record(conn, row) for row in rows]

    def remove_install(self, install_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM installations WHERE id = ?", (install_id,))
            return cur.rowcount > 0

    def record_verification(self, item: VerificationItem) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO verification_runs (install_id, checked_at, status, findings_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    item.install_id,
                    item.checked_at,
                    item.status,
                    json.dumps([f.to_dict() for f in item.findings]),
                ),
            )
            conn.execute(
                """
                UPDATE installations
                SET last_verified_at = ?, last_verify_status = ?
                WHERE id = ?
                """,
                (item.checked_at, item.status, item.install_id),
            )

    def record_update(self, item: UpdateItem) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO update_history (install_id, ran_at, status, old_version, new_version, message)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    item.install_id,
                    utc_now_iso(),
                    item.status,
                    item.old_version,
                    item.new_version,
                    item.message,
                ),
            )

    def get_history(self, install_id: str) -> dict[str, list[dict[str, Any]]]:
        with self._connect() as conn:
            ver_rows = conn.execute(
                "SELECT checked_at, status, findings_json FROM verification_runs WHERE install_id = ? ORDER BY id DESC LIMIT 5",
                (install_id,),
            ).fetchall()
            upd_rows = conn.execute(
                "SELECT ran_at, status, old_version, new_version, message FROM update_history WHERE install_id = ? ORDER BY id DESC LIMIT 5",
                (install_id,),
            ).fetchall()
            return {
                "verifications": [
                    {
                        "checked_at": r["checked_at"],
                        "status": r["status"],
                        "findings": json.loads(r["findings_json"]),
                    }
                    for r in ver_rows
                ],
                "updates": [dict(r) for r in upd_rows],
            }

    def get_all_history(
        self,
        *,
        install_id: str | None = None,
        limit: int = 25,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return recent update and verification history across all (or one) tracked installs."""
        cap = max(1, min(int(limit), 500))
        with self._connect() as conn:
            if install_id:
                ver_rows = conn.execute(
                    """
                    SELECT v.install_id, i.name, i.manager, v.checked_at, v.status, v.findings_json
                    FROM verification_runs v
                    LEFT JOIN installations i ON i.id = v.install_id
                    WHERE v.install_id = ?
                    ORDER BY v.id DESC LIMIT ?
                    """,
                    (install_id, cap),
                ).fetchall()
                upd_rows = conn.execute(
                    """
                    SELECT u.install_id, i.name, i.manager, u.ran_at, u.status, u.old_version, u.new_version, u.message
                    FROM update_history u
                    LEFT JOIN installations i ON i.id = u.install_id
                    WHERE u.install_id = ?
                    ORDER BY u.id DESC LIMIT ?
                    """,
                    (install_id, cap),
                ).fetchall()
            else:
                ver_rows = conn.execute(
                    """
                    SELECT v.install_id, i.name, i.manager, v.checked_at, v.status, v.findings_json
                    FROM verification_runs v
                    LEFT JOIN installations i ON i.id = v.install_id
                    ORDER BY v.id DESC LIMIT ?
                    """,
                    (cap,),
                ).fetchall()
                upd_rows = conn.execute(
                    """
                    SELECT u.install_id, i.name, i.manager, u.ran_at, u.status, u.old_version, u.new_version, u.message
                    FROM update_history u
                    LEFT JOIN installations i ON i.id = u.install_id
                    ORDER BY u.id DESC LIMIT ?
                    """,
                    (cap,),
                ).fetchall()
            return {
                "verifications": [
                    {
                        "install_id": r["install_id"],
                        "name": r["name"] or r["install_id"],
                        "manager": r["manager"] or "",
                        "checked_at": r["checked_at"],
                        "status": r["status"],
                        "findings": json.loads(r["findings_json"]),
                    }
                    for r in ver_rows
                ],
                "updates": [
                    {
                        "install_id": r["install_id"],
                        "name": r["name"] or r["install_id"],
                        "manager": r["manager"] or "",
                        "ran_at": r["ran_at"],
                        "status": r["status"],
                        "old_version": r["old_version"],
                        "new_version": r["new_version"],
                        "message": r["message"],
                    }
                    for r in upd_rows
                ],
            }

    def match_installs(self, query: str) -> list[tuple[float, TrackedInstall, str]]:
        """Best-effort match a user query against tracked installations."""
        q = query.strip()
        if not q:
            return []
        q_lower = q.lower()
        q_norm = normalize_token(q)
        q_tokens = tokenize(q)
        scored: list[tuple[float, TrackedInstall, str]] = []

        for rec in self.list_installs():
            best_score = 0.0
            reason = ""

            candidates = [rec.name]
            if rec.package_name:
                candidates.append(rec.package_name)
            candidates.extend(rec.aliases)
            candidates.extend(Path(bp).name for bp in rec.bin_paths)

            if rec.id.lower() == q_lower:
                scored.append((1.0, rec, "exact id"))
                continue

            for cand in candidates:
                c_lower = cand.lower()
                c_norm = normalize_token(cand)
                if c_lower == q_lower:
                    score, r = 0.99, f"exact match ({cand})"
                elif q_norm and c_norm == q_norm:
                    score, r = 0.96, f"normalized match ({cand})"
                elif c_lower.startswith(q_lower) or (q_norm and c_norm.startswith(q_norm)):
                    score, r = 0.88, f"prefix match ({cand})"
                elif q_lower in c_lower or (q_norm and len(q_norm) >= 3 and q_norm in c_norm):
                    score, r = 0.80, f"substring match ({cand})"
                else:
                    c_tokens = tokenize(cand)
                    overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0
                    ratio = difflib.SequenceMatcher(None, q_norm or q_lower, c_norm or c_lower).ratio()
                    if overlap > 0 and overlap >= ratio:
                        score, r = 0.55 + 0.25 * overlap, f"token match ({cand})"
                    else:
                        score, r = ratio * 0.85, f"fuzzy match ({cand})"
                if score > best_score:
                    best_score = score
                    reason = r

            if best_score >= 0.52:
                scored.append((round(best_score, 4), rec, reason))

        scored.sort(key=lambda item: (-item[0], item[1].name.lower()))
        return scored
