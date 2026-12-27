"""Shared data models for orbo."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class DetectedFile:
    """Result of inspecting a local file or directory."""

    path: str
    kind: str  # appimage, deb, rpm, flatpak, flatpakbundle, flatpakref, snap, wheel, pyz, node_pkg, archive, binary, script, python_dir, node_dir, source_dir, unsupported, unknown
    mime_hint: str = ""
    extension: str = ""
    arch: str | None = None
    inferred_name: str = ""
    version: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RouteCandidate:
    """One possible installation route scored for a target."""

    manager: str
    kind: str  # manager_pkg, download_file, local_file
    target: str
    score: int
    label: str
    reason: str
    package_name: str | None = None
    version: str | None = None
    checksum_url: str | None = None
    checksum_sha256: str | None = None
    requires_sudo: bool = False
    requires_script_consent: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TrackedFile:
    """Single filesystem artifact recorded for integrity checking."""

    path: str
    kind: str  # binary, appimage, symlink, desktop, package_file, library, asset, script, venv_bin
    sha256: str | None = None
    size: int | None = None
    mode: int | None = None
    symlink_target: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TrackedInstall:
    """An installation tracked in orbo's registry."""

    id: str
    name: str
    version: str | None
    manager: str
    install_kind: str  # appimage, deb, rpm_extracted, flatpak, snap, archive, binary, wheel, pyz, node_pkg, script, apt, uv, npm, pipx, brew, cargo, pixi, nix
    source: str
    source_url: str | None
    package_name: str | None
    install_path: str | None
    bin_paths: list[str]
    aliases: list[str]
    source_sha256: str | None
    installed_at: str
    updated_at: str
    last_verified_at: str | None = None
    last_verify_status: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    files: list[TrackedFile] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["files"] = [f.to_dict() for f in self.files]
        return data


@dataclass(slots=True)
class InstallResult:
    """Outcome of installing a file, URL, or package."""

    ok: bool
    name: str = ""
    version: str | None = None
    manager: str = ""
    install_id: str | None = None
    install_path: str | None = None
    bin_paths: list[str] = field(default_factory=list)
    message: str = ""
    instructions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reason: str | None = None
    suggestion: str | None = None
    dry_run: bool = False
    chosen_route: RouteCandidate | None = None
    candidates: list[RouteCandidate] = field(default_factory=list)
    tie_auto_resolved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "name": self.name,
            "version": self.version,
            "manager": self.manager,
            "install_id": self.install_id,
            "install_path": self.install_path,
            "bin_paths": list(self.bin_paths),
            "message": self.message,
            "instructions": list(self.instructions),
            "warnings": list(self.warnings),
            "reason": self.reason,
            "suggestion": self.suggestion,
            "dry_run": self.dry_run,
            "chosen_route": self.chosen_route.to_dict() if self.chosen_route else None,
            "candidates": [c.to_dict() for c in self.candidates],
            "tie_auto_resolved": self.tie_auto_resolved,
        }


@dataclass(slots=True)
class IntegrityFinding:
    """One finding from an integrity verification check."""

    severity: str  # ok, warn, fail
    code: str
    path: str | None
    message: str
    suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VerificationItem:
    """Verification result for one tracked installation."""

    install_id: str
    name: str
    manager: str
    status: str  # OK, WARN, FAIL, MISSING
    checked_at: str
    findings: list[IntegrityFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "install_id": self.install_id,
            "name": self.name,
            "manager": self.manager,
            "status": self.status,
            "checked_at": self.checked_at,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(slots=True)
class VerificationReport:
    """Aggregate report from verifying one or more tracked installations."""

    checked_at: str
    items: list[VerificationItem] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(item.status in {"OK", "WARN"} for item in self.items)

    @property
    def strict_ok(self) -> bool:
        return all(item.status == "OK" for item in self.items)

    def summary_counts(self) -> dict[str, int]:
        counts = {"OK": 0, "WARN": 0, "FAIL": 0, "MISSING": 0}
        for item in self.items:
            counts[item.status] = counts.get(item.status, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked_at": self.checked_at,
            "ok": self.ok,
            "counts": self.summary_counts(),
            "items": [item.to_dict() for item in self.items],
        }


@dataclass(slots=True)
class UpdateItem:
    """Outcome of updating one tracked installation."""

    install_id: str
    name: str
    manager: str
    status: str  # updated, up_to_date, skipped_integrity, skipped_local, failed
    old_version: str | None = None
    new_version: str | None = None
    message: str = ""
    reason: str | None = None
    suggestion: str | None = None
    verification_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ManagerStatus:
    """Runtime status and configuration of a package manager or installer."""

    name: str
    category: str  # system, ecosystem, file, container
    description: str
    installed: bool
    enabled: bool
    binary_path: str | None
    baseline: bool
    install_supported: bool
    install_hint: str
    version: str | None = None
    notes: str = ""
    install_method: str = ""  # native | binary | script | builtin | foreign_distro | manual
    requires_sudo: bool = False
    requires_script_consent: bool = False
    distro_native: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SelfInstallAction:
    """Result of one step in `orbo self-install`."""

    name: str
    action: str  # self_bin | path | install | enable | flathub
    status: str  # ok | skipped | failed | dry_run | already_ready
    message: str
    method: str = ""
    suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
