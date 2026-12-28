"""Standalone integrity verification component for orbo-managed installations."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

from .config import Config
from .detect import analyze_url_routes
from .models import IntegrityFinding, TrackedInstall, VerificationItem, VerificationReport
from .registry import Registry, utc_now_iso
from .security import SecurityError, inspect_permissions, sha256_file, validate_url


def _severity_to_status(findings: list[IntegrityFinding], *, has_missing: bool = False) -> str:
    missing_codes = {"missing_file", "dangling_symlink", "pm_missing"}
    if any(f.severity == "fail" for f in findings):
        return (
            "MISSING"
            if has_missing and all(f.code in missing_codes for f in findings if f.severity == "fail")
            else "FAIL"
        )
    if any(f.severity == "warn" for f in findings):
        return "WARN"
    return "OK"


def _verify_tracked_files(record: TrackedInstall, findings: list[IntegrityFinding]) -> bool:
    """Verify existence, SHA-256, size, permissions, and symlink targets."""
    has_missing = False
    for tf in record.files:
        path = Path(tf.path)
        if tf.kind == "symlink":
            if not path.exists() and not path.is_symlink():
                has_missing = True
                findings.append(
                    IntegrityFinding(
                        severity="fail",
                        code="missing_file",
                        path=tf.path,
                        message=f"Tracked symlink is missing: {tf.path}",
                        suggestion=f"Reinstall '{record.name}' or run `orbo remove {record.name}`.",
                    )
                )
                continue
            if not path.is_symlink():
                findings.append(
                    IntegrityFinding(
                        severity="fail",
                        code="symlink_replaced",
                        path=tf.path,
                        message=f"Tracked symlink was replaced with a regular file/directory: {tf.path}",
                        suggestion="Investigate unexpected replacement before updating.",
                    )
                )
                continue
            actual_target = os.readlink(path)
            if tf.symlink_target and actual_target != tf.symlink_target:
                findings.append(
                    IntegrityFinding(
                        severity="fail",
                        code="symlink_target_changed",
                        path=tf.path,
                        message=f"Symlink target changed: expected {tf.symlink_target}, got {actual_target}",
                        suggestion="Do not update until you verify who modified this symlink.",
                    )
                )
            elif not path.exists():
                has_missing = True
                findings.append(
                    IntegrityFinding(
                        severity="fail",
                        code="dangling_symlink",
                        path=tf.path,
                        message=f"Symlink target does not exist: {tf.path} -> {actual_target}",
                        suggestion=f"Reinstall '{record.name}'.",
                    )
                )
            continue

        if not path.exists():
            has_missing = True
            findings.append(
                IntegrityFinding(
                    severity="fail",
                    code="missing_file",
                    path=tf.path,
                    message=f"Tracked file is missing: {tf.path}",
                    suggestion=f"Reinstall '{record.name}' or remove stale record with `orbo remove {record.name}`.",
                )
            )
            continue

        try:
            st = path.lstat()
        except OSError as exc:
            findings.append(
                IntegrityFinding(
                    severity="fail",
                    code="stat_error",
                    path=tf.path,
                    message=f"Cannot stat tracked file {tf.path}: {exc}",
                )
            )
            continue

        if stat.S_ISLNK(st.st_mode):
            findings.append(
                IntegrityFinding(
                    severity="fail",
                    code="file_replaced_with_symlink",
                    path=tf.path,
                    message=f"Regular tracked file was replaced with a symlink: {tf.path}",
                    suggestion="Investigate potential tampering before updating.",
                )
            )
            continue

        if tf.size is not None and st.st_size != tf.size:
            findings.append(
                IntegrityFinding(
                    severity="fail",
                    code="size_mismatch",
                    path=tf.path,
                    message=f"File size changed: expected {tf.size} bytes, got {st.st_size} bytes.",
                    suggestion=f"Possible tampering or out-of-band update; verify source before running `orbo update {record.name}`.",
                )
            )

        if tf.sha256:
            actual_sha = sha256_file(path)
            if actual_sha != tf.sha256:
                findings.append(
                    IntegrityFinding(
                        severity="fail",
                        code="sha256_mismatch",
                        path=tf.path,
                        message=f"SHA-256 mismatch: expected {tf.sha256[:16]}..., got {actual_sha[:16]}...",
                        suggestion="Hold off on updating! Re-verify or reinstall from a trusted source.",
                    )
                )

        perm_warnings = inspect_permissions(path)
        for pw in perm_warnings:
            sev = "fail" if ("setuid" in pw or "setgid" in pw or "world-writable" in pw) else "warn"
            findings.append(
                IntegrityFinding(
                    severity=sev,
                    code="unsafe_permissions",
                    path=tf.path,
                    message=f"Unsafe file permissions: {pw}.",
                    suggestion=f"Fix permissions (e.g., `chmod 0755 {tf.path}`) or reinstall.",
                )
            )

        if tf.mode is not None:
            actual_mode = stat.S_IMODE(st.st_mode)
            if actual_mode != tf.mode and not perm_warnings:
                findings.append(
                    IntegrityFinding(
                        severity="warn",
                        code="mode_changed",
                        path=tf.path,
                        message=f"File permissions changed from {oct(tf.mode)} to {oct(actual_mode)}.",
                        suggestion="Confirm the permission change was intentional.",
                    )
                )
    return has_missing


def _verify_package_manager(record: TrackedInstall, findings: list[IntegrityFinding]) -> bool:
    """Run native verification checks for package-manager-backed installs."""
    pkg = record.package_name or record.name
    mgr = record.manager
    has_missing = False

    if mgr == "apt" and shutil.which("dpkg"):
        status_proc = subprocess.run(["dpkg-query", "-W", "-f=${Status}", "--", pkg], check=False, capture_output=True, text=True, timeout=10)
        if status_proc.returncode != 0 or "installed" not in status_proc.stdout.lower():
            has_missing = True
            findings.append(
                IntegrityFinding(
                    severity="fail",
                    code="pm_missing",
                    path=None,
                    message=f"Debian package '{pkg}' is not currently installed.",
                    suggestion=f"Reinstall or run `orbo remove {record.name}`.",
                )
            )
            return has_missing
        ver_proc = subprocess.run(["dpkg", "-V", "--", pkg], check=False, capture_output=True, text=True, timeout=15)
        # dpkg -V outputs lines for changed files (empty stdout means intact)
        lines = [ln.strip() for ln in ver_proc.stdout.splitlines() if ln.strip()]
        # Ignore config files marked with 'c' unless binary files changed
        suspicious = [ln for ln in lines if " c " not in ln]
        if suspicious:
            findings.append(
                IntegrityFinding(
                    severity="fail",
                    code="dpkg_verify_failed",
                    path=None,
                    message=f"dpkg -V reported {len(suspicious)} altered file(s) for '{pkg}': {suspicious[0]}",
                    suggestion=f"Inspect with `dpkg -V {pkg}` and consider reinstalling.",
                )
            )
        elif lines:
            findings.append(
                IntegrityFinding(
                    severity="warn",
                    code="dpkg_config_modified",
                    path=None,
                    message=f"Configuration file(s) modified for '{pkg}' ({len(lines)} file(s)).",
                )
            )

    elif mgr == "snap" and shutil.which("snap"):
        proc = subprocess.run(["snap", "list", pkg], check=False, capture_output=True, text=True, timeout=10)
        if proc.returncode != 0:
            has_missing = True
            findings.append(IntegrityFinding(severity="fail", code="pm_missing", path=None, message=f"Snap '{pkg}' is not installed."))

    elif mgr == "flatpak" and shutil.which("flatpak"):
        scope = record.metadata.get("scope", "--user")
        proc = subprocess.run(["flatpak", "info", scope, pkg], check=False, capture_output=True, text=True, timeout=10)
        if proc.returncode != 0:
            has_missing = True
            findings.append(IntegrityFinding(severity="fail", code="pm_missing", path=None, message=f"Flatpak '{pkg}' is not installed ({scope})."))

    elif mgr == "uv" and shutil.which("uv"):
        proc = subprocess.run(["uv", "tool", "list"], check=False, capture_output=True, text=True, timeout=10)
        if proc.returncode == 0 and pkg.lower() not in proc.stdout.lower():
            has_missing = True
            findings.append(IntegrityFinding(severity="fail", code="pm_missing", path=None, message=f"uv tool '{pkg}' was not found in `uv tool list`."))

    elif mgr == "pipx" and shutil.which("pipx"):
        proc = subprocess.run(["pipx", "list", "--short"], check=False, capture_output=True, text=True, timeout=10)
        if proc.returncode == 0 and pkg.lower() not in proc.stdout.lower():
            has_missing = True
            findings.append(IntegrityFinding(severity="fail", code="pm_missing", path=None, message=f"pipx package '{pkg}' was not found."))

    elif mgr == "npm" and shutil.which("npm"):
        npm_prefix = record.metadata.get("npm_prefix") or record.install_path
        cmd = ["npm", "ls", "-g", "--depth=0", pkg]
        if npm_prefix:
            cmd = ["npm", "ls", "-g", "--prefix", npm_prefix, "--depth=0", pkg]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=15)
        if proc.returncode != 0:
            has_missing = True
            findings.append(IntegrityFinding(severity="fail", code="pm_missing", path=None, message=f"npm package '{pkg}' was not found in global prefix."))

    elif mgr == "pixi" and shutil.which("pixi"):
        proc = subprocess.run(["pixi", "global", "list"], check=False, capture_output=True, text=True, timeout=10)
        if proc.returncode == 0 and pkg.lower() not in proc.stdout.lower():
            has_missing = True
            findings.append(IntegrityFinding(severity="fail", code="pm_missing", path=None, message=f"pixi tool '{pkg}' was not found."))

    elif mgr in {"cargo", "brew", "dnf"} and not shutil.which(mgr):
        findings.append(
            IntegrityFinding(
                severity="warn",
                code="pm_unavailable",
                path=None,
                message=f"Manager '{mgr}' binary is not currently available to verify '{pkg}'.",
            )
        )
    return has_missing


def verify_install(
    record: TrackedInstall,
    config: Config,
    registry: Registry | None = None,
    *,
    check_remote: bool = False,
) -> VerificationItem:
    """Verify integrity of a single tracked installation."""
    checked_at = utc_now_iso()
    findings: list[IntegrityFinding] = []
    has_missing = False

    if record.source_url:
        try:
            validate_url(record.source_url, allow_http=config.allow_http_download)
        except SecurityError as exc:
            findings.append(
                IntegrityFinding(
                    severity="warn",
                    code="source_url_insecure",
                    path=None,
                    message=f"Recorded source URL failed safety policy: {exc}",
                )
            )

    if record.files:
        has_missing = _verify_tracked_files(record, findings) or has_missing
    elif record.install_path and record.install_kind in {"appimage", "binary", "archive", "rpm_extracted", "pyz", "script"}:
        if not Path(record.install_path).exists():
            has_missing = True
            findings.append(
                IntegrityFinding(
                    severity="fail",
                    code="missing_file",
                    path=record.install_path,
                    message=f"Install path is missing: {record.install_path}",
                )
            )

    if record.manager in {"apt", "snap", "flatpak", "uv", "pipx", "npm", "pixi", "cargo", "brew", "dnf"} and not record.files:
        has_missing = _verify_package_manager(record, findings) or has_missing

    if record.install_kind in {"container_image", "compose", "k8s_manifest", "k8s_kustomize", "helm_chart"}:
        from .containers import verify_container_install

        has_missing = verify_container_install(record, findings) or has_missing

    if check_remote and record.source_url:
        try:
            routes, _ = analyze_url_routes(record.source_url, config, offline=False)
            route_mgr = "deb" if record.install_kind == "deb" else record.manager
            matching = [r for r in routes if r.manager == route_mgr and r.checksum_sha256]
            if matching and record.source_sha256 and matching[0].version == record.version:
                if matching[0].checksum_sha256 != record.source_sha256:
                    findings.append(
                        IntegrityFinding(
                            severity="fail",
                            code="remote_checksum_mismatch",
                            path=None,
                            message="Upstream release digest differs from recorded source SHA-256 for the same version.",
                            suggestion="Investigate upstream release repacking or compromise before updating.",
                        )
                    )
        except Exception as exc:
            findings.append(
                IntegrityFinding(
                    severity="warn",
                    code="remote_check_unavailable",
                    path=None,
                    message=f"Could not perform remote checksum cross-check: {exc}",
                )
            )

    status = _severity_to_status(findings, has_missing=has_missing)
    if not findings:
        findings.append(
            IntegrityFinding(
                severity="ok",
                code="verified_ok",
                path=record.install_path,
                message="All tracked integrity checks passed.",
            )
        )

    item = VerificationItem(
        install_id=record.id,
        name=record.name,
        manager=record.manager,
        status=status,
        checked_at=checked_at,
        findings=findings,
    )
    if registry is not None:
        registry.record_verification(item)
    return item


def verify_all(
    registry: Registry,
    config: Config,
    *,
    records: list[TrackedInstall] | None = None,
    check_remote: bool = False,
) -> VerificationReport:
    """Verify all (or a subset of) tracked installations."""
    targets = records if records is not None else registry.list_installs()
    items = [verify_install(rec, config, registry, check_remote=check_remote) for rec in targets]
    return VerificationReport(checked_at=utc_now_iso(), items=items)
