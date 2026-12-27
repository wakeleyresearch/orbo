"""Installer execution engine for local artifacts, URLs, and package managers."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .backups import create_backup_snapshot
from .config import AppPaths, Config
from .detect import (
    USER_AGENT,
    analyze_url_routes,
    detect_local_file,
    find_tied_routes,
    infer_app_name,
)
from .managers import enabled_manager_names, resolve_manager_alias
from .models import DetectedFile, InstallResult, RouteCandidate, TrackedFile, TrackedInstall
from .pathmgr import (
    detect_deb_extra_bin_dirs,
    detect_new_script_shell_env,
    ensure_bin_dir_in_path,
    ensure_manager_shell_env,
    ensure_path_entries,
    snapshot_script_bin_dirs,
)
from .net import download_to_dir
from .progress import get_active_session, run_logged_subprocess
from .registry import Registry, utc_now_iso
from .security import (
    SecurityError,
    detect_elf_arch,
    has_libfuse2,
    inspect_script_preview,
    normalize_host_arch,
    safe_extract_7z,
    safe_extract_tar,
    safe_extract_zip,
    safe_name,
    safe_remove_managed_dir,
    sha256_file,
    sudo_prefix,
    validate_url,
)

TiePrompter = Callable[[list[RouteCandidate]], RouteCandidate | None]
ConfirmPrompter = Callable[[str], bool]


def _snapshot_file(path: Path, kind: str) -> TrackedFile:
    if path.is_symlink():
        return TrackedFile(
            path=str(path),
            kind="symlink",
            symlink_target=os.readlink(path),
        )
    st = path.lstat()
    digest = sha256_file(path) if stat.S_ISREG(st.st_mode) else None
    return TrackedFile(
        path=str(path),
        kind=kind,
        sha256=digest,
        size=st.st_size,
        mode=stat.S_IMODE(st.st_mode),
    )


def _create_symlink(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    os.symlink(str(target), str(link_path))


def _maybe_ensure_path(
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool,
    manager: str | None = None,
) -> list[str]:
    if manager:
        res = ensure_manager_shell_env(
            manager,
            paths,
            config,
            dry_run=dry_run,
            auto_modify=config.auto_add_path,
        )
        return res.instructions
    res = ensure_bin_dir_in_path(
        paths.bin_dir,
        dry_run=dry_run,
        auto_modify=config.auto_add_path,
    )
    return res.instructions


def _run_cmd(cmd: list[str], *, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return run_logged_subprocess(cmd, timeout=timeout)


def _last_error_line(proc: subprocess.CompletedProcess[str]) -> str:
    combined = (proc.stderr or proc.stdout or "").strip().splitlines()
    return combined[-1] if combined else f"command exited with code {proc.returncode}"


def _download_file(
    url: str,
    dest_dir: Path,
    *,
    allow_http: bool,
    max_mb: int,
    expected_sha256: str | None = None,
    checksum_url: str | None = None,
) -> tuple[Path, str]:
    return download_to_dir(
        url,
        dest_dir,
        allow_http=allow_http,
        max_bytes=max_mb * 1024 * 1024,
        timeout=60,
        headers={"User-Agent": USER_AGENT},
        expected_sha256=expected_sha256,
        checksum_url=checksum_url,
    )


def _upsert_record(
    registry: Registry,
    *,
    name: str,
    version: str | None,
    manager: str,
    install_kind: str,
    source: str,
    source_url: str | None,
    package_name: str | None,
    install_path: str | None,
    bin_paths: list[str],
    aliases: list[str],
    source_sha256: str | None,
    files: list[TrackedFile],
    metadata: dict[str, Any] | None = None,
) -> TrackedInstall:
    now = utc_now_iso()
    existing = registry.find_existing_by_identity(name=name, manager=manager, package_name=package_name)
    record = TrackedInstall(
        id=existing.id if existing else registry.generate_id(name),
        name=name,
        version=version,
        manager=manager,
        install_kind=install_kind,
        source=source,
        source_url=source_url,
        package_name=package_name,
        install_path=install_path,
        bin_paths=sorted(set(bin_paths)),
        aliases=sorted(set(a for a in aliases if a)),
        source_sha256=source_sha256,
        installed_at=existing.installed_at if existing else now,
        updated_at=now,
        last_verified_at=now,
        last_verify_status="OK",
        metadata=metadata or {},
        files=files,
    )
    registry.upsert_install(record)
    return record


_INTERNAL_HELPER_BINS: frozenset[str] = frozenset({
    "chrome-sandbox",
    "chrome_crashpad_handler",
    "crashpad_handler",
    "nacl_helper",
    "nacl_helper_bootstrap",
    "nacl_irt_x86_64.nexe",
    "qtwebengineprocess",
    "minidump_stackwalk",
    "squirrel",
    "updater",
    "xdg-open",
    "xdg-mime",
    "xdg-settings",
})


def _discover_executables(root: Path, app_name: str) -> list[Path]:
    """Identify user-facing executable binaries inside an extracted directory."""
    found: list[Path] = []
    skip_dirs = {
        "lib", "lib64", "include", "doc", "docs", "share", "man",
        "tests", "test", "__pycache__", "node_modules",
        "resources", "locales", "swiftshader", "plugins", "qml",
    }
    skip_exts = {
        ".so", ".a", ".o", ".h", ".md", ".txt", ".json", ".yaml", ".yml", ".toml",
        ".png", ".svg", ".ico", ".desktop", ".xml", ".css", ".html", ".js",
        ".cmd", ".bat", ".ps1", ".exe", ".dll", ".pak", ".dat", ".bin", ".asar",
    }
    root_resolved = root.resolve()

    def _is_valid_bin_entry(item: Path) -> bool:
        low_name = item.name.lower()
        if low_name in _INTERNAL_HELPER_BINS:
            return False
        if item.suffix.lower() in skip_exts or ".so." in low_name:
            return False
        if item.is_symlink():
            try:
                resolved = item.resolve(strict=True)
                resolved.relative_to(root_resolved)
            except (OSError, ValueError):
                return False
            return resolved.is_file() and bool((resolved.stat().st_mode & 0o111) or detect_elf_arch(resolved))
        if not item.is_file():
            return False
        return bool((item.stat().st_mode & 0o111) or detect_elf_arch(item))

    # Priority 1: top-level or non-library `bin/` directories (preserving executable symlinks like `bin/npm`)
    for bin_dir in sorted(p for p in root.rglob("bin") if p.is_dir()):
        rel_parents = {part.lower() for part in bin_dir.relative_to(root).parts[:-1]}
        if rel_parents & skip_dirs:
            continue
        for item in sorted(bin_dir.iterdir()):
            if _is_valid_bin_entry(item):
                found.append(item)
    if found:
        return found

    # Priority 2: executables anywhere outside skipped dirs (excluding Electron/Chromium internal helpers)
    app_tokens = {app_name.lower(), app_name.lower().replace("-", "_"), app_name.lower().replace("_", "-")}
    for item in sorted(root.rglob("*")):
        if not item.is_file() or item.is_symlink():
            continue
        rel_parts = {p.lower() for p in item.relative_to(root).parts[:-1]}
        if rel_parts & skip_dirs:
            continue
        low_name = item.name.lower()
        if low_name in _INTERNAL_HELPER_BINS:
            continue
        if item.suffix.lower() in skip_exts or ".so." in low_name:
            continue
        st_mode = item.stat().st_mode
        if detect_elf_arch(item) or ((st_mode & 0o111) and low_name in app_tokens):
            found.append(item)
    if not found:
        for item in sorted(root.rglob("*")):
            low_name = item.name.lower()
            if (
                item.is_file()
                and not item.is_symlink()
                and (item.stat().st_mode & 0o111)
                and low_name not in _INTERNAL_HELPER_BINS
                and item.suffix.lower() not in skip_exts
                and ".so." not in low_name
            ):
                found.append(item)
    # Put primary executable matching app_name first
    found.sort(key=lambda p: (0 if p.name.lower() in app_tokens else 1, len(p.relative_to(root).parts), p.name.lower()))
    return found


def _is_gui_desktop_app(dest_dir: Path, app_name: str, *, is_appimage: bool = False) -> bool:
    """Detect whether an extracted directory is a desktop GUI application needing a .desktop launcher."""
    if is_appimage:
        return True
    if any(dest_dir.glob("*.desktop")):
        return True
    # Electron / Chromium desktop app markers (e.g., MarkText, Obsidian, VS Code)
    if (dest_dir / "resources" / "app.asar").exists() or (dest_dir / "resources" / "app").is_dir():
        return True
    if (dest_dir / "chrome-sandbox").exists() or (dest_dir / "libffmpeg.so").exists():
        return True
    # Bundled desktop entries under share/applications
    share_apps = dest_dir / "share" / "applications"
    if share_apps.is_dir() and any(share_apps.glob("*.desktop")):
        return True
    # Qt / GTK GUI app markers
    try:
        top_names = {p.name.lower() for p in dest_dir.iterdir()}
    except OSError:
        top_names = set()
    if any(n.startswith(("libqt5", "libqt6", "libgtk-", "libegl.so", "libvk_swiftshader")) for n in top_names):
        return True
    _ = app_name
    return False


def _find_app_icon(dest_dir: Path, app_name: str) -> Path | None:
    """Find the best application icon (.svg or largest .png) inside an installed app directory."""
    candidates: list[tuple[int, int, Path]] = []
    app_low = app_name.lower()
    for ext in ("*.svg", "*.png", "*.xpm"):
        for fp in dest_dir.rglob(ext):
            if not fp.is_file():
                continue
            low = fp.name.lower()
            rel_low = str(fp.relative_to(dest_dir)).lower()
            if any(skip in rel_low for skip in ("node_modules/", "test/", "tests/", "locales/")):
                continue
            score = 0
            if app_low in low or "icon" in low or "logo" in low:
                score += 20
            if fp.suffix.lower() == ".svg":
                score += 15
            elif "512" in rel_low or "256" in rel_low:
                score += 12
            elif "128" in rel_low or "scalable" in rel_low:
                score += 10
            try:
                size = fp.stat().st_size
            except OSError:
                size = 0
            candidates.append((score, size, fp))
    if not candidates:
        return None
    candidates.sort(key=lambda t: (-t[0], -t[1], str(t[2])))
    return candidates[0][2]


def _quote_desktop_exec(path_str: str) -> str:
    if any(ch in path_str for ch in (" ", "\t", '"', "'")):
        escaped = path_str.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return path_str


def _refresh_desktop_database(apps_dir: Path) -> None:
    """Best-effort refresh of XDG / KDE desktop launcher caches (never fails install)."""
    if os.environ.get("ORBO_DATA_DIR") or os.environ.get("ORBO_APPLICATIONS_DIR"):
        return
    udd = shutil.which("update-desktop-database")
    if udd:
        try:
            subprocess.run([udd, str(apps_dir)], check=False, capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            pass


def _maybe_install_desktop_entry(
    *,
    app_name: str,
    dest_dir: Path,
    exec_path: Path,
    paths: AppPaths,
    is_appimage: bool = False,
    exec_prefix: str = "",
) -> tuple[Path, TrackedFile] | None:
    """Create a FreeDesktop .desktop launcher (KDE Plasma / GNOME / XDG) for GUI desktop apps."""
    if not _is_gui_desktop_app(dest_dir, app_name, is_appimage=is_appimage):
        return None

    apps_dir = paths.applications_dir
    apps_dir.mkdir(parents=True, exist_ok=True)
    desktop_path = apps_dir / f"orbo-{app_name}.desktop"

    # Look for a bundled .desktop file to preserve Name, Comment, Categories, MimeType, StartupWMClass
    bundled_desktops = list(dest_dir.glob("*.desktop"))
    if not bundled_desktops and (dest_dir / "share" / "applications").is_dir():
        bundled_desktops = list((dest_dir / "share" / "applications").glob("*.desktop"))

    icon_file = _find_app_icon(dest_dir, app_name)
    icon_val = str(icon_file) if icon_file else app_name
    display_name = app_name.replace("-", " ").replace("_", " ").title()
    exec_cmd = f"{exec_prefix}{_quote_desktop_exec(str(exec_path))} %U"

    fields: dict[str, str] = {
        "Type": "Application",
        "Name": display_name,
        "Comment": f"{display_name} (installed by orbo)",
        "Exec": exec_cmd,
        "Icon": icon_val,
        "Terminal": "false",
        "Categories": "Utility;",
        "StartupNotify": "true",
        "StartupWMClass": app_name,
    }

    if bundled_desktops:
        try:
            raw_lines = bundled_desktops[0].read_text(encoding="utf-8", errors="replace").splitlines()
            in_entry = False
            for ln in raw_lines:
                stripped = ln.strip()
                if stripped.startswith("["):
                    in_entry = stripped == "[Desktop Entry]"
                    continue
                if not in_entry or "=" not in stripped or stripped.startswith("#"):
                    continue
                k, v = stripped.split("=", 1)
                k = k.strip()
                v = v.strip()
                if k in {"Name", "GenericName", "Comment", "Categories", "MimeType", "Keywords", "StartupWMClass", "Terminal"} and v:
                    fields[k] = v
                elif k == "Icon" and v and icon_file is None:
                    fields["Icon"] = v
        except OSError:
            pass

    lines = ["[Desktop Entry]"]
    for key in ("Type", "Name", "GenericName", "Comment", "Exec", "Icon", "Terminal", "Categories", "MimeType", "Keywords", "StartupNotify", "StartupWMClass"):
        if key in fields and fields[key]:
            lines.append(f"{key}={fields[key]}")
    desktop_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(desktop_path, 0o644)
    _refresh_desktop_database(apps_dir)
    return desktop_path, _snapshot_file(desktop_path, "desktop")


def _cleanup_stale_bin_symlinks(
    registry: Registry,
    *,
    app_name: str,
    manager: str,
    dest_dir: Path,
    new_bin_paths: list[str],
) -> None:
    """Remove obsolete symlinks in bin_dir left over from an earlier version of the same install."""
    prev = registry.find_existing_by_identity(name=app_name, manager=manager, package_name=app_name)
    if not prev or not prev.bin_paths:
        return
    keep = set(new_bin_paths)
    old_roots = [str(dest_dir)]
    if prev.install_path and prev.install_path not in old_roots:
        old_roots.append(prev.install_path)
    for old_bp in prev.bin_paths:
        if old_bp in keep:
            continue
        link = Path(old_bp)
        if not link.is_symlink():
            continue
        try:
            target_str = os.readlink(link)
        except OSError:
            continue
        if any(target_str.startswith(r) for r in old_roots):
            link.unlink(missing_ok=True)


def _extract_appimage_no_fuse(appimage_file: Path, dest_dir: Path) -> Path | None:
    """Extract a Type 2 AppImage via `--appimage-extract` so it runs natively without libfuse2 or sudo."""
    try:
        if appimage_file.stat().st_size <= 4096:
            return None
    except OSError:
        return None
    with tempfile.TemporaryDirectory(prefix="orbo-appimage-extract-") as tmp:
        stage = Path(tmp)
        try:
            proc = subprocess.run(
                [str(appimage_file), "--appimage-extract"],
                cwd=str(stage),
                check=False,
                capture_output=True,
                text=True,
                timeout=90,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        sq_root = stage / "squashfs-root"
        app_run = sq_root / "AppRun"
        if proc.returncode != 0 or not sq_root.is_dir() or not app_run.exists():
            return None
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(sq_root), str(dest_dir))
        # Strip any setuid/setgid bits across extracted AppImage tree
        for root, _, fnames in os.walk(dest_dir):
            for fn in fnames:
                fp = Path(root) / fn
                if fp.is_symlink():
                    continue
                try:
                    st_mode = fp.lstat().st_mode
                    if st_mode & 0o6000:
                        os.chmod(fp, st_mode & 0o0755)
                except OSError:
                    pass
        final_run = dest_dir / "AppRun"
        if not final_run.is_symlink():
            os.chmod(final_run, 0o755)
        return final_run


def _backup_existing_if_present(
    registry: Registry,
    paths: AppPaths,
    *,
    name: str,
    manager: str,
    package_name: str | None = None,
) -> None:
    """Create a rollback snapshot when overwriting an existing local/managed installation."""
    try:
        existing = registry.find_existing_by_identity(
            name=name,
            manager=manager,
            package_name=package_name,
        )
        if existing is not None:
            create_backup_snapshot(existing, paths)
    except Exception:
        # Backups are best-effort safety nets and must never block a valid install.
        pass


def _install_appimage(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str | None,
    dry_run: bool,
) -> InstallResult:
    src = Path(detected.path)
    app_name = safe_name(name_override or detected.inferred_name)
    host_arch = normalize_host_arch()
    if detected.arch and detected.arch != host_arch:
        return InstallResult(
            ok=False,
            name=app_name,
            manager="appimage",
            reason=f"Architecture mismatch: AppImage is {detected.arch}, host is {host_arch}.",
            suggestion=f"Download the {host_arch} AppImage build instead.",
        )

    dest_file = paths.apps_dir / src.name
    if name_override:
        dest_file = paths.apps_dir / f"{app_name}.AppImage"
    link_path = paths.bin_dir / app_name
    fuse2_ok = has_libfuse2()

    if dry_run:
        note = "" if fuse2_ok else " (libfuse.so.2 not detected — would extract via --appimage-extract to run without FUSE2)"
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            version=detected.version,
            manager="appimage",
            install_path=str(dest_file),
            bin_paths=[str(link_path)],
            message=f"[dry-run] Would copy AppImage to {dest_file}, chmod 0755, and symlink {link_path}{note}.",
            instructions=_maybe_ensure_path(paths, config, dry_run=True),
        )

    _backup_existing_if_present(registry, paths, name=app_name, manager="appimage", package_name=app_name)
    paths.apps_dir.mkdir(parents=True, exist_ok=True)
    paths.bin_dir.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(src)
    if src.resolve() != dest_file.resolve():
        shutil.copy2(src, dest_file)
    os.chmod(dest_file, 0o755)

    extracted_dir: Path | None = None
    app_run: Path | None = None
    if not fuse2_ok:
        candidate_dir = paths.managed_apps_dir / app_name
        app_run = _extract_appimage_no_fuse(dest_file, candidate_dir)
        if app_run is not None:
            extracted_dir = candidate_dir

    exec_target = app_run if app_run is not None else dest_file
    _create_symlink(exec_target, link_path)

    files = [_snapshot_file(dest_file, "appimage"), _snapshot_file(link_path, "symlink")]
    if app_run is not None:
        files.append(_snapshot_file(app_run, "binary"))

    metadata: dict[str, Any] = {"arch": detected.arch}
    desktop_entry_path: Path | None = None
    if extracted_dir is not None:
        metadata["extracted_dir"] = str(extracted_dir)
        metadata["fuse2_fallback"] = "extracted"
        desktop_info = _maybe_install_desktop_entry(
            app_name=app_name,
            dest_dir=extracted_dir,
            exec_path=link_path,
            paths=paths,
            is_appimage=True,
        )
        if desktop_info is not None:
            desktop_entry_path, desktop_tf = desktop_info
            files.append(desktop_tf)
            metadata["desktop_entry"] = str(desktop_entry_path)

    rec = _upsert_record(
        registry,
        name=app_name,
        version=detected.version,
        manager="appimage",
        install_kind="appimage",
        source=source_url or str(src),
        source_url=source_url,
        package_name=app_name,
        install_path=str(dest_file),
        bin_paths=[str(link_path)],
        aliases=[strip_ext_alias(src.name), app_name],
        source_sha256=src_sha,
        files=files,
        metadata=metadata,
    )

    instructions = _maybe_ensure_path(paths, config, dry_run=False)
    if extracted_dir is not None:
        instructions.append(
            f"libfuse.so.2 was not detected; extracted AppImage to {extracted_dir} so `{app_name}` runs natively with no FUSE2 or sudo."
        )
        if desktop_entry_path is not None:
            instructions.append(f"Installed desktop launcher: {desktop_entry_path} (available in KDE/GNOME app menu).")
    else:
        instructions.append(f"Launch with `{app_name}` (symlinked to {dest_file}).")
        if not fuse2_ok:
            instructions.append(
                "libfuse.so.2 was not detected (Type 2 AppImages cannot mount via FUSE without libfuse2). "
                "Run with `APPIMAGE_EXTRACT_AND_RUN=1`, prefer a Linux `.tar.gz`/Flatpak release, or install `libfuse2t64`."
            )
    return InstallResult(
        ok=True,
        name=app_name,
        version=detected.version,
        manager="appimage",
        install_id=rec.id,
        install_path=str(dest_file),
        bin_paths=[str(link_path)],
        message=(
            f"Installed AppImage '{app_name}' (extracted without FUSE2) and linked `{link_path}`."
            if extracted_dir is not None
            else f"Installed AppImage '{app_name}' and linked `{link_path}`."
        ),
        instructions=instructions,
    )


def strip_ext_alias(filename: str) -> str:
    return re.sub(r"\.appimage$", "", filename, flags=re.IGNORECASE).lower()


def _install_binary(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str | None,
    dry_run: bool,
) -> InstallResult:
    src = Path(detected.path)
    app_name = safe_name(name_override or detected.inferred_name or src.stem)
    host_arch = normalize_host_arch()
    if detected.arch and detected.arch != host_arch:
        return InstallResult(
            ok=False,
            name=app_name,
            manager="binary",
            reason=f"Architecture mismatch: ELF binary is {detected.arch}, host is {host_arch}.",
            suggestion=f"Download the {host_arch} build instead.",
        )

    app_dir = paths.managed_apps_dir / app_name
    dest_file = app_dir / app_name
    link_path = paths.bin_dir / app_name

    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            version=detected.version,
            manager="binary",
            install_path=str(dest_file),
            bin_paths=[str(link_path)],
            message=f"[dry-run] Would install executable to {dest_file}, chmod 0755, and symlink {link_path}.",
            instructions=_maybe_ensure_path(paths, config, dry_run=True),
        )

    _backup_existing_if_present(registry, paths, name=app_name, manager="binary", package_name=app_name)
    app_dir.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(src)
    shutil.copy2(src, dest_file)
    os.chmod(dest_file, 0o755)
    _create_symlink(dest_file, link_path)

    rec = _upsert_record(
        registry,
        name=app_name,
        version=detected.version,
        manager="binary",
        install_kind="binary",
        source=source_url or str(src),
        source_url=source_url,
        package_name=app_name,
        install_path=str(dest_file),
        bin_paths=[str(link_path)],
        aliases=[src.name, src.stem, app_name],
        source_sha256=src_sha,
        files=[_snapshot_file(dest_file, "binary"), _snapshot_file(link_path, "symlink")],
        metadata={"arch": detected.arch},
    )

    instructions = _maybe_ensure_path(paths, config, dry_run=False)
    instructions.append(f"Run `{app_name}` from your terminal.")
    return InstallResult(
        ok=True,
        name=app_name,
        version=detected.version,
        manager="binary",
        install_id=rec.id,
        install_path=str(dest_file),
        bin_paths=[str(link_path)],
        message=f"Installed binary '{app_name}' to {dest_file} and linked `{link_path}`.",
        instructions=instructions,
    )


def _install_archive(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str | None,
    dry_run: bool,
    allow_scripts: bool,
    no_sudo: bool,
    confirm_prompter: ConfirmPrompter | None,
    override_manager: str | None = None,
) -> InstallResult:
    src = Path(detected.path)
    app_name = safe_name(name_override or detected.inferred_name)
    src_sha = sha256_file(src)

    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            version=detected.version,
            manager=override_manager or "archive",
            install_path=str(paths.managed_apps_dir / app_name),
            message=f"[dry-run] Would safely extract {src.name} to {paths.managed_apps_dir / app_name} and symlink executables into {paths.bin_dir}.",
            instructions=_maybe_ensure_path(paths, config, dry_run=True),
        )

    with tempfile.TemporaryDirectory(prefix="orbo-extract-") as tmp:
        stage = Path(tmp)
        session = get_active_session()
        if session is not None:
            session.set_phase("Extracting archive", 0.3, detail=src.name)
        try:
            lower = src.name.lower()
            if detected.extension == ".zip" or lower.endswith(".zip"):
                safe_extract_zip(src, stage)
            elif detected.extension == ".7z" or lower.endswith(".7z"):
                safe_extract_7z(src, stage)
            else:
                safe_extract_tar(src, stage)
        except (SecurityError, OSError, subprocess.SubprocessError) as exc:
            return InstallResult(
                ok=False,
                name=app_name,
                manager=override_manager or "archive",
                reason=f"Archive extraction blocked or failed: {exc}",
                suggestion="Verify the archive is intact and from a trusted source.",
            )

        # Unwrap single top-level directory if present
        entries = list(stage.iterdir())
        content_root = entries[0] if len(entries) == 1 and entries[0].is_dir() else stage

        # Delegate if archive wraps a single higher-level installable artifact
        top_files = [p for p in content_root.iterdir() if p.is_file()]
        if len(top_files) == 1 and top_files[0].suffix.lower() in {".deb", ".appimage", ".whl", ".flatpak", ".snap"}:
            inner = detect_local_file(top_files[0])
            return _dispatch_detected_file(
                inner,
                paths,
                config,
                registry,
                name_override=name_override,
                source_url=source_url,
                dry_run=False,
                allow_scripts=allow_scripts,
                no_sudo=no_sudo,
                confirm_prompter=confirm_prompter,
            )

        executables = _discover_executables(content_root, app_name)
        if not executables:
            has_build = any((content_root / f).exists() for f in ("Makefile", "CMakeLists.txt", "Cargo.toml", "pyproject.toml", "package.json"))
            if has_build:
                build_file = next(f for f in ("pyproject.toml", "package.json", "Cargo.toml", "CMakeLists.txt", "Makefile") if (content_root / f).exists())
                return InstallResult(
                    ok=False,
                    name=app_name,
                    manager="archive",
                    reason=f"Archive contains a source tree ({build_file}) with no prebuilt executable.",
                    suggestion=f"Extract it and build with the appropriate toolchain (for {build_file}), or pass the directory to `orbo` if it's Python/Node.",
                )
            return InstallResult(
                ok=False,
                name=app_name,
                manager="archive",
                reason="No executable binaries or recognized installers were found inside the archive.",
                suggestion="Inspect the archive contents manually (`tar -tf` or `unzip -l`).",
            )

        _backup_existing_if_present(
            registry,
            paths,
            name=app_name,
            manager=override_manager or "archive",
            package_name=app_name,
        )
        dest_dir = paths.managed_apps_dir / app_name
        safe_remove_managed_dir(dest_dir, paths.managed_apps_dir)
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(content_root, dest_dir, symlinks=True)

        tracked: list[TrackedFile] = []
        bin_paths: list[str] = []
        aliases: list[str] = [app_name]
        paths.bin_dir.mkdir(parents=True, exist_ok=True)

        for exe in executables:
            rel = exe.relative_to(content_root)
            installed_exe = dest_dir / rel
            if not installed_exe.exists():
                continue
            if not installed_exe.is_symlink() and not (installed_exe.stat().st_mode & 0o111):
                os.chmod(installed_exe, (installed_exe.stat().st_mode & 0o0755) | 0o0755)
            cmd_name = safe_name(exe.name)
            link_path = paths.bin_dir / cmd_name
            _create_symlink(installed_exe, link_path)
            bin_paths.append(str(link_path))
            aliases.append(cmd_name)
            tracked.append(_snapshot_file(installed_exe, "binary"))
            tracked.append(_snapshot_file(link_path, "symlink"))

        _cleanup_stale_bin_symlinks(
            registry,
            app_name=app_name,
            manager=override_manager or "archive",
            dest_dir=dest_dir,
            new_bin_paths=bin_paths,
        )

        metadata: dict[str, Any] = {}
        desktop_entry_path: Path | None = None
        if bin_paths:
            primary_link = next(
                (Path(p) for p in bin_paths if Path(p).name.lower() == app_name.lower()),
                Path(bin_paths[0]),
            )
            desktop_info = _maybe_install_desktop_entry(
                app_name=app_name,
                dest_dir=dest_dir,
                exec_path=primary_link,
                paths=paths,
                is_appimage=False,
            )
            if desktop_info is not None:
                desktop_entry_path, desktop_tf = desktop_info
                tracked.append(desktop_tf)
                metadata["desktop_entry"] = str(desktop_entry_path)

        rec = _upsert_record(
            registry,
            name=app_name,
            version=detected.version,
            manager=override_manager or "archive",
            install_kind="rpm_extracted" if override_manager == "rpm" else "archive",
            source=source_url or str(src),
            source_url=source_url,
            package_name=app_name,
            install_path=str(dest_dir),
            bin_paths=bin_paths,
            aliases=aliases,
            source_sha256=src_sha,
            files=tracked,
            metadata=metadata,
        )

    instructions = _maybe_ensure_path(paths, config, dry_run=False)
    cmd_names = ", ".join(f"`{Path(p).name}`" for p in bin_paths)
    instructions.append(f"Installed command(s): {cmd_names}")
    if desktop_entry_path is not None:
        instructions.append(f"Installed desktop launcher: {desktop_entry_path} (available in KDE/GNOME app menu).")
    return InstallResult(
        ok=True,
        name=app_name,
        version=detected.version,
        manager=override_manager or "archive",
        install_id=rec.id,
        install_path=str(dest_dir),
        bin_paths=bin_paths,
        message=f"Extracted '{app_name}' to {dest_dir} and linked {len(bin_paths)} executable(s).",
        instructions=instructions,
    )


def _install_deb(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str | None,
    dry_run: bool,
    no_sudo: bool,
) -> InstallResult:
    src = Path(detected.path).resolve()
    pkg_name = detected.details.get("package") or detected.inferred_name
    app_name = safe_name(name_override or pkg_name)
    host_arch = normalize_host_arch()
    deb_arch = (detected.arch or "").lower()
    if deb_arch and deb_arch != "all":
        arch_ok = (
            (host_arch == "x86_64" and deb_arch in {"amd64", "x86_64"})
            or (host_arch == "aarch64" and deb_arch in {"arm64", "aarch64"})
            or (host_arch == "i386" and deb_arch in {"i386", "i686"})
        )
        if not arch_ok:
            return InstallResult(
                ok=False,
                name=app_name,
                manager="deb",
                reason=f"Architecture mismatch: .deb is '{deb_arch}', host is '{host_arch}'.",
                suggestion=f"Download the package matching host architecture ({host_arch}).",
            )

    apt = shutil.which("apt-get")
    dpkg = shutil.which("dpkg")
    if not apt and not dpkg:
        return InstallResult(
            ok=False,
            name=app_name,
            manager="deb",
            reason="Neither apt-get nor dpkg is available on this system.",
            suggestion="Install on a Debian/Ubuntu system, or extract manually with `ar x`.",
        )

    prefix = sudo_prefix(no_sudo=no_sudo)
    if prefix is None:
        return InstallResult(
            ok=False,
            name=app_name,
            manager="deb",
            reason="Installing a .deb package requires root/sudo privileges.",
            suggestion=f"Re-run with sudo enabled or execute: sudo apt-get install -y {src}",
        )

    cmd = [*prefix, apt, "install", "-y", "--", str(src)] if apt else [*prefix, dpkg, "-i", str(src)]
    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            version=detected.version,
            manager="deb",
            message=f"[dry-run] Would run: {' '.join(cmd)}",
        )

    src_sha = sha256_file(src)
    proc = _run_cmd(cmd)
    if proc.returncode != 0:
        return InstallResult(
            ok=False,
            name=app_name,
            manager="deb",
            reason=f"Package installation failed: {_last_error_line(proc)}",
            suggestion="Check dependencies or run `sudo apt-get install -f`.",
        )

    rec = _upsert_record(
        registry,
        name=app_name,
        version=detected.version,
        manager="apt",
        install_kind="deb",
        source=source_url or str(src),
        source_url=source_url,
        package_name=pkg_name,
        install_path=None,
        bin_paths=[],
        aliases=[app_name, pkg_name],
        source_sha256=src_sha,
        files=[],
        metadata={"deb_arch": deb_arch},
    )
    instructions = [f"Managed with apt/dpkg; verify anytime with `orbo verify {app_name}`."]
    extra_dirs = detect_deb_extra_bin_dirs(pkg_name)
    if extra_dirs:
        path_res = ensure_path_entries(extra_dirs, dry_run=False, auto_modify=config.auto_add_path)
        instructions.extend(path_res.instructions)
    return InstallResult(
        ok=True,
        name=app_name,
        version=detected.version,
        manager="apt",
        install_id=rec.id,
        message=f"Installed Debian package '{pkg_name}' ({detected.version or 'unknown version'}).",
        instructions=instructions,
    )


def _install_rpm(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str | None,
    dry_run: bool,
    no_sudo: bool,
) -> InstallResult:
    src = Path(detected.path).resolve()
    app_name = safe_name(name_override or detected.inferred_name)
    dnf = shutil.which("dnf")
    if dnf:
        prefix = sudo_prefix(no_sudo=no_sudo)
        if prefix is None:
            return InstallResult(
                ok=False,
                name=app_name,
                manager="rpm",
                reason="Installing an .rpm via dnf requires root/sudo privileges.",
                suggestion=f"Run manually: sudo dnf install -y {src}",
            )
        cmd = [*prefix, dnf, "install", "-y", str(src)]
        if dry_run:
            return InstallResult(ok=True, dry_run=True, name=app_name, manager="rpm", message=f"[dry-run] Would run: {' '.join(cmd)}")
        proc = _run_cmd(cmd)
        if proc.returncode != 0:
            return InstallResult(ok=False, name=app_name, manager="rpm", reason=_last_error_line(proc), suggestion=f"Try running: sudo dnf install {src}")
        rec = _upsert_record(
            registry, name=app_name, version=detected.version, manager="dnf", install_kind="rpm",
            source=source_url or str(src), source_url=source_url, package_name=app_name,
            install_path=None, bin_paths=[], aliases=[app_name], source_sha256=sha256_file(src), files=[],
        )
        return InstallResult(ok=True, name=app_name, version=detected.version, manager="dnf", install_id=rec.id, message=f"Installed RPM '{app_name}' via dnf.")

    # Debian/Ubuntu fallback: extract safely with rpm2cpio+cpio or 7z
    rpm2cpio = shutil.which("rpm2cpio")
    cpio = shutil.which("cpio")
    seven_z = shutil.which("7z") or shutil.which("7zz")
    if not ((rpm2cpio and cpio) or seven_z):
        return InstallResult(
            ok=False,
            name=app_name,
            manager="rpm",
            reason="Native dnf/rpm is unavailable, and neither rpm2cpio+cpio nor 7z is installed.",
            suggestion="Run `orbo managers install rpm` (or install `alien` to convert .rpm to .deb).",
        )
    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            manager="rpm",
            message=f"[dry-run] Would safely extract RPM '{src.name}' into {paths.managed_apps_dir / app_name} and link binaries into {paths.bin_dir}.",
        )
    if seven_z and not (rpm2cpio and cpio):
        # Convert nested cpio inside temp dir if 7z extracts a .cpio file
        with tempfile.TemporaryDirectory(prefix="orbo-rpm-") as tmp:
            stage = Path(tmp)
            try:
                safe_extract_7z(src, stage)
                cpio_files = list(stage.glob("*.cpio"))
                if cpio_files:
                    inner = stage / "extracted"
                    safe_extract_7z(cpio_files[0], inner)
                    root = inner
                else:
                    root = stage
            except SecurityError as exc:
                return InstallResult(ok=False, name=app_name, manager="rpm", reason=str(exc), suggestion="Verify the RPM package or install `rpm2cpio`.")
            return _finalize_extracted_dir(
                root, src, app_name, detected.version, paths, config, registry,
                source_url=source_url, manager="rpm", install_kind="rpm_extracted",
            )

    assert rpm2cpio and cpio
    with tempfile.TemporaryDirectory(prefix="orbo-rpm-") as tmp:
        stage = Path(tmp)
        cpio_blob = stage / "payload.cpio"
        with cpio_blob.open("wb") as out:
            p1 = subprocess.run([rpm2cpio, str(src)], check=False, stdout=out, stderr=subprocess.PIPE)
        if p1.returncode != 0:
            return InstallResult(ok=False, name=app_name, manager="rpm", reason="rpm2cpio failed to read RPM payload.", suggestion="Check that the .rpm file is valid.")
        list_proc = _run_cmd([cpio, "-t", "-F", str(cpio_blob)])
        for entry in list_proc.stdout.splitlines():
            clean = entry.strip().lstrip("./")
            if clean.startswith("/") or ".." in Path(clean).parts:
                return InstallResult(ok=False, name=app_name, manager="rpm", reason=f"Unsafe path in RPM payload: {entry}", suggestion="Refusing to extract untrusted RPM.")
        extract_dir = stage / "root"
        extract_dir.mkdir()
        ext_proc = subprocess.run([cpio, "-idmv", "-F", str(cpio_blob)], cwd=str(extract_dir), check=False, capture_output=True, text=True)
        if ext_proc.returncode != 0:
            return InstallResult(ok=False, name=app_name, manager="rpm", reason=_last_error_line(ext_proc), suggestion="Try converting with `alien` or installing on an RPM distro.")
        return _finalize_extracted_dir(
            extract_dir, src, app_name, detected.version, paths, config, registry,
            source_url=source_url, manager="rpm", install_kind="rpm_extracted",
        )


def _finalize_extracted_dir(
    content_root: Path,
    src: Path,
    app_name: str,
    version: str | None,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    source_url: str | None,
    manager: str,
    install_kind: str,
) -> InstallResult:
    executables = _discover_executables(content_root, app_name)
    if not executables:
        return InstallResult(
            ok=False,
            name=app_name,
            manager=manager,
            reason="Extracted package contained no discoverable executable binaries.",
            suggestion="Check the package contents or look for a native .deb / AppImage build.",
        )
    _backup_existing_if_present(registry, paths, name=app_name, manager=manager, package_name=app_name)
    dest_dir = paths.managed_apps_dir / app_name
    safe_remove_managed_dir(dest_dir, paths.managed_apps_dir)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(content_root, dest_dir, symlinks=True)

    # Strip any setuid/setgid bits across extracted tree
    for root, _, fnames in os.walk(dest_dir):
        for fn in fnames:
            fp = Path(root) / fn
            if fp.is_symlink():
                continue
            st_mode = fp.lstat().st_mode
            if st_mode & 0o6000:
                os.chmod(fp, st_mode & 0o0755)

    tracked: list[TrackedFile] = []
    bin_paths: list[str] = []
    aliases = [app_name]
    paths.bin_dir.mkdir(parents=True, exist_ok=True)
    for exe in executables:
        rel = exe.relative_to(content_root)
        installed_exe = dest_dir / rel
        if not installed_exe.exists():
            continue
        cmd_name = safe_name(exe.name)
        link = paths.bin_dir / cmd_name
        _create_symlink(installed_exe, link)
        bin_paths.append(str(link))
        aliases.append(cmd_name)
        tracked.append(_snapshot_file(installed_exe, "binary"))
        tracked.append(_snapshot_file(link, "symlink"))

    rec = _upsert_record(
        registry,
        name=app_name,
        version=version,
        manager=manager,
        install_kind=install_kind,
        source=source_url or str(src),
        source_url=source_url,
        package_name=app_name,
        install_path=str(dest_dir),
        bin_paths=bin_paths,
        aliases=aliases,
        source_sha256=sha256_file(src),
        files=tracked,
    )
    instructions = _maybe_ensure_path(paths, config, dry_run=False, manager=manager)
    return InstallResult(
        ok=True,
        name=app_name,
        version=version,
        manager=manager,
        install_id=rec.id,
        install_path=str(dest_dir),
        bin_paths=bin_paths,
        message=f"Extracted {manager.upper()} package '{app_name}' to {dest_dir} and linked {len(bin_paths)} executable(s).",
        instructions=instructions,
        warnings=["RPM was extracted into user space rather than installed natively; shared system dependencies may need apt packages."],
    )


def _install_python_artifact(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str | None,
    dry_run: bool,
) -> InstallResult:
    src = Path(detected.path).resolve()
    app_name = safe_name(name_override or detected.inferred_name)
    enabled = enabled_manager_names(config)

    if detected.kind == "pyz":
        dest_dir = paths.managed_apps_dir / app_name
        dest_file = dest_dir / f"{app_name}.pyz"
        link_path = paths.bin_dir / app_name
        if dry_run:
            return InstallResult(ok=True, dry_run=True, name=app_name, manager="wheel", message=f"[dry-run] Would copy zipapp to {dest_file} and link {link_path}.")
        _backup_existing_if_present(registry, paths, name=app_name, manager="wheel", package_name=app_name)
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_file)
        os.chmod(dest_file, 0o755)
        _create_symlink(dest_file, link_path)
        rec = _upsert_record(
            registry, name=app_name, version=detected.version, manager="wheel", install_kind="pyz",
            source=source_url or str(src), source_url=source_url, package_name=app_name,
            install_path=str(dest_file), bin_paths=[str(link_path)], aliases=[app_name],
            source_sha256=sha256_file(src),
            files=[_snapshot_file(dest_file, "binary"), _snapshot_file(link_path, "symlink")],
        )
        return InstallResult(ok=True, name=app_name, version=detected.version, manager="wheel", install_id=rec.id, install_path=str(dest_file), bin_paths=[str(link_path)], message=f"Installed Python zipapp '{app_name}'.", instructions=_maybe_ensure_path(paths, config, dry_run=False))

    # Prefer uv tool install, then pipx, then isolated venv
    if "uv" in enabled and shutil.which("uv"):
        cmd = ["uv", "tool", "install", "--force", str(src)]
        mgr = "uv"
    elif "pipx" in enabled and shutil.which("pipx"):
        cmd = ["pipx", "install", "--force", str(src)]
        mgr = "pipx"
    else:
        venv_dir = paths.venvs_dir / app_name
        if dry_run:
            return InstallResult(ok=True, dry_run=True, name=app_name, manager="wheel", message=f"[dry-run] Would create isolated venv at {venv_dir} and pip install {src.name}.")
        _backup_existing_if_present(
            registry,
            paths,
            name=app_name,
            manager="wheel",
            package_name=detected.details.get("package_name") or app_name,
        )
        proc_v = _run_cmd(["python3", "-m", "venv", str(venv_dir)])
        if proc_v.returncode != 0:
            return InstallResult(ok=False, name=app_name, manager="wheel", reason=_last_error_line(proc_v), suggestion="Install `uv` or `python3-venv`.")
        pip_bin = venv_dir / "bin" / "pip"
        if not pip_bin.exists():
            return InstallResult(ok=False, name=app_name, manager="wheel", reason="Created venv does not include pip.", suggestion="Install `uv` (recommended) or `python3-pip`.")
        before = set((venv_dir / "bin").iterdir())
        proc_i = _run_cmd([str(pip_bin), "install", "--upgrade", str(src)])
        if proc_i.returncode != 0:
            return InstallResult(ok=False, name=app_name, manager="wheel", reason=_last_error_line(proc_i), suggestion="Try installing with `uv tool install` or check Python version compatibility.")
        after = set((venv_dir / "bin").iterdir())
        new_bins = sorted(p for p in (after - before) if p.is_file() and (p.stat().st_mode & 0o111))
        bin_paths = []
        tracked = []
        for nb in new_bins:
            link = paths.bin_dir / nb.name
            _create_symlink(nb, link)
            bin_paths.append(str(link))
            tracked.append(_snapshot_file(nb, "venv_bin"))
            tracked.append(_snapshot_file(link, "symlink"))
        rec = _upsert_record(
            registry, name=app_name, version=detected.version, manager="wheel", install_kind="wheel",
            source=source_url or str(src), source_url=source_url, package_name=detected.details.get("package_name") or app_name,
            install_path=str(venv_dir), bin_paths=bin_paths, aliases=[app_name, *(Path(p).name for p in bin_paths)],
            source_sha256=sha256_file(src) if src.is_file() else None, files=tracked,
        )
        return InstallResult(ok=True, name=app_name, version=detected.version, manager="wheel", install_id=rec.id, install_path=str(venv_dir), bin_paths=bin_paths, message=f"Installed '{app_name}' into isolated venv {venv_dir}.", instructions=_maybe_ensure_path(paths, config, dry_run=False))

    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            manager=mgr,
            message=f"[dry-run] Would run: {' '.join(cmd)}",
            instructions=_maybe_ensure_path(paths, config, dry_run=True, manager=mgr),
        )
    proc = _run_cmd(cmd)
    if proc.returncode != 0:
        return InstallResult(ok=False, name=app_name, manager=mgr, reason=_last_error_line(proc), suggestion=f"Try running manually: {' '.join(cmd)}")
    pkg = detected.details.get("package_name") or app_name
    rec = _upsert_record(
        registry, name=app_name, version=detected.version, manager=mgr, install_kind=mgr,
        source=source_url or str(src), source_url=source_url, package_name=pkg,
        install_path=None, bin_paths=[], aliases=[app_name, pkg],
        source_sha256=sha256_file(src) if src.is_file() else None, files=[],
    )
    return InstallResult(ok=True, name=app_name, version=detected.version, manager=mgr, install_id=rec.id, message=f"Installed Python package '{pkg}' via {mgr}.", instructions=_maybe_ensure_path(paths, config, dry_run=False, manager=mgr))


def _install_node_artifact(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str | None,
    dry_run: bool,
) -> InstallResult:
    npm = shutil.which("npm")
    app_name = safe_name(name_override or detected.inferred_name)
    if not npm:
        return InstallResult(ok=False, name=app_name, manager="npm", reason="npm is not installed.", suggestion="Run `orbo managers install npm`.")
    prefix = config.npm_prefix or str(paths.bin_dir.parent)
    src = Path(detected.path).resolve()
    cmd = [npm, "install", "-g", "--prefix", prefix, str(src)]
    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            manager="npm",
            message=f"[dry-run] Would run: {' '.join(cmd)}",
            instructions=_maybe_ensure_path(paths, config, dry_run=True, manager="npm"),
        )
    runtime_notes: list[str] = []
    updated_rt, note = _maybe_auto_update_runtime("node_pkg", paths, config, registry, force=False)
    if note:
        runtime_notes.append(note)
    proc = _run_cmd(cmd)
    if proc.returncode != 0 and not updated_rt:
        if _looks_like_runtime_version_error(f"{proc.stderr or ''}\n{proc.stdout or ''}"):
            did_upd, note = _maybe_auto_update_runtime("node_pkg", paths, config, registry, force=True)
            if did_upd:
                if note:
                    runtime_notes.append(note)
                proc = _run_cmd(cmd)
    if proc.returncode != 0:
        return InstallResult(ok=False, name=app_name, manager="npm", reason=_last_error_line(proc), suggestion=f"Try running: {' '.join(cmd)}", warnings=runtime_notes)
    pkg = detected.details.get("package_name") or app_name
    rec = _upsert_record(
        registry, name=app_name, version=detected.version, manager="npm", install_kind="node_pkg",
        source=source_url or str(src), source_url=source_url, package_name=pkg,
        install_path=prefix, bin_paths=[], aliases=[app_name, pkg],
        source_sha256=sha256_file(src) if src.is_file() else None, files=[],
        metadata={"npm_prefix": prefix},
    )
    return InstallResult(ok=True, name=app_name, version=detected.version, manager="npm", install_id=rec.id, message=f"Installed Node package '{pkg}' via npm (prefix: {prefix}).", instructions=[*runtime_notes, *_maybe_ensure_path(paths, config, dry_run=False, manager="npm")])


def _install_flatpak_file(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str | None,
    dry_run: bool,
) -> InstallResult:
    fp = shutil.which("flatpak")
    app_name = safe_name(name_override or detected.inferred_name)
    if not fp:
        return InstallResult(ok=False, name=app_name, manager="flatpak", reason="flatpak is not installed.", suggestion="Run `orbo managers install flatpak`.")
    scope = "--user" if config.prefer_user_scope else "--system"
    cmd = [fp, "install", scope, "-y", str(Path(detected.path).resolve())]
    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            manager="flatpak",
            message=f"[dry-run] Would run: {' '.join(cmd)}",
            instructions=_maybe_ensure_path(paths, config, dry_run=True, manager="flatpak"),
        )
    proc = _run_cmd(cmd)
    if proc.returncode != 0:
        return InstallResult(ok=False, name=app_name, manager="flatpak", reason=_last_error_line(proc), suggestion="Ensure Flathub remote is added: flatpak remote-add --user --if-not-exists flathub https://dl.flathub.org/repo/flathub.flatpakrepo")
    rec = _upsert_record(
        registry, name=app_name, version=detected.version, manager="flatpak", install_kind="flatpak",
        source=source_url or str(detected.path), source_url=source_url, package_name=app_name,
        install_path=None, bin_paths=[], aliases=[app_name],
        source_sha256=sha256_file(Path(detected.path)), files=[], metadata={"scope": scope},
    )
    return InstallResult(
        ok=True,
        name=app_name,
        version=detected.version,
        manager="flatpak",
        install_id=rec.id,
        message=f"Installed Flatpak '{app_name}'.",
        instructions=_maybe_ensure_path(paths, config, dry_run=False, manager="flatpak"),
    )


def _install_snap_file(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str | None,
    dry_run: bool,
    no_sudo: bool,
) -> InstallResult:
    snap = shutil.which("snap")
    app_name = safe_name(name_override or detected.inferred_name)
    if not snap:
        return InstallResult(ok=False, name=app_name, manager="snap", reason="snap is not installed.", suggestion="Run `orbo managers install snap`.")
    prefix = sudo_prefix(no_sudo=no_sudo)
    if prefix is None:
        return InstallResult(ok=False, name=app_name, manager="snap", reason="Installing a .snap requires root/sudo privileges.", suggestion=f"Run manually: sudo snap install {detected.path}")
    cmd = [*prefix, snap, "install", str(Path(detected.path).resolve())]
    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            manager="snap",
            message=f"[dry-run] Would run: {' '.join(cmd)}",
            instructions=_maybe_ensure_path(paths, config, dry_run=True, manager="snap"),
        )
    proc = _run_cmd(cmd)
    if proc.returncode != 0:
        return InstallResult(
            ok=False,
            name=app_name,
            manager="snap",
            reason=_last_error_line(proc),
            suggestion="Unasserted local .snap files require vendor assertion or explicit manual `sudo snap install --dangerous <file>`.",
        )
    rec = _upsert_record(
        registry, name=app_name, version=detected.version, manager="snap", install_kind="snap",
        source=source_url or str(detected.path), source_url=source_url, package_name=app_name,
        install_path=None, bin_paths=[], aliases=[app_name],
        source_sha256=sha256_file(Path(detected.path)), files=[],
    )
    return InstallResult(
        ok=True,
        name=app_name,
        version=detected.version,
        manager="snap",
        install_id=rec.id,
        message=f"Installed Snap '{app_name}'.",
        instructions=_maybe_ensure_path(paths, config, dry_run=False, manager="snap"),
    )


def _install_shell_script(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str | None,
    dry_run: bool,
    allow_scripts: bool,
    confirm_prompter: ConfirmPrompter | None,
) -> InstallResult:
    src = Path(detected.path).resolve()
    app_name = safe_name(name_override or detected.inferred_name)
    preview, risks = inspect_script_preview(src)
    risk_warnings = [f"Risk detected: {r}" for r in risks]
    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            manager="shell_script",
            message=f"[dry-run] Would request consent and execute shell script {src.name}.",
            warnings=risk_warnings or ["Shell scripts execute arbitrary code."],
        )
    if not allow_scripts:
        if confirm_prompter is None:
            return InstallResult(
                ok=False,
                name=app_name,
                manager="shell_script",
                reason="Refusing to execute shell installer script without explicit consent.",
                suggestion="Review the script first, then pass `--allow-scripts` or run interactively.",
                warnings=risk_warnings,
            )
        prompt_text = f"Execute shell script '{src.name}'?"
        if risks:
            prompt_text += "\nFlags: " + "; ".join(risks)
        if preview:
            prompt_text += "\nPreview:\n  " + "\n  ".join(preview[:6])
        if not confirm_prompter(prompt_text):
            return InstallResult(
                ok=False,
                name=app_name,
                manager="shell_script",
                reason="User declined shell script execution.",
                suggestion="Look for a .deb, .AppImage, Flatpak, or archive alternative instead.",
                warnings=risk_warnings,
            )

    src_sha = sha256_file(src)
    before_bins = snapshot_script_bin_dirs(paths)
    proc = _run_cmd(["sh", str(src)])
    if proc.returncode != 0:
        return InstallResult(
            ok=False,
            name=app_name,
            manager="shell_script",
            reason=f"Script exited with error: {_last_error_line(proc)}",
            suggestion="Inspect the script output above and verify prerequisites.",
            warnings=risk_warnings,
        )
    new_dirs, new_hooks = detect_new_script_shell_env(
        before_bins,
        paths,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )
    instructions: list[str] = []
    if new_dirs or new_hooks:
        path_res = ensure_path_entries(
            new_dirs,
            hooks=new_hooks,
            dry_run=False,
            auto_modify=config.auto_add_path,
        )
        instructions.extend(path_res.instructions)

    saved_copy = paths.managed_apps_dir / app_name / src.name
    saved_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, saved_copy)
    os.chmod(saved_copy, 0o600)
    rec = _upsert_record(
        registry,
        name=app_name,
        version=detected.version,
        manager="shell_script",
        install_kind="script",
        source=source_url or str(src),
        source_url=source_url,
        package_name=app_name,
        install_path=str(saved_copy),
        bin_paths=[],
        aliases=[app_name],
        source_sha256=src_sha,
        files=[_snapshot_file(saved_copy, "script")],
        metadata={"risks": risks},
    )
    return InstallResult(
        ok=True,
        name=app_name,
        version=detected.version,
        manager="shell_script",
        install_id=rec.id,
        install_path=str(saved_copy),
        message=f"Executed shell installer script '{src.name}' and archived its copy for audit.",
        instructions=instructions,
        warnings=risk_warnings,
    )


def _dispatch_detected_file(
    detected: DetectedFile,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None = None,
    source_url: str | None = None,
    dry_run: bool = False,
    allow_scripts: bool = False,
    no_sudo: bool = False,
    confirm_prompter: ConfirmPrompter | None = None,
    enable_containers: bool = False,
    prefer: str | None = None,
    image_tag: str | None = None,
    kube_namespace: str | None = None,
    kube_context: str | None = None,
    assume_yes: bool = False,
    runtime_prompter: Callable[[list[str]], str | None] | None = None,
) -> InstallResult:
    kind = detected.kind
    enabled = enabled_manager_names(config)

    # Map detected kind to manager toggle check
    kind_to_mgr = {
        "appimage": "appimage",
        "deb": "deb",
        "rpm": "rpm",
        "flatpak": "flatpak",
        "flatpakbundle": "flatpak",
        "flatpakref": "flatpak",
        "snap": "snap",
        "archive": "archive",
        "binary": "binary",
        "wheel": "wheel",
        "pyz": "wheel",
        "python_dir": "wheel",
        "node_pkg": "node_pkg",
        "node_dir": "node_pkg",
        "script": "shell_script",
    }
    req_mgr = kind_to_mgr.get(kind)
    if req_mgr and req_mgr not in enabled:
        return InstallResult(
            ok=False,
            name=safe_name(name_override or detected.inferred_name),
            manager=req_mgr,
            reason=f"Installer '{req_mgr}' is currently disabled or unavailable.",
            suggestion=f"Run `orbo managers enable {req_mgr}` (or `orbo managers install {req_mgr}`).",
        )

    if kind == "appimage":
        return _install_appimage(detected, paths, config, registry, name_override=name_override, source_url=source_url, dry_run=dry_run)
    if kind == "binary":
        return _install_binary(detected, paths, config, registry, name_override=name_override, source_url=source_url, dry_run=dry_run)
    if kind == "archive":
        return _install_archive(
            detected, paths, config, registry, name_override=name_override, source_url=source_url,
            dry_run=dry_run, allow_scripts=allow_scripts, no_sudo=no_sudo, confirm_prompter=confirm_prompter,
        )
    if kind == "deb":
        return _install_deb(detected, paths, config, registry, name_override=name_override, source_url=source_url, dry_run=dry_run, no_sudo=no_sudo)
    if kind == "rpm":
        return _install_rpm(detected, paths, config, registry, name_override=name_override, source_url=source_url, dry_run=dry_run, no_sudo=no_sudo)
    if kind in {"flatpak", "flatpakbundle", "flatpakref"}:
        return _install_flatpak_file(detected, paths, config, registry, name_override=name_override, source_url=source_url, dry_run=dry_run)
    if kind == "snap":
        return _install_snap_file(detected, paths, config, registry, name_override=name_override, source_url=source_url, dry_run=dry_run, no_sudo=no_sudo)
    if kind in {"wheel", "pyz", "python_dir"}:
        return _install_python_artifact(detected, paths, config, registry, name_override=name_override, source_url=source_url, dry_run=dry_run)
    if kind in {"node_pkg", "node_dir"}:
        return _install_node_artifact(detected, paths, config, registry, name_override=name_override, source_url=source_url, dry_run=dry_run)
    if kind == "script":
        return _install_shell_script(
            detected, paths, config, registry, name_override=name_override, source_url=source_url,
            dry_run=dry_run, allow_scripts=allow_scripts, confirm_prompter=confirm_prompter,
        )
    if kind in {"containerfile", "compose", "k8s_manifest", "k8s_kustomize", "helm_chart"}:
        from .containers import build_or_apply_container, detect_container_artifact

        cart = detect_container_artifact(detected.path)
        if cart is None:
            return InstallResult(
                ok=False,
                name=safe_name(name_override or detected.inferred_name),
                reason=f"Could not load container artifact from {detected.path}.",
            )
        rt_override = None
        if prefer and resolve_manager_alias(prefer) in {"podman", "docker", "kubernetes"}:
            rt_override = resolve_manager_alias(prefer)
        return build_or_apply_container(
            cart,
            paths,
            config,
            registry,
            runtime_override=rt_override,
            name_override=name_override,
            image_tag=image_tag,
            namespace=kube_namespace,
            kube_context=kube_context,
            dry_run=dry_run,
            assume_yes=assume_yes,
            allow_explicit=enable_containers or (rt_override is not None),
            confirm_prompter=confirm_prompter,
            runtime_prompter=runtime_prompter,
        )
    if kind == "unsupported":
        return InstallResult(
            ok=False,
            name=safe_name(name_override or detected.inferred_name),
            reason=f"Unsupported filetype: {detected.details.get('label', detected.extension)}.",
            suggestion=detected.details.get("suggestion") or "Run `orbo ask` for a compatible Linux alternative.",
        )
    if kind == "source_dir":
        build_file = detected.details.get("build_file", "build system")
        return InstallResult(
            ok=False,
            name=safe_name(name_override or detected.inferred_name),
            reason=f"Directory is a source project ({build_file}), not a packaged installer.",
            suggestion="Build it explicitly with the project's toolchain, or ask `orbo ask` for a prebuilt package.",
            warnings=detected.warnings,
        )
    return InstallResult(
        ok=False,
        name=safe_name(name_override or detected.inferred_name),
        reason=f"Could not determine how to install '{Path(detected.path).name}'.",
        suggestion="Check the file type, or run `orbo ask` with the program name for install guidance.",
        warnings=detected.warnings,
    )


def install_local_path(
    target_path: str | Path,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None = None,
    source_url: str | None = None,
    dry_run: bool = False,
    allow_scripts: bool = False,
    no_sudo: bool = False,
    confirm_prompter: ConfirmPrompter | None = None,
    enable_containers: bool = False,
    prefer: str | None = None,
    image_tag: str | None = None,
    kube_namespace: str | None = None,
    kube_context: str | None = None,
    assume_yes: bool = False,
    runtime_prompter: Callable[[list[str]], str | None] | None = None,
) -> InstallResult:
    """Detect and install a local file or directory."""
    try:
        detected = detect_local_file(target_path)
    except FileNotFoundError as exc:
        raw = str(target_path).strip()
        if raw and "/" not in raw and not raw.startswith((".", "~")):
            suggestion = f"Check the path spelling, or search for a package with `orbo get {raw}`."
        else:
            suggestion = "Check the path spelling, or pass a valid URL (e.g., https://...)."
        return InstallResult(
            ok=False,
            reason=str(exc),
            suggestion=suggestion,
        )
    return _dispatch_detected_file(
        detected,
        paths,
        config,
        registry,
        name_override=name_override,
        source_url=source_url,
        dry_run=dry_run,
        allow_scripts=allow_scripts,
        no_sudo=no_sudo,
        confirm_prompter=confirm_prompter,
        enable_containers=enable_containers,
        prefer=prefer,
        image_tag=image_tag,
        kube_namespace=kube_namespace,
        kube_context=kube_context,
        assume_yes=assume_yes,
        runtime_prompter=runtime_prompter,
    )


_MANAGER_RUNTIME_NAMES: dict[str, tuple[str, ...]] = {
    "npm": ("node", "nodejs"),
    "node_pkg": ("node", "nodejs"),
    "uv": ("uv",),
    "pipx": ("pipx",),
    "pixi": ("pixi",),
}
_RUNTIME_AUTOUPDATE_TTL_SECONDS = 6 * 3600
_RUNTIME_VERSION_ERROR_RE = re.compile(
    r"(?:EBADENGINE|Unsupported engine|requires\s+(?:a\s+)?Node(?:\.js)?\b|"
    r"Cannot find module .*npm-cli\.js|Requires-Python|rustc\s+[0-9.]+\s+is not supported)",
    re.IGNORECASE,
)


def _npm_has_explicit_version(spec: str) -> bool:
    s = spec.strip()
    if s.startswith("@"):
        return s.count("@") >= 2
    return "@" in s


def _py_has_explicit_version(spec: str) -> bool:
    return any(op in spec for op in ("==", ">=", "<=", "~=", "!=", "@"))


def _looks_like_runtime_version_error(output: str) -> bool:
    return bool(_RUNTIME_VERSION_ERROR_RE.search(output or ""))


def _maybe_auto_update_runtime(
    mgr: str,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    force: bool = False,
    no_sudo: bool = False,
    offline: bool = False,
) -> tuple[bool, str | None]:
    """Auto-update an orbo-managed runtime (e.g., Node.js for npm) unless pinned or disabled."""
    if not config.auto_update or offline:
        return False, None
    runtime_names = _MANAGER_RUNTIME_NAMES.get(mgr)
    if not runtime_names:
        return False, None

    rec: TrackedInstall | None = None
    for candidate in registry.list_installs():
        names = {candidate.name.lower(), (candidate.package_name or "").lower()}
        if names & set(runtime_names):
            rec = candidate
            break
    if rec is None or rec.metadata.get("pinned_version"):
        return False, None

    cache_file = paths.cache_dir / "runtime_autoupdate.json"
    now = time.time()
    cache_data: dict[str, float] = {}
    try:
        if cache_file.exists():
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cache_data = {str(k): float(v) for k, v in raw.items()}
    except (OSError, json.JSONDecodeError, ValueError):
        cache_data = {}

    last_checked = cache_data.get(rec.id, 0.0)
    if not force and (now - last_checked) < _RUNTIME_AUTOUPDATE_TTL_SECONDS:
        return False, None

    cache_data[rec.id] = now
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache_data), encoding="utf-8")
    except OSError:
        pass

    from .updater import update_installs

    items = update_installs(
        [rec],
        paths,
        config,
        registry,
        dry_run=False,
        offline=False,
        no_sudo=no_sudo,
    )
    if items and items[0].status == "updated":
        upd = items[0]
        return True, f"Auto-updated orbo-managed '{rec.name}' ({upd.old_version or '?'} -> {upd.new_version or 'latest'})."
    return False, None


def _install_via_manager_pkg(
    route: RouteCandidate,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str,
    dry_run: bool,
    no_sudo: bool,
    exact_version: bool = False,
    no_auto_update: bool = False,
    offline: bool = False,
) -> InstallResult:
    mgr = resolve_manager_alias(route.manager)
    pkg = route.package_name or route.target
    target_spec = route.target or pkg
    app_name = safe_name(name_override or pkg)
    prefix = sudo_prefix(no_sudo=no_sudo)
    pinned_ver = route.metadata.get("pinned_version") or (route.version if exact_version else None)

    if mgr == "apt":
        if prefix is None:
            return InstallResult(ok=False, name=app_name, manager="apt", reason="apt install requires sudo.", suggestion=f"Run: sudo apt-get install -y {pkg}")
        cmd = [*prefix, "apt-get", "install", "-y", "--", pkg]
    elif mgr == "flatpak":
        scope = "--user" if config.prefer_user_scope else "--system"
        cmd = ["flatpak", "install", scope, "-y", pkg]
    elif mgr == "snap":
        if prefix is None:
            return InstallResult(ok=False, name=app_name, manager="snap", reason="snap install requires sudo.", suggestion=f"Run: sudo snap install {pkg}")
        cmd = [*prefix, "snap", "install", pkg]
    elif mgr == "uv":
        if exact_version or _py_has_explicit_version(target_spec):
            cmd = ["uv", "tool", "install", target_spec]
        else:
            cmd = ["uv", "tool", "install", "--upgrade", target_spec]
    elif mgr == "pipx":
        if exact_version or _py_has_explicit_version(target_spec):
            cmd = ["pipx", "install", target_spec]
        else:
            cmd = ["pipx", "install", "--force", target_spec]
    elif mgr == "npm":
        npm_prefix = config.npm_prefix or str(paths.bin_dir.parent)
        npm_spec = target_spec if (exact_version or _npm_has_explicit_version(target_spec)) else f"{target_spec}@latest"
        cmd = ["npm", "install", "-g", "--prefix", npm_prefix, npm_spec]
    elif mgr == "cargo":
        if pinned_ver:
            cmd = ["cargo", "install", pkg, "--version", str(pinned_ver)]
        else:
            cmd = ["cargo", "install", pkg]
    elif mgr == "brew":
        cmd = ["brew", "install", pkg]
    elif mgr == "pixi":
        cmd = ["pixi", "global", "install", pkg]
    else:
        return InstallResult(ok=False, name=app_name, manager=mgr, reason=f"Unsupported manager route: {mgr}", suggestion="Run `orbo managers list` to inspect enabled managers.")

    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            manager=mgr,
            chosen_route=route,
            message=f"Would run: {' '.join(cmd)}",
            instructions=_maybe_ensure_path(paths, config, dry_run=True, manager=mgr),
        )

    runtime_notes: list[str] = []
    updated_runtime = False
    if not no_auto_update and not exact_version:
        updated_runtime, note = _maybe_auto_update_runtime(
            mgr, paths, config, registry, force=False, no_sudo=no_sudo, offline=offline,
        )
        if note:
            runtime_notes.append(note)

    proc = _run_cmd(cmd)
    if proc.returncode != 0 and not updated_runtime and not no_auto_update and not exact_version:
        combined_err = f"{proc.stderr or ''}\n{proc.stdout or ''}"
        if _looks_like_runtime_version_error(combined_err):
            did_upd, note = _maybe_auto_update_runtime(
                mgr, paths, config, registry, force=True, no_sudo=no_sudo, offline=offline,
            )
            if did_upd:
                if note:
                    runtime_notes.append(note)
                proc = _run_cmd(cmd)

    if proc.returncode != 0:
        return InstallResult(
            ok=False,
            name=app_name,
            manager=mgr,
            chosen_route=route,
            reason=f"{mgr} installation failed: {_last_error_line(proc)}",
            suggestion=f"Try running manually: {' '.join(cmd)}",
            warnings=runtime_notes,
        )

    metadata: dict[str, Any] = {}
    if mgr == "flatpak":
        metadata["scope"] = "--user" if config.prefer_user_scope else "--system"
    if mgr == "npm":
        metadata["npm_prefix"] = config.npm_prefix or str(paths.bin_dir.parent)
    if pinned_ver:
        metadata["pinned_version"] = str(pinned_ver)

    rec = _upsert_record(
        registry,
        name=app_name,
        version=route.version,
        manager=mgr,
        install_kind=mgr,
        source=source_url,
        source_url=source_url,
        package_name=pkg,
        install_path=metadata.get("npm_prefix"),
        bin_paths=[],
        aliases=[app_name, pkg],
        source_sha256=None,
        files=[],
        metadata=metadata,
    )
    instructions = [*runtime_notes, *_maybe_ensure_path(paths, config, dry_run=False, manager=mgr)]
    if mgr == "apt":
        extra_dirs = detect_deb_extra_bin_dirs(pkg)
        if extra_dirs:
            path_res = ensure_path_entries(extra_dirs, dry_run=False, auto_modify=config.auto_add_path)
            instructions.extend(path_res.instructions)
    return InstallResult(
        ok=True,
        name=app_name,
        version=route.version,
        manager=mgr,
        install_id=rec.id,
        chosen_route=route,
        message=f"Installed '{pkg}' via {mgr}.",
        instructions=instructions,
    )


def _install_python_lib_route(
    route: RouteCandidate,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None,
    source_url: str,
    dry_run: bool,
    exact_version: bool = False,
) -> InstallResult:
    """Install a Python library or hardware-matched wheel (e.g. PyTorch) into an isolated venv."""
    pkg = route.package_name or route.target
    target_spec = route.target or pkg
    if exact_version and route.version and not _py_has_explicit_version(target_spec):
        target_spec = f"{pkg}=={route.version}"
    app_name = safe_name(name_override or pkg)
    venv_dir = paths.venvs_dir / app_name

    raw_index = route.metadata.get("index_url") if isinstance(route.metadata, dict) else None
    index_url: str | None = None
    if isinstance(raw_index, str) and raw_index.strip():
        try:
            validate_url(raw_index.strip(), allow_http=config.allow_http_download, allow_file=False)
            index_url = raw_index.strip()
        except SecurityError as exc:
            return InstallResult(
                ok=False,
                name=app_name,
                manager="wheel",
                chosen_route=route,
                reason=f"Unsafe Python wheel index URL: {exc}",
                suggestion="Use an https:// package index URL.",
            )

    enabled = enabled_manager_names(config)
    uv_bin = shutil.which("uv") if "uv" in enabled else None
    index_args = ["--index-url", index_url] if index_url else []

    if dry_run:
        via = f"uv pip install ({venv_dir})" if uv_bin else f"venv pip install ({venv_dir})"
        idx_note = f" from {index_url}" if index_url else ""
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            version=route.version,
            manager="wheel",
            chosen_route=route,
            install_path=str(venv_dir),
            message=f"Would install Python wheel/package '{target_spec}'{idx_note} into isolated venv via {via}.",
            instructions=_maybe_ensure_path(paths, config, dry_run=True, manager="wheel"),
        )

    _backup_existing_if_present(registry, paths, name=app_name, manager="wheel", package_name=pkg)
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    bin_dir_v = venv_dir / "bin"
    before = set(bin_dir_v.iterdir()) if bin_dir_v.is_dir() else set()

    if uv_bin:
        proc_v = _run_cmd([uv_bin, "venv", "--allow-existing", str(venv_dir)])
        if proc_v.returncode != 0:
            return InstallResult(
                ok=False,
                name=app_name,
                manager="wheel",
                chosen_route=route,
                reason=_last_error_line(proc_v),
                suggestion="Verify Python 3.11+ / uv setup.",
            )
        py_bin = bin_dir_v / "python"
        cmd = [uv_bin, "pip", "install", "--python", str(py_bin), *index_args, target_spec]
    else:
        proc_v = _run_cmd(["python3", "-m", "venv", str(venv_dir)])
        if proc_v.returncode != 0:
            return InstallResult(
                ok=False,
                name=app_name,
                manager="wheel",
                chosen_route=route,
                reason=_last_error_line(proc_v),
                suggestion="Install `uv` or `python3-venv`.",
            )
        pip_bin = bin_dir_v / "pip"
        if not pip_bin.exists():
            return InstallResult(
                ok=False,
                name=app_name,
                manager="wheel",
                chosen_route=route,
                reason="Created venv does not include pip.",
                suggestion="Install `uv` (recommended) or `python3-pip`.",
            )
        cmd = [str(pip_bin), "install", "--upgrade", *index_args, target_spec]

    proc_i = _run_cmd(cmd, timeout=900)
    if proc_i.returncode != 0:
        return InstallResult(
            ok=False,
            name=app_name,
            manager="wheel",
            chosen_route=route,
            reason=_last_error_line(proc_i),
            suggestion=f"Try running manually: {' '.join(cmd)}",
        )

    after = set(bin_dir_v.iterdir()) if bin_dir_v.is_dir() else set()
    new_bins = sorted(p for p in (after - before) if p.is_file() and (p.stat().st_mode & 0o111) and not p.name.startswith("python"))
    bin_paths: list[str] = []
    tracked: list[TrackedFile] = []
    paths.bin_dir.mkdir(parents=True, exist_ok=True)
    for nb in new_bins:
        link = paths.bin_dir / nb.name
        _create_symlink(nb, link)
        bin_paths.append(str(link))
        tracked.append(_snapshot_file(nb, "venv_bin"))
        tracked.append(_snapshot_file(link, "symlink"))

    meta: dict[str, Any] = {"venv_python": str(bin_dir_v / "python")}
    if index_url:
        meta["index_url"] = index_url
    if exact_version and route.version:
        meta["pinned_version"] = route.version

    rec = _upsert_record(
        registry,
        name=app_name,
        version=route.version,
        manager="wheel",
        install_kind="wheel",
        source=source_url,
        source_url=source_url,
        package_name=pkg,
        install_path=str(venv_dir),
        bin_paths=bin_paths,
        aliases=[app_name, pkg, *(Path(p).name for p in bin_paths)],
        source_sha256=None,
        files=tracked,
        metadata=meta,
    )
    instructions = [
        *_maybe_ensure_path(paths, config, dry_run=False, manager="wheel"),
        f"Activate or invoke via `{bin_dir_v / 'python'}` (e.g. `{bin_dir_v / 'python'} -c \"import {pkg.replace('-', '_')}; print('ok')\"`).",
    ]
    return InstallResult(
        ok=True,
        name=app_name,
        version=route.version,
        manager="wheel",
        install_id=rec.id,
        chosen_route=route,
        install_path=str(venv_dir),
        bin_paths=bin_paths,
        message=f"Installed Python wheel '{pkg}' into isolated venv {venv_dir}.",
        instructions=instructions,
    )


def install_route(
    chosen: RouteCandidate,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    source_url: str | None = None,
    name_override: str | None = None,
    dry_run: bool = False,
    allow_scripts: bool = False,
    no_sudo: bool = False,
    exact_version: bool = False,
    no_auto_update: bool = False,
    offline: bool = False,
    confirm_prompter: ConfirmPrompter | None = None,
    candidates: list[RouteCandidate] | None = None,
    warnings: list[str] | None = None,
    tie_auto_resolved: bool = False,
) -> InstallResult:
    """Execute a pre-selected `RouteCandidate` (package manager or download URL)."""
    canonical_source = str(chosen.metadata.get("source_url")) if (chosen.metadata.get("source_url") and not exact_version) else None
    effective_source = canonical_source or source_url or chosen.target
    all_candidates = candidates if candidates is not None else [chosen]
    all_warnings = list(warnings or [])

    if chosen.kind == "python_lib":
        res = _install_python_lib_route(
            chosen,
            paths,
            config,
            registry,
            name_override=name_override,
            source_url=effective_source,
            dry_run=dry_run,
            exact_version=exact_version,
        )
        res.candidates = all_candidates
        res.warnings = [*all_warnings, *res.warnings]
        res.tie_auto_resolved = tie_auto_resolved
        return res

    if chosen.kind == "manager_pkg":
        res = _install_via_manager_pkg(
            chosen,
            paths,
            config,
            registry,
            name_override=name_override,
            source_url=effective_source,
            dry_run=dry_run,
            no_sudo=no_sudo,
            exact_version=exact_version,
            no_auto_update=no_auto_update,
            offline=offline,
        )
        res.candidates = all_candidates
        res.warnings = [*all_warnings, *res.warnings]
        res.tie_auto_resolved = tie_auto_resolved
        return res

    # Download artifact and dispatch locally
    if dry_run:
        return InstallResult(
            ok=True,
            dry_run=True,
            name=safe_name(name_override or chosen.package_name or infer_app_name(chosen.target)),
            version=chosen.version,
            manager=chosen.manager,
            chosen_route=chosen,
            candidates=all_candidates,
            tie_auto_resolved=tie_auto_resolved,
            warnings=all_warnings,
            message=f"Would download {chosen.target} and install via '{chosen.manager}'.",
            instructions=_maybe_ensure_path(paths, config, dry_run=True),
        )

    paths.staging_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(paths.staging_dir), prefix="dl-") as tmp:
        try:
            dl_path, _sha = _download_file(
                chosen.target,
                Path(tmp),
                allow_http=config.allow_http_download,
                max_mb=config.max_download_mb,
                expected_sha256=chosen.checksum_sha256,
                checksum_url=chosen.checksum_url,
            )
        except (SecurityError, urllib.error.URLError, TimeoutError, OSError) as exc:
            return InstallResult(
                ok=False,
                manager=chosen.manager,
                chosen_route=chosen,
                candidates=all_candidates,
                warnings=all_warnings,
                reason=f"Download failed: {exc}",
                suggestion="Check your network connection, URL validity, and checksum configuration.",
            )

        res = install_local_path(
            dl_path,
            paths,
            config,
            registry,
            name_override=name_override or chosen.package_name,
            source_url=effective_source,
            dry_run=False,
            allow_scripts=allow_scripts,
            no_sudo=no_sudo,
            confirm_prompter=confirm_prompter,
        )
        res.chosen_route = chosen
        res.candidates = all_candidates
        res.warnings = [*all_warnings, *res.warnings]
        res.tie_auto_resolved = tie_auto_resolved
        if res.ok and res.install_id and chosen.metadata:
            rec = registry.get_install(res.install_id)
            if rec:
                rec.metadata.update(chosen.metadata)
                if exact_version and (res.version or chosen.version):
                    rec.metadata["pinned_version"] = res.version or chosen.version
                elif not exact_version:
                    rec.metadata.pop("pinned_version", None)
                registry.upsert_install(rec)
        return res


def install_from_url(
    url: str,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    name_override: str | None = None,
    prefer: str | None = None,
    prompt_on_tie: bool | None = None,
    on_tie: str | None = None,
    dry_run: bool = False,
    offline: bool = False,
    allow_scripts: bool = False,
    no_sudo: bool = False,
    exact_version: bool = False,
    no_auto_update: bool = False,
    tie_prompter: TiePrompter | None = None,
    confirm_prompter: ConfirmPrompter | None = None,
) -> InstallResult:
    """Resolve installation routes for a URL, handle ties, download, and install."""
    try:
        parsed = validate_url(url, allow_http=config.allow_http_download)
    except SecurityError as exc:
        return InstallResult(
            ok=False,
            reason=str(exc),
            suggestion="Pass a valid https:// URL or local filesystem path.",
        )

    if parsed.scheme.lower() == "file":
        local = Path(urllib.parse.unquote(parsed.path))
        return install_local_path(
            local,
            paths,
            config,
            registry,
            name_override=name_override,
            source_url=None,
            dry_run=dry_run,
            allow_scripts=allow_scripts,
            no_sudo=no_sudo,
            confirm_prompter=confirm_prompter,
        )

    session = get_active_session()
    if session is not None:
        session.set_phase("Resolving routes", 0.1, detail=url)
    candidates, warnings = analyze_url_routes(url, config, offline=offline, exact_version=exact_version)
    if not candidates:
        is_portal_like = not parsed.path or parsed.path == "/" or any(
            tok in parsed.path.lower() for tok in ("/login", "/signin", "/console", "/portal", "/dashboard")
        )
        if is_portal_like:
            suggestion = (
                "This URL looks like a website or login portal rather than a direct installer. "
                "Download the Linux package (.deb/.AppImage/.tar.gz) in your browser, then run `orbo <path-to-file>`."
            )
        else:
            suggestion = "Check `orbo managers list`, pass a direct download URL (.deb/.AppImage/.tar.gz), or download the file manually and run `orbo <path>`."
        return InstallResult(
            ok=False,
            warnings=warnings,
            reason="Could not find any compatible, enabled installation route for this URL.",
            suggestion=suggestion,
        )

    chosen: RouteCandidate | None = None
    tie_auto_resolved = False

    if prefer:
        pref_mgr = resolve_manager_alias(prefer)
        matching = [c for c in candidates if resolve_manager_alias(c.manager) == pref_mgr]
        if not matching:
            avail = ", ".join(sorted({c.manager for c in candidates}))
            return InstallResult(
                ok=False,
                candidates=candidates,
                warnings=warnings,
                reason=f"Preferred route '{prefer}' is not available for this URL.",
                suggestion=f"Choose one of the detected routes: {avail}",
            )
        chosen = matching[0]
    else:
        tied = find_tied_routes(candidates)
        effective_prompt = config.prompt_on_tie if prompt_on_tie is None else prompt_on_tie
        effective_on_tie = on_tie or ("prompt" if effective_prompt else (config.on_tie if config.on_tie != "prompt" else "first"))

        if len(tied) > 1:
            if effective_prompt and effective_on_tie == "prompt" and tie_prompter is not None:
                picked = tie_prompter(tied)
                if picked is None:
                    return InstallResult(
                        ok=False,
                        candidates=candidates,
                        warnings=warnings,
                        reason="Installation cancelled during route selection.",
                        suggestion="Re-run with `--prefer <manager>` or `--no-prompt` to skip selection.",
                    )
                chosen = picked
            elif effective_on_tie == "fail":
                names = ", ".join(c.label for c in tied)
                return InstallResult(
                    ok=False,
                    candidates=candidates,
                    warnings=warnings,
                    reason=f"Multiple equal installation routes found: {names}",
                    suggestion="Pass `--prefer <manager>` or enable prompting (`orbo config prompt on`).",
                )
            else:
                chosen = tied[0]
                tie_auto_resolved = True
                warnings.append(
                    f"Tie resolved automatically via configured priority order: picked {chosen.label} over "
                    + ", ".join(c.label for c in tied[1:])
                )
        else:
            chosen = candidates[0]

    assert chosen is not None
    return install_route(
        chosen,
        paths,
        config,
        registry,
        source_url=url,
        name_override=name_override,
        dry_run=dry_run,
        allow_scripts=allow_scripts,
        no_sudo=no_sudo,
        exact_version=exact_version,
        no_auto_update=no_auto_update,
        offline=offline,
        confirm_prompter=confirm_prompter,
        candidates=candidates,
        warnings=warnings,
        tie_auto_resolved=tie_auto_resolved,
    )


def install_target(
    target: str,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    **kwargs: Any,
) -> InstallResult:
    """Install either a URL or local path automatically."""
    raw = target.strip()
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        return install_from_url(
            raw,
            paths,
            config,
            registry,
            name_override=kwargs.get("name_override"),
            prefer=kwargs.get("prefer"),
            prompt_on_tie=kwargs.get("prompt_on_tie"),
            on_tie=kwargs.get("on_tie"),
            dry_run=kwargs.get("dry_run", False),
            offline=kwargs.get("offline", False),
            allow_scripts=kwargs.get("allow_scripts", False),
            no_sudo=kwargs.get("no_sudo", False),
            exact_version=kwargs.get("exact_version", False),
            no_auto_update=kwargs.get("no_auto_update", False),
            tie_prompter=kwargs.get("tie_prompter"),
            confirm_prompter=kwargs.get("confirm_prompter"),
        )
    return install_local_path(
        raw,
        paths,
        config,
        registry,
        name_override=kwargs.get("name_override"),
        source_url=None,
        dry_run=kwargs.get("dry_run", False),
        allow_scripts=kwargs.get("allow_scripts", False),
        no_sudo=kwargs.get("no_sudo", False),
        confirm_prompter=kwargs.get("confirm_prompter"),
        enable_containers=kwargs.get("enable_containers", False),
        prefer=kwargs.get("prefer"),
        image_tag=kwargs.get("image_tag"),
        kube_namespace=kwargs.get("kube_namespace"),
        kube_context=kwargs.get("kube_context"),
        assume_yes=kwargs.get("assume_yes", False),
        runtime_prompter=kwargs.get("runtime_prompter"),
    )


def remove_tracked_install(
    record: TrackedInstall,
    registry: Registry,
    *,
    dry_run: bool = False,
    no_sudo: bool = False,
    skip_paths: set[str] | None = None,
) -> InstallResult:
    """Cleanly uninstall a tracked installation and remove it from the registry."""
    mgr = record.manager
    pkg = record.package_name or record.name
    protected = {str(Path(p)) for p in (skip_paths or ())}

    if record.install_kind in {"container_image", "compose", "k8s_manifest", "k8s_kustomize", "helm_chart"}:
        from .containers import remove_container_install

        return remove_container_install(record, registry, dry_run=dry_run)

    if record.install_kind in {"appimage", "binary", "archive", "rpm_extracted", "pyz", "script", "wheel"} and record.install_path:
        extra_desktops = [Path(tf.path) for tf in record.files if tf.kind == "desktop" and str(Path(tf.path)) not in protected]
        extracted_dir_meta = record.metadata.get("extracted_dir") if isinstance(record.metadata, dict) else None
        extra_dirs = [
            Path(extracted_dir_meta)
            for _ in ([1] if isinstance(extracted_dir_meta, str) and extracted_dir_meta and str(Path(extracted_dir_meta)) not in protected else [])
        ]
        bin_targets = [Path(p) for p in record.bin_paths if str(Path(p)) not in protected]
        ip = Path(record.install_path)
        ip_targets = [] if str(ip) in protected else [ip]
        targets = [*ip_targets, *extra_dirs, *bin_targets, *extra_desktops]
        if dry_run:
            return InstallResult(ok=True, dry_run=True, name=record.name, manager=mgr, message=f"[dry-run] Would remove {', '.join(str(t) for t in targets)} and unregister {record.id}.")
        for p in bin_targets:
            if p.is_symlink() or p.is_file():
                p.unlink(missing_ok=True)
        for dp in extra_desktops:
            if dp.is_symlink() or dp.is_file():
                dp.unlink(missing_ok=True)
        for ed in extra_dirs:
            if ed.is_dir():
                shutil.rmtree(ed, ignore_errors=True)
        for target_ip in ip_targets:
            if target_ip.is_dir():
                shutil.rmtree(target_ip, ignore_errors=True)
            elif target_ip.exists() or target_ip.is_symlink():
                target_ip.unlink(missing_ok=True)
        registry.remove_install(record.id)
        return InstallResult(ok=True, name=record.name, manager=mgr, message=f"Removed '{record.name}' and cleaned up tracked files.")

    prefix = sudo_prefix(no_sudo=no_sudo)
    cmd: list[str] | None = None
    if mgr == "apt":
        cmd = [*prefix, "apt-get", "remove", "-y", "--", pkg] if prefix is not None else None
    elif mgr == "flatpak":
        scope = record.metadata.get("scope", "--user")
        cmd = ["flatpak", "uninstall", scope, "-y", pkg]
    elif mgr == "snap":
        cmd = [*prefix, "snap", "remove", pkg] if prefix is not None else None
    elif mgr == "uv":
        cmd = ["uv", "tool", "uninstall", pkg]
    elif mgr == "pipx":
        cmd = ["pipx", "uninstall", pkg]
    elif mgr == "npm":
        npm_prefix = record.metadata.get("npm_prefix") or record.install_path
        cmd = ["npm", "uninstall", "-g", *(["--prefix", npm_prefix] if npm_prefix else []), pkg]
    elif mgr == "cargo":
        cmd = ["cargo", "uninstall", pkg]
    elif mgr == "brew":
        cmd = ["brew", "uninstall", pkg]
    elif mgr == "pixi":
        cmd = ["pixi", "global", "uninstall", pkg]

    if not cmd:
        return InstallResult(ok=False, name=record.name, manager=mgr, reason="Cannot run package removal without required privileges or manager.", suggestion=f"Uninstall '{pkg}' manually using {mgr}.")
    if dry_run:
        return InstallResult(ok=True, dry_run=True, name=record.name, manager=mgr, message=f"[dry-run] Would run: {' '.join(cmd)}")
    proc = _run_cmd(cmd)
    if proc.returncode != 0:
        return InstallResult(ok=False, name=record.name, manager=mgr, reason=_last_error_line(proc), suggestion=f"Try running manually: {' '.join(cmd)}")
    registry.remove_install(record.id)
    return InstallResult(ok=True, name=record.name, manager=mgr, message=f"Uninstalled '{pkg}' via {mgr} and removed from registry.")
