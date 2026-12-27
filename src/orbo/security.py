"""Security utilities: hashing, safe extraction, URL/path validation, ELF checks."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import stat
import subprocess
import tarfile
import urllib.parse
import zipfile
from pathlib import Path

SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
VERSION_RE = re.compile(r"v?(\d+\.\d+(?:\.\d+)?(?:[-+.~][0-9A-Za-z._-]+)?)")

ELF_MACHINES = {
    0x03: "i386",
    0x28: "arm",
    0x3E: "x86_64",
    0xB7: "aarch64",
    0xF3: "riscv64",
    0x14: "ppc",
    0x15: "ppc64",
    0x16: "s390x",
}

ARCH_ALIASES = {
    "x86_64": ("x86_64", "amd64", "x64", "x86-64"),
    "aarch64": ("aarch64", "arm64", "armv8", "armv8l"),
    "i386": ("i386", "i686", "x86", "ia32", "386"),
    "arm": ("armv7l", "armv7", "armhf", "arm"),
    "riscv64": ("riscv64",),
}

SCRIPT_RISK_PATTERNS = [
    (re.compile(r"\b(?:curl|wget)\b.*\|\s*(?:sudo\s+)?(?:ba|z|da|k)?sh\b", re.IGNORECASE), "Downloads and pipes remote code directly into a shell"),
    (re.compile(r"\bsudo\b"), "Invokes sudo (elevated privileges)"),
    (re.compile(r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+/(\s|$|\*)", re.IGNORECASE), "Contains destructive root-level rm -rf pattern"),
    (re.compile(r"\bchmod\s+(?:[0-7]*[46][0-7]{3}|[ug]\+s)\b"), "Sets setuid or setgid permission bit"),
    (re.compile(r"\b(?:eval|base64\s+-d)\b"), "Uses dynamic eval or base64 decoding"),
]


class SecurityError(ValueError):
    """Raised when an artifact or URL violates safety invariants."""


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(raw: str, fallback: str = "app") -> str:
    """Sanitize an application or command name for filesystem/CLI use."""
    cleaned = raw.strip().replace("\\", "/")
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    cleaned = SAFE_NAME_RE.sub("-", cleaned).strip(".-_")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned[:80].lower()


def normalize_host_arch(machine: str | None = None) -> str:
    """Normalize host CPU architecture string."""
    raw = (machine or platform.machine()).strip().lower()
    for canonical, aliases in ARCH_ALIASES.items():
        if raw == canonical or raw in aliases:
            return canonical
    return raw or "unknown"


def arch_aliases(arch: str) -> tuple[str, ...]:
    """Return known equivalent tokens for a canonical architecture name."""
    norm = normalize_host_arch(arch)
    return ARCH_ALIASES.get(norm, (norm,))


def detect_elf_arch(path: Path) -> str | None:
    """Inspect ELF header and return canonical architecture, or None if not ELF."""
    try:
        with path.open("rb") as fh:
            header = fh.read(20)
    except OSError:
        return None
    if len(header) < 20 or header[:4] != b"\x7fELF":
        return None
    ei_data = header[5]
    endian = "little" if ei_data == 1 else "big" if ei_data == 2 else None
    if endian is None:
        return None
    e_machine = int.from_bytes(header[18:20], endian)
    return ELF_MACHINES.get(e_machine, f"elf-0x{e_machine:x}")


def is_appimage_elf(path: Path) -> bool:
    """Detect AppImage Type 1 or Type 2 magic signature in ELF header."""
    try:
        with path.open("rb") as fh:
            header = fh.read(16)
    except OSError:
        return False
    return (
        len(header) >= 11
        and header[:4] == b"\x7fELF"
        and header[8:11] in {b"AI\x01", b"AI\x02"}
    )


def has_libfuse2() -> bool:
    """Return True if libfuse.so.2 (required to mount Type 2 AppImages via FUSE) is installed."""
    lib_dirs: list[Path] = [
        Path("/lib"),
        Path("/lib64"),
        Path("/usr/lib"),
        Path("/usr/lib64"),
        Path("/lib/x86_64-linux-gnu"),
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/lib/aarch64-linux-gnu"),
        Path("/usr/lib/aarch64-linux-gnu"),
        Path("/lib/i386-linux-gnu"),
        Path("/usr/lib/i386-linux-gnu"),
        Path("/usr/local/lib"),
        Path("/usr/local/lib64"),
    ]
    for raw_dir in (os.environ.get("LD_LIBRARY_PATH") or "").split(":"):
        if raw_dir.strip():
            lib_dirs.append(Path(raw_dir.strip()))

    for d in lib_dirs:
        if not d.is_dir():
            continue
        try:
            for entry in d.iterdir():
                if entry.name == "libfuse.so.2" or entry.name.startswith("libfuse.so.2."):
                    return True
        except OSError:
            continue

    ldconfig = shutil.which("ldconfig") or ("/sbin/ldconfig" if Path("/sbin/ldconfig").is_file() else None)
    if ldconfig:
        try:
            proc = subprocess.run([ldconfig, "-p"], check=False, capture_output=True, text=True, timeout=5)
            if proc.returncode == 0 and "libfuse.so.2" in proc.stdout:
                return True
        except (OSError, subprocess.SubprocessError):
            return False  # ldconfig unavailable or failed; assume libfuse2 not present.
    return False


def sudo_prefix(*, no_sudo: bool = False) -> list[str] | None:
    """Return `['sudo']`, `[]` when root, or `None` when sudo is unavailable/disabled."""
    if os.geteuid() == 0:
        return []
    if no_sudo:
        return None
    sudo = shutil.which("sudo")
    return [sudo] if sudo else None


def run_captured_cmd(cmd: list[str], timeout: int = 10) -> subprocess.CompletedProcess[str]:
    """Run a command capturing UTF-8 text stdout/stderr without raising on non-zero exit."""
    return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)


def validate_url(
    url: str,
    *,
    allow_http: bool = False,
    allow_file: bool = True,
) -> urllib.parse.SplitResult:
    """Validate URL scheme and basic safety rules."""
    if not url or any(ch in url for ch in ("\x00", "\r", "\n")):
        raise SecurityError("URL contains empty or control characters.")
    parsed = urllib.parse.urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    if scheme == "https":
        if not parsed.netloc:
            raise SecurityError(f"URL is missing a host: {url}")
        return parsed
    if scheme == "http":
        if not allow_http:
            raise SecurityError(
                "Refusing insecure http:// URL by default. "
                "Use https:// or pass --allow-http (or set allow_http_download=true)."
            )
        if not parsed.netloc:
            raise SecurityError(f"URL is missing a host: {url}")
        return parsed
    if scheme == "file" and allow_file:
        return parsed
    raise SecurityError(f"Unsupported or unsafe URL scheme: {scheme!r}")


def safe_remove_managed_dir(dest_dir: Path, managed_root: Path) -> None:
    """Safely remove an existing managed app directory without following escaping symlinks."""
    if dest_dir.is_symlink():
        dest_dir.unlink()
        return
    if not dest_dir.exists():
        return
    resolved_dest = dest_dir.resolve()
    resolved_root = managed_root.resolve()
    if resolved_dest == resolved_root or not _is_within_directory(resolved_root, resolved_dest):
        raise SecurityError(f"Refusing to remove directory outside managed root: {dest_dir}")
    shutil.rmtree(dest_dir)


def _is_within_directory(base: Path, target: Path) -> bool:
    base_resolved = base.resolve()
    target_resolved = target.resolve()
    try:
        target_resolved.relative_to(base_resolved)
        return True
    except ValueError:
        return False


def _validate_member_path(member_name: str, dest: Path) -> Path:
    if "\x00" in member_name:
        raise SecurityError(f"Archive entry contains NUL byte: {member_name!r}")
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[a-zA-Z]:", normalized):
        raise SecurityError(f"Archive contains unsafe absolute path: {member_name!r}")
    rel_parts = Path(normalized).parts
    if ".." in rel_parts:
        raise SecurityError(f"Archive contains path traversal entry: {member_name!r}")
    target = (dest / normalized).resolve()
    if not _is_within_directory(dest, target) and target != dest.resolve():
        raise SecurityError(f"Archive entry escapes destination directory: {member_name!r}")
    return dest / normalized


def _assert_no_symlink_parent(target: Path, dest_dir: Path, member_name: str) -> None:
    """Reject archive extraction through any already-created symlink directory."""
    dest_resolved = dest_dir.resolve()
    cur = target.parent
    while True:
        try:
            cur.resolve().relative_to(dest_resolved)
        except ValueError as exc:
            raise SecurityError(f"Archive entry parent escapes destination: {member_name!r}") from exc
        if cur == dest_dir or cur.resolve() == dest_resolved:
            break
        if cur.is_symlink():
            raise SecurityError(f"Archive entry traverses symlink directory: {member_name!r}")
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def _rel_parent_prefixes(normalized: str) -> tuple[str, ...]:
    parts = Path(normalized).parts
    prefixes: list[str] = []
    for idx in range(1, len(parts)):
        prefixes.append("/".join(parts[:idx]))
    return tuple(prefixes)


def safe_extract_tar(archive_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract a tar archive, preventing traversal, symlink-chain escape, and setuid."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(archive_path, mode="r:*") as tf:
        members = tf.getmembers()
        symlink_paths: set[str] = set()
        # First pass: validate every member before writing anything.
        for member in members:
            norm = member.name.replace("\\", "/")
            target = _validate_member_path(norm, dest_dir)
            if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                raise SecurityError(f"Archive contains disallowed special file: {member.name!r}")
            if member.issym():
                link_target = member.linkname.replace("\\", "/")
                if link_target.startswith("/") or "\x00" in link_target:
                    raise SecurityError(f"Archive contains unsafe absolute symlink: {member.name!r} -> {link_target!r}")
                resolved_link = (target.parent / link_target).resolve()
                if not _is_within_directory(dest_dir, resolved_link):
                    raise SecurityError(f"Archive symlink escapes destination: {member.name!r} -> {link_target!r}")
                symlink_paths.add(Path(norm).as_posix())
            elif member.islnk():
                _validate_member_path(member.linkname, dest_dir)

        for member in members:
            norm = Path(member.name.replace("\\", "/")).as_posix()
            if any(prefix in symlink_paths for prefix in _rel_parent_prefixes(norm)):
                raise SecurityError(f"Archive entry traverses symlink path: {member.name!r}")
            if member.islnk():
                link_norm = Path(member.linkname.replace("\\", "/")).as_posix()
                if link_norm in symlink_paths or any(prefix in symlink_paths for prefix in _rel_parent_prefixes(link_norm)):
                    raise SecurityError(f"Archive hardlink references symlink path: {member.name!r} -> {member.linkname!r}")

        # Second pass: extract safely without preserving setuid/setgid/ownership.
        for member in members:
            target = dest_dir / member.name.replace("\\", "/")
            _assert_no_symlink_parent(target, dest_dir, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if member.issym():
                if target.exists() or target.is_symlink():
                    target.unlink()
                resolved_link = (target.parent.resolve() / member.linkname.replace("\\", "/")).resolve()
                if not _is_within_directory(dest_dir, resolved_link):
                    raise SecurityError(f"Archive symlink escapes destination: {member.name!r} -> {member.linkname!r}")
                os.symlink(member.linkname, target)
                extracted.append(target)
            elif member.islnk():
                link_src = dest_dir / member.linkname.replace("\\", "/")
                _assert_no_symlink_parent(link_src, dest_dir, member.linkname)
                if link_src.is_symlink():
                    raise SecurityError(f"Archive hardlink targets symlink: {member.name!r} -> {member.linkname!r}")
                if target.exists() or target.is_symlink():
                    target.unlink()
                if link_src.exists():
                    if not _is_within_directory(dest_dir, link_src):
                        raise SecurityError(f"Archive hardlink source escapes destination: {member.linkname!r}")
                    os.link(link_src, target)
                    extracted.append(target)
            elif member.isfile():
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
                safe_mode = member.mode & 0o0755
                if safe_mode == 0:
                    safe_mode = 0o0644
                os.chmod(target, safe_mode)
                extracted.append(target)
    return extracted


def safe_extract_zip(archive_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract a zip archive, preventing zip-slip, symlink-chain escape, and setuid."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(archive_path, mode="r") as zf:
        infos = zf.infolist()
        symlink_paths: set[str] = set()
        for info in infos:
            norm = info.filename.replace("\\", "/")
            _validate_member_path(norm, dest_dir)
            unix_mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(unix_mode):
                link_target = zf.read(info).decode("utf-8", errors="strict")
                if link_target.startswith("/") or "\x00" in link_target:
                    raise SecurityError(f"Zip contains unsafe absolute symlink: {info.filename!r}")
                target = dest_dir / norm
                resolved = (target.parent / link_target).resolve()
                if not _is_within_directory(dest_dir, resolved):
                    raise SecurityError(f"Zip symlink escapes destination: {info.filename!r} -> {link_target!r}")
                symlink_paths.add(Path(norm).as_posix())

        for info in infos:
            norm = Path(info.filename.replace("\\", "/")).as_posix()
            if any(prefix in symlink_paths for prefix in _rel_parent_prefixes(norm)):
                raise SecurityError(f"Zip entry traverses symlink path: {info.filename!r}")

        for info in infos:
            name = info.filename.replace("\\", "/")
            target = dest_dir / name
            _assert_no_symlink_parent(target, dest_dir, info.filename)
            if name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            unix_mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(unix_mode):
                link_target = zf.read(info).decode("utf-8")
                resolved = (target.parent.resolve() / link_target.replace("\\", "/")).resolve()
                if not _is_within_directory(dest_dir, resolved):
                    raise SecurityError(f"Zip symlink escapes destination: {info.filename!r} -> {link_target!r}")
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(link_target, target)
                extracted.append(target)
                continue
            with zf.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            if unix_mode:
                safe_mode = unix_mode & 0o0755
                os.chmod(target, safe_mode or 0o0644)
            else:
                os.chmod(target, 0o0644)
            extracted.append(target)
    return extracted


def safe_extract_7z(archive_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract a 7z archive using 7z binary after validating member paths."""
    seven_z = shutil.which("7z") or shutil.which("7zz")
    if not seven_z:
        raise SecurityError("7z tool is not installed.")
    listing = subprocess.run(
        [seven_z, "l", "-slt", str(archive_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if listing.returncode != 0:
        raise SecurityError(f"Failed to inspect 7z archive: {listing.stderr.strip()}")
    for line in listing.stdout.splitlines():
        if line.startswith("Path = "):
            member = line[len("Path = ") :].strip()
            if member == str(archive_path) or member == archive_path.name:
                continue
            _validate_member_path(member, dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [seven_z, "x", "-y", f"-o{dest_dir}", str(archive_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SecurityError(f"Failed to extract 7z archive: {proc.stderr.strip() or proc.stdout.strip()}")
    extracted: list[Path] = []
    for root, dirs, files in os.walk(dest_dir):
        for fname in files:
            fpath = Path(root) / fname
            if fpath.is_symlink():
                target = Path(os.readlink(fpath))
                if target.is_absolute() or not _is_within_directory(dest_dir, (fpath.parent / target)):
                    fpath.unlink()
                    raise SecurityError(f"7z archive contained escaping symlink: {fpath}")
                continue
            st = fpath.lstat()
            if st.st_mode & 0o6000:
                os.chmod(fpath, st.st_mode & 0o0755)
            extracted.append(fpath)
        for dname in dirs:
            dpath = Path(root) / dname
            if dpath.is_symlink():
                dpath.unlink()
                raise SecurityError(f"7z archive contained directory symlink: {dpath}")
    return extracted


def inspect_permissions(path: Path) -> list[str]:
    """Return security warnings for unsafe permissions on a tracked file."""
    warnings: list[str] = []
    try:
        st = path.lstat()
    except OSError:
        return warnings
    if stat.S_ISLNK(st.st_mode):
        return warnings
    mode = stat.S_IMODE(st.st_mode)
    if mode & stat.S_ISUID:
        warnings.append("setuid bit is set")
    if mode & stat.S_ISGID:
        warnings.append("setgid bit is set")
    if mode & stat.S_IWOTH:
        warnings.append("file is world-writable")
    return warnings


def inspect_script_preview(path: Path, max_lines: int = 18) -> tuple[list[str], list[str]]:
    """Read the top lines of a shell script and flag risky patterns."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], ["Could not read script contents"]
    lines = text.splitlines()
    preview = lines[:max_lines]
    findings: list[str] = []
    seen: set[str] = set()
    for regex, description in SCRIPT_RISK_PATTERNS:
        if regex.search(text) and description not in seen:
            findings.append(description)
            seen.add(description)
    return preview, findings


# Lazy re-export to preserve backwards-compatible imports without a cycle with net.py.
def __getattr__(name: str):
    if name in {"SafeRedirectHandler", "safe_urlopen"}:
        from . import net

        return getattr(net, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
