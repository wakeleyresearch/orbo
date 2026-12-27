"""Filetype detection and URL installation route analysis/scoring."""

from __future__ import annotations

import html.parser
import json
import os
import re
import shutil
import subprocess
import tarfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

from .config import Config
from .managers import enabled_manager_names, resolve_manager_alias
from .models import DetectedFile, RouteCandidate
from .net import DEFAULT_USER_AGENT, safe_urlopen
from .security import (
    VERSION_RE,
    arch_aliases,
    detect_elf_arch,
    has_libfuse2,
    is_appimage_elf,
    normalize_host_arch,
    safe_name,
    validate_url,
)

USER_AGENT = DEFAULT_USER_AGENT

ARCHIVE_SUFFIXES = (
    ".tar.gz",
    ".tgz",
    ".tar.xz",
    ".txz",
    ".tar.bz2",
    ".tbz2",
    ".tar.zst",
    ".tar",
    ".zip",
    ".7z",
)

UNSUPPORTED_EXTENSIONS = {
    ".exe": ("Windows executable (.exe)", "Cannot run natively on Linux. Use Wine/Bottles or run `orbo ask <program> linux alternative`."),
    ".msi": ("Windows installer (.msi)", "Cannot install natively on Linux. Use Wine/Bottles or look for a Linux .deb/.AppImage/Flatpak."),
    ".dmg": ("macOS disk image (.dmg)", "Cannot mount/install on Linux. Look for a Linux release (.AppImage, .deb, Flatpak, or tarball)."),
    ".pkg": ("macOS installer package (.pkg)", "Cannot install on Linux. Look for a Linux release."),
    ".apk": ("Android package (.apk)", "Use Waydroid/adb for Android apps on Linux."),
    ".pdf": ("PDF document", "This is a document, not an installable package."),
    ".png": ("Image file", "This is an image, not an installable package."),
    ".jpg": ("Image file", "This is an image, not an installable package."),
    ".jpeg": ("Image file", "This is an image, not an installable package."),
    ".mp4": ("Video file", "This is a media file, not an installable package."),
    ".txt": ("Plain text file", "This is a text file, not an installable package."),
}

KNOWN_URL_DOWNLOAD_EXTS = (
    ".appimage",
    ".deb",
    ".rpm",
    ".flatpakbundle",
    ".flatpakref",
    ".flatpak",
    ".snap",
    ".whl",
    ".pyz",
    ".tar.gz",
    ".tgz",
    ".tar.xz",
    ".txz",
    ".tar.bz2",
    ".tbz2",
    ".tar.zst",
    ".tar",
    ".zip",
    ".7z",
    ".sh",
)

JsonFetcher = Callable[[str], Any]
TextFetcher = Callable[[str], tuple[str, str]]  # returns (final_url, body)


def strip_known_extensions(filename: str) -> str:
    lower = filename.lower()
    for ext in (*ARCHIVE_SUFFIXES, ".appimage", ".deb", ".rpm", ".flatpakbundle", ".flatpakref", ".flatpak", ".snap", ".whl", ".pyz", ".sh"):
        if lower.endswith(ext):
            return filename[: -len(ext)]
    return filename


def extract_version_from_name(name: str) -> str | None:
    stem = strip_known_extensions(name)
    cleaned = re.sub(
        r"[-_.](?:x86_64|amd64|x64|aarch64|arm64|armv7l|armv7|armhf|i386|i686|linux|gnu|musl|unknown|pc|portable|installer|setup)+$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    # Run twice in case both OS and arch appear at the end (e.g. -linux-x86_64)
    cleaned = re.sub(
        r"[-_.](?:x86_64|amd64|x64|aarch64|arm64|armv7l|armv7|armhf|i386|i686|linux|gnu|musl|unknown|pc|portable|installer|setup)+$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    match = VERSION_RE.search(cleaned)
    if not match:
        return None
    ver = match.group(1)
    # Trim any trailing platform/arch suffix captured as prerelease tag
    ver = re.sub(
        r"[-_.](?:x86_64|amd64|x64|aarch64|arm64|armv7l|armv7|armhf|i386|i686|linux|gnu|musl|unknown|pc).*$",
        "",
        ver,
        flags=re.IGNORECASE,
    )
    return ver.strip("-_.") or None


def infer_app_name(filename: str) -> str:
    stem = strip_known_extensions(filename)
    # Strip trailing arch / platform tokens and version numbers
    cleaned = re.sub(
        r"[-_.](?:x86_64|amd64|x64|aarch64|arm64|armv7l|i386|i686|linux|gnu|musl|unknown|pc|appimage|portable|installer|setup)+",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[-_.]v?\d+\.\d+(?:\.\d+)?(?:[-+.~][0-9A-Za-z._-]+)?", "", cleaned)
    # Handle Debian format pkg_1.2.3_amd64
    if "_" in cleaned and not cleaned.startswith("_"):
        cleaned = cleaned.split("_", 1)[0]
    return safe_name(cleaned or stem)


def _read_magic(path: Path, n: int = 32) -> bytes:
    try:
        with path.open("rb") as fh:
            return fh.read(n)
    except OSError:
        return b""


def _looks_like_deb_ar(path: Path) -> bool:
    magic = _read_magic(path, 16)
    if not magic.startswith(b"!<arch>\n"):
        return False
    try:
        with path.open("rb") as fh:
            chunk = fh.read(128)
        return b"debian-binary" in chunk
    except OSError:
        return False


def _inspect_deb_metadata(path: Path) -> dict[str, Any]:
    dpkg_deb = shutil.which("dpkg-deb")
    if not dpkg_deb:
        return {}
    try:
        proc = subprocess.run(
            [dpkg_deb, "-f", str(path), "Package", "Version", "Architecture", "Description"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            return {}
        info: dict[str, Any] = {}
        for line in proc.stdout.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip().lower()] = v.strip()
        return info
    except (OSError, subprocess.SubprocessError):
        return {}


def _is_node_tarball(path: Path) -> bool:
    try:
        with tarfile.open(path, mode="r:*") as tf:
            names = [m.name.lstrip("./") for m in tf.getmembers()[:40]]
            return "package/package.json" in names
    except (tarfile.TarError, OSError):
        return False


def _is_zipapp(path: Path) -> bool:
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return "__main__.py" in zf.namelist()
    except (zipfile.BadZipFile, OSError):
        return False


def _read_shebang(path: Path) -> str | None:
    try:
        with path.open("rb") as fh:
            first = fh.readline(160)
        if first.startswith(b"#!"):
            return first[2:].decode("utf-8", errors="ignore").strip()
    except OSError:
        pass
    return None


def detect_local_file(path_input: str | Path) -> DetectedFile:
    """Detect installable filetype using extension, magic bytes, and metadata."""
    path = Path(path_input).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    if path.is_dir():
        name = safe_name(path.name)
        if (path / "pyproject.toml").exists() or (path / "setup.py").exists():
            return DetectedFile(
                path=str(path),
                kind="python_dir",
                inferred_name=name,
                details={"build_file": "pyproject.toml" if (path / "pyproject.toml").exists() else "setup.py"},
            )
        if (path / "package.json").exists():
            details: dict[str, Any] = {}
            try:
                pkg = json.loads((path / "package.json").read_text(encoding="utf-8"))
                name = safe_name(pkg.get("name", path.name))
                details = {"package_name": pkg.get("name"), "version": pkg.get("version")}
            except (OSError, json.JSONDecodeError):
                pass
            return DetectedFile(
                path=str(path),
                kind="node_dir",
                inferred_name=name,
                version=details.get("version"),
                details=details,
            )
        if any((path / f).exists() for f in ("Makefile", "CMakeLists.txt", "meson.build", "Cargo.toml")):
            build = next(f for f in ("Cargo.toml", "CMakeLists.txt", "meson.build", "Makefile") if (path / f).exists())
            return DetectedFile(
                path=str(path),
                kind="source_dir",
                inferred_name=name,
                details={"build_file": build},
                warnings=[f"Detected source project ({build}); building requires explicit confirmation or toolchain."],
            )
        from .containers import detect_container_artifact

        cart = detect_container_artifact(path)
        if cart is not None:
            return DetectedFile(
                path=str(path),
                kind=cart.kind,
                inferred_name=cart.inferred_name,
                details=cart.details,
            )
        return DetectedFile(
            path=str(path),
            kind="unknown",
            inferred_name=name,
            warnings=["Directory does not contain a recognized package manifest (pyproject.toml, package.json, Cargo.toml, Makefile)."],
        )

    fname = path.name
    lower = fname.lower()
    magic = _read_magic(path, 32)
    inferred = infer_app_name(fname)
    version = extract_version_from_name(fname)

    # Known non-installable extensions
    suffix = Path(lower).suffix
    if suffix in UNSUPPORTED_EXTENSIONS:
        label, suggestion = UNSUPPORTED_EXTENSIONS[suffix]
        return DetectedFile(
            path=str(path),
            kind="unsupported",
            extension=suffix,
            inferred_name=inferred,
            details={"label": label, "suggestion": suggestion},
        )

    # AppImage (extension or magic)
    if lower.endswith(".appimage") or is_appimage_elf(path):
        elf_arch = detect_elf_arch(path)
        return DetectedFile(
            path=str(path),
            kind="appimage",
            extension=".appimage",
            arch=elf_arch,
            inferred_name=inferred,
            version=version,
            mime_hint="application/x-appimage",
        )

    # Debian package
    if lower.endswith(".deb") or _looks_like_deb_ar(path):
        meta = _inspect_deb_metadata(path)
        return DetectedFile(
            path=str(path),
            kind="deb",
            extension=".deb",
            arch=meta.get("architecture"),
            inferred_name=safe_name(meta.get("package") or inferred),
            version=meta.get("version") or version,
            mime_hint="application/vnd.debian.binary-package",
            details=meta,
        )

    # RPM package (extension or magic 0xedabeedb)
    if lower.endswith(".rpm") or magic.startswith(b"\xed\xab\xee\xdb"):
        return DetectedFile(
            path=str(path),
            kind="rpm",
            extension=".rpm",
            inferred_name=inferred,
            version=version,
            mime_hint="application/x-rpm",
        )

    # Flatpak formats
    if lower.endswith(".flatpakbundle"):
        return DetectedFile(path=str(path), kind="flatpakbundle", extension=".flatpakbundle", inferred_name=inferred, version=version)
    if lower.endswith(".flatpakref"):
        return DetectedFile(path=str(path), kind="flatpakref", extension=".flatpakref", inferred_name=inferred, version=version)
    if lower.endswith(".flatpak"):
        return DetectedFile(path=str(path), kind="flatpak", extension=".flatpak", inferred_name=inferred, version=version)

    # Snap package
    if lower.endswith(".snap"):
        return DetectedFile(path=str(path), kind="snap", extension=".snap", inferred_name=inferred, version=version)

    # Python wheel / zipapp
    if lower.endswith(".whl"):
        pkg_name = fname.split("-", 1)[0].replace("_", "-")
        parts = fname.split("-")
        whl_ver = parts[1] if len(parts) > 1 else version
        return DetectedFile(
            path=str(path),
            kind="wheel",
            extension=".whl",
            inferred_name=safe_name(pkg_name),
            version=whl_ver,
            details={"package_name": pkg_name},
        )
    if lower.endswith(".pyz") or (lower.endswith(".zip") and _is_zipapp(path) and _read_shebang(path)):
        return DetectedFile(path=str(path), kind="pyz", extension=".pyz", inferred_name=inferred, version=version)

    # Node tarball (.tgz / .tar.gz with package/package.json)
    if (lower.endswith(".tgz") or lower.endswith(".tar.gz")) and _is_node_tarball(path):
        details = {}
        try:
            with tarfile.open(path, "r:*") as tf:
                f = tf.extractfile("package/package.json")
                if f:
                    pkg = json.loads(f.read().decode("utf-8"))
                    inferred = safe_name(pkg.get("name", inferred))
                    version = pkg.get("version") or version
                    details = {"package_name": pkg.get("name"), "bin": pkg.get("bin")}
        except (tarfile.TarError, json.JSONDecodeError, OSError):
            pass
        return DetectedFile(
            path=str(path),
            kind="node_pkg",
            extension=".tgz" if lower.endswith(".tgz") else ".tar.gz",
            inferred_name=inferred,
            version=version,
            details=details,
        )

    # Generic archives
    for ext in ARCHIVE_SUFFIXES:
        if lower.endswith(ext):
            return DetectedFile(path=str(path), kind="archive", extension=ext, inferred_name=inferred, version=version)

    # Detect archive by magic even without extension
    if magic.startswith(b"\x1f\x8b") or magic.startswith(b"\xfd7zXZ\x00") or magic.startswith(b"BZh") or magic.startswith(b"\x28\xb5\x2f\xfd"):
        return DetectedFile(path=str(path), kind="archive", inferred_name=inferred, version=version, mime_hint="compressed-tar")
    if magic.startswith(b"PK\x03\x04"):
        return DetectedFile(path=str(path), kind="archive", extension=".zip", inferred_name=inferred, version=version, mime_hint="application/zip")
    if magic.startswith(b"7z\xbc\xaf\x27\x1c"):
        return DetectedFile(path=str(path), kind="archive", extension=".7z", inferred_name=inferred, version=version, mime_hint="application/x-7z-compressed")

    # Shell installer script
    shebang = _read_shebang(path)
    if lower.endswith(".sh") or (shebang and any(tok in shebang for tok in ("/sh", "bash", "zsh", "dash"))):
        is_installer_like = lower.endswith(".sh") or "install" in lower or "setup" in lower
        if is_installer_like:
            return DetectedFile(
                path=str(path),
                kind="script",
                extension=suffix or ".sh",
                inferred_name=inferred,
                version=version,
                details={"shebang": shebang},
                warnings=["Shell script execution runs arbitrary code; user consent is required."],
            )
        return DetectedFile(
            path=str(path),
            kind="binary",
            extension=suffix,
            inferred_name=inferred,
            version=version,
            details={"shebang": shebang, "script_executable": True},
        )

    # Executable ELF binary
    elf_arch = detect_elf_arch(path)
    if elf_arch is not None:
        return DetectedFile(
            path=str(path),
            kind="binary",
            arch=elf_arch,
            inferred_name=inferred,
            version=version,
            mime_hint="application/x-executable",
        )

    # Other shebang executables (python/node/ruby/perl CLIs)
    if shebang:
        return DetectedFile(
            path=str(path),
            kind="binary",
            inferred_name=inferred,
            version=version,
            details={"shebang": shebang},
        )

    from .containers import detect_container_artifact

    cart = detect_container_artifact(path)
    if cart is not None:
        return DetectedFile(
            path=str(path),
            kind=cart.kind,
            extension=suffix,
            inferred_name=cart.inferred_name,
            details=cart.details,
        )

    return DetectedFile(
        path=str(path),
        kind="unknown",
        extension=suffix,
        inferred_name=inferred,
        version=version,
        warnings=[f"Could not identify '{fname}' as a supported installable package or executable."],
    )


def default_json_fetcher(url: str) -> Any:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/vnd.github+json, application/json",
    }
    parsed = urllib.parse.urlsplit(url)
    if (parsed.hostname or "").lower() == "api.github.com":
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if token and token.strip():
            headers["Authorization"] = f"Bearer {token.strip()}"
    req = urllib.request.Request(url, headers=headers)
    with safe_urlopen(
        req,
        allow_http=False,
        allow_file=False,
        timeout=15,
        allowed_auth_hosts={"api.github.com"},
    ) as resp:
        raw = resp.read(4 * 1024 * 1024)
    return json.loads(raw.decode("utf-8", errors="replace"))


def default_text_fetcher(url: str) -> tuple[str, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with safe_urlopen(
        req,
        allow_http=False,
        allow_file=False,
        timeout=15,
        allowed_auth_hosts={"api.github.com"},
    ) as resp:
        final_url = resp.geturl()
        raw = resp.read(1024 * 1024)
    return final_url, raw.decode("utf-8", errors="replace")


def _asset_matches_host(asset_name: str, host_arch: str) -> tuple[bool, int]:
    """Return (compatible, arch_bonus) for a release asset filename."""
    lower = asset_name.lower()
    # Skip clearly foreign platforms and checksum/signature sidecars
    foreign_tokens = (
        "windows", "win32", "win64", "msvc", "mingw", ".exe", ".msi",
        "darwin", "macos", "osx", ".dmg", ".pkg", "apple-darwin",
        ".apk", ".sha256", ".sha512", ".asc", ".sig", ".minisig", ".zsync",
        ".sbom", ".spdx", "blockmap", "sha256sums", "checksums",
    )
    if any(tok in lower for tok in foreign_tokens):
        return False, 0

    all_arches = {
        "x86_64": arch_aliases("x86_64"),
        "aarch64": arch_aliases("aarch64"),
        "i386": arch_aliases("i386"),
        "arm": arch_aliases("arm"),
        "riscv64": arch_aliases("riscv64"),
    }
    host_tokens = all_arches.get(host_arch, (host_arch,))
    matched_host = any(re.search(rf"(^|[^a-z0-9]){re.escape(tok)}([^a-z0-9]|$)", lower) for tok in host_tokens)
    matched_other = False
    for other_arch, tokens in all_arches.items():
        if other_arch == host_arch:
            continue
        if any(re.search(rf"(^|[^a-z0-9]){re.escape(tok)}([^a-z0-9]|$)", lower) for tok in tokens):
            matched_other = True
            break

    if matched_other and not matched_host:
        return False, 0
    bonus = 10 if matched_host else 0
    if "linux" in lower or "gnu" in lower or "ubuntu" in lower or "debian" in lower:
        bonus += 5
    return True, bonus


def _classify_asset_route(asset_name: str, download_url: str, *, host_arch: str, version: str | None = None, repo: str | None = None, digest: str | None = None) -> RouteCandidate | None:
    lower = asset_name.lower()
    ok, _bonus = _asset_matches_host(asset_name, host_arch)
    if not ok:
        return None
    if lower.endswith(".deb"):
        return RouteCandidate(
            manager="deb",
            kind="download_file",
            target=download_url,
            score=90,
            label=f"Debian package ({asset_name})",
            reason="Native package format for Debian/Ubuntu systems.",
            package_name=infer_app_name(asset_name),
            version=version,
            checksum_sha256=digest,
            requires_sudo=os.geteuid() != 0,
            metadata={"asset_name": asset_name, "repo": repo},
        )
    if lower.endswith(".appimage"):
        return RouteCandidate(
            manager="appimage",
            kind="download_file",
            target=download_url,
            score=90,
            label=f"AppImage ({asset_name})",
            reason="Self-contained user-space desktop app (no sudo required).",
            package_name=infer_app_name(asset_name),
            version=version,
            checksum_sha256=digest,
            metadata={"asset_name": asset_name, "repo": repo},
        )
    if lower.endswith((".flatpak", ".flatpakbundle", ".flatpakref")):
        return RouteCandidate(
            manager="flatpak",
            kind="download_file",
            target=download_url,
            score=90,
            label=f"Flatpak bundle ({asset_name})",
            reason="Sandboxed user-space Flatpak installation.",
            package_name=infer_app_name(asset_name),
            version=version,
            checksum_sha256=digest,
            metadata={"asset_name": asset_name, "repo": repo},
        )
    if lower.endswith(".snap"):
        return RouteCandidate(
            manager="snap",
            kind="download_file",
            target=download_url,
            score=85,
            label=f"Snap package ({asset_name})",
            reason="Snap package asset (local snap may need assertion or --dangerous consent).",
            package_name=infer_app_name(asset_name),
            version=version,
            checksum_sha256=digest,
            requires_sudo=os.geteuid() != 0,
            metadata={"asset_name": asset_name, "repo": repo},
        )
    if lower.endswith(".whl"):
        pkg = asset_name.split("-", 1)[0].replace("_", "-")
        return RouteCandidate(
            manager="wheel",
            kind="download_file",
            target=download_url,
            score=85,
            label=f"Python wheel ({asset_name})",
            reason="Installable isolated Python package.",
            package_name=pkg,
            version=version,
            checksum_sha256=digest,
            metadata={"asset_name": asset_name, "repo": repo},
        )
    if lower.endswith(ARCHIVE_SUFFIXES):
        return RouteCandidate(
            manager="archive",
            kind="download_file",
            target=download_url,
            score=75,
            label=f"Archive ({asset_name})",
            reason="Portable binary archive extracted safely into user space.",
            package_name=infer_app_name(asset_name),
            version=version,
            checksum_sha256=digest,
            metadata={"asset_name": asset_name, "repo": repo},
        )
    if lower.endswith(".rpm"):
        return RouteCandidate(
            manager="rpm",
            kind="download_file",
            target=download_url,
            score=65,
            label=f"RPM package ({asset_name})",
            reason="Extracted safely on Debian/Ubuntu (native on Fedora/RHEL).",
            package_name=infer_app_name(asset_name),
            version=version,
            checksum_sha256=digest,
            metadata={"asset_name": asset_name, "repo": repo},
        )
    if lower.endswith(".sh"):
        return RouteCandidate(
            manager="shell_script",
            kind="download_file",
            target=download_url,
            score=35,
            label=f"Shell script ({asset_name})",
            reason="Requires manual review and explicit consent before running.",
            package_name=infer_app_name(asset_name),
            version=version,
            checksum_sha256=digest,
            requires_script_consent=True,
            metadata={"asset_name": asset_name, "repo": repo},
        )
    # Linux-tagged extensionless binary
    if "linux" in lower and "." not in asset_name.split("/")[-1]:
        return RouteCandidate(
            manager="binary",
            kind="download_file",
            target=download_url,
            score=70,
            label=f"Binary ({asset_name})",
            reason="Direct Linux executable.",
            package_name=infer_app_name(asset_name),
            version=version,
            checksum_sha256=digest,
            metadata={"asset_name": asset_name, "repo": repo},
        )
    return None


def _parse_sha256_digest(value: Any) -> str | None:
    if isinstance(value, str):
        if value.startswith("sha256:") and len(value) == 71:
            return value[7:].lower()
        if re.fullmatch(r"[0-9a-fA-F]{64}", value):
            return value.lower()
    return None


class _LinkExtractor(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self.links.append(v)


def _github_release_routes(
    owner: str,
    repo: str,
    tag: str | None,
    *,
    host_arch: str,
    json_fetcher: JsonFetcher,
) -> list[RouteCandidate]:
    api_url = (
        f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{urllib.parse.quote(tag)}"
        if tag
        else f"https://api.github.com/repos/{owner}/{repo}/releases/latest"
    )
    release = json_fetcher(api_url)
    if not isinstance(release, dict):
        return []
    rel_tag = str(release.get("tag_name") or tag or "").lstrip("v") or None
    assets = release.get("assets") or []
    routes: list[RouteCandidate] = []
    seen_managers: dict[str, RouteCandidate] = {}

    for asset in assets:
        if not isinstance(asset, dict):
            continue
        aname = str(asset.get("name") or "")
        dl_url = str(asset.get("browser_download_url") or "")
        if not aname or not dl_url:
            continue
        digest = _parse_sha256_digest(asset.get("digest"))
        cand = _classify_asset_route(
            aname,
            dl_url,
            host_arch=host_arch,
            version=rel_tag,
            repo=f"github:{owner}/{repo}",
            digest=digest,
        )
        if not cand:
            continue
        cand.metadata["release_tag"] = release.get("tag_name")
        cand.metadata["repo_owner"] = owner
        cand.metadata["repo_name"] = repo
        # Keep the single best asset per manager (e.g., avoid listing 3 identical tarballs)
        prev = seen_managers.get(cand.manager)
        _, bonus = _asset_matches_host(aname, host_arch)
        cand.metadata["arch_bonus"] = bonus
        if prev is None or bonus > prev.metadata.get("arch_bonus", 0):
            seen_managers[cand.manager] = cand

    routes.extend(seen_managers.values())
    # On modern Linux systems without libfuse.so.2 (e.g., Ubuntu 24.04+/26.04+),
    # prefer a portable Linux archive (.tar.gz/.tar.xz) over an AppImage when both
    # are provided in the same release (no FUSE2 or sudo required).
    if any(r.manager == "appimage" for r in routes) and not has_libfuse2():
        has_archive = any(r.manager == "archive" for r in routes)
        for r in routes:
            if r.manager == "appimage":
                r.metadata["needs_fuse2"] = True
                if has_archive:
                    r.score = 80
                    r.reason = "AppImage (libfuse.so.2 not detected; requires extraction or FUSE2)."
                else:
                    r.reason = "Self-contained user-space desktop app (libfuse.so.2 not detected; orbo will extract to run without FUSE2 or sudo)."
            elif r.manager == "archive" and has_archive:
                r.score = 92
                r.reason = "Portable Linux archive (preferred over AppImage because libfuse.so.2 is not installed — no FUSE2 or sudo required)."
    # Deduplicate archive checksum lookup hints if a SHA256SUMS asset exists
    checksum_asset = next(
        (
            str(a.get("browser_download_url"))
            for a in assets
            if isinstance(a, dict)
            and any(k in str(a.get("name", "")).lower() for k in ("sha256sums", "checksums.txt", "sha256.txt"))
            and a.get("browser_download_url")
        ),
        None,
    )
    if checksum_asset:
        for r in routes:
            if not r.checksum_url:
                r.checksum_url = checksum_asset
    return routes


NODEJS_INDEX_URL = "https://nodejs.org/dist/index.json"
NODEJS_ARCH_MAP = {
    "x86_64": "x64",
    "aarch64": "arm64",
    "arm": "armv7l",
    "ppc64": "ppc64le",
    "s390x": "s390x",
}


def _nodejs_release_routes(
    url: str,
    path: str,
    *,
    host_arch: str,
    json_fetcher: JsonFetcher,
    exact_version: bool = False,
    offline: bool = False,
) -> tuple[list[RouteCandidate], list[str]]:
    """Resolve official Node.js release routes from nodejs.org (latest stable unless pinned)."""
    warnings: list[str] = []
    node_arch = NODEJS_ARCH_MAP.get(host_arch)
    m_dist = re.match(r"^/dist/(v\d+\.\d+\.\d+(?:[-+][0-9A-Za-z._-]+)?)(?:/([^/]+))?", path)
    requested_ver = m_dist.group(1) if m_dist else None
    requested_file = m_dist.group(2) if m_dist else None

    # Honor explicit pin on a specific versioned tarball URL (or offline direct URL)
    if (exact_version or offline) and requested_ver and requested_file and any(
        requested_file.lower().endswith(ext) for ext in ARCHIVE_SUFFIXES
    ):
        cand = _classify_asset_route(
            requested_file,
            url,
            host_arch=host_arch,
            version=requested_ver.lstrip("v"),
        )
        if cand:
            cand.score = 95
            cand.package_name = "node"
            cand.checksum_url = f"https://nodejs.org/dist/{requested_ver}/SHASUMS256.txt"
            cand.metadata["upstream_kind"] = "nodejs"
            if exact_version:
                cand.metadata["pinned_version"] = requested_ver.lstrip("v")
            return [cand], warnings
        warnings.append(f"Node.js archive '{requested_file}' does not match host architecture ({host_arch}).")
        return [], warnings

    if offline:
        warnings.append("Offline mode: skipping nodejs.org release index lookup.")
        return [], warnings

    if not node_arch:
        warnings.append(f"No official Node.js Linux binary mapping for host architecture ({host_arch}).")
        return [], warnings

    try:
        index = json_fetcher(NODEJS_INDEX_URL)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        warnings.append(f"Could not query nodejs.org release index: {exc}")
        if requested_ver and requested_file:
            cand = _classify_asset_route(requested_file, url, host_arch=host_arch, version=requested_ver.lstrip("v"))
            if cand:
                cand.score = 95
                cand.package_name = "node"
                cand.checksum_url = f"https://nodejs.org/dist/{requested_ver}/SHASUMS256.txt"
                cand.metadata["upstream_kind"] = "nodejs"
                return [cand], warnings
        return [], warnings

    if not isinstance(index, list):
        return [], ["Unexpected response format from nodejs.org release index."]

    chosen_entry: dict[str, Any] | None = None
    target_file_tag = f"linux-{node_arch}"
    for entry in index:
        if not isinstance(entry, dict):
            continue
        ver = str(entry.get("version") or "")
        files = entry.get("files") or []
        if not isinstance(files, list) or target_file_tag not in files:
            continue
        if exact_version and requested_ver:
            if ver == requested_ver:
                chosen_entry = entry
                break
        else:
            # Latest stable release (skip -alpha / -beta / -rc / nightly prereleases)
            if re.fullmatch(r"v\d+\.\d+\.\d+", ver):
                chosen_entry = entry
                break

    if chosen_entry is None:
        warnings.append(f"No matching Node.js Linux ({node_arch}) release found on nodejs.org.")
        return [], warnings

    resolved_ver = str(chosen_entry["version"])
    ext = ".tar.xz" if shutil.which("xz") or True else ".tar.gz"  # Python stdlib lzma handles .tar.xz natively
    asset_name = f"node-{resolved_ver}-linux-{node_arch}{ext}"
    dl_url = f"https://nodejs.org/dist/{resolved_ver}/{asset_name}"
    checksum_url = f"https://nodejs.org/dist/{resolved_ver}/SHASUMS256.txt"
    clean_ver = resolved_ver.lstrip("v")

    if requested_ver and not exact_version and requested_ver != resolved_ver:
        warnings.append(
            f"Resolved Node.js URL from {requested_ver} to latest stable {resolved_ver} "
            "(pass --exact-version to pin an older release)."
        )

    meta: dict[str, Any] = {
        "asset_name": asset_name,
        "upstream_kind": "nodejs",
        "source_url": "https://nodejs.org/dist/latest/",
        "lts": chosen_entry.get("lts"),
    }
    if exact_version and requested_ver:
        meta["pinned_version"] = clean_ver

    cand = RouteCandidate(
        manager="archive",
        kind="download_file",
        target=dl_url,
        score=95,
        label=f"Node.js {resolved_ver} ({asset_name})",
        reason="Official Node.js release archive with SHA-256 verification.",
        package_name="node",
        version=clean_ver,
        checksum_url=checksum_url,
        metadata=meta,
    )
    return [cand], warnings


def analyze_url_routes(
    url: str,
    config: Config,
    *,
    offline: bool = False,
    exact_version: bool = False,
    json_fetcher: JsonFetcher | None = None,
    text_fetcher: TextFetcher | None = None,
    enabled_override: set[str] | None = None,
) -> tuple[list[RouteCandidate], list[str]]:
    """Determine and score candidate installation routes for a URL.

    Resolves to the latest stable version by default unless `exact_version=True`.
    Returns (sorted_enabled_candidates, warnings).
    """
    parsed = validate_url(url, allow_http=config.allow_http_download)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    path_lower = path.lower()
    host_arch = normalize_host_arch()
    enabled = enabled_override if enabled_override is not None else enabled_manager_names(config)
    jfetch = json_fetcher or default_json_fetcher
    tfetch = text_fetcher or default_text_fetcher

    candidates: list[RouteCandidate] = []
    warnings: list[str] = []

    # 0a. Official Node.js URLs (always resolve latest stable from nodejs.org/dist/index.json unless pinned)
    if host in {"nodejs.org", "www.nodejs.org"}:
        node_cands, node_warns = _nodejs_release_routes(
            url,
            path,
            host_arch=host_arch,
            json_fetcher=jfetch,
            exact_version=exact_version,
            offline=offline,
        )
        candidates.extend(node_cands)
        warnings.extend(node_warns)

    # 0b. GitHub versioned release download URL -> resolve latest release unless --exact-version
    elif host in {"github.com", "www.github.com"} and re.match(
        r"^/([^/]+)/([^/]+)/releases/download/([^/]+)/([^/]+)$", path
    ):
        m_dl = re.match(r"^/([^/]+)/([^/]+)/releases/download/([^/]+)/([^/]+)$", path)
        assert m_dl is not None
        owner, repo, tag, dl_fname = m_dl.group(1), m_dl.group(2), urllib.parse.unquote(m_dl.group(3)), urllib.parse.unquote(m_dl.group(4))
        direct_cand = _classify_asset_route(
            dl_fname,
            url,
            host_arch=host_arch,
            version=extract_version_from_name(dl_fname) or tag.lstrip("v"),
            repo=f"github:{owner}/{repo}",
        )
        resolved_latest = False
        if not exact_version and not offline:
            try:
                latest_routes = _github_release_routes(owner, repo, None, host_arch=host_arch, json_fetcher=jfetch)
                if latest_routes:
                    # Prefer matching asset manager (e.g. .deb -> .deb, .tar.gz -> .tar.gz) when upgrading
                    if direct_cand:
                        same_mgr = [r for r in latest_routes if r.manager == direct_cand.manager]
                        picked_routes = same_mgr or latest_routes
                    else:
                        picked_routes = latest_routes
                    latest_tag = str(picked_routes[0].metadata.get("release_tag") or picked_routes[0].version or "")
                    if latest_tag and latest_tag.lstrip("v") != tag.lstrip("v"):
                        warnings.append(
                            f"Resolved GitHub release download from '{tag}' to latest '{latest_tag}' "
                            "(pass --exact-version to pin an older release)."
                        )
                    candidates.extend(picked_routes)
                    resolved_latest = True
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                warnings.append(f"Could not query latest GitHub release for {owner}/{repo} ({exc}); falling back to provided URL.")
        if not resolved_latest:
            if direct_cand:
                direct_cand.score = max(direct_cand.score, 95) if direct_cand.manager != "shell_script" else 40
                if exact_version:
                    direct_cand.metadata["pinned_version"] = direct_cand.version or tag.lstrip("v")
                candidates.append(direct_cand)
            else:
                warnings.append(f"URL asset '{dl_fname}' does not appear compatible with host architecture ({host_arch}).")

    # 1. Direct downloadable artifact URL
    elif (filename := (urllib.parse.unquote(path.rsplit("/", 1)[-1]) if "/" in path else "")) and any(
        path_lower.endswith(ext) for ext in KNOWN_URL_DOWNLOAD_EXTS
    ):
        cand = _classify_asset_route(filename, url, host_arch=host_arch, version=extract_version_from_name(filename))
        if cand:
            cand.score = max(cand.score, 95) if cand.manager != "shell_script" else 40
            if exact_version and cand.version:
                cand.metadata["pinned_version"] = cand.version
            candidates.append(cand)
        else:
            warnings.append(f"URL asset '{filename}' does not appear compatible with host architecture ({host_arch}).")

    # 2. Flathub app page
    elif host in {"flathub.org", "www.flathub.org"}:
        m = re.match(r"^/(?:[a-z-]+/)?apps/(?:details/)?([A-Za-z0-9._-]+)", path)
        if m:
            app_id = m.group(1)
            candidates.append(
                RouteCandidate(
                    manager="flatpak",
                    kind="manager_pkg",
                    target=app_id,
                    score=95,
                    label=f"Flatpak ({app_id})",
                    reason="Direct Flathub application URL.",
                    package_name=app_id,
                )
            )

    # 3. Snapcraft store page
    elif host in {"snapcraft.io", "www.snapcraft.io"}:
        m = re.match(r"^/([A-Za-z0-9-]+)", path)
        if m and m.group(1) not in {"store", "docs", "about"}:
            snap_name = m.group(1)
            candidates.append(
                RouteCandidate(
                    manager="snap",
                    kind="manager_pkg",
                    target=snap_name,
                    score=95,
                    label=f"Snap ({snap_name})",
                    reason="Direct Snapcraft store URL.",
                    package_name=snap_name,
                    requires_sudo=os.geteuid() != 0,
                )
            )

    # 4. PyPI project URL -> uv and pipx intentionally tie at 90 when both enabled!
    elif host in {"pypi.org", "www.pypi.org"}:
        m = re.match(r"^/project/([A-Za-z0-9._-]+)(?:/([^/]+))?", path)
        if m:
            pkg = m.group(1)
            req_ver = m.group(2) if (m.group(2) and re.match(r"^\d", m.group(2))) else None
            target_pkg = f"{pkg}=={req_ver}" if (exact_version and req_ver) else pkg
            pin_meta = {"pinned_version": req_ver} if (exact_version and req_ver) else {}
            candidates.append(
                RouteCandidate(
                    manager="uv",
                    kind="manager_pkg",
                    target=target_pkg,
                    score=90,
                    label=f"uv tool install {target_pkg}",
                    reason="Isolated Python CLI install via uv.",
                    package_name=pkg,
                    version=req_ver if exact_version else None,
                    metadata=dict(pin_meta),
                )
            )
            candidates.append(
                RouteCandidate(
                    manager="pipx",
                    kind="manager_pkg",
                    target=target_pkg,
                    score=90,
                    label=f"pipx install {target_pkg}",
                    reason="Isolated Python CLI install via pipx.",
                    package_name=pkg,
                    version=req_ver if exact_version else None,
                    metadata=dict(pin_meta),
                )
            )

    # 5. npm package URL
    elif host in {"npmjs.com", "www.npmjs.com"}:
        m = re.match(r"^/package/((?:@[^/]+/)?[^/]+)(?:/v/([^/]+))?", path)
        if m:
            pkg = m.group(1)
            req_ver = m.group(2)
            target_pkg = f"{pkg}@{req_ver}" if (exact_version and req_ver) else pkg
            pin_meta = {"pinned_version": req_ver} if (exact_version and req_ver) else {}
            candidates.append(
                RouteCandidate(
                    manager="npm",
                    kind="manager_pkg",
                    target=target_pkg,
                    score=95,
                    label=f"npm install -g {target_pkg}",
                    reason="User-scoped global npm package install.",
                    package_name=pkg,
                    version=req_ver if exact_version else None,
                    metadata=pin_meta,
                )
            )

    # 6. crates.io URL
    elif host in {"crates.io", "www.crates.io"}:
        m = re.match(r"^/crates/([A-Za-z0-9_-]+)(?:/([^/]+))?", path)
        if m:
            crate = m.group(1)
            req_ver = m.group(2) if (m.group(2) and re.match(r"^\d", m.group(2))) else None
            pin_meta = {"pinned_version": req_ver} if (exact_version and req_ver) else {}
            candidates.append(
                RouteCandidate(
                    manager="cargo",
                    kind="manager_pkg",
                    target=crate,
                    score=95,
                    label=f"cargo install {crate}" + (f" --version {req_ver}" if (exact_version and req_ver) else ""),
                    reason="Direct crates.io Rust package URL.",
                    package_name=crate,
                    version=req_ver if exact_version else None,
                    metadata=pin_meta,
                )
            )

    # 7. Homebrew formula URL
    elif host in {"formulae.brew.sh"}:
        m = re.match(r"^/formula/([A-Za-z0-9@._+-]+)", path)
        if m:
            formula = m.group(1)
            candidates.append(
                RouteCandidate(
                    manager="brew",
                    kind="manager_pkg",
                    target=formula,
                    score=95,
                    label=f"brew install {formula}",
                    reason="Direct Homebrew formula URL.",
                    package_name=formula,
                )
            )

    # 8. GitHub repo or release URL
    elif host in {"github.com", "www.github.com"}:
        m_tag = re.match(r"^/([^/]+)/([^/]+)/releases/tag/([^/]+)", path)
        m_repo = re.match(r"^/([^/]+)/([^/]+?)(?:\.git)?(?:/releases(?:/latest)?)?/?$", path)
        if m_tag or m_repo:
            match = m_tag or m_repo
            assert match is not None
            owner, repo = match.group(1), match.group(2)
            req_tag = urllib.parse.unquote(m_tag.group(3)) if m_tag else None
            effective_tag = req_tag if exact_version else None
            if offline:
                warnings.append(f"Offline mode: skipping GitHub release API lookup for {owner}/{repo}.")
            else:
                try:
                    gh_routes = _github_release_routes(owner, repo, effective_tag, host_arch=host_arch, json_fetcher=jfetch)
                    if req_tag and not exact_version and gh_routes:
                        latest_tag = str(gh_routes[0].metadata.get("release_tag") or gh_routes[0].version or "")
                        if latest_tag and latest_tag.lstrip("v") != req_tag.lstrip("v"):
                            warnings.append(
                                f"Resolved GitHub release tag '{req_tag}' to latest '{latest_tag}' "
                                "(pass --exact-version to pin an older release)."
                            )
                    elif req_tag and exact_version:
                        for r in gh_routes:
                            r.metadata["pinned_version"] = r.version or req_tag.lstrip("v")
                    candidates.extend(gh_routes)
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                    warnings.append(f"Could not query GitHub releases for {owner}/{repo}: {exc}")

    # 9. Generic webpage link discovery (safe HTML parsing, no JS execution)
    elif not offline:
        try:
            final_url, body = tfetch(url)
            extractor = _LinkExtractor()
            extractor.feed(body)
            seen_urls: set[str] = set()
            for href in extractor.links:
                abs_url = urllib.parse.urljoin(final_url, href)
                if abs_url in seen_urls:
                    continue
                seen_urls.add(abs_url)
                hp = urllib.parse.urlsplit(abs_url)
                if hp.scheme.lower() not in {"https"} and not (config.allow_http_download and hp.scheme.lower() == "http"):
                    continue
                link_name = urllib.parse.unquote(hp.path.rsplit("/", 1)[-1]) if "/" in hp.path else ""
                if link_name and any(hp.path.lower().endswith(ext) for ext in KNOWN_URL_DOWNLOAD_EXTS):
                    cand = _classify_asset_route(link_name, abs_url, host_arch=host_arch, version=extract_version_from_name(link_name))
                    if cand:
                        candidates.append(cand)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            warnings.append(f"Could not fetch webpage to inspect download links: {exc}")

    # Filter to enabled managers; note disabled matches clearly
    enabled_candidates: list[RouteCandidate] = []
    disabled_notes: list[str] = []
    for cand in candidates:
        cand_mgr = resolve_manager_alias(cand.manager)
        if cand_mgr in enabled:
            enabled_candidates.append(cand)
        else:
            disabled_notes.append(f"{cand.label} (manager '{cand.manager}' is disabled or not installed)")

    if not enabled_candidates and disabled_notes:
        warnings.append(
            "Found matching route(s) for disabled/uninstalled managers: " + "; ".join(disabled_notes)
        )

    order_index = {m: i for i, m in enumerate(config.tie_break_order)}
    enabled_candidates.sort(
        key=lambda c: (-c.score, order_index.get(resolve_manager_alias(c.manager), 999), c.label.lower())
    )
    return enabled_candidates, warnings


def find_tied_routes(candidates: list[RouteCandidate]) -> list[RouteCandidate]:
    """Return all top-scoring candidates sharing the highest score."""
    if not candidates:
        return []
    top = candidates[0].score
    return [c for c in candidates if c.score == top]
