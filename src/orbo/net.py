"""Safe HTTP transport, redirect hardening, streaming downloads, and checksum verification."""

from __future__ import annotations

import contextlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Collection

from . import __version__
from .security import SecurityError, sha256_file, validate_url

DEFAULT_USER_AGENT = f"orbo/{__version__} (+https://github.com/wakeleyresearch/orbo)"

_SENSITIVE_AUTH_HEADERS = frozenset(
    {"authorization", "proxy-authorization", "x-goog-api-key", "cookie"}
)


def _strip_sensitive_headers(req: urllib.request.Request) -> None:
    for hdr_map in (req.headers, req.unredirected_hdrs):
        for key in list(hdr_map.keys()):
            if key.lower() in _SENSITIVE_AUTH_HEADERS:
                hdr_map.pop(key, None)


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that blocks scheme downgrades/unsafe schemes and strips auth cross-host."""

    def __init__(
        self,
        *,
        allow_http: bool = False,
        allowed_auth_hosts: Collection[str] | None = None,
    ) -> None:
        super().__init__()
        self._allow_http = allow_http
        self._allowed_auth_hosts = (
            frozenset(h.strip().lower() for h in allowed_auth_hosts if h.strip())
            if allowed_auth_hosts is not None
            else None
        )

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        try:
            new_parsed = validate_url(resolved_url, allow_http=self._allow_http, allow_file=False)
        except SecurityError:
            # Best-effort close of the redirect response stream before raising SecurityError.
            with contextlib.suppress(Exception):
                fp.close()
            raise
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved_url)
        if new_req is None:
            return None
        old_parsed = urllib.parse.urlsplit(req.full_url)
        old_host = (old_parsed.hostname or "").lower()
        new_host = (new_parsed.hostname or "").lower()
        downgraded = old_parsed.scheme.lower() == "https" and new_parsed.scheme.lower() != "https"
        host_disallowed = (
            self._allowed_auth_hosts is not None and new_host not in self._allowed_auth_hosts
        )
        if new_host != old_host or downgraded or host_disallowed:
            _strip_sensitive_headers(new_req)
        return new_req


def safe_urlopen(
    req_or_url: urllib.request.Request | str,
    *,
    allow_http: bool = False,
    allow_file: bool = False,
    timeout: float = 30,
    allowed_auth_hosts: Collection[str] | None = None,
):
    """Open a URL with pre-flight and redirect-hop URL validation and cross-host auth stripping."""
    if isinstance(req_or_url, urllib.request.Request):
        req = req_or_url
        url = req.full_url
    else:
        url = str(req_or_url)
        req = urllib.request.Request(url)

    parsed = validate_url(url, allow_http=allow_http, allow_file=allow_file)
    norm_auth_hosts = (
        frozenset(h.strip().lower() for h in allowed_auth_hosts if h.strip())
        if allowed_auth_hosts is not None
        else None
    )
    if norm_auth_hosts is not None and (parsed.hostname or "").lower() not in norm_auth_hosts:
        _strip_sensitive_headers(req)

    opener = urllib.request.build_opener(
        SafeRedirectHandler(allow_http=allow_http, allowed_auth_hosts=norm_auth_hosts)
    )
    resp = opener.open(req, timeout=timeout)
    try:
        validate_url(resp.geturl(), allow_http=allow_http, allow_file=allow_file)
    except BaseException:
        resp.close()
        raise
    return resp


def _parse_content_length(resp) -> int | None:
    raw_cl = resp.headers.get("Content-Length")
    if not raw_cl:
        return None
    try:
        parsed_cl = int(raw_cl)
        return parsed_cl if parsed_cl > 0 else None
    except ValueError:
        return None


def _sanitize_download_filename(content_disposition: str, final_url: str) -> str:
    fname = ""
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', content_disposition, flags=re.IGNORECASE)
    if match:
        fname = urllib.parse.unquote(match.group(1).strip())
    if not fname:
        fname = urllib.parse.unquote(urllib.parse.urlsplit(final_url).path.rsplit("/", 1)[-1]) or "download.bin"
    fname = re.sub(r"[\x00-\x1f\x7f]", "", fname.replace("\\", "/"))
    fname = Path(fname).name
    if fname in {".", "..", ""}:
        return "download.bin"
    return fname


def fetch_bytes(
    url: str,
    *,
    allow_http: bool = False,
    allow_file: bool = False,
    max_bytes: int = 16 * 1024 * 1024,
    timeout: float = 30,
    headers: dict[str, str] | None = None,
    allowed_auth_hosts: Collection[str] | None = None,
) -> bytes:
    """Fetch bounded response bytes over safe_urlopen."""
    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with safe_urlopen(
        req,
        allow_http=allow_http,
        allow_file=allow_file,
        timeout=timeout,
        allowed_auth_hosts=allowed_auth_hosts,
    ) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise SecurityError(f"Download from {url} exceeded limit of {max_bytes} bytes.")
    return data


def stream_download(
    url: str,
    dest: Path,
    *,
    allow_http: bool = False,
    allow_file: bool = False,
    max_bytes: int = 256 * 1024 * 1024,
    timeout: float = 60,
    headers: dict[str, str] | None = None,
    allowed_auth_hosts: Collection[str] | None = None,
    progress_label: str | None = None,
) -> tuple[Path, str]:
    """Stream a URL to `dest` with bounded size and InstallSession ETA updates."""
    from .progress import get_active_session

    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = get_active_session()
    dl_start = time.monotonic()
    total = 0
    label = progress_label or dest.name
    with safe_urlopen(
        req,
        allow_http=allow_http,
        allow_file=allow_file,
        timeout=timeout,
        allowed_auth_hosts=allowed_auth_hosts,
    ) as resp, dest.open("wb") as out:
        content_length = _parse_content_length(resp)
        while chunk := resp.read(256 * 1024):
            total += len(chunk)
            if total > max_bytes:
                dest.unlink(missing_ok=True)
                raise SecurityError(f"Download from {url} exceeded limit of {max_bytes} bytes.")
            out.write(chunk)
            if session is not None:
                session.update_download(total, content_length, label=label, started_at=dl_start)
    return dest, sha256_file(dest)


def download_to_dir(
    url: str,
    dest_dir: Path,
    *,
    allow_http: bool = False,
    max_bytes: int = 512 * 1024 * 1024,
    timeout: float = 60,
    headers: dict[str, str] | None = None,
    expected_sha256: str | None = None,
    checksum_url: str | None = None,
    allowed_auth_hosts: Collection[str] | None = None,
) -> tuple[Path, str]:
    """Download a URL into `dest_dir`, resolving a safe filename and verifying SHA-256."""
    from .progress import get_active_session

    validate_url(url, allow_http=allow_http, allow_file=False)
    dest_dir.mkdir(parents=True, exist_ok=True)
    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    session = get_active_session()
    if session is not None:
        session.set_phase("Downloading", 0.0, detail=url.rsplit("/", 1)[-1] or url)

    with safe_urlopen(
        req,
        allow_http=allow_http,
        allow_file=False,
        timeout=timeout,
        allowed_auth_hosts=allowed_auth_hosts,
    ) as resp:
        final_url = resp.geturl()
        cd = resp.headers.get("Content-Disposition", "")
        fname = _sanitize_download_filename(cd, final_url)
        out_path = dest_dir / fname
        content_length = _parse_content_length(resp)

        total = 0
        dl_start = time.monotonic()
        with out_path.open("wb") as out:
            while chunk := resp.read(256 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    out_path.unlink(missing_ok=True)
                    max_mb = max(1, max_bytes // (1024 * 1024))
                    raise SecurityError(f"Download exceeded configured limit of {max_mb} MB.")
                out.write(chunk)
                if session is not None:
                    session.update_download(total, content_length, label=fname, started_at=dl_start)

    if session is not None:
        session.set_phase("Verifying SHA-256", 0.9, detail=out_path.name)
    actual_sha = sha256_file(out_path)
    expected = expected_sha256.lower() if expected_sha256 else None

    if not expected and checksum_url:
        try:
            creq = urllib.request.Request(checksum_url, headers=req_headers)
            with safe_urlopen(
                creq,
                allow_http=allow_http,
                allow_file=False,
                timeout=15,
                allowed_auth_hosts=allowed_auth_hosts,
            ) as cresp:
                sums_text = cresp.read(512 * 1024).decode("utf-8", errors="replace")
            for line in sums_text.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2:
                    h, target_name = parts[0].lower(), parts[-1].lstrip("*")
                    if re.fullmatch(r"[0-9a-f]{64}", h) and Path(target_name).name == out_path.name:
                        expected = h
                        break
        except (urllib.error.URLError, SecurityError, OSError):
            # Optional checksum sidecar fetch is best-effort; continue if unavailable.
            expected = None

    if expected and actual_sha != expected:
        out_path.unlink(missing_ok=True)
        raise SecurityError(
            f"SHA-256 verification failed for {out_path.name}: expected {expected[:16]}..., got {actual_sha[:16]}..."
        )
    return out_path, actual_sha
