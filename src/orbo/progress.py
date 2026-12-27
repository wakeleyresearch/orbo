"""Unified install progress bar, ETA estimation, live log streaming, and log retention."""

from __future__ import annotations

import contextvars
import datetime
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, TextIO

from .config import AppPaths, Config
from .security import safe_name

MAX_RETAINED_LOGS = 50
MAX_IN_MEMORY_LOG_LINES = 5000

_ACTIVE_SESSION: contextvars.ContextVar[InstallSession | None] = contextvars.ContextVar(
    "orbo_active_install_session",
    default=None,
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z_-]{15,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"ya29\.[0-9A-Za-z._-]{12,}"), "[REDACTED_OAUTH_TOKEN]"),
    (re.compile(r"GOCSPX-[0-9A-Za-z_-]{10,}"), "[REDACTED_CLIENT_SECRET]"),
    (re.compile(r"\bgh[pousr]_[0-9A-Za-z]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bgithub_pat_[0-9A-Za-z_]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(x-goog-api-key\s*:\s*)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:gemini_api_key|google_api_key|api_key|access_token|refresh_token|client_secret)\s*[=:]\s*[\"']?)[^\"'\s,&]+"), r"\1[REDACTED]"),
)

_PCT_RE = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%")
_FRAC_RE = re.compile(r"(?:\[|\(|\b)(\d{1,4})\s*(?:/|of)\s*(\d{1,4})(?:\]|\)|\b)", re.IGNORECASE)
_SPINNER_FRAMES = ("|", "/", "-", "\\")


def redact_secrets(text: str) -> str:
    """Scrub API keys, OAuth tokens, and auth headers before logging or sending to Gemini."""
    out = text
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def format_duration(seconds: float | None) -> str:
    """Format seconds into compact MM:SS or HhMMm."""
    if seconds is None or seconds < 0 or seconds == float("inf"):
        return "--:--"
    total = int(round(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h{mins:02d}m"
    return f"{mins:02d}:{secs:02d}"


def format_bytes(num_bytes: float) -> str:
    """Format byte counts cleanly (B, KB, MB, GB)."""
    units = ("B", "KB", "MB", "GB", "TB")
    val = float(max(0.0, num_bytes))
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} TB"


def parse_subprocess_progress(line: str) -> float | None:
    """Extract a 0.0..1.0 progress hint from package manager stdout/stderr if present."""
    if not line:
        return None
    m_pct = _PCT_RE.search(line)
    if m_pct:
        try:
            pct = float(m_pct.group(1))
            if 0.0 <= pct <= 100.0:
                return pct / 100.0
        except ValueError:
            pass
    m_frac = _FRAC_RE.search(line)
    if m_frac:
        try:
            num, den = int(m_frac.group(1)), int(m_frac.group(2))
            if 0 < num <= den <= 2000:
                return num / den
        except ValueError:
            pass
    return None


def get_active_session() -> InstallSession | None:
    """Return the active InstallSession for the current execution context, if any."""
    return _ACTIVE_SESSION.get()


def clear_active_inline() -> None:
    """Clear any active inline progress bar so stdout/prompts start cleanly at column 0."""
    session = _ACTIVE_SESSION.get()
    if session is not None:
        session.clear_inline()


class InstallSession:
    """Live progress bar, ETA estimator, rolling log viewer, and disk log retainer."""

    def __init__(
        self,
        *,
        action: str,
        label: str,
        paths: AppPaths,
        config: Config,
        total_items: int = 1,
        json_mode: bool = False,
        dry_run: bool = False,
        stream: TextIO | None = None,
        quiet: bool | None = None,
    ) -> None:
        self.action = safe_name(action, fallback="install")
        self.label = label.strip() or self.action
        self.paths = paths
        self.config = config
        self.total_items = max(1, int(total_items))
        self.completed_items = 0
        self.current_index = 1
        self.current_item = self.label
        self.phase = "Starting"
        self.phase_fraction: float | None = None
        self.json_mode = bool(json_mode)
        self.dry_run = bool(dry_run)
        self.stream: TextIO = stream if stream is not None else sys.stderr
        env_quiet = os.environ.get("ORBO_QUIET", "").strip().lower() in {"1", "true", "yes"}
        self.enabled = (not self.json_mode) and (not self.dry_run) and (not env_quiet) and (not bool(quiet))
        self.is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.use_ascii = bool(os.environ.get("NO_COLOR"))

        self.started_at = time.monotonic()
        self.started_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.item_started_at = self.started_at
        self.phase_started_at = self.started_at
        self._last_render_at = 0.0
        self._last_non_tty_pct = -10
        self._spin_idx = 0
        self._inline_active = False
        self._last_log_snippet = ""
        self._lock = threading.RLock()
        self._ctx_token: contextvars.Token[InstallSession | None] | None = None

        self.entries: list[str] = []
        self.saved_log_path: Path | None = None
        self.last_failure_path: Path | None = None
        self.ok = True
        self._finalized = False

        self.log(f"Started {self.action}: {self.label} ({self.total_items} item(s))", show_inline=False)

    def __enter__(self) -> InstallSession:
        self._ctx_token = _ACTIVE_SESSION.set(self)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._finalized:
            ok = self.ok and (exc_type is None)
            summary = f"Exception: {exc}" if exc is not None else ""
            self.finalize(ok=ok, summary=summary)
        if self._ctx_token is not None:
            _ACTIVE_SESSION.reset(self._ctx_token)
            self._ctx_token = None

    def _term_width(self) -> int:
        try:
            cols = shutil.get_terminal_size(fallback=(100, 24)).columns
            return max(50, min(140, cols))
        except Exception:
            return 90

    def clear_inline(self) -> None:
        """Erase the current inline progress bar line without finalizing the session."""
        with self._lock:
            self._clear_inline_locked()

    def _clear_inline_locked(self) -> None:
        if self._inline_active and self.enabled and self.is_tty:
            width = self._term_width()
            self.stream.write("\r" + (" " * (width - 1)) + "\r")
            self.stream.flush()
            self._inline_active = False

    def _overall_fraction_locked(self) -> float | None:
        if self.total_items > 1:
            sub = self.phase_fraction if self.phase_fraction is not None else 0.0
            frac = (self.completed_items + max(0.0, min(1.0, sub))) / self.total_items
            return max(0.0, min(1.0, frac))
        if self.phase_fraction is not None:
            return max(0.0, min(1.0, self.phase_fraction))
        return None

    def estimate_eta_seconds(self) -> float | None:
        """Estimate remaining seconds based on active phase or multi-item rate."""
        with self._lock:
            now = time.monotonic()
            if self.phase_fraction is not None and 0.01 <= self.phase_fraction < 1.0:
                phase_elapsed = max(0.01, now - self.phase_started_at)
                phase_eta = phase_elapsed * (1.0 - self.phase_fraction) / self.phase_fraction
                if self.total_items > 1:
                    remaining_after = max(0, self.total_items - self.completed_items - 1)
                    avg_item = (
                        (now - self.started_at) / self.completed_items
                        if self.completed_items > 0
                        else max(phase_elapsed + phase_eta, 2.0)
                    )
                    return phase_eta + remaining_after * avg_item
                return phase_eta
            if self.total_items > 1 and self.completed_items > 0:
                elapsed = max(0.01, now - self.started_at)
                rate = self.completed_items / elapsed
                remaining = max(0, self.total_items - self.completed_items)
                return remaining / rate if rate > 0 else None
            return None

    def _render_bar_locked(
        self,
        *,
        detail: str = "",
        eta_override: float | None = None,
        force: bool = False,
    ) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if not force and (now - self._last_render_at) < 0.12:
            return
        self._last_render_at = now
        self._spin_idx = (self._spin_idx + 1) % len(_SPINNER_FRAMES)

        elapsed = now - self.started_at
        frac = self._overall_fraction_locked()
        eta = eta_override if eta_override is not None else self.estimate_eta_seconds()
        prefix = f"[{self.current_index}/{self.total_items}] " if self.total_items > 1 else ""

        if frac is not None:
            bar_w = 16
            filled = int(round(frac * bar_w))
            fill_ch = "#" if self.use_ascii else "█"
            empty_ch = "-" if self.use_ascii else "░"
            bar = f"[{fill_ch * filled}{empty_ch * (bar_w - filled)}] {int(round(frac * 100)):3d}%"
        else:
            bar = f"[{_SPINNER_FRAMES[self._spin_idx]}]"

        timing = f"elapsed {format_duration(elapsed)}"
        if eta is not None:
            timing += f" | ETA {format_duration(eta)}"

        extra = f" | {detail}" if detail else (f" | {self._last_log_snippet}" if self._last_log_snippet else "")
        line = f"{prefix}{self.current_item}: {self.phase} {bar} {timing}{extra}"

        if self.is_tty:
            width = self._term_width()
            if len(line) >= width:
                line = line[: max(10, width - 2)] + "…"
            self.stream.write("\r" + line.ljust(width - 1))
            self.stream.flush()
            self._inline_active = True
        else:
            # Non-TTY: print clean milestone lines without \r spam
            if frac is not None:
                pct_bucket = int(frac * 100) // 25 * 25
                if not force and pct_bucket == self._last_non_tty_pct:
                    return
                self._last_non_tty_pct = pct_bucket
            self.stream.write(f"[orbo] {line}\n")
            self.stream.flush()

    def start_item(self, index: int, total: int, name: str) -> None:
        with self._lock:
            self.total_items = max(1, total)
            self.current_index = max(1, min(index, self.total_items))
            self.current_item = name.strip() or self.label
            self.item_started_at = time.monotonic()
            self.phase = "Preparing"
            self.phase_fraction = 0.0
            self.phase_started_at = self.item_started_at
            self._last_log_snippet = ""
            self._last_non_tty_pct = -10
            self.log(f"Item {self.current_index}/{self.total_items}: {self.current_item}", show_inline=False)
            self._render_bar_locked(force=True)

    def set_phase(self, phase: str, fraction: float | None = None, *, detail: str = "") -> None:
        with self._lock:
            now = time.monotonic()
            if phase != self.phase:
                self.phase = phase
                self.phase_started_at = now
                self._last_non_tty_pct = -10
                self.log(f"[{self.current_item}] {phase}" + (f": {detail}" if detail else ""), show_inline=False)
            if fraction is not None:
                self.phase_fraction = max(0.0, min(1.0, fraction))
            else:
                self.phase_fraction = None
            self._render_bar_locked(detail=detail, force=(fraction in {0.0, 1.0} or detail != ""))

    def update_download(
        self,
        downloaded: int,
        total: int | None,
        *,
        label: str = "",
        started_at: float | None = None,
    ) -> None:
        with self._lock:
            now = time.monotonic()
            dl_start = started_at if started_at is not None else self.phase_started_at
            elapsed = max(0.05, now - dl_start)
            speed = downloaded / elapsed
            if total and total > 0:
                frac = min(1.0, downloaded / total)
                self.phase_fraction = frac
                eta = (total - downloaded) / speed if speed > 0 else None
                detail = f"{format_bytes(downloaded)}/{format_bytes(total)} ({format_bytes(speed)}/s)"
            else:
                self.phase_fraction = None
                eta = None
                detail = f"{format_bytes(downloaded)} ({format_bytes(speed)}/s)"
            if label:
                self.phase = f"Downloading {label}"
            self._render_bar_locked(detail=detail, eta_override=eta, force=(total is not None and downloaded >= total))

    def log(self, line: str, *, level: str = "INFO", show_inline: bool = True) -> None:
        clean = redact_secrets(line.rstrip("\r\n"))
        if not clean:
            return
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
        formatted = f"[{ts}] [{level}] {clean}"
        with self._lock:
            if len(self.entries) < MAX_IN_MEMORY_LOG_LINES:
                self.entries.append(formatted)
            elif len(self.entries) == MAX_IN_MEMORY_LOG_LINES:
                self.entries.append(f"[{ts}] [INFO] ... (log truncated at {MAX_IN_MEMORY_LOG_LINES} lines) ...")
            if show_inline:
                self._last_log_snippet = clean[:64]
                frac = parse_subprocess_progress(clean)
                if frac is not None:
                    self.phase_fraction = frac
                self._render_bar_locked(force=False)

    def finish_item(self, name: str, *, ok: bool, summary: str = "") -> None:
        with self._lock:
            self.completed_items = min(self.total_items, self.completed_items + 1)
            if not ok:
                self.ok = False
            item_elapsed = time.monotonic() - self.item_started_at
            status = "OK" if ok else "FAILED"
            msg = f"[{status}] {name} ({format_duration(item_elapsed)})" + (f" — {summary}" if summary else "")
            self.log(msg, level="INFO" if ok else "ERROR", show_inline=False)
            self._clear_inline_locked()
            if self.enabled and self.total_items > 1:
                self.stream.write(f"[orbo] [{self.completed_items}/{self.total_items}] {redact_secrets(msg)}\n")
                self.stream.flush()

    def _write_log_file(self, dest: Path, *, ok: bool, summary: str) -> Path | None:
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            elapsed = time.monotonic() - self.started_at
            header = [
                f"# orbo install log",
                f"# action={self.action} target={self.label} status={'OK' if ok else 'FAILED'}",
                f"# started_at={self.started_iso} duration={format_duration(elapsed)} items={self.completed_items}/{self.total_items}",
            ]
            if summary:
                header.append(f"# summary={redact_secrets(summary)}")
            header.append("")
            body = "\n".join([*header, *self.entries]) + "\n"
            dest.write_text(body, encoding="utf-8")
            os.chmod(dest, 0o600)
            return dest
        except OSError:
            return None

    def _prune_old_logs(self) -> None:
        logs_dir = self.paths.logs_dir
        if not logs_dir.is_dir():
            return
        files = sorted(
            (p for p in logs_dir.glob("*.log") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in files[MAX_RETAINED_LOGS:]:
            try:
                stale.unlink()
            except OSError:
                pass

    def finalize(self, *, ok: bool, summary: str = "") -> Path | None:
        with self._lock:
            if self._finalized:
                return self.saved_log_path
            self._finalized = True
            self.ok = bool(ok)
            elapsed = time.monotonic() - self.started_at
            self.log(
                f"Finished {self.action} ({'OK' if ok else 'FAILED'}) in {format_duration(elapsed)}"
                + (f": {summary}" if summary else ""),
                level="INFO" if ok else "ERROR",
                show_inline=False,
            )
            self._clear_inline_locked()

            if not ok and not self.dry_run:
                self.last_failure_path = self._write_log_file(
                    self.paths.last_failure_log, ok=False, summary=summary,
                )

            if self.config.retain_logs and not self.dry_run:
                stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
                slug = safe_name(self.label, fallback="run")[:32]
                status_tag = "ok" if ok else "fail"
                dest = self.paths.logs_dir / f"{stamp}-{self.action}-{slug}-{status_tag}.log"
                self.saved_log_path = self._write_log_file(dest, ok=ok, summary=summary)
                self._prune_old_logs()

            if self.enabled:
                note = f" | log: {self.saved_log_path}" if self.saved_log_path else ""
                self.stream.write(
                    f"[orbo] {self.action} {'completed' if ok else 'failed'} in {format_duration(elapsed)}{note}\n"
                )
                self.stream.flush()
            return self.saved_log_path


def run_logged_subprocess(
    cmd: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 300,
    label: str = "",
    interactive_io: bool = False,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess while streaming stdout/stderr live into the active InstallSession."""
    session = get_active_session()
    cmd_display = redact_secrets(" ".join(str(c) for c in cmd))
    phase_label = label or (Path(cmd[0]).name if cmd else "command")

    if session is not None:
        session.set_phase(f"Running {phase_label}")
        session.log(f"$ {cmd_display}", show_inline=False)

    # Interactive `sudo` writes its password prompt directly to /dev/tty; clear the
    # progress bar and hand over the terminal so the prompt never collides inline.
    needs_sudo_tty = (
        not interactive_io
        and stdin_text is None
        and bool(cmd)
        and Path(cmd[0]).name == "sudo"
        and "-n" not in cmd[1:]
        and "--non-interactive" not in cmd[1:]
        and sys.stdin.isatty()
    )
    if needs_sudo_tty:
        interactive_io = True

    if interactive_io:
        if session is not None:
            session._clear_inline_locked()
        proc = subprocess.run(cmd, cwd=cwd, env=env, check=False, timeout=timeout)
        if session is not None:
            session.log(f"Command exited with code {proc.returncode}", level="INFO" if proc.returncode == 0 else "ERROR", show_inline=False)
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout="", stderr="")

    try:
        child = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        if session is not None:
            session.log(f"Failed to start command: {exc}", level="ERROR")
        return subprocess.CompletedProcess(cmd, 127, stdout="", stderr=str(exc))

    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain(pipe: Any, sink: list[str], level: str) -> None:
        if pipe is None:
            return
        try:
            for raw_line in iter(pipe.readline, ""):
                sink.append(raw_line)
                if session is not None:
                    stripped = raw_line.strip()
                    if stripped:
                        session.log(stripped, level=level, show_inline=True)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    t_out = threading.Thread(target=_drain, args=(child.stdout, out_chunks, "OUT"), daemon=True)
    t_err = threading.Thread(target=_drain, args=(child.stderr, err_chunks, "ERR"), daemon=True)
    t_out.start()
    t_err.start()

    if stdin_text is not None and child.stdin is not None:
        try:
            child.stdin.write(stdin_text)
            child.stdin.close()
        except OSError:
            pass

    timed_out = False
    try:
        rc = child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            child.kill()
        except OSError:
            pass
        rc = 124
        err_chunks.append(f"Command timed out after {timeout}s: {cmd_display}\n")

    t_out.join(timeout=2)
    t_err.join(timeout=2)

    if session is not None:
        session.log(
            f"Exited {rc}" + (" (timed out)" if timed_out else ""),
            level="INFO" if rc == 0 else "ERROR",
            show_inline=False,
        )
    return subprocess.CompletedProcess(cmd, rc, stdout="".join(out_chunks), stderr="".join(err_chunks))


# --- Retained log helpers (`orbo debug`) ---


def list_retained_logs(paths: AppPaths) -> list[dict[str, Any]]:
    """List retained install/update logs (newest first) plus last_failure.log if present."""
    results: list[dict[str, Any]] = []
    if paths.logs_dir.is_dir():
        for fp in sorted(paths.logs_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                st = fp.stat()
            except OSError:
                continue
            results.append({
                "name": fp.name,
                "path": str(fp),
                "size": st.st_size,
                "mtime": datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "kind": "retained",
            })
    if paths.last_failure_log.is_file():
        try:
            st = paths.last_failure_log.stat()
            results.append({
                "name": paths.last_failure_log.name,
                "path": str(paths.last_failure_log),
                "size": st.st_size,
                "mtime": datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "kind": "last_failure",
            })
        except OSError:
            pass
    return results


def latest_debug_log_path(paths: AppPaths, *, prefer_failure: bool = True) -> Path | None:
    """Return the most useful recent log path for `orbo debug`."""
    retained = (
        sorted(paths.logs_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if paths.logs_dir.is_dir()
        else []
    )
    if prefer_failure:
        failed_retained = [p for p in retained if p.name.endswith("-fail.log")]
        candidates: list[Path] = []
        if failed_retained:
            candidates.append(failed_retained[0])
        if paths.last_failure_log.is_file():
            candidates.append(paths.last_failure_log)
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return candidates[0]
    if retained:
        return retained[0]
    if paths.last_failure_log.is_file():
        return paths.last_failure_log
    return None


def read_log_tail(path: Path, max_chars: int = 16000) -> str:
    """Read a secret-redacted tail of a log file suitable for display or Gemini debugging."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if len(raw) > max_chars:
        raw = "... [earlier log lines truncated] ...\n" + raw[-max_chars:]
    return redact_secrets(raw)


def clear_retained_logs(paths: AppPaths) -> int:
    """Delete all retained logs and last_failure.log. Returns count of removed files."""
    removed = 0
    if paths.logs_dir.is_dir():
        for fp in paths.logs_dir.glob("*.log"):
            try:
                fp.unlink()
                removed += 1
            except OSError:
                pass
    if paths.last_failure_log.is_file():
        try:
            paths.last_failure_log.unlink()
            removed += 1
        except OSError:
            pass
    return removed
