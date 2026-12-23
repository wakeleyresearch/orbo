"""Zero-dependency interactive terminal UI widgets (stdlib only).

Provides arrow-key-driven enumerable radio selectors, checkbox multi-selects,
reorderable priority lists, text/secret prompts, and confirmations, with
clean terminal state restoration and graceful fallback when raw mode is
unavailable. All widgets accept injectable `key_reader` / `input_fn` / `out`
for deterministic testing without a PTY.
"""

from __future__ import annotations

import getpass
import os
import re
import select
import shutil
import sys
from dataclasses import dataclass
from typing import Any, Callable, Sequence, TextIO

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - non-POSIX platforms
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

KeyReader = Callable[[], str]
InputFn = Callable[[str], str]
SecretFn = Callable[[str], str]


@dataclass(slots=True)
class SelectOption:
    """Single item in an enumerable radio/single-select menu."""

    value: Any
    label: str
    description: str = ""
    badge: str = ""
    disabled: bool = False


@dataclass(slots=True)
class CheckItem:
    """Single item in a checkbox multi-select menu."""

    value: Any
    label: str
    checked: bool = False
    description: str = ""
    badge: str = ""
    disabled: bool = False


def is_interactive(stream: TextIO | None = None) -> bool:
    """Return True when stdin and output stream are interactive TTYs."""
    target_out = stream if stream is not None else sys.stdout
    return bool(sys.stdin.isatty() and target_out.isatty())


def _use_color(out: TextIO) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return bool(getattr(out, "isatty", lambda: False)())


def _paint(text: str, code: str, out: TextIO) -> str:
    if not _use_color(out):
        return text
    return f"\033[{code}m{text}\033[0m"


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def _fit_line(line: str, max_cols: int) -> str:
    """Truncate a line to avoid wrapping so ANSI redraw line counts stay exact."""
    if max_cols <= 4:
        return line
    plain = _strip_ansi(line)
    if len(plain) <= max_cols:
        return line
    # Safe truncation preserving ANSI reset if colored.
    target = max_cols - 1
    result: list[str] = []
    visible = 0
    idx = 0
    has_ansi = False
    while idx < len(line) and visible < target:
        match = ANSI_RE.match(line, idx)
        if match:
            has_ansi = True
            result.append(match.group(0))
            idx = match.end()
            continue
        result.append(line[idx])
        visible += 1
        idx += 1
    suffix = "…"
    if has_ansi:
        suffix += "\033[0m"
    return "".join(result) + suffix


def _term_size() -> tuple[int, int]:
    size = shutil.get_terminal_size((80, 24))
    return max(size.columns, 40), max(size.lines, 12)


def _read_key_from_fd(fd: int) -> str:
    """Read a single logical keypress from a raw-mode file descriptor."""
    ch = os.read(fd, 1)
    if not ch:
        return "EOF"
    if ch == b"\x03":
        return "CTRL_C"
    if ch == b"\x04":
        return "EOF"
    if ch in (b"\r", b"\n"):
        return "ENTER"
    if ch == b" ":
        return "SPACE"
    if ch in (b"\x7f", b"\x08"):
        return "BACKSPACE"
    if ch == b"\x1b":
        # Peek briefly to differentiate standalone Escape from ANSI sequences.
        seq = b""
        while len(seq) < 8:
            ready, _, _ = select.select([fd], [], [], 0.05)
            if not ready:
                break
            nxt = os.read(fd, 1)
            if not nxt:
                break
            seq += nxt
            if seq in {b"[A", b"OA"}:
                return "UP"
            if seq in {b"[B", b"OB"}:
                return "DOWN"
            if seq in {b"[C", b"OC"}:
                return "RIGHT"
            if seq in {b"[D", b"OD"}:
                return "LEFT"
            if seq == b"[H":
                return "HOME"
            if seq == b"[F":
                return "END"
            if seq == b"[5~":
                return "PGUP"
            if seq == b"[6~":
                return "PGDN"
            if seq == b"[1;2A":
                return "SHIFT_UP"
            if seq == b"[1;2B":
                return "SHIFT_DOWN"
            if nxt.isalpha() or nxt == b"~":
                break
        if not seq:
            return "ESC"
        return "UNKNOWN"
    try:
        return ch.decode("utf-8", errors="ignore")
    except Exception:
        return "UNKNOWN"


def _can_use_raw_mode(out: TextIO) -> bool:
    if termios is None or tty is None:
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    return bool(sys.stdin.isatty() and getattr(out, "isatty", lambda: False)())


class _RawSession:
    """Context manager for raw terminal input + clean ANSI frame redraws."""

    def __init__(self, out: TextIO, *, key_reader: KeyReader | None = None) -> None:
        self.out = out
        self._custom_reader = key_reader
        self._fd: int | None = None
        self._old_attrs: Any = None
        self._last_line_count = 0
        self.use_ansi = key_reader is None and _can_use_raw_mode(out)

    def __enter__(self) -> _RawSession:
        if self._custom_reader is None:
            self._fd = sys.stdin.fileno()
            self._old_attrs = termios.tcgetattr(self._fd)
            tty.setraw(self._fd)
            self.out.write("\033[?25l")
            self.out.flush()
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._old_attrs is not None and self._fd is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass
            self._old_attrs = None
            self.out.write("\033[?25h")
            self.out.flush()

    def read_key(self) -> str:
        if self._custom_reader is not None:
            return self._custom_reader()
        assert self._fd is not None
        return _read_key_from_fd(self._fd)

    def clear(self) -> None:
        if self.use_ansi and self._last_line_count > 0:
            self.out.write(f"\033[{self._last_line_count}A\r\033[J")
            self.out.flush()
            self._last_line_count = 0

    def render(self, lines: Sequence[str]) -> None:
        cols, _ = _term_size()
        fitted = [_fit_line(line, cols - 1) for line in lines]
        if self.use_ansi:
            if self._last_line_count > 0:
                self.out.write(f"\033[{self._last_line_count}A\r\033[J")
            self.out.write("".join(f"{line}\r\n" for line in fitted))
            self.out.flush()
            self._last_line_count = len(fitted)
        else:
            self.out.write("".join(f"{line}\n" for line in fitted))
            self.out.flush()


def _window_bounds(cursor: int, total: int, max_visible: int) -> tuple[int, int]:
    """Compute [start, end) slice keeping cursor visible inside viewport."""
    if total <= max_visible:
        return 0, total
    half = max_visible // 2
    start = max(0, cursor - half)
    end = start + max_visible
    if end > total:
        end = total
        start = max(0, end - max_visible)
    return start, end


def _next_enabled(items: Sequence[Any], start: int, step: int) -> int:
    total = len(items)
    if total == 0:
        return 0
    idx = start
    for _ in range(total):
        idx = (idx + step) % total
        if not getattr(items[idx], "disabled", False):
            return idx
    return start


def _fallback_select_one(
    title: str,
    options: Sequence[SelectOption],
    *,
    default_index: int,
    subtitle: str | None,
    input_fn: InputFn,
    out: TextIO,
) -> Any | None:
    out.write(f"\n{_paint(title, '1', out)}\n")
    if subtitle:
        out.write(f"{subtitle}\n")
    for idx, opt in enumerate(options, start=1):
        suffix_parts = []
        if opt.badge:
            suffix_parts.append(f"[{opt.badge}]")
        if opt.description:
            suffix_parts.append(f"— {opt.description}")
        if opt.disabled:
            suffix_parts.append("(unavailable)")
        extra = (" " + " ".join(suffix_parts)) if suffix_parts else ""
        default_mark = " (current)" if (idx - 1) == default_index else ""
        out.write(f"  {idx}. {opt.label}{default_mark}{extra}\n")
    out.write("  q. Cancel\n")
    out.flush()

    while True:
        try:
            raw = input_fn(f"Choose [{default_index + 1}]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            out.flush()
            return None
        if raw == "":
            chosen = options[default_index]
            if not chosen.disabled:
                return chosen.value
            out.write("Default option is unavailable; enter a number.\n")
            out.flush()
            continue
        if raw in {"q", "quit", "cancel"}:
            return None
        if raw.isdigit():
            pos = int(raw)
            if 1 <= pos <= len(options):
                chosen = options[pos - 1]
                if chosen.disabled:
                    out.write("That option is unavailable; pick another.\n")
                    out.flush()
                    continue
                return chosen.value
        out.write(f"Enter 1-{len(options)}, or 'q' to cancel.\n")
        out.flush()


def select_one(
    title: str,
    options: Sequence[SelectOption],
    *,
    default_index: int = 0,
    subtitle: str | None = None,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> Any | None:
    """Interactive enumerable single-select menu. Returns chosen value or None."""
    target = out if out is not None else sys.stdout
    if not options:
        return None
    cursor = min(max(default_index, 0), len(options) - 1)
    if options[cursor].disabled:
        cursor = _next_enabled(options, cursor, 1)
        if options[cursor].disabled:
            return None

    if key_reader is None and (input_fn is not None or not _can_use_raw_mode(target)):
        return _fallback_select_one(
            title,
            options,
            default_index=cursor,
            subtitle=subtitle,
            input_fn=input_fn or input,
            out=target,
        )

    _, rows = _term_size()
    max_visible = max(5, rows - 6)

    with _RawSession(target, key_reader=key_reader) as session:
        while True:
            start, end = _window_bounds(cursor, len(options), max_visible)
            lines = [_paint(title, "1", target)]
            if subtitle:
                lines.append(_paint(subtitle, "36", target))
            lines.append(_paint("  ↑/↓ or j/k move  •  1-9 quick pick  •  Enter select  •  q/Esc cancel", "2", target))
            if start > 0:
                lines.append(f"  ▲ {start} more above")
            for idx in range(start, end):
                opt = options[idx]
                active = idx == cursor
                marker = _paint(">", "36", target) if active else " "
                bullet = "●" if active else "○"
                label = _paint(opt.label, "1", target) if active else opt.label
                if opt.disabled:
                    label = _paint(f"{opt.label} (unavailable)", "2", target)
                badge = f" {_paint(f'[{opt.badge}]', '33', target)}" if opt.badge else ""
                desc = f" — {opt.description}" if opt.description else ""
                lines.append(f"  {marker} {bullet} {label}{badge}{desc}")
            if end < len(options):
                lines.append(f"  ▼ {len(options) - end} more below")
            session.render(lines)

            key = session.read_key()
            if key in {"CTRL_C", "EOF", "ESC", "q", "Q"}:
                session.clear()
                return None
            if key in {"UP", "k", "K"}:
                cursor = _next_enabled(options, cursor, -1)
            elif key in {"DOWN", "j", "J"}:
                cursor = _next_enabled(options, cursor, 1)
            elif key == "PGUP":
                cursor = _next_enabled(options, max(0, cursor - max_visible) + 1, -1)
            elif key == "PGDN":
                cursor = _next_enabled(options, min(len(options) - 1, cursor + max_visible) - 1, 1)
            elif key == "HOME":
                cursor = _next_enabled(options, len(options) - 1, 1)
            elif key == "END":
                cursor = _next_enabled(options, 0, -1)
            elif key == "ENTER":
                if not options[cursor].disabled:
                    session.clear()
                    return options[cursor].value
            elif len(key) == 1 and "1" <= key <= "9":
                pos = int(key) - 1
                if pos < len(options) and not options[pos].disabled:
                    session.clear()
                    return options[pos].value


def _fallback_toggle_many(
    title: str,
    items: Sequence[CheckItem],
    *,
    subtitle: str | None,
    min_selected: int,
    input_fn: InputFn,
    out: TextIO,
) -> list[Any] | None:
    working = [CheckItem(i.value, i.label, i.checked, i.description, i.badge, i.disabled) for i in items]
    while True:
        out.write(f"\n{_paint(title, '1', out)}\n")
        if subtitle:
            out.write(f"{subtitle}\n")
        for idx, item in enumerate(working, start=1):
            box = "[x]" if item.checked else "[ ]"
            if item.disabled:
                box = "[-]"
            badge = f" [{item.badge}]" if item.badge else ""
            desc = f" — {item.description}" if item.description else ""
            out.write(f"  {idx}. {box} {item.label}{badge}{desc}\n")
        out.write("Toggle numbers (e.g. '1 3'), 'all', 'none', Enter to save, or 'q' to cancel.\n")
        out.flush()
        try:
            raw = input_fn("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            out.flush()
            return None
        if raw == "":
            chosen = [i.value for i in working if i.checked and not i.disabled]
            if len(chosen) < min_selected:
                out.write(f"Select at least {min_selected} item(s).\n")
                out.flush()
                continue
            return chosen
        if raw in {"q", "quit", "cancel"}:
            return None
        if raw == "all":
            for i in working:
                if not i.disabled:
                    i.checked = True
            continue
        if raw == "none":
            for i in working:
                if not i.disabled:
                    i.checked = False
            continue
        tokens = raw.replace(",", " ").split()
        bad = False
        for tok in tokens:
            if not tok.isdigit() or not (1 <= int(tok) <= len(working)):
                out.write(f"Invalid selection: {tok!r}\n")
                out.flush()
                bad = True
                break
            target_item = working[int(tok) - 1]
            if target_item.disabled:
                out.write(f"'{target_item.label}' is unavailable and cannot be toggled.\n")
                out.flush()
                continue
            target_item.checked = not target_item.checked
        if bad:
            continue


def toggle_many(
    title: str,
    items: Sequence[CheckItem],
    *,
    subtitle: str | None = None,
    min_selected: int = 0,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> list[Any] | None:
    """Interactive checkbox multi-select menu. Returns list of checked values or None."""
    target = out if out is not None else sys.stdout
    if not items:
        return []
    working = [
        CheckItem(i.value, i.label, bool(i.checked) and not i.disabled, i.description, i.badge, i.disabled)
        for i in items
    ]
    if key_reader is None and (input_fn is not None or not _can_use_raw_mode(target)):
        return _fallback_toggle_many(
            title,
            working,
            subtitle=subtitle,
            min_selected=min_selected,
            input_fn=input_fn or input,
            out=target,
        )

    cursor = 0
    _, rows = _term_size()
    max_visible = max(5, rows - 7)
    notice = ""

    with _RawSession(target, key_reader=key_reader) as session:
        while True:
            start, end = _window_bounds(cursor, len(working), max_visible)
            checked_count = sum(1 for i in working if i.checked and not i.disabled)
            lines = [_paint(f"{title} ({checked_count} selected)", "1", target)]
            if subtitle:
                lines.append(_paint(subtitle, "36", target))
            lines.append(_paint("  ↑/↓ move  •  Space toggle  •  a all  •  n none  •  Enter confirm  •  q/Esc cancel", "2", target))
            if start > 0:
                lines.append(f"  ▲ {start} more above")
            for idx in range(start, end):
                item = working[idx]
                active = idx == cursor
                marker = _paint(">", "36", target) if active else " "
                if item.disabled:
                    box = _paint("[-]", "2", target)
                    label = _paint(item.label, "2", target)
                elif item.checked:
                    box = _paint("[x]", "32", target)
                    label = _paint(item.label, "1", target) if active else item.label
                else:
                    box = "[ ]"
                    label = _paint(item.label, "1", target) if active else item.label
                badge = f" {_paint(f'[{item.badge}]', '33', target)}" if item.badge else ""
                desc = f" — {item.description}" if item.description else ""
                lines.append(f"  {marker} {box} {label}{badge}{desc}")
            if end < len(working):
                lines.append(f"  ▼ {len(working) - end} more below")
            if notice:
                lines.append(_paint(f"  ! {notice}", "33", target))
            session.render(lines)

            notice = ""
            key = session.read_key()
            if key in {"CTRL_C", "EOF", "ESC", "q", "Q"}:
                session.clear()
                return None
            if key in {"UP", "k", "K"}:
                cursor = (cursor - 1) % len(working)
            elif key in {"DOWN", "j", "J"}:
                cursor = (cursor + 1) % len(working)
            elif key == "PGUP":
                cursor = max(0, cursor - max_visible)
            elif key == "PGDN":
                cursor = min(len(working) - 1, cursor + max_visible)
            elif key == "HOME":
                cursor = 0
            elif key == "END":
                cursor = len(working) - 1
            elif key == "SPACE":
                if working[cursor].disabled:
                    notice = f"'{working[cursor].label}' is unavailable."
                else:
                    working[cursor].checked = not working[cursor].checked
            elif key in {"a", "A"}:
                for i in working:
                    if not i.disabled:
                        i.checked = True
            elif key in {"n", "N"}:
                for i in working:
                    if not i.disabled:
                        i.checked = False
            elif key == "ENTER":
                chosen = [i.value for i in working if i.checked and not i.disabled]
                if len(chosen) < min_selected:
                    notice = f"Select at least {min_selected} item(s)."
                    continue
                session.clear()
                return chosen


def _fallback_reorder_list(
    title: str,
    items: Sequence[str],
    *,
    subtitle: str | None,
    defaults: Sequence[str] | None,
    input_fn: InputFn,
    out: TextIO,
) -> list[str] | None:
    working = list(items)
    while True:
        out.write(f"\n{_paint(title, '1', out)}\n")
        if subtitle:
            out.write(f"{subtitle}\n")
        for idx, name in enumerate(working, start=1):
            out.write(f"  {idx:>2}. {name}\n")
        out.write("Commands: '<from> <to>' to move, 'r' reset default, Enter save, 'q' cancel.\n")
        out.flush()
        try:
            raw = input_fn("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            out.flush()
            return None
        if raw == "":
            return working
        if raw in {"q", "quit", "cancel"}:
            return None
        if raw == "r" and defaults is not None:
            working = list(defaults)
            continue
        parts = raw.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            src = int(parts[0]) - 1
            dst = int(parts[1]) - 1
            if 0 <= src < len(working) and 0 <= dst < len(working):
                val = working.pop(src)
                working.insert(dst, val)
                continue
        out.write(f"Enter two positions 1-{len(working)} (e.g. '5 1'), 'r', Enter, or 'q'.\n")
        out.flush()


def reorder_list(
    title: str,
    items: Sequence[str],
    *,
    subtitle: str | None = None,
    defaults: Sequence[str] | None = None,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> list[str] | None:
    """Interactive priority list reorderer. Returns reordered list or None."""
    target = out if out is not None else sys.stdout
    working = list(items)
    if not working:
        return []
    if key_reader is None and (input_fn is not None or not _can_use_raw_mode(target)):
        return _fallback_reorder_list(
            title,
            working,
            subtitle=subtitle,
            defaults=defaults,
            input_fn=input_fn or input,
            out=target,
        )

    cursor = 0
    grabbed = False
    _, rows = _term_size()
    max_visible = max(5, rows - 6)

    with _RawSession(target, key_reader=key_reader) as session:
        while True:
            start, end = _window_bounds(cursor, len(working), max_visible)
            lines = [_paint(title, "1", target)]
            if subtitle:
                lines.append(_paint(subtitle, "36", target))
            reset_hint = "  •  r reset" if defaults is not None else ""
            lines.append(_paint(f"  ↑/↓ move  •  Space grab/drop  •  K/J or +/- shift{reset_hint}  •  Enter save  •  q/Esc cancel", "2", target))
            if start > 0:
                lines.append(f"  ▲ {start} more above")
            for idx in range(start, end):
                active = idx == cursor
                if active and grabbed:
                    marker = _paint("↕", "33", target)
                    label = _paint(working[idx], "33;1", target)
                elif active:
                    marker = _paint(">", "36", target)
                    label = _paint(working[idx], "1", target)
                else:
                    marker = " "
                    label = working[idx]
                lines.append(f"  {marker} {idx + 1:>2}. {label}")
            if end < len(working):
                lines.append(f"  ▼ {len(working) - end} more below")
            session.render(lines)

            key = session.read_key()
            if key in {"CTRL_C", "EOF", "ESC", "q", "Q"}:
                session.clear()
                return None
            if key == "SPACE":
                grabbed = not grabbed
            elif key in {"SHIFT_UP", "K", "+"}:
                if cursor > 0:
                    working[cursor - 1], working[cursor] = working[cursor], working[cursor - 1]
                    cursor -= 1
            elif key in {"SHIFT_DOWN", "J", "-"}:
                if cursor < len(working) - 1:
                    working[cursor + 1], working[cursor] = working[cursor], working[cursor + 1]
                    cursor += 1
            elif key in {"UP", "k"}:
                if grabbed:
                    if cursor > 0:
                        working[cursor - 1], working[cursor] = working[cursor], working[cursor - 1]
                        cursor -= 1
                else:
                    cursor = (cursor - 1) % len(working)
            elif key in {"DOWN", "j"}:
                if grabbed:
                    if cursor < len(working) - 1:
                        working[cursor + 1], working[cursor] = working[cursor], working[cursor + 1]
                        cursor += 1
                else:
                    cursor = (cursor + 1) % len(working)
            elif key in {"r", "R"} and defaults is not None:
                working = list(defaults)
                cursor = 0
                grabbed = False
            elif key == "ENTER":
                session.clear()
                return working


def prompt_text(
    title: str,
    *,
    default: str = "",
    subtitle: str | None = None,
    allow_empty: bool = True,
    secret: bool = False,
    validator: Callable[[str], str | None] | None = None,
    input_fn: InputFn | None = None,
    secret_fn: SecretFn | None = None,
    out: TextIO | None = None,
) -> str | None:
    """Prompt for a text or secret value with optional validation. Returns None on cancel."""
    target = out if out is not None else sys.stdout
    target.write(f"\n{_paint(title, '1', target)}\n")
    if subtitle:
        target.write(f"{subtitle}\n")
    hint = f" [{default}]" if default and not secret else ""
    label = f"Value{hint} ('!cancel' to abort): " if allow_empty else f"Value{hint}: "
    target.flush()

    reader = (secret_fn or getpass.getpass) if secret else (input_fn or input)
    while True:
        try:
            raw = reader(label).strip()
        except (EOFError, KeyboardInterrupt):
            target.write("\n")
            target.flush()
            return None
        if raw == "!cancel":
            return None
        if raw == "":
            if default and not secret:
                value = default
            elif allow_empty:
                return ""
            else:
                target.write("Value cannot be empty.\n")
                target.flush()
                continue
        else:
            value = raw
        if validator is not None:
            err = validator(value)
            if err:
                target.write(f"Error: {err}\n")
                target.flush()
                continue
        return value


def prompt_confirm_choice(
    title: str,
    *,
    default: bool = False,
    details: str | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> bool:
    """Prompt for yes/no confirmation. Returns `default` on Enter, False on EOF/Ctrl+C."""
    target = out if out is not None else sys.stdout
    if input_fn is None and not sys.stdin.isatty():
        return False
    if details:
        target.write(f"\n{_paint(title, '33;1', target)}\n{details}\n")
        target.flush()
        prompt_str = "Proceed? [Y/n]: " if default else "Proceed? [y/N]: "
    else:
        suffix = "[Y/n]" if default else "[y/N]"
        prompt_str = f"{title} {suffix}: "
    reader = input_fn or input
    try:
        raw = reader(prompt_str).strip().lower()
    except (EOFError, KeyboardInterrupt):
        target.write("\n")
        target.flush()
        return False
    if raw == "":
        return default
    return raw in {"y", "yes"}
