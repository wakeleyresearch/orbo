"""PATH inspection and idempotent shell profile configuration."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

MARKER_START = "# >>> orbo PATH >>>"
MARKER_END = "# <<< orbo PATH <<<"


@dataclass(slots=True)
class PathCheckResult:
    bin_dir: str
    already_in_path: bool
    modified_files: list[str]
    instructions: list[str]


def is_in_path(bin_dir: Path, path_env: str | None = None) -> bool:
    """Return True if `bin_dir` is present in PATH."""
    raw = os.environ.get("PATH", "") if path_env is None else path_env
    target = bin_dir.expanduser().resolve()
    for entry in raw.split(os.pathsep):
        if not entry:
            continue
        try:
            if Path(entry).expanduser().resolve() == target:
                return True
        except OSError:
            continue
    return False


def detect_shell_rc_files(home: Path | None = None) -> tuple[str, list[Path]]:
    """Detect user's shell name and relevant rc files to update."""
    home_dir = home or Path.home()
    shell_name = Path(os.environ.get("SHELL", "/bin/bash")).name.lower()
    files: list[Path] = []
    if shell_name == "zsh":
        files.append(home_dir / ".zshrc")
    elif shell_name == "fish":
        files.append(home_dir / ".config" / "fish" / "config.fish")
    else:
        files.append(home_dir / ".bashrc")
        profile = home_dir / ".profile"
        if profile.exists():
            files.append(profile)
    # Also update .zshrc if user maintains one alongside bash
    zshrc = home_dir / ".zshrc"
    if shell_name != "zsh" and zshrc.exists() and zshrc not in files:
        files.append(zshrc)
    return shell_name, files


def _build_block(bin_dir: Path, shell_name: str) -> str:
    path_str = str(bin_dir)
    if shell_name == "fish":
        return f'{MARKER_START}\nif not contains "{path_str}" $PATH\n    set -gx PATH "{path_str}" $PATH\nend\n{MARKER_END}\n'
    return (
        f"{MARKER_START}\n"
        f'case ":$PATH:" in\n'
        f'  *:"{path_str}":*) ;;\n'
        f'  *) export PATH="{path_str}:$PATH" ;;\n'
        f"esac\n"
        f"{MARKER_END}\n"
    )


def ensure_bin_dir_in_path(
    bin_dir: Path,
    *,
    dry_run: bool = False,
    auto_modify: bool = True,
    home: Path | None = None,
    path_env: str | None = None,
) -> PathCheckResult:
    """Ensure `bin_dir` is in PATH; idempotently patch shell rc files when needed."""
    resolved = bin_dir.expanduser()
    if is_in_path(resolved, path_env=path_env):
        return PathCheckResult(
            bin_dir=str(resolved),
            already_in_path=True,
            modified_files=[],
            instructions=[],
        )

    shell_name, rc_files = detect_shell_rc_files(home=home)
    instructions: list[str] = []
    modified: list[str] = []

    if not auto_modify:
        instructions.append(
            f'Add "{resolved}" to your PATH (e.g. export PATH="{resolved}:$PATH" in {rc_files[0]}).'
        )
        return PathCheckResult(
            bin_dir=str(resolved),
            already_in_path=False,
            modified_files=[],
            instructions=instructions,
        )

    for rc in rc_files:
        rc_shell = "fish" if rc.name == "config.fish" else "posix"
        if rc.name == "config.fish" and shell_name != "fish":
            continue
        existing = rc.read_text(encoding="utf-8") if rc.exists() else ""
        if str(resolved) in existing and MARKER_START in existing:
            instructions.append(
                f"{resolved} is already configured in {rc}; restart your shell or run `source {rc}`."
            )
            continue
        block = _build_block(resolved, "fish" if rc_shell == "fish" else shell_name)
        if dry_run:
            instructions.append(f"[dry-run] Would add {resolved} to PATH in {rc}.")
            continue
        try:
            rc.parent.mkdir(parents=True, exist_ok=True)
            if rc.exists():
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup = rc.with_name(f"{rc.name}.orbo-bak-{stamp}")
                shutil.copy2(rc, backup)
            sep = "" if (not existing or existing.endswith("\n")) else "\n"
            rc.write_text(f"{existing}{sep}\n{block}", encoding="utf-8")
            modified.append(str(rc))
        except OSError as exc:
            instructions.append(
                f'Could not update {rc} ({exc.strerror or exc}). '
                f'Add manually: export PATH="{resolved}:$PATH"'
            )

    if modified:
        primary = modified[0]
        instructions.append(
            f"Added {resolved} to PATH in {', '.join(modified)}. "
            f"Open a new terminal or run `source {primary}` to apply now."
        )
    elif not instructions:
        instructions.append(f'Export PATH="{resolved}:$PATH" in your shell profile.')

    return PathCheckResult(
        bin_dir=str(resolved),
        already_in_path=False,
        modified_files=modified,
        instructions=instructions,
    )
