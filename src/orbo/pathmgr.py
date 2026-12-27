"""PATH inspection, shell-hook detection, and idempotent shell profile configuration."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from .config import AppPaths, Config

MARKER_START = "# >>> orbo PATH >>>"
MARKER_END = "# <<< orbo PATH <<<"

# Tracks directories added only to the current process's os.environ["PATH"] during
# this invocation so later steps still check persistent shell rc files accurately.
_SESSION_ADDED_PATHS: set[str] = set()

_SYSTEM_DEFAULT_PATH_DIRS = frozenset({"/bin", "/usr/bin", "/sbin", "/usr/sbin", "/usr/local/bin", "/usr/local/sbin"})
_UNSAFE_SHELL_CHARS = ("\n", "\r", "\x00", '"', "`", "$", "\\")

_EXPORT_PATH_RE = re.compile(
    r"""(?:export\s+PATH=|fish_add_path\s+|set\s+-gx\s+PATH\s+)(?P<val>[^\n;#]+)""",
    re.IGNORECASE,
)


@dataclass(slots=True)
class PathCheckResult:
    bin_dir: str
    already_in_path: bool
    modified_files: list[str]
    instructions: list[str]
    configured_entries: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ShellHook:
    """An idempotent shell initialization snippet (e.g., Homebrew shellenv or Nix profile)."""

    name: str
    posix_snippet: str
    fish_snippet: str
    detect_markers: tuple[str, ...]
    expected_bin_dirs: tuple[Path, ...] = ()


def _is_safe_path_for_rc(path_str: str) -> bool:
    return bool(path_str) and not any(ch in path_str for ch in _UNSAFE_SHELL_CHARS)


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


def _is_in_persistent_path(bin_dir: Path, path_env: str | None = None) -> bool:
    """Return True if `bin_dir` was already on PATH before this orbo session."""
    if path_env is not None:
        return is_in_path(bin_dir, path_env=path_env)
    resolved = str(bin_dir.expanduser().resolve())
    if resolved in _SESSION_ADDED_PATHS:
        return False
    return is_in_path(bin_dir)


def prepend_process_path(bin_dir: Path) -> None:
    """Prepend `bin_dir` to this process's PATH so follow-up steps find newly installed tools."""
    resolved_path = bin_dir.expanduser()
    if is_in_path(resolved_path):
        return
    cur = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{resolved_path}{os.pathsep}{cur}" if cur else str(resolved_path)
    _SESSION_ADDED_PATHS.add(str(resolved_path.resolve()))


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


def _path_snippet(bin_dir: Path, shell_kind: str) -> str:
    path_str = str(bin_dir)
    if shell_kind == "fish":
        return (
            f'if not contains "{path_str}" $PATH\n'
            f'    set -gx PATH "{path_str}" $PATH\n'
            f"end"
        )
    return (
        f'case ":$PATH:" in\n'
        f'  *:"{path_str}":*) ;;\n'
        f'  *) export PATH="{path_str}:$PATH" ;;\n'
        f"esac"
    )


def _build_block(bin_dir: Path, shell_name: str) -> str:
    shell_kind = "fish" if shell_name == "fish" else "posix"
    return f"{MARKER_START}\n{_path_snippet(bin_dir, shell_kind)}\n{MARKER_END}\n"


def _candidate_path_tokens(target_dir: Path, home_dir: Path) -> list[str]:
    expanded = target_dir.expanduser()
    tokens: list[str] = [str(expanded)]
    try:
        resolved = str(expanded.resolve())
        if resolved not in tokens:
            tokens.append(resolved)
    except OSError:
        pass
    try:
        rel = expanded.resolve().relative_to(home_dir.expanduser().resolve())
        rel_str = rel.as_posix()
        for prefix in ("$HOME", "${HOME}", "~"):
            tok = f"{prefix}/{rel_str}" if rel_str != "." else prefix
            if tok not in tokens:
                tokens.append(tok)
    except (OSError, ValueError):
        pass
    return tokens


def _token_present_bounded(line: str, token: str) -> bool:
    idx = line.find(token)
    while idx != -1:
        end = idx + len(token)
        if end == len(line) or line[end] in ('"', "'", ":", " ", "\t", ")", "}", ";", "/"):
            # Guard against `/foo/bar` matching `/foo/bar/baz` unless trailing `/` is end of path
            if end < len(line) and line[end] == "/":
                nxt = end + 1
                if nxt < len(line) and line[nxt] not in ('"', "'", ":", " ", "\t", ")", "}", ";"):
                    idx = line.find(token, idx + 1)
                    continue
            return True
        idx = line.find(token, idx + 1)
    return False


def _rc_already_configures_path(content: str, target_dir: Path, home_dir: Path) -> bool:
    """Return True if an rc file already adds `target_dir` to PATH (by orbo or the installer itself)."""
    if not content:
        return False
    tokens = _candidate_path_tokens(target_dir, home_dir)
    posix_path = target_dir.expanduser().as_posix()
    special_hooks: list[str] = []
    if posix_path.endswith("/.cargo/bin"):
        special_hooks.append(".cargo/env")
    if posix_path.endswith("/linuxbrew/bin") or posix_path.endswith("/.linuxbrew/bin"):
        special_hooks.append("brew shellenv")
    if posix_path.endswith("/.nix-profile/bin") or posix_path.endswith("/nix/var/nix/profiles/default/bin"):
        special_hooks.extend(["nix-daemon.sh", "nix.sh", "nix-daemon.fish", "nix.fish"])

    in_orbo_block = False
    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if stripped == MARKER_START:
            in_orbo_block = True
            continue
        if stripped == MARKER_END:
            in_orbo_block = False
            continue
        if not stripped or stripped.startswith("#"):
            continue
        for hook_tok in special_hooks:
            if hook_tok in stripped:
                return True
        line_is_path_related = in_orbo_block or any(
            kw in stripped for kw in ("PATH", "fish_add_path", "path=")
        )
        if not line_is_path_related:
            continue
        for tok in tokens:
            if _token_present_bounded(stripped, tok):
                return True
    return False


def _rc_already_configures_hook(content: str, hook: ShellHook) -> bool:
    """Return True if an rc file already contains this shell initialization hook."""
    if not content:
        return False
    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for marker in hook.detect_markers:
            if marker and marker in stripped:
                return True
    return False


def _upsert_into_managed_block(existing: str, snippets: Sequence[str]) -> str:
    """Insert one or more shell snippets into the single `# >>> orbo PATH >>>` block."""
    body = "\n".join(s.rstrip("\n") for s in snippets if s.strip())
    if not body:
        return existing
    if MARKER_START in existing and MARKER_END in existing:
        end_idx = existing.index(MARKER_END)
        before = existing[:end_idx]
        after = existing[end_idx:]
        sep = "" if (not before or before.endswith("\n")) else "\n"
        return f"{before}{sep}{body}\n{after}"
    sep = "" if (not existing or existing.endswith("\n")) else "\n"
    return f"{existing}{sep}\n{MARKER_START}\n{body}\n{MARKER_END}\n"


def _write_rc_with_backup(rc: Path, new_content: str, backed_up: set[Path] | None = None) -> None:
    rc.parent.mkdir(parents=True, exist_ok=True)
    if rc.exists() and (backed_up is None or rc not in backed_up):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = rc.with_name(f"{rc.name}.orbo-bak-{stamp}")
        shutil.copy2(rc, backup)
        if backed_up is not None:
            backed_up.add(rc)
    rc.write_text(new_content, encoding="utf-8")


def ensure_path_entries(
    dirs: Sequence[Path] = (),
    *,
    hooks: Sequence[ShellHook] = (),
    dry_run: bool = False,
    auto_modify: bool = True,
    home: Path | None = None,
    path_env: str | None = None,
    update_process_env: bool = True,
) -> PathCheckResult:
    """Ensure all given PATH directories and shell hooks are configured in shell rc files.

    Skips anything already present on the user's persistent PATH or already configured
    in the target shell rc file (whether by `orbo` or by an installer itself).
    """
    home_dir = (home or Path.home()).expanduser()
    shell_name, rc_files = detect_shell_rc_files(home=home_dir)

    # Deduplicate requested directories while preserving order
    unique_dirs: list[Path] = []
    seen_dirs: set[str] = set()
    for raw_dir in dirs:
        expanded = raw_dir.expanduser()
        if not _is_safe_path_for_rc(str(expanded)):
            continue
        key = str(expanded.resolve())
        if key not in seen_dirs:
            seen_dirs.add(key)
            unique_dirs.append(expanded)

    unique_hooks: list[ShellHook] = []
    seen_hooks: set[str] = set()
    for hk in hooks:
        if hk.name not in seen_hooks:
            seen_hooks.add(hk.name)
            unique_hooks.append(hk)

    pending_dirs = [d for d in unique_dirs if not _is_in_persistent_path(d, path_env=path_env)]
    pending_hooks = [
        hk
        for hk in unique_hooks
        if not (hk.expected_bin_dirs and all(_is_in_persistent_path(d, path_env=path_env) for d in hk.expected_bin_dirs))
    ]

    primary_label = str(unique_dirs[0]) if unique_dirs else (unique_hooks[0].name if unique_hooks else "")
    if not pending_dirs and not pending_hooks:
        return PathCheckResult(
            bin_dir=primary_label,
            already_in_path=True,
            modified_files=[],
            instructions=[],
            configured_entries=[],
        )

    instructions: list[str] = []
    modified: list[str] = []
    configured_entries: list[str] = []

    if not auto_modify:
        primary_rc = rc_files[0]
        for d in pending_dirs:
            instructions.append(
                f'Add "{d}" to your PATH (e.g. export PATH="{d}:$PATH" in {primary_rc}).'
            )
        for hk in pending_hooks:
            snippet = hk.fish_snippet if shell_name == "fish" else hk.posix_snippet
            one_line = " ".join(ln.strip() for ln in snippet.splitlines())
            instructions.append(f"Configure {hk.name} in {primary_rc}: {one_line}")
        return PathCheckResult(
            bin_dir=primary_label,
            already_in_path=False,
            modified_files=[],
            instructions=instructions,
            configured_entries=[],
        )

    backed_up: set[Path] = set()
    already_configured_notes: list[str] = []

    for rc in rc_files:
        rc_shell = "fish" if rc.name == "config.fish" else "posix"
        if rc.name == "config.fish" and shell_name != "fish":
            continue
        existing = rc.read_text(encoding="utf-8") if rc.exists() else ""
        snippets_to_add: list[str] = []
        rc_labels: list[str] = []

        for d in pending_dirs:
            if _rc_already_configures_path(existing, d, home_dir):
                already_configured_notes.append(
                    f"{d} is already configured in {rc}; restart your shell or run `source {rc}`."
                )
                continue
            snippets_to_add.append(_path_snippet(d, rc_shell))
            rc_labels.append(str(d))

        for hk in pending_hooks:
            if _rc_already_configures_hook(existing, hk):
                already_configured_notes.append(
                    f"{hk.name} shell init is already configured in {rc}; restart your shell or run `source {rc}`."
                )
                continue
            snippets_to_add.append(hk.fish_snippet if rc_shell == "fish" else hk.posix_snippet)
            rc_labels.append(f"{hk.name} shell init")

        if not snippets_to_add:
            continue

        if dry_run:
            joined = ", ".join(rc_labels)
            instructions.append(f"[dry-run] Would add {joined} to {rc}.")
            for lbl in rc_labels:
                if lbl not in configured_entries:
                    configured_entries.append(lbl)
            continue

        updated = _upsert_into_managed_block(existing, snippets_to_add)
        try:
            _write_rc_with_backup(rc, updated, backed_up=backed_up)
            modified.append(str(rc))
            for lbl in rc_labels:
                if lbl not in configured_entries:
                    configured_entries.append(lbl)
        except OSError as exc:
            instructions.append(
                f"Could not update {rc} ({exc.strerror or exc}). "
                f"Add manually: {', '.join(rc_labels)}"
            )

    if not dry_run and update_process_env and path_env is None:
        for d in pending_dirs:
            prepend_process_path(d)
        for hk in pending_hooks:
            for d in hk.expected_bin_dirs:
                if d.is_dir():
                    prepend_process_path(d)

    if modified:
        primary = modified[0]
        added_desc = ", ".join(configured_entries) or primary_label
        instructions.append(
            f"Added {added_desc} to PATH/shell config in {', '.join(modified)}. "
            f"Open a new terminal or run `source {primary}` to apply now."
        )
    elif already_configured_notes:
        # Preserve unique notes in order
        for note in dict.fromkeys(already_configured_notes):
            instructions.append(note)
    elif not instructions and pending_dirs:
        instructions.append(f'Export PATH="{pending_dirs[0]}:$PATH" in your shell profile.')

    return PathCheckResult(
        bin_dir=primary_label,
        already_in_path=False,
        modified_files=modified,
        instructions=instructions,
        configured_entries=configured_entries,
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
    return ensure_path_entries(
        [bin_dir],
        dry_run=dry_run,
        auto_modify=auto_modify,
        home=home,
        path_env=path_env,
        update_process_env=(path_env is None),
    )


# --- Manager-specific shell & PATH discovery ---


def _build_brew_hook(brew_bin: Path) -> ShellHook | None:
    brew_str = str(brew_bin)
    if not _is_safe_path_for_rc(brew_str):
        return None
    return ShellHook(
        name="brew",
        posix_snippet=f'if [ -x "{brew_str}" ]; then\n  eval "$({brew_str} shellenv)"\nfi',
        fish_snippet=f'if test -x "{brew_str}"\n    eval ({brew_str} shellenv)\nend',
        detect_markers=("brew shellenv", str(brew_bin.parent)),
        expected_bin_dirs=(brew_bin.parent,),
    )


def _build_nix_hook(profile_sh: Path, profile_fish: Path | None, bin_dir: Path) -> ShellHook | None:
    sh_str = str(profile_sh)
    bin_str = str(bin_dir)
    if not (_is_safe_path_for_rc(sh_str) and _is_safe_path_for_rc(bin_str)):
        return None
    if profile_fish is not None:
        fish_str = str(profile_fish)
        if not _is_safe_path_for_rc(fish_str):
            return None
        fish_snippet = (
            f'if test -e "{fish_str}"\n'
            f'    source "{fish_str}"\n'
            f'else if test -d "{bin_str}"; and not contains "{bin_str}" $PATH\n'
            f'    set -gx PATH "{bin_str}" $PATH\n'
            f"end"
        )
    else:
        fish_snippet = (
            f'if test -d "{bin_str}"; and not contains "{bin_str}" $PATH\n'
            f'    set -gx PATH "{bin_str}" $PATH\n'
            f"end"
        )
    return ShellHook(
        name="nix",
        posix_snippet=f'if [ -e "{sh_str}" ]; then\n  . "{sh_str}"\nfi',
        fish_snippet=fish_snippet,
        detect_markers=("nix-daemon.sh", "nix.sh", "nix-daemon.fish", "nix.fish", bin_str),
        expected_bin_dirs=(bin_dir,),
    )


def shell_env_for_manager(
    manager: str,
    paths: AppPaths,
    config: Config,
    *,
    home: Path | None = None,
) -> tuple[list[Path], list[ShellHook]]:
    """Return `(path_dirs, shell_hooks)` required so `manager` and apps it installs are runnable."""
    home_dir = (home or Path.home()).expanduser()
    mgr = manager.strip().lower().replace("-", "_")
    dirs: list[Path] = []
    hooks: list[ShellHook] = []

    if mgr in {"orbo", "appimage", "binary", "archive", "rpm", "wheel", "pyz", "kubernetes"}:
        dirs.append(paths.bin_dir)
    elif mgr == "uv":
        dirs.append(paths.bin_dir)
        uv_tool_bin = os.environ.get("UV_TOOL_BIN_DIR") or os.environ.get("XDG_BIN_HOME")
        dirs.append(Path(uv_tool_bin).expanduser() if uv_tool_bin else (home_dir / ".local" / "bin"))
    elif mgr == "pipx":
        dirs.append(paths.bin_dir)
        pipx_bin = os.environ.get("PIPX_BIN_DIR")
        dirs.append(Path(pipx_bin).expanduser() if pipx_bin else (home_dir / ".local" / "bin"))
    elif mgr in {"npm", "node_pkg"}:
        prefix = Path(config.npm_prefix).expanduser() if config.npm_prefix else paths.bin_dir.parent
        dirs.append(prefix / "bin")
    elif mgr == "cargo":
        cargo_home = Path(os.environ.get("CARGO_HOME") or (home_dir / ".cargo")).expanduser()
        dirs.append(cargo_home / "bin")
    elif mgr == "pixi":
        dirs.append(paths.bin_dir)
        pixi_home = Path(os.environ.get("PIXI_HOME") or (home_dir / ".pixi")).expanduser()
        dirs.append(pixi_home / "bin")
    elif mgr == "flatpak":
        if config.prefer_user_scope:
            dirs.append(home_dir / ".local" / "share" / "flatpak" / "exports" / "bin")
        else:
            dirs.append(Path("/var/lib/flatpak/exports/bin"))
    elif mgr == "snap":
        dirs.append(Path("/snap/bin"))
    elif mgr == "brew":
        brew_candidates = [
            Path(p) for p in [shutil.which("brew")] if p
        ] + [
            Path("/home/linuxbrew/.linuxbrew/bin/brew"),
            home_dir / ".linuxbrew" / "bin" / "brew",
        ]
        chosen = next((p for p in brew_candidates if p.is_file()), Path("/home/linuxbrew/.linuxbrew/bin/brew"))
        brew_hk = _build_brew_hook(chosen)
        if brew_hk is not None:
            hooks.append(brew_hk)
    elif mgr == "nix":
        daemon_sh = Path("/nix/var/nix/profiles/default/etc/profile.d/nix-daemon.sh")
        daemon_fish = Path("/nix/var/nix/profiles/default/etc/profile.d/nix-daemon.fish")
        user_sh = home_dir / ".nix-profile" / "etc" / "profile.d" / "nix.sh"
        user_fish = home_dir / ".nix-profile" / "etc" / "profile.d" / "nix.fish"
        if daemon_sh.is_file():
            nix_hk = _build_nix_hook(daemon_sh, daemon_fish if daemon_fish.is_file() else None, Path("/nix/var/nix/profiles/default/bin"))
            if nix_hk is not None:
                hooks.append(nix_hk)
            dirs.append(home_dir / ".nix-profile" / "bin")
        elif user_sh.is_file():
            nix_hk = _build_nix_hook(user_sh, user_fish if user_fish.is_file() else None, home_dir / ".nix-profile" / "bin")
            if nix_hk is not None:
                hooks.append(nix_hk)
        else:
            dirs.append(home_dir / ".nix-profile" / "bin")
    return dirs, hooks


def ensure_manager_shell_env(
    manager: str,
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool = False,
    auto_modify: bool | None = None,
    home: Path | None = None,
    path_env: str | None = None,
) -> PathCheckResult:
    """Ensure `manager` and the executables it installs are configured in PATH / shell rc."""
    dirs, hooks = shell_env_for_manager(manager, paths, config, home=home)
    if not dirs and not hooks:
        return PathCheckResult(bin_dir="", already_in_path=True, modified_files=[], instructions=[])
    effective_auto = config.auto_add_path if auto_modify is None else auto_modify
    return ensure_path_entries(
        dirs,
        hooks=hooks,
        dry_run=dry_run,
        auto_modify=effective_auto,
        home=home,
        path_env=path_env,
        update_process_env=(path_env is None),
    )


# --- Post-install discovery for shell scripts & .deb / apt packages ---


def _candidate_script_bin_dirs(paths: AppPaths, home_dir: Path) -> list[Path]:
    raw = [
        paths.bin_dir,
        home_dir / ".local" / "bin",
        home_dir / "bin",
        Path(os.environ.get("CARGO_HOME") or (home_dir / ".cargo")).expanduser() / "bin",
        Path(os.environ.get("PIXI_HOME") or (home_dir / ".pixi")).expanduser() / "bin",
        home_dir / ".bun" / "bin",
        home_dir / ".deno" / "bin",
        home_dir / "go" / "bin",
        home_dir / ".go" / "bin",
        home_dir / ".local" / "share" / "mise" / "shims",
        home_dir / ".asdf" / "shims",
        home_dir / ".nix-profile" / "bin",
        Path("/home/linuxbrew/.linuxbrew/bin"),
        home_dir / ".linuxbrew" / "bin",
    ]
    out: list[Path] = []
    seen: set[str] = set()
    for p in raw:
        key = str(p.expanduser())
        if key not in seen:
            seen.add(key)
            out.append(p.expanduser())
    return out


def _dir_executables(directory: Path) -> set[str]:
    if not directory.is_dir():
        return set()
    found: set[str] = set()
    try:
        for entry in directory.iterdir():
            try:
                if (entry.is_file() or entry.is_symlink()) and os.access(entry, os.X_OK):
                    found.add(entry.name)
            except OSError:
                continue
    except OSError:
        return set()
    return found


def snapshot_script_bin_dirs(paths: AppPaths, *, home: Path | None = None) -> dict[Path, set[str]]:
    """Snapshot executable filenames across common user bin directories before running a script."""
    home_dir = (home or Path.home()).expanduser()
    return {d: _dir_executables(d) for d in _candidate_script_bin_dirs(paths, home_dir)}


def _extract_path_dirs_from_output(output_text: str, home_dir: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    for match in _EXPORT_PATH_RE.finditer(output_text):
        raw_val = match.group("val").strip().strip("\"'")
        # Split colon-separated or space-separated entries (fish_add_path / set -gx PATH)
        pieces = re.split(r"[:\s]+", raw_val)
        for piece in pieces:
            tok = piece.strip().strip("\"'")
            if not tok or tok in {"$PATH", "${PATH}", "PATH"} or tok.startswith("-"):
                continue
            tok = tok.replace("$HOME", str(home_dir)).replace("${HOME}", str(home_dir))
            if tok == "~":
                tok = str(home_dir)
            elif tok.startswith("~/"):
                tok = str(home_dir / tok[2:])
            if not _is_safe_path_for_rc(tok):
                continue
            cand = Path(tok)
            if not cand.is_absolute():
                continue
            norm = str(cand)
            if norm in _SYSTEM_DEFAULT_PATH_DIRS or norm in seen:
                continue
            if cand.is_dir() and _dir_executables(cand):
                seen.add(norm)
                found.append(cand)
    return found


def detect_new_script_shell_env(
    before: dict[Path, set[str]],
    paths: AppPaths,
    *,
    stdout: str = "",
    stderr: str = "",
    home: Path | None = None,
) -> tuple[list[Path], list[ShellHook]]:
    """Identify newly populated bin directories or shell hooks left unconfigured by a shell installer."""
    home_dir = (home or Path.home()).expanduser()
    new_dirs: list[Path] = []
    new_hooks: list[ShellHook] = []
    seen: set[str] = set()

    for directory, prev_bins in before.items():
        cur_bins = _dir_executables(directory)
        if not (cur_bins - prev_bins):
            continue
        if directory.as_posix().endswith(("linuxbrew/bin", ".linuxbrew/bin")) and (directory / "brew").is_file():
            brew_hk = _build_brew_hook(directory / "brew")
            if brew_hk is not None:
                new_hooks.append(brew_hk)
            continue
        key = str(directory.resolve())
        if key not in seen and key not in _SYSTEM_DEFAULT_PATH_DIRS:
            seen.add(key)
            new_dirs.append(directory)

    for hinted in _extract_path_dirs_from_output(f"{stdout}\n{stderr}", home_dir):
        key = str(hinted.resolve())
        if key not in seen:
            seen.add(key)
            new_dirs.append(hinted)

    return new_dirs, new_hooks


def detect_deb_extra_bin_dirs(package_name: str, *, path_env: str | None = None) -> list[Path]:
    """Return non-PATH bin directories for a dpkg package only if it installs no binary on PATH."""
    dpkg = shutil.which("dpkg")
    if not dpkg or not package_name:
        return []
    try:
        proc = subprocess.run(
            [dpkg, "-L", "--", package_name],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []

    candidate_dirs: list[Path] = []
    seen: set[str] = set()
    has_on_path_bin = False

    for line in proc.stdout.splitlines():
        raw = line.strip()
        if not raw or not raw.startswith("/"):
            continue
        p = Path(raw)
        try:
            st = p.stat()
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode) or not (st.st_mode & 0o111):
            continue
        parent = p.parent
        parent_str = str(parent)
        if is_in_path(parent, path_env=path_env) or parent_str in _SYSTEM_DEFAULT_PATH_DIRS:
            has_on_path_bin = True
            continue
        if parent.name in {"bin", "sbin", "games"} or parent_str.startswith("/opt/"):
            if parent.name in {"bin", "games"} and parent_str not in seen:
                seen.add(parent_str)
                candidate_dirs.append(parent)

    return [] if has_on_path_bin else candidate_dirs
