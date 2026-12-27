"""Shared runtime helpers for split CLI command modules."""

from __future__ import annotations

from typing import Any

from ..config import AppPaths, Config, get_paths, load_config
from ..hooks import run_custom_hooks_for_event
from ..output import format_custom_hook_results, print_json, red, yellow
from ..progress import clear_active_inline
from ..registry import Registry
from ..tui import is_interactive, prompt_confirm_choice


def load_runtime(
    *,
    bin_dir_override: str | None = None,
    apps_dir_override: str | None = None,
) -> tuple[AppPaths, Config, Registry]:
    """Load config, resolve XDG/override paths, ensure directories, and open Registry."""
    base_paths = get_paths()
    config = load_config(base_paths)
    paths = get_paths(
        bin_dir_override=bin_dir_override or config.bin_dir,
        apps_dir_override=apps_dir_override or config.apps_dir,
    )
    paths.ensure_dirs()
    registry = Registry(paths.db_file)
    return paths, config, registry


def dispatch_custom_hooks(
    event: str,
    context: dict[str, Any],
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool,
    offline: bool,
    assume_yes: bool,
    json_mode: bool,
    suppress_output: bool = False,
) -> tuple[bool, list[Any]]:
    """Run enabled custom hooks for `event` and enforce warn/confirm/block policies."""
    results = run_custom_hooks_for_event(
        event,
        context,
        paths,
        config,
        dry_run=dry_run,
        offline=offline,
    )
    if not results:
        return True, []

    if not json_mode and not suppress_output:
        clear_active_inline()
        print(format_custom_hook_results(results))

    if dry_run or not event.startswith("pre_"):
        return True, results

    for res in results:
        if res.status == "block":
            if not suppress_output:
                if json_mode:
                    print_json({
                        "ok": False,
                        "blocked_by_custom_hook": res.hook_id,
                        "custom_hooks": [r.to_dict() for r in results],
                        "reason": res.message,
                        "suggestion": f"Review custom hook '{res.hook_id}' (`orbo hooks`), or pass `--no-hooks` to skip hooks for this run.",
                    })
                else:
                    print(f"{red('[BLOCKED]')} Custom hook '{res.hook_id}' blocked '{event}': {res.message}")
                    print("  Suggestion: Inspect or disable the hook via `orbo hooks`, or pass `--no-hooks`.")
            return False, results

        if res.status == "confirm":
            if is_interactive() and not json_mode and not suppress_output:
                ok = prompt_confirm_choice(
                    f"Custom hook '{res.hook_id}' requests confirmation before proceeding. Continue?",
                    default=False,
                    details=res.message,
                )
                if not ok:
                    print("Cancelled.")
                    return False, results
            elif not assume_yes:
                if not suppress_output:
                    if json_mode:
                        print_json({
                            "ok": False,
                            "needs_confirmation": True,
                            "blocked_by_custom_hook": res.hook_id,
                            "custom_hooks": [r.to_dict() for r in results],
                            "reason": res.message,
                            "suggestion": "Re-run with `--yes` / `--no-prompt` or `--no-hooks`.",
                        })
                    else:
                        print(f"{yellow('[CONFIRM]')} Custom hook '{res.hook_id}' requires confirmation: {res.message}")
                        print("  Suggestion: Re-run interactively, or pass `--yes` / `--no-hooks`.")
                return False, results

    return True, results
