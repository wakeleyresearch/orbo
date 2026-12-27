"""System, inspection, recovery, bundle, and completion CLI handlers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

from .. import __version__
from ..ai import auth_status_summary, debug_with_gemini
from ..backups import list_backups, restore_backup
from ..bundle import export_bundle, import_bundle, load_bundle
from ..completions import generate_completions, install_completions
from ..config import AppPaths, Config, HOOK_SPECS
from ..hooks import apply_repair_actions, diagnose_local_repairs
from ..installers import remove_tracked_install
from ..interactive import pick_installs, pick_repairs, run_interactive_debug_menu
from ..managers import list_managers
from ..output import (
    bold,
    format_backups,
    format_bundle_import_result,
    format_debug_result,
    format_history,
    format_install_result,
    format_repair_outcomes,
    format_retained_logs,
    green,
    print_json,
    prompt_confirm,
    red,
    yellow,
)
from ..pathmgr import ensure_path_entries, is_in_path, shell_env_for_manager
from ..progress import (
    InstallSession,
    clear_retained_logs,
    latest_debug_log_path,
    list_retained_logs,
    read_log_tail,
)
from ..security import SecurityError
from ..tui import SelectOption, is_interactive, prompt_confirm_choice, select_one
from ..updater import resolve_update_target
from . import load_runtime


def collect_enabled_shell_env(paths: AppPaths, config: Config) -> tuple[list[Path], list]:
    all_dirs: list[Path] = [paths.bin_dir]
    all_hooks = []
    for st in list_managers(config, probe_versions=False, paths=paths):
        if not st.enabled:
            continue
        m_dirs, m_hooks = shell_env_for_manager(st.name, paths, config)
        all_dirs.extend(m_dirs)
        all_hooks.extend(m_hooks)
    return all_dirs, all_hooks


def cmd_info(args: argparse.Namespace) -> int:
    _paths, _config, registry = load_runtime()
    query = " ".join(args.query).strip() if args.query else ""
    if not query or args.select:
        if args.json or not is_interactive():
            print(f"{red('[FAILED]')} Specify an installation name/ID (or run interactively in a terminal).")
            print("  Suggestion: Run `orbo list` to see tracked installations.")
            return 1
        all_records = registry.list_installs()
        if not all_records:
            print("No installations tracked yet.")
            return 0
        picked = pick_installs(all_records, title="Select an installation to inspect", multi=False)
        if not picked:
            print("Cancelled.")
            return 0
        rec = picked[0]
    else:
        res = resolve_update_target(registry, query)
        if res.error:
            if res.ambiguous and is_interactive() and not args.json:
                picked = pick_installs(
                    [r for _, r, _ in res.ambiguous],
                    title=f"Multiple matches for '{query}' — select one to inspect",
                    multi=False,
                )
                if not picked:
                    print("Cancelled.")
                    return 0
                rec = picked[0]
            else:
                print(f"{red('[FAILED]')} {res.error}")
                if res.suggestion:
                    print(f"  Suggestion: {res.suggestion}")
                return 1
        else:
            rec = res.selected[0]
    hist = registry.get_history(rec.id)
    if args.json:
        print_json({"installation": rec.to_dict(), "history": hist})
    else:
        print(bold(f"{rec.name} (id={rec.id})"))
        print(f"  Version:      {rec.version or '-'}")
        print(f"  Manager:      {rec.manager} ({rec.install_kind})")
        print(f"  Source:       {rec.source}")
        print(f"  Source URL:   {rec.source_url or '-'}")
        print(f"  Install path: {rec.install_path or '-'}")
        print(f"  Binaries:     {', '.join(rec.bin_paths) or '-'}")
        print(f"  SHA-256:      {rec.source_sha256 or '-'}")
        print(f"  Installed:    {rec.installed_at}")
        print(f"  Updated:      {rec.updated_at}")
        print(f"  Last verify:  {rec.last_verify_status or 'unverified'} ({rec.last_verified_at or '-'})")
        print(f"  Tracked files:{len(rec.files)}")
    return 0


def cmd_remove(args: argparse.Namespace) -> int:
    _paths, _config, registry = load_runtime()
    query = " ".join(args.query).strip() if args.query else ""
    targets = []
    if not query or args.select:
        if args.json or not is_interactive():
            print(f"{red('[FAILED]')} Specify an installation name/ID (or run interactively in a terminal).")
            print("  Suggestion: Run `orbo list` to see tracked installations.")
            return 1
        all_records = registry.list_installs()
        if not all_records:
            print("No installations tracked yet.")
            return 0
        targets = pick_installs(all_records, title="Select installation(s) to remove", multi=True)
        if not targets:
            print("Cancelled.")
            return 0
    else:
        res = resolve_update_target(registry, query)
        if res.error:
            if res.ambiguous and is_interactive() and not args.json:
                targets = pick_installs(
                    [r for _, r, _ in res.ambiguous],
                    title=f"Multiple matches for '{query}' — select installation(s) to remove",
                    multi=True,
                )
                if not targets:
                    print("Cancelled.")
                    return 0
            else:
                print(f"{red('[FAILED]')} {res.error}")
                if res.suggestion:
                    print(f"  Suggestion: {res.suggestion}")
                return 1
        else:
            targets = [res.selected[0]]

    if is_interactive() and not args.yes and not args.dry_run and not args.json:
        names = ", ".join(r.name for r in targets)
        if not prompt_confirm_choice(
            f"Uninstall and unregister {len(targets)} installation(s): {names}?",
            default=False,
        ):
            print("Cancelled.")
            return 0

    results = [
        remove_tracked_install(rec, registry, dry_run=args.dry_run, no_sudo=args.no_sudo)
        for rec in targets
    ]
    if args.json:
        print_json(results[0].to_dict() if len(results) == 1 else [r.to_dict() for r in results])
    else:
        for out in results:
            print(format_install_result(out))
    return 0 if all(r.ok for r in results) else 1


def cmd_path(args: argparse.Namespace) -> int:
    paths, config, _registry = load_runtime()
    all_dirs, all_hooks = collect_enabled_shell_env(paths, config)
    if args.ensure:
        res = ensure_path_entries(all_dirs, hooks=all_hooks, dry_run=args.dry_run, auto_modify=True)
        if res.already_in_path:
            print(f"{green('[OK]')} {paths.bin_dir} and all enabled installer paths are already on PATH.")
        else:
            for inst in res.instructions:
                print(inst)
        return 0
    present = is_in_path(paths.bin_dir)
    missing_extra = [
        str(d)
        for d in dict.fromkeys(all_dirs)
        if d != paths.bin_dir and not is_in_path(d)
    ]
    if present and not missing_extra:
        print(f"{green('[OK]')} {paths.bin_dir} and all enabled installer paths are on PATH.")
        return 0
    if present:
        print(f"{green('[OK]')} {paths.bin_dir} is on PATH.")
    else:
        print(f"{yellow('[WARN]')} {paths.bin_dir} is NOT on PATH. Run `orbo path --ensure` to add it.")
    if missing_extra:
        print(f"{yellow('[WARN]')} Enabled installer path(s) missing from PATH: {', '.join(missing_extra)}")
        print("  Suggestion: Run `orbo path --ensure` to add them to your shell config.")
    return 0 if present else 1


def cmd_doctor(args: argparse.Namespace) -> int:
    paths, config, registry = load_runtime()
    auth = auth_status_summary(paths, config)
    mgrs = list_managers(config, probe_versions=False)
    enabled_count = sum(1 for m in mgrs if m.enabled)
    on_path = is_in_path(paths.bin_dir)
    all_dirs, _all_hooks = collect_enabled_shell_env(paths, config)
    missing_mgr_paths = [
        str(d)
        for d in dict.fromkeys(all_dirs)
        if d != paths.bin_dir and not is_in_path(d)
    ]
    tracked_count = len(registry.list_installs())
    hooks_enabled = [k for k, _, _ in HOOK_SPECS if config.hook_enabled(k)]
    custom_hooks_enabled = [hk.id for hk in config.custom_hooks if hk.enabled]
    saved_logs = list_retained_logs(paths)
    local_repairs = diagnose_local_repairs(paths, config, registry)

    summary: dict[str, object] = {
        "version": __version__,
        "config_file": str(paths.config_file),
        "db_file": str(paths.db_file),
        "bin_dir": str(paths.bin_dir),
        "bin_dir_on_path": on_path,
        "missing_manager_paths": missing_mgr_paths,
        "apps_dir": str(paths.apps_dir),
        "prompt_on_tie": config.prompt_on_tie,
        "verify_before_update": config.verify_before_update,
        "auto_add_path": config.auto_add_path,
        "auto_update": config.auto_update,
        "retain_logs": config.retain_logs,
        "logs_dir": str(paths.logs_dir),
        "saved_logs_count": len(saved_logs),
        "hooks_enabled": hooks_enabled,
        "custom_hooks_enabled": custom_hooks_enabled,
        "hooks_model": config.hooks_model,
        "offer_containers": config.offer_containers,
        "preferred_container_runtime": config.preferred_container_runtime,
        "enabled_managers": [m.name for m in mgrs if m.enabled],
        "tracked_installs": tracked_count,
        "ai_auth": auth,
        "local_repairs": [r.to_dict() for r in local_repairs],
    }

    fix_requested = bool(getattr(args, "fix", False))
    repair_outcomes = []
    exit_code = 0

    if fix_requested:
        if not local_repairs:
            if args.json:
                summary["repairs"] = []
                print_json(summary)
            else:
                print(f"{green('[OK]')} No local repairable issues detected.")
            return 0
        if args.dry_run:
            repair_outcomes = apply_repair_actions(
                local_repairs, paths, config, registry, dry_run=True, no_sudo=args.no_sudo,
            )
        elif is_interactive() and not args.yes and not args.json:
            picked = pick_repairs(local_repairs, title="Apply local doctor repairs?")
            if picked:
                repair_outcomes = apply_repair_actions(
                    picked, paths, config, registry, dry_run=False, no_sudo=args.no_sudo,
                )
        elif args.yes:
            safe_repairs = [p for p in local_repairs if p.safe_auto]
            if safe_repairs:
                repair_outcomes = apply_repair_actions(
                    safe_repairs, paths, config, registry, dry_run=False, no_sudo=args.no_sudo,
                )
        else:
            if args.json:
                summary["ok"] = False
                summary["needs_confirmation"] = True
                summary["reason"] = "Confirmation required before applying local doctor repairs."
                summary["suggestion"] = "Re-run with `orbo doctor --fix --yes` or preview with `orbo doctor --fix --dry-run`."
                print_json(summary)
                return 1
            print(bold(f"Detected {len(local_repairs)} local repairable issue(s):"))
            for idx, rep in enumerate(local_repairs, start=1):
                print(f"  {idx}. {bold(rep.target)} [{rep.action}]: {rep.reason}")
            print(f"\n{yellow('[CONFIRM]')} Re-run with `orbo doctor --fix --yes` to apply safe repairs (or `--dry-run` to preview).")
            return 1

        summary["repairs"] = [r.to_dict() for r in repair_outcomes]
        if any(r.status == "failed" for r in repair_outcomes):
            exit_code = 1

    if args.json:
        print_json(summary)
        return exit_code

    print(bold(f"orbo {__version__} doctor:"))
    print(f"  Config:            {paths.config_file}")
    print(f"  Registry DB:       {paths.db_file} ({tracked_count} tracked)")
    print(f"  Bin dir:           {paths.bin_dir} ({green('on PATH') if on_path else yellow('NOT on PATH')})")
    if missing_mgr_paths:
        print(f"  Missing tool PATH: {yellow(', '.join(missing_mgr_paths))} (run `orbo path --ensure`)")
    print(f"  Apps dir:          {paths.apps_dir}")
    print(f"  Prompt on tie:     {'on' if config.prompt_on_tie else 'off'} (policy={config.on_tie})")
    print(f"  Verify pre-update: {'on' if config.verify_before_update else 'off'}")
    print(f"  Auto-add PATH:     {'on' if config.auto_add_path else 'off'}")
    print(f"  Auto-update:       {'on' if config.auto_update else 'off'}")
    print(f"  Retain logs:       {'on' if config.retain_logs else 'off'} ({len(saved_logs)} saved in {paths.logs_dir})")
    h_desc = f"{len(hooks_enabled)}/{len(HOOK_SPECS)} ({', '.join(hooks_enabled)})" if hooks_enabled else f"0/{len(HOOK_SPECS)} (off by default)"
    if config.custom_hooks:
        h_desc += f" + {len(custom_hooks_enabled)}/{len(config.custom_hooks)} custom"
    print(f"  Hooks:             {h_desc} | model={config.hooks_model}")
    cstate = f"on ({config.preferred_container_runtime})" if config.offer_containers else "off (opt-in)"
    print(f"  Containers:        {cstate}")
    print(f"  Enabled managers:  {enabled_count} ({', '.join(summary['enabled_managers'])})")
    ai_state = green(f"{auth['active_mode']} ({auth['active_source']})") if auth["configured"] else yellow("not configured")
    print(f"  AI (ask) auth:     {ai_state} | model={auth['default_model']}")
    if local_repairs and not fix_requested:
        print(f"  Local issues:      {yellow(f'{len(local_repairs)} repairable')} — run `orbo doctor --fix` (or `--fix --dry-run`)")
    if repair_outcomes:
        print()
        print(format_repair_outcomes(repair_outcomes))
    return exit_code


def cmd_debug(args: argparse.Namespace) -> int:
    paths, config, registry = load_runtime()

    if args.interactive:
        if not is_interactive():
            print(f"{red('[FAILED]')} Interactive debug menu requires a terminal.")
            print("  Suggestion: Run `orbo debug [problem]`, `orbo debug --list-logs`, or `orbo debug --show`.")
            return 1
        run_interactive_debug_menu(paths, config, registry=registry)
        return 0

    if args.clear_logs:
        removed = clear_retained_logs(paths)
        if args.json:
            print_json({"ok": True, "removed": removed})
        else:
            print(f"{green('[OK]')} Cleared {removed} saved log file(s).")
        return 0

    if args.list_logs:
        logs = list_retained_logs(paths)
        if args.json:
            print_json({"retain_logs": config.retain_logs, "logs_dir": str(paths.logs_dir), "logs": logs})
        else:
            print(format_retained_logs(logs, retain_enabled=config.retain_logs, logs_dir=str(paths.logs_dir)))
        return 0

    if args.show is not None:
        target_path: Path | None
        if args.show == "__latest__":
            target_path = latest_debug_log_path(paths, prefer_failure=False)
        else:
            cand = Path(args.show).expanduser()
            target_path = cand if cand.is_file() else (paths.logs_dir / args.show)
            if not target_path.is_file() and args.show == paths.last_failure_log.name:
                target_path = paths.last_failure_log
        if target_path is None or not target_path.is_file():
            if args.json:
                print_json({"ok": False, "reason": "No matching log file found."})
            else:
                print(f"{yellow('[WARN]')} No matching log file found. Enable full log retention with `orbo config set retain_logs on`.")
            return 1
        content = read_log_tail(target_path, max_chars=32000)
        if args.json:
            print_json({"ok": True, "log_path": str(target_path), "content": content})
        else:
            print(bold(f"--- {target_path} ---"))
            print(content)
        return 0

    problem = " ".join(args.problem).strip()
    log_path = Path(args.log).expanduser() if args.log else None
    result = debug_with_gemini(
        problem,
        paths,
        config,
        registry=registry,
        log_path=log_path,
        model_override=args.model,
    )
    if args.json:
        print_json(result.to_dict())
    else:
        print(format_debug_result(result))
    return 0 if result.ok else 1


def cmd_history(args: argparse.Namespace) -> int:
    _paths, _config, registry = load_runtime()
    query = " ".join(args.query).strip() if args.query else ""
    install_id: str | None = None
    target_label: str | None = None
    if query:
        res = resolve_update_target(registry, query)
        if res.error:
            if args.json:
                print_json({"ok": False, "reason": res.error, "suggestion": res.suggestion})
            else:
                print(f"{red('[FAILED]')} {res.error}")
                if res.suggestion:
                    print(f"  Suggestion: {res.suggestion}")
            return 1
        install_id = res.selected[0].id
        target_label = res.selected[0].name

    history = registry.get_all_history(install_id=install_id, limit=args.limit)
    if args.updates_only and not args.verifications_only:
        history["verifications"] = []
    elif args.verifications_only and not args.updates_only:
        history["updates"] = []

    if args.json:
        payload: dict[str, object] = {"ok": True, **history}
        if target_label:
            payload["target"] = target_label
            payload["install_id"] = install_id
        print_json(payload)
    else:
        print(format_history(history, target_label=target_label))
    return 0


def cmd_rollback(args: argparse.Namespace) -> int:
    paths, _config, registry = load_runtime()
    query = " ".join(args.query).strip() if args.query else ""

    if args.list:
        snaps = list_backups(paths, query=query or None, registry=registry)
        if args.json:
            print_json({"ok": True, "snapshots": [s.to_dict() for s in snaps]})
        else:
            print(format_backups(snaps))
        return 0

    all_snaps = list_backups(paths, query=query or None, registry=registry)
    if args.snapshot:
        snap_id = args.snapshot.strip()
        all_candidates = list_backups(paths, registry=registry)
        matched = [s for s in all_candidates if s.snapshot_id == snap_id or s.snapshot_id.endswith(snap_id)]
        if not matched:
            if args.json:
                print_json({"ok": False, "reason": f"Snapshot '{snap_id}' not found."})
            else:
                print(f"{red('[FAILED]')} Snapshot '{snap_id}' not found.")
                print("  Suggestion: Run `orbo rollback --list` to see available snapshots.")
            return 1
        chosen = matched[0]
    elif not all_snaps:
        # Helpful message when user asked to roll back a manager-backed package.
        if query:
            res = resolve_update_target(registry, query)
            if not res.error and res.selected:
                rec = res.selected[0]
                if rec.manager in {"apt", "flatpak", "snap", "uv", "pipx", "npm", "cargo", "brew", "pixi"}:
                    msg = f"'{rec.name}' is managed by {rec.manager}, which does not store orbo rollback snapshots."
                    sug = f"Downgrade via {rec.manager} directly (or reinstall a pinned version)."
                    if args.json:
                        print_json({"ok": False, "reason": msg, "suggestion": sug})
                    else:
                        print(f"{yellow('[WARN]')} {msg}")
                        print(f"  Suggestion: {sug}")
                    return 1
        msg = f"No rollback snapshots found{f' for {query!r}' if query else ''}."
        sug = "Snapshots are created automatically when local/managed installs (AppImage, binary, archive, pyz, wheel) are upgraded or overwritten."
        if args.json:
            print_json({"ok": False, "reason": msg, "suggestion": sug})
        else:
            print(f"{yellow('[WARN]')} {msg}")
            print(f"  Suggestion: {sug}")
        return 1
    elif (args.select or (not query and len(all_snaps) > 1)) and is_interactive() and not args.json:
        opts = [
            SelectOption(
                value=s,
                label=f"{s.name} v{s.version or '?'} ({s.snapshot_id})",
                description=f"{s.manager}/{s.install_kind} — {s.created_at}",
            )
            for s in all_snaps
        ]
        picked = select_one("Select a snapshot to roll back to:", opts, default_index=0)
        if picked is None:
            print("Cancelled.")
            return 0
        chosen = picked
    elif not query and not args.select and not args.yes and not args.dry_run:
        if args.json:
            print_json({
                "ok": False,
                "reason": "Specify a program name, --snapshot <id>, or --list.",
                "snapshots": [s.to_dict() for s in all_snaps],
            })
        else:
            print(format_backups(all_snaps))
            print(f"\n{yellow('[WARN]')} Specify a program name or `--snapshot <id>` to restore.")
        return 1
    else:
        chosen = all_snaps[0]

    if not args.dry_run and not args.yes:
        if is_interactive() and not args.json:
            ok = prompt_confirm_choice(
                f"Roll back '{chosen.name}' to version {chosen.version or '?'} ({chosen.snapshot_id})?",
                default=False,
            )
            if not ok:
                print("Cancelled.")
                return 0
        else:
            sug = f"Confirm with `orbo rollback {chosen.name} --snapshot {chosen.snapshot_id} --yes` (or `--dry-run`)."
            if args.json:
                print_json({
                    "ok": False,
                    "needs_confirmation": True,
                    "snapshot": chosen.to_dict(),
                    "reason": "Confirmation required before rolling back in non-interactive mode.",
                    "suggestion": sug,
                })
            else:
                print(f"{yellow('[CONFIRM]')} Refusing to roll back without confirmation in non-interactive mode.")
                print(f"  Suggestion: {sug}")
            return 1

    result = restore_backup(chosen, paths, registry, dry_run=args.dry_run)
    if args.json:
        payload = result.to_dict()
        payload["snapshot"] = chosen.to_dict()
        print_json(payload)
    else:
        print(format_install_result(result))
    return 0 if result.ok else 1


def cmd_export(args: argparse.Namespace) -> int:
    paths, config, registry = load_runtime()
    bundle = export_bundle(paths, config, registry, include_managers=not args.no_managers)
    out_raw = args.output or args.file
    if out_raw:
        out_path = Path(out_raw).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        if args.json:
            print_json({"ok": True, "path": str(out_path), "count": len(bundle["packages"])})
        else:
            print(f"{green('[OK]')} Exported {len(bundle['packages'])} tracked package(s) to {out_path}.")
        return 0
    print_json(bundle)
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    paths, config, registry = load_runtime()
    bundle_path = Path(args.file).expanduser()
    if not bundle_path.is_file():
        msg = f"Bundle file does not exist: {bundle_path}"
        if args.json:
            print_json({"ok": False, "reason": msg})
        else:
            print(f"{red('[FAILED]')} {msg}")
        return 1
    try:
        bundle, warnings = load_bundle(bundle_path, allow_http=args.allow_http)
    except (OSError, json.JSONDecodeError, ValueError, SecurityError) as exc:
        if args.json:
            print_json({"ok": False, "reason": str(exc)})
        else:
            print(f"{red('[FAILED]')} Could not load bundle: {exc}")
        return 1

    pkgs = bundle.get("packages") or []
    if not args.dry_run and not args.yes:
        if is_interactive() and not args.json:
            ok = prompt_confirm_choice(
                f"Import {len(pkgs)} package(s) from {bundle_path.name}?",
                default=False,
            )
            if not ok:
                print("Cancelled.")
                return 0
        else:
            sug = f"Preview with `orbo import {bundle_path} --dry-run` or confirm with `--yes`."
            if args.json:
                print_json({
                    "ok": False,
                    "needs_confirmation": True,
                    "total": len(pkgs),
                    "warnings": warnings,
                    "reason": "Confirmation required before importing a bundle in non-interactive mode.",
                    "suggestion": sug,
                })
            else:
                print(f"{yellow('[CONFIRM]')} Refusing to import {len(pkgs)} package(s) without confirmation.")
                print(f"  Suggestion: {sug}")
            return 1

    confirm_cb = prompt_confirm if (is_interactive() and not args.yes and not args.json and not args.dry_run) else None
    with InstallSession(
        action="import",
        label=bundle_path.name,
        paths=paths,
        config=config,
        total_items=max(1, len(pkgs)),
        json_mode=args.json,
        dry_run=args.dry_run,
    ) as session:
        summary = import_bundle(
            bundle,
            paths,
            config,
            registry,
            dry_run=args.dry_run,
            force=args.force,
            prefer=args.prefer,
            pin_versions=args.pin_versions,
            no_sudo=args.no_sudo,
            allow_scripts=args.allow_scripts,
            allow_http=args.allow_http,
            offline=args.offline,
            confirm_prompter=confirm_cb,
        )
        session.finalize(ok=summary["ok"], summary=f"{summary['installed']} installed/planned, {summary['skipped']} skipped, {summary['failed']} failed")

    if warnings:
        summary["warnings"] = warnings
    if args.json:
        print_json(summary)
    else:
        for w in warnings:
            print(f"{yellow('Warning:')} {w}")
        print(format_bundle_import_result(summary))
    return 0 if summary["ok"] else 1


def cmd_completions(args: argparse.Namespace, parser_builder: Callable[[], argparse.ArgumentParser]) -> int:
    parser = parser_builder()
    if args.install:
        target, _script = install_completions(parser, args.shell, dry_run=args.dry_run)
        if args.dry_run:
            print(f"{yellow('[DRY-RUN]')} Would write {args.shell} completions to {target}.")
        else:
            print(f"{green('[OK]')} Installed {args.shell} completions to {target}.")
        return 0
    sys.stdout.write(generate_completions(parser, args.shell))
    return 0
