"""Management CLI handlers: auth, managers, self-install, config, list, hooks, containers."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path
from typing import Any

from ..ai import auth_status_summary, clear_auth, describe_signin_error, perform_browser_signin, save_api_key
from ..config import (
    Config,
    HOOK_SPECS,
    default_hooks_dict,
    parse_bool_value,
    save_config,
)
from ..containers import (
    build_or_apply_container,
    detect_container_artifact,
    probe_container_environment,
)
from ..hooks import (
    apply_repair_actions,
    gather_system_packages,
    generate_custom_hook_with_gemini,
    record_to_system_package,
    run_hook_package_audit,
)
from ..interactive import (
    pick_repairs,
    run_interactive_auth_setup,
    run_interactive_config,
    run_interactive_container_settings,
    run_interactive_hooks_settings,
    run_interactive_managers_install,
    run_interactive_managers_select,
    run_interactive_self_install,
)
from ..managers import (
    MANAGER_SPECS,
    execute_self_install,
    get_manager_status,
    get_self_install_overview,
    install_manager,
    list_managers,
    resolve_manager_alias,
)
from ..output import (
    bold,
    format_custom_hook_draft,
    format_hooks_status,
    format_install_list,
    format_install_result,
    format_managers,
    format_package_audit,
    format_repair_outcomes,
    format_self_install_results,
    format_system_package_list,
    green,
    print_json,
    prompt_confirm,
    red,
    yellow,
)
from ..progress import InstallSession
from ..tui import is_interactive, prompt_confirm_choice
from . import dispatch_custom_hooks, load_runtime


def cmd_auth(args: argparse.Namespace) -> int:
    paths, config, _registry = load_runtime()
    action = args.auth_action
    if action is None:
        if is_interactive():
            run_interactive_auth_setup(paths, config)
            return 0
        action = "status"

    if action in {"setup", "interactive"}:
        if not is_interactive():
            print(f"{red('[FAILED]')} Interactive auth setup requires a terminal.")
            print("  Suggestion: Use `orbo auth set-key`, `orbo auth login`, `orbo auth mode <mode>`, or `orbo auth set-model <model>`.")
            return 1
        run_interactive_auth_setup(paths, config)
        return 0

    if action == "status":
        status = auth_status_summary(paths, config)
        if getattr(args, "json", False):
            print_json(status)
        else:
            print(bold("orbo AI authentication status:"))
            state = green("configured") if status["configured"] else yellow("not configured")
            print(f"  Status:          {state}")
            print(f"  Preference:      {status['auth_mode_preference']}")
            print(f"  Active mode:     {status['active_mode'] or '-'}")
            print(f"  Active source:   {status['active_source'] or '-'}")
            print(f"  Default model:   {status['default_model']}")
            print(f"  Stored API key:  {'yes' if status['has_stored_api_key'] else 'no'}")
            print(f"  Stored OAuth:    {'yes' if status['has_stored_oauth_token'] else 'no'}")
            print(f"  gcloud present:  {'yes' if status['has_gcloud'] else 'no'}")
        return 0

    if action == "set-key":
        key = args.key
        if not key:
            if not sys.stdin.isatty():
                key = sys.stdin.read().strip()
            else:
                key = getpass.getpass("Enter Gemini API key: ").strip()
        try:
            save_api_key(paths, key)
        except ValueError as exc:
            print(f"{red('[FAILED]')} {exc}")
            return 1
        print(f"{green('[OK]')} Saved Gemini API key securely to {paths.credentials_file} (mode 0600).")
        return 0

    if action == "login":
        cfg_path = Path(args.client_secrets).expanduser() if args.client_secrets else None
        ok, status_code = perform_browser_signin(
            paths,
            config_file_path=cfg_path,
            project_id=args.project,
            open_browser=not args.no_browser,
        )
        if ok:
            print(f"{green('[OK]')} Signed in via Google OAuth. Credentials saved securely (mode 0600).")
            return 0
        failure_msg, failure_hint = describe_signin_error(status_code)
        print(f"{red('[FAILED]')} {failure_msg}")
        if failure_hint:
            print(f"  Suggestion: {failure_hint}")
        return 1

    if action == "logout":
        removed = clear_auth(paths)
        if removed:
            print(f"{green('[OK]')} Cleared stored auth file(s): {', '.join(removed)}")
        else:
            print("No stored orbo auth credentials found.")
        return 0

    if action == "set-model":
        config.default_model = args.model.strip()
        save_config(paths, config)
        print(f"{green('[OK]')} Default Gemini model set to '{config.default_model}'.")
        return 0

    if action == "mode":
        config.auth_mode = args.mode
        save_config(paths, config)
        print(f"{green('[OK]')} Auth mode preference set to '{config.auth_mode}'.")
        return 0

    return 2


def cmd_managers(args: argparse.Namespace) -> int:
    paths, config, _registry = load_runtime()
    action = args.pm_action
    if action is None:
        if is_interactive():
            run_interactive_managers_select(paths, config)
            return 0
        action = "list"

    if action in {"select", "toggle"}:
        if not is_interactive():
            print(f"{red('[FAILED]')} Interactive manager selection requires a terminal.")
            print("  Suggestion: Use `orbo managers list`, `orbo managers enable <name>`, or `orbo managers disable <name>`.")
            return 1
        run_interactive_managers_select(paths, config)
        return 0

    if action == "list":
        items = list_managers(config, probe_versions=getattr(args, "versions", False))
        if getattr(args, "json", False):
            print_json([m.to_dict() for m in items])
        else:
            print(format_managers(items))
        return 0

    if action == "install" and not args.name:
        if not is_interactive():
            print(f"{red('[FAILED]')} Specify a manager name when running non-interactively.")
            print("  Suggestion: Run `orbo managers install <name>`, `orbo managers list`, or `orbo self-install --dry-run`.")
            return 1
        run_interactive_managers_install(
            paths,
            config,
            dry_run=args.dry_run,
            no_sudo=args.no_sudo,
            allow_scripts=args.allow_scripts,
        )
        return 0

    name = resolve_manager_alias(args.name)
    if name not in MANAGER_SPECS:
        print(f"{red('[FAILED]')} Unknown manager '{args.name}'.")
        print("  Suggestion: Run `orbo managers list` to see available managers.")
        return 1

    if action == "info":
        st = get_manager_status(name, config, probe_version=True)
        if args.json:
            print_json(st.to_dict())
        else:
            print(format_managers([st]))
        return 0

    if action == "enable":
        config.enabled_managers[name] = True
        save_config(paths, config)
        st = get_manager_status(name, config)
        if st.installed:
            print(f"{green('[OK]')} Enabled '{name}'.")
            return 0
        print(f"{yellow('[WARN]')} Marked '{name}' enabled, but it is not installed yet.")
        print(f"  Suggestion: Run `orbo managers install {name}` or: {st.install_hint}")
        return 0

    if action == "disable":
        config.enabled_managers[name] = False
        save_config(paths, config)
        print(f"{green('[OK]')} Disabled '{name}'.")
        return 0

    if action == "install":
        confirm_cb = prompt_confirm if is_interactive() else None
        with InstallSession(
            action="managers-install",
            label=name,
            paths=paths,
            config=config,
            total_items=1,
            json_mode=False,
            dry_run=args.dry_run,
        ) as session:
            session.start_item(1, 1, name)
            ok, msg, suggestion = install_manager(
                name,
                paths=paths,
                config=config,
                dry_run=args.dry_run,
                no_sudo=args.no_sudo,
                allow_scripts=args.allow_scripts,
                confirm_prompter=confirm_cb,
                interactive_io=is_interactive(),
            )
            session.finish_item(name, ok=ok, summary=msg[:80])
            session.finalize(ok=ok, summary=msg)
        if ok:
            if not args.dry_run:
                config.enabled_managers[name] = True
                save_config(paths, config)
            badge = yellow("[DRY-RUN]") if args.dry_run else green("[OK]")
            cleaned_msg = msg.removeprefix("[dry-run] ") if args.dry_run else msg
            print(f"{badge} {cleaned_msg}")
            return 0
        print(f"{red('[FAILED]')} {msg}")
        if suggestion:
            print(f"  Suggestion: {suggestion}")
        if not args.dry_run:
            print("  Tip: Run `orbo debug` to diagnose this failure with Gemini.")
        return 1

    return 2


def cmd_self_install(args: argparse.Namespace) -> int:
    if args.include_containers and args.no_containers:
        print(f"{red('[FAILED]')} Cannot combine --include-containers and --no-containers.")
        return 1

    paths, config, _registry = load_runtime(bin_dir_override=args.bin_dir)
    include_containers = bool(args.include_containers)
    exclude_containers = bool(args.no_containers)

    if is_interactive() and not args.yes and not args.json and not args.dry_run:
        actions, _changed = run_interactive_self_install(
            paths,
            config,
            dry_run=args.dry_run,
            no_sudo=args.no_sudo,
            allow_scripts=args.allow_scripts,
            include_containers=include_containers,
            exclude_containers=exclude_containers,
            skip_self=args.skip_self,
            persist=True,
        )
        return 0 if all(a.status != "failed" for a in actions) else 1

    overview = get_self_install_overview(
        config,
        paths=paths,
        include_containers=include_containers,
        exclude_containers=exclude_containers,
        no_sudo=args.no_sudo,
    )
    selected_names = [c.status.name for c in overview.candidates if c.default_selected]

    if args.dry_run:
        actions, _changed = execute_self_install(
            selected_names,
            paths,
            config,
            dry_run=True,
            no_sudo=args.no_sudo,
            allow_scripts=args.allow_scripts,
            skip_self=args.skip_self,
            persist=False,
        )
        if args.json:
            print_json({
                "ok": True,
                "dry_run": True,
                "selected": selected_names,
                "actions": [a.to_dict() for a in actions],
                "already_ready": [m.name for m in overview.already_ready],
                "foreign_distro": [m.name for m in overview.foreign_distro],
                "manual_only": [{"name": m.name, "install_hint": m.install_hint} for m in overview.manual_only],
            })
        else:
            print(
                format_self_install_results(
                    actions,
                    already_ready=overview.already_ready,
                    foreign_distro=overview.foreign_distro,
                    manual_only=overview.manual_only,
                    dry_run=True,
                )
            )
        return 0

    if not args.yes:
        preview_actions, _ = execute_self_install(
            selected_names,
            paths,
            config,
            dry_run=True,
            no_sudo=args.no_sudo,
            allow_scripts=args.allow_scripts,
            skip_self=args.skip_self,
            persist=False,
        )
        needs_scripts = any(
            c.plan.requires_script_consent
            for c in overview.candidates
            if c.default_selected
        )
        extra_flags = " --allow-scripts" if needs_scripts else ""
        suggestion = (
            f"Run interactively in a terminal, preview with `orbo self-install --dry-run`, "
            f"or confirm with `orbo self-install --yes{extra_flags}`."
        )
        if args.json:
            print_json({
                "ok": False,
                "needs_confirmation": True,
                "selected": selected_names,
                "actions": [a.to_dict() for a in preview_actions],
                "already_ready": [m.name for m in overview.already_ready],
                "foreign_distro": [m.name for m in overview.foreign_distro],
                "manual_only": [{"name": m.name, "install_hint": m.install_hint} for m in overview.manual_only],
                "reason": "Confirmation required before running `orbo self-install` in non-interactive mode.",
                "suggestion": suggestion,
            })
        else:
            print(
                format_self_install_results(
                    preview_actions,
                    already_ready=overview.already_ready,
                    foreign_distro=overview.foreign_distro,
                    manual_only=overview.manual_only,
                    dry_run=True,
                )
            )
            print()
            print(f"{yellow('[CONFIRM]')} Refusing to run self-install without confirmation in non-interactive mode.")
            print(f"  Suggestion: {suggestion}")
        return 1

    with InstallSession(
        action="self-install",
        label=f"{len(selected_names)} installers",
        paths=paths,
        config=config,
        total_items=max(1, len(selected_names)),
        json_mode=args.json,
        dry_run=False,
    ) as session:
        actions, config_changed = execute_self_install(
            selected_names,
            paths,
            config,
            dry_run=False,
            no_sudo=args.no_sudo,
            allow_scripts=args.allow_scripts,
            skip_self=args.skip_self,
            persist=True,
            confirm_prompter=None,
            interactive_io=(is_interactive() and not args.json),
        )
        all_ok = all(a.status != "failed" for a in actions)
        session.finalize(ok=all_ok, summary=f"{sum(1 for a in actions if a.status == 'ok')} installed, {sum(1 for a in actions if a.status == 'failed')} failed")
    if args.json:
        print_json({
            "ok": all_ok,
            "dry_run": False,
            "config_changed": config_changed,
            "selected": selected_names,
            "actions": [a.to_dict() for a in actions],
            "already_ready": [m.name for m in overview.already_ready],
            "foreign_distro": [m.name for m in overview.foreign_distro],
            "manual_only": [{"name": m.name, "install_hint": m.install_hint} for m in overview.manual_only],
        })
    else:
        print(
            format_self_install_results(
                actions,
                already_ready=overview.already_ready,
                foreign_distro=overview.foreign_distro,
                manual_only=overview.manual_only,
                dry_run=False,
            )
        )
    return 0 if all_ok else 1


def cmd_config(args: argparse.Namespace) -> int:
    paths, config, _registry = load_runtime()
    action = args.cfg_action
    if action is None:
        if is_interactive():
            run_interactive_config(paths, config)
            return 0
        action = "show"

    if action in {"interactive", "edit", "menu"}:
        if not is_interactive():
            print(f"{red('[FAILED]')} Interactive configuration requires a terminal.")
            print("  Suggestion: Use `orbo config show`, `orbo config set <key> <value>`, or `orbo config prompt on|off`.")
            return 1
        run_interactive_config(paths, config)
        return 0

    if action == "show":
        data = config.to_dict()
        if getattr(args, "json", False):
            print_json(data)
        else:
            print(json.dumps(data, indent=2))
        return 0
    if action == "prompt":
        config.prompt_on_tie = args.state == "on"
        config.on_tie = "prompt" if config.prompt_on_tie else "first"
        save_config(paths, config)
        print(f"{green('[OK]')} prompt_on_tie = {config.prompt_on_tie} (on_tie = {config.on_tie})")
        return 0
    if action == "model":
        config.default_model = args.model.strip()
        save_config(paths, config)
        print(f"{green('[OK]')} default_model = {config.default_model}")
        return 0
    if action == "reset":
        fresh = Config(hooks=default_hooks_dict())
        save_config(paths, fresh)
        print(f"{green('[OK]')} Reset configuration to defaults at {paths.config_file}.")
        return 0
    if action == "get":
        data = config.to_dict()
        if args.key not in data:
            print(f"{red('[FAILED]')} Unknown config key '{args.key}'.")
            return 1
        print(json.dumps(data[args.key]))
        return 0
    if action == "set":
        key, value = args.key, args.value
        try:
            if key in {"prompt_on_tie", "verify_before_update", "auto_add_path", "auto_update", "retain_logs", "prefer_user_scope", "allow_http_download", "offer_containers"}:
                setattr(config, key, parse_bool_value(value))
            elif key == "preferred_container_runtime":
                norm = value.strip().lower()
                if norm == "k8s":
                    norm = "kubernetes"
                if norm not in {"auto", "podman", "docker", "kubernetes"}:
                    raise ValueError("preferred_container_runtime must be one of: auto, podman, docker, kubernetes")
                config.preferred_container_runtime = norm
            elif key == "on_tie":
                if value not in {"prompt", "first", "fail"}:
                    raise ValueError("on_tie must be one of: prompt, first, fail")
                config.on_tie = value
                config.prompt_on_tie = value == "prompt"
            elif key == "auth_mode":
                if value not in {"auto", "api_key", "oauth", "gcloud"}:
                    raise ValueError("auth_mode must be one of: auto, api_key, oauth, gcloud")
                config.auth_mode = value
            elif key == "max_download_mb":
                iv = int(value)
                if iv <= 0:
                    raise ValueError("max_download_mb must be > 0")
                config.max_download_mb = iv
            elif key in {"default_model", "hooks_model", "bin_dir", "apps_dir", "npm_prefix"}:
                setattr(config, key, None if value.lower() in {"null", "none"} else value)
            elif key == "tie_break_order":
                items = [resolve_manager_alias(x.strip()) for x in value.split(",") if x.strip()]
                if not items:
                    raise ValueError("tie_break_order must contain at least one manager name")
                unknown = [m for m in items if m not in MANAGER_SPECS]
                if unknown:
                    valid = ", ".join(sorted(MANAGER_SPECS))
                    raise ValueError(
                        f"Unknown manager(s) in tie_break_order: {', '.join(unknown)}. Valid values: {valid}"
                    )
                config.tie_break_order = items
            else:
                raise ValueError(f"Unsupported or read-only config key: {key}")
        except ValueError as exc:
            print(f"{red('[FAILED]')} {exc}")
            return 1
        save_config(paths, config)
        print(f"{green('[OK]')} Set {key} = {getattr(config, key)!r}")
        return 0
    return 2


def cmd_list(args: argparse.Namespace) -> int:
    paths, config, registry = load_runtime()
    records = registry.list_installs()
    use_system = (config.hook_enabled("list_system_packages") or args.system) and not args.no_hooks
    use_audit = (config.hook_enabled("list_trust_audit") or args.audit) and not args.no_hooks
    use_repair = (config.hook_enabled("list_repair_hooks") or args.repair) and not args.no_hooks
    has_custom_list = (not args.no_hooks) and any(hk.enabled and hk.event == "post_list" for hk in config.custom_hooks)

    if not (use_system or use_audit or use_repair or has_custom_list):
        if args.json:
            print_json([r.to_dict() for r in records])
        else:
            print(format_install_list(records))
        return 0

    packages = (
        gather_system_packages(paths, config, registry)
        if use_system
        else [record_to_system_package(r) for r in records]
    )
    if not args.json:
        if use_system:
            print(format_system_package_list(packages))
        else:
            print(format_install_list(records))

    audit_report = None
    repair_outcomes = []
    if use_audit or use_repair:
        audit_report = run_hook_package_audit(
            packages,
            paths,
            config,
            registry,
            mode="list",
            include_repairs=use_repair,
        )
        if not args.json:
            print()
            print(format_package_audit(audit_report))
        if use_repair and audit_report.repairs:
            if args.dry_run:
                repair_outcomes = apply_repair_actions(
                    audit_report.repairs, paths, config, registry, dry_run=True, no_sudo=args.no_sudo,
                )
            elif is_interactive() and not args.json:
                picked_repairs = pick_repairs(
                    audit_report.repairs,
                    title="Apply updater & hook repairs?",
                )
                if picked_repairs:
                    repair_outcomes = apply_repair_actions(
                        picked_repairs, paths, config, registry, dry_run=False, no_sudo=args.no_sudo,
                    )
            elif args.yes:
                safe_repairs = [r for r in audit_report.repairs if r.safe_auto]
                if safe_repairs:
                    repair_outcomes = apply_repair_actions(
                        safe_repairs, paths, config, registry, dry_run=False, no_sudo=args.no_sudo,
                    )
            if repair_outcomes and not args.json:
                print()
                print(format_repair_outcomes(repair_outcomes))

    custom_post: list[Any] = []
    if has_custom_list:
        _, custom_post = dispatch_custom_hooks(
            "post_list",
            {
                "tracked_count": len(records),
                "total_count": len(packages),
                "packages": [p.to_dict() for p in packages[:80]],
            },
            paths,
            config,
            dry_run=args.dry_run,
            offline=False,
            assume_yes=args.yes,
            json_mode=args.json,
        )

    if args.json:
        payload: dict[str, object] = {
            "tracked": [r.to_dict() for r in records],
            "packages": [p.to_dict() for p in packages],
        }
        if audit_report is not None:
            payload["audit"] = audit_report.to_dict()
        if repair_outcomes:
            payload["repairs"] = [r.to_dict() for r in repair_outcomes]
        if custom_post:
            payload["custom_hooks"] = [r.to_dict() for r in custom_post]
        print_json(payload)
    return 0


def cmd_hooks(args: argparse.Namespace) -> int:
    paths, config, _registry = load_runtime()
    action = args.h_action
    valid_keys = [k for k, _, _ in HOOK_SPECS]

    if action is None:
        if is_interactive():
            run_interactive_hooks_settings(paths, config)
            return 0
        action = "status"

    if action in {"setup", "interactive", "config"}:
        if not is_interactive():
            print(f"{red('[FAILED]')} Interactive hooks menu requires a terminal.")
            print("  Suggestion: Use `orbo hooks status`, `orbo hooks enable <name|all>`, `orbo hooks disable <name|all>`, `orbo hooks create \"...\"`, or `orbo hooks model <model>`.")
            return 1
        run_interactive_hooks_settings(paths, config)
        return 0

    if action == "status":
        auth = auth_status_summary(paths, config)
        if getattr(args, "json", False):
            print_json({
                "hooks": {k: config.hook_enabled(k) for k in valid_keys},
                "custom_hooks": [hk.to_dict() for hk in config.custom_hooks],
                "hooks_model": config.hooks_model,
                "ai_auth_configured": auth["configured"],
                "ai_auth_mode": auth["active_mode"],
            })
        else:
            print(format_hooks_status(config, auth))
        return 0

    if action == "model":
        config.hooks_model = args.model.strip()
        save_config(paths, config)
        print(f"{green('[OK]')} Hooks Gemini model set to '{config.hooks_model}'.")
        return 0

    if action in {"create", "add", "new"}:
        req = " ".join(args.description).strip()
        draft = generate_custom_hook_with_gemini(
            req,
            paths,
            config,
            model_override=args.model,
        )
        if not draft.ok or draft.hook is None:
            if args.json:
                print_json(draft.to_dict())
            else:
                print(format_custom_hook_draft(draft))
            return 1

        hk = draft.hook
        if args.dry_run:
            if args.json:
                print_json({"ok": True, "dry_run": True, **draft.to_dict()})
            else:
                print(format_custom_hook_draft(draft))
                print(f"\n{yellow('[DRY-RUN]')} Hook '{hk.id}' was not saved.")
            return 0

        enable_now = bool(args.enable)
        if enable_now and hk.kind == "shell_command" and not args.yes:
            if is_interactive() and not args.json:
                print(format_custom_hook_draft(draft))
                print()
                enable_now = prompt_confirm_choice(
                    f"Confirm you reviewed this shell command and want to enable '{hk.id}' on '{hk.event}'?",
                    default=False,
                    details=hk.command,
                )
            else:
                enable_now = False
                if not args.json:
                    print(
                        f"{yellow('[WARN]')} Saved shell_command hook '{hk.id}' DISABLED for safety. "
                        f"Inspect it, then run `orbo hooks enable {hk.id}` (or pass `--enable --yes`)."
                    )
        hk.enabled = enable_now
        config.upsert_custom_hook(hk)
        save_config(paths, config)
        if args.json:
            print_json({"ok": True, "saved": True, **draft.to_dict()})
        else:
            print(format_custom_hook_draft(draft))
            state = green("enabled") if hk.enabled else yellow("disabled")
            print(f"\n{green('[OK]')} Saved custom hook '{hk.id}' ({state}).")
        return 0

    if action in {"remove", "delete"}:
        removed = config.remove_custom_hook(args.name.strip())
        if not removed:
            print(f"{red('[FAILED]')} Custom hook '{args.name}' not found.")
            print("  Suggestion: Run `orbo hooks status` to list custom hook IDs.")
            return 1
        save_config(paths, config)
        print(f"{green('[OK]')} Removed custom hook '{args.name.strip()}'.")
        return 0

    if action in {"enable", "disable"}:
        raw_target = args.name.strip()
        target = raw_target.lower().replace("-", "_")
        want = action == "enable"
        if target == "all":
            config.hooks = {k: want for k in valid_keys}
            if not want:
                for hk in config.custom_hooks:
                    hk.enabled = False
            save_config(paths, config)
            extra = " (and all custom hooks)" if (not want and config.custom_hooks) else ""
            print(f"{green('[OK]')} {'Enabled' if want else 'Disabled'} all {len(valid_keys)} built-in hooks{extra}.")
            return 0
        if target in valid_keys:
            config.hooks[target] = want
            save_config(paths, config)
            print(f"{green('[OK]')} {'Enabled' if want else 'Disabled'} hook '{target}'.")
            return 0
        custom = config.get_custom_hook(raw_target) or config.get_custom_hook(target)
        if custom is not None:
            custom.enabled = want
            save_config(paths, config)
            print(f"{green('[OK]')} {'Enabled' if want else 'Disabled'} custom hook '{custom.id}'.")
            return 0
        custom_ids = [hk.id for hk in config.custom_hooks]
        all_valid = [*valid_keys, *custom_ids]
        print(f"{red('[FAILED]')} Unknown hook '{args.name}'.")
        print(f"  Suggestion: Valid hooks are: {', '.join(all_valid)}, or `all`.")
        return 1

    return 2


def cmd_containers(args: argparse.Namespace) -> int:
    paths, config, registry = load_runtime()
    action = args.c_action
    if action is None:
        if is_interactive():
            run_interactive_container_settings(paths, config)
            return 0
        action = "status"

    if action in {"setup", "interactive", "config"}:
        if not is_interactive():
            print(f"{red('[FAILED]')} Interactive container configuration requires a terminal.")
            print("  Suggestion: Use `orbo containers status|enable|disable|runtime`, or `orbo config set offer_containers on`.")
            return 1
        run_interactive_container_settings(paths, config)
        return 0

    if action == "status":
        env = probe_container_environment(config)
        if getattr(args, "json", False):
            print_json(env.to_dict())
            return 0
        print(bold("orbo optional container support:"))
        state = green("enabled") if env.offer_containers else yellow("disabled (opt-in)")
        print(f"  Offer containers:  {state}")
        print(f"  Preferred runtime: {env.preferred_runtime}")
        print(f"  Enabled runtimes:  {', '.join(env.enabled_runtimes) if env.enabled_runtimes else '-'}")
        print(f"  podman:            {env.podman or 'not installed'}")
        print(f"  docker:            {env.docker or 'not installed'}")
        print(f"  buildah:           {env.buildah or 'not installed'}")
        print(f"  kubectl:           {env.kubectl or 'not installed'}")
        print(f"  helm:              {env.helm or 'not installed'}")
        print(f"  kind / minikube:   {env.kind or '-'} / {env.minikube or '-'}")
        if env.kube_context:
            print(f"  kube context:      {env.kube_context}")
        if not env.offer_containers:
            print("\n  Enable with: `orbo containers enable` (or `orbo config set offer_containers on`).")
        return 0

    if action == "enable":
        config.offer_containers = True
        save_config(paths, config)
        print(f"{green('[OK]')} Optional container support is now ENABLED.")
        env = probe_container_environment(config)
        if env.enabled_runtimes:
            print(f"  Active runtimes: {', '.join(env.enabled_runtimes)}")
        else:
            print(f"  {yellow('Note:')} Install a runtime with `orbo managers install podman`, `docker`, or `kubernetes`.")
        return 0

    if action == "disable":
        config.offer_containers = False
        save_config(paths, config)
        print(f"{green('[OK]')} Optional container support is now DISABLED.")
        return 0

    if action == "runtime":
        rt = args.runtime.strip().lower()
        if rt == "k8s":
            rt = "kubernetes"
        config.preferred_container_runtime = rt
        save_config(paths, config)
        print(f"{green('[OK]')} Preferred container runtime set to '{rt}'.")
        return 0

    if action == "build":
        cart = detect_container_artifact(args.target)
        if cart is None:
            print(f"{red('[FAILED]')} No Containerfile/Dockerfile, Compose file, Kustomize dir, Helm chart, or Kubernetes manifest found at '{args.target}'.")
            print("  Suggestion: Pass a Dockerfile, Containerfile, docker-compose.yml, k8s manifest, Chart.yaml, or directory containing one.")
            return 1

        def _pick_rt(choices: list[str]) -> str | None:
            from ..tui import SelectOption, select_one

            return select_one(
                "Choose container runtime:",
                [SelectOption(value=r, label=r) for r in choices],
                default_index=0,
            )

        with InstallSession(
            action="containers-build",
            label=args.name or Path(args.target).name,
            paths=paths,
            config=config,
            total_items=1,
            json_mode=args.json,
            dry_run=args.dry_run,
        ) as session:
            session.start_item(1, 1, args.name or Path(args.target).name)
            res = build_or_apply_container(
                cart,
                paths,
                config,
                registry,
                runtime_override=args.runtime,
                name_override=args.name,
                image_tag=args.tag,
                namespace=args.namespace,
                kube_context=args.kube_context,
                dry_run=args.dry_run,
                assume_yes=args.yes,
                allow_explicit=True,
                confirm_prompter=prompt_confirm if (is_interactive() and not args.yes and not args.json) else None,
                runtime_prompter=_pick_rt if (is_interactive() and not args.yes and not args.json) else None,
            )
            session.finish_item(res.name or args.target, ok=res.ok, summary=res.message if res.ok else (res.reason or "failed"))
            session.finalize(ok=res.ok, summary=res.message if res.ok else (res.reason or "failed"))
        if args.json:
            print_json(res.to_dict())
        else:
            print(format_install_result(res))
        return 0 if res.ok else 1

    return 2
