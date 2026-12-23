"""Command-line interface for orbo."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

from . import __version__
from .ai import (
    ask_gemini,
    auth_status_summary,
    clear_auth,
    run_oauth_login,
    save_api_key,
)
from .config import (
    AppPaths,
    Config,
    DEFAULT_GEMINI_MODEL,
    get_paths,
    load_config,
    parse_bool_value,
    save_config,
)
from .containers import (
    build_or_apply_container,
    detect_container_artifact,
    probe_container_environment,
)
from .installers import install_route, install_target, remove_tracked_install
from .interactive import (
    extract_install_target_from_rec,
    pick_ask_recommendations,
    pick_installs,
    pick_package_match,
    run_interactive_auth_setup,
    run_interactive_config,
    run_interactive_container_settings,
    run_interactive_managers_install,
    run_interactive_managers_select,
)
from .integrity import verify_all
from .managers import (
    MANAGER_SPECS,
    get_manager_status,
    install_manager,
    list_managers,
    resolve_manager_alias,
)
from .output import (
    bold,
    format_ask_result,
    format_install_list,
    format_install_result,
    format_managers,
    format_package_matches,
    format_update_results,
    format_verification_report,
    green,
    print_json,
    prompt_confirm,
    prompt_tie_choice,
    red,
    yellow,
)
from .pathmgr import ensure_bin_dir_in_path, is_in_path
from .registry import Registry
from .search import search_packages
from .tui import is_interactive, prompt_confirm_choice
from .updater import resolve_update_target, update_installs

SUBCOMMANDS = {
    "install",
    "get",
    "containers",
    "container",
    "update",
    "verify",
    "check",
    "integrity",
    "audit",
    "ask",
    "auth",
    "managers",
    "pm",
    "config",
    "list",
    "ls",
    "info",
    "remove",
    "uninstall",
    "path",
    "ensure-path",
    "doctor",
}


def _load_runtime(
    *,
    bin_dir_override: str | None = None,
    apps_dir_override: str | None = None,
) -> tuple[AppPaths, Config, Registry]:
    base_paths = get_paths()
    config = load_config(base_paths)
    paths = get_paths(
        bin_dir_override=bin_dir_override or config.bin_dir,
        apps_dir_override=apps_dir_override or config.apps_dir,
    )
    paths.ensure_dirs()
    registry = Registry(paths.db_file)
    return paths, config, registry


def _add_install_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--name", help="Override inferred program name.")
    parser.add_argument("--prefer", "--via", dest="prefer", help="Explicitly choose a package manager/installer route.")
    parser.add_argument("--no-prompt", "-y", "--non-interactive", dest="no_prompt", action="store_true", help="Disable interactive prompts (auto-resolves equal routes using priority order).")
    parser.add_argument("--prompt", dest="force_prompt", action="store_true", help="Prompt on equal routes even if disabled in config.")
    parser.add_argument("--on-tie", choices=("prompt", "first", "fail"), help="Override equal-route tie policy for this run.")
    parser.add_argument("--dry-run", action="store_true", help="Preview actions without modifying the system.")
    parser.add_argument("--offline", action="store_true", help="Do not make network requests during route resolution.")
    parser.add_argument("--allow-scripts", action="store_true", help="Permit execution of shell installer scripts (.sh).")
    parser.add_argument("--allow-http", action="store_true", help="Allow insecure http:// URLs for this run.")
    parser.add_argument("--no-sudo", action="store_true", help="Do not invoke sudo; fail with manual command suggestion instead.")
    parser.add_argument("--container", action="store_true", help="Allow container build/apply (Dockerfile, Compose, K8s, Helm) for this run even if offer_containers is off.")
    parser.add_argument("--tag", help="Container image tag when building a Containerfile/Dockerfile (e.g., localhost/myapp:dev).")
    parser.add_argument("--namespace", help="Kubernetes namespace when applying manifests or Helm charts.")
    parser.add_argument("--context", dest="kube_context", help="Kubernetes context override.")
    parser.add_argument("--bin-dir", help="Override target symlink/bin directory (default ~/.local/bin).")
    parser.add_argument("--apps-dir", help="Override AppImage storage directory (default ~/Applications).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")


def _cmd_install(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime(bin_dir_override=args.bin_dir, apps_dir_override=args.apps_dir)
    if args.allow_http:
        config.allow_http_download = True

    if args.no_prompt:
        prompt_on_tie: bool | None = False
    elif args.force_prompt:
        prompt_on_tie = True
    else:
        prompt_on_tie = None

    tie_cb = prompt_tie_choice if (sys.stdin.isatty() and not args.no_prompt and not args.json) else None
    confirm_cb = prompt_confirm if (sys.stdin.isatty() and not args.no_prompt and not args.json) else None

    def _pick_rt(choices: list[str]) -> str | None:
        from .tui import SelectOption, select_one

        return select_one(
            "Choose container runtime:",
            [SelectOption(value=r, label=r) for r in choices],
            default_index=0,
        )

    result = install_target(
        args.target,
        paths,
        config,
        registry,
        name_override=args.name,
        prefer=args.prefer,
        prompt_on_tie=prompt_on_tie,
        on_tie=args.on_tie,
        dry_run=args.dry_run,
        offline=args.offline,
        allow_scripts=args.allow_scripts,
        no_sudo=args.no_sudo,
        tie_prompter=tie_cb,
        confirm_prompter=confirm_cb,
        enable_containers=args.container,
        image_tag=args.tag,
        kube_namespace=args.namespace,
        kube_context=args.kube_context,
        assume_yes=args.no_prompt,
        runtime_prompter=_pick_rt if (is_interactive() and not args.no_prompt and not args.json) else None,
    )
    if args.json:
        print_json(result.to_dict())
    else:
        print(format_install_result(result))
    return 0 if result.ok else 1


def _cmd_get(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime(bin_dir_override=args.bin_dir, apps_dir_override=args.apps_dir)
    if args.allow_http:
        config.allow_http_download = True
    query = " ".join(args.pkg).strip()
    if not query:
        print(f"{red('[FAILED]')} Package name cannot be empty.")
        print("  Suggestion: Run `orbo get <pkg-name>`, e.g., `orbo get obsidian`.")
        return 1

    matches, warnings = search_packages(
        query,
        config,
        prefer=args.prefer,
        offline=args.offline,
        limit=args.limit,
    )
    if not matches:
        if args.json:
            print_json({
                "ok": False,
                "query": query,
                "matches": [],
                "warnings": warnings,
                "reason": f"No matching packages found for '{query}'.",
                "suggestion": f'Check spelling, enable more managers (`orbo managers list`), or run `orbo ask "{query}"`.',
            })
        else:
            print(format_package_matches(query, [], warnings))
        return 1

    if args.dry_run:
        top = matches[0]
        inst_res = install_route(
            top.route,
            paths,
            config,
            registry,
            source_url=top.source_url,
            name_override=args.name,
            dry_run=True,
            allow_scripts=args.allow_scripts,
            no_sudo=args.no_sudo,
            candidates=[m.route for m in matches],
            warnings=warnings,
        )
        if args.json:
            print_json({
                "ok": inst_res.ok,
                "query": query,
                "dry_run": True,
                "selected": top.to_dict(),
                "matches": [m.to_dict() for m in matches],
                "warnings": warnings,
                "result": inst_res.to_dict(),
            })
        else:
            print(format_package_matches(query, matches, warnings))
            print()
            print(format_install_result(inst_res))
        return 0 if inst_res.ok else 1

    chosen = matches[0]
    if args.yes:
        pass
    elif is_interactive() and not args.json:
        print(format_package_matches(query, matches, warnings))
        print()
        if len(matches) == 1 and not args.select:
            ver = f" ({chosen.route.version})" if chosen.route.version else ""
            sudo_note = " [requires sudo]" if chosen.route.requires_sudo else ""
            details = chosen.description or (chosen.source_url or chosen.route.target)
            confirmed = prompt_confirm_choice(
                f"Install {chosen.route.label}{ver}{sudo_note}?",
                default=True,
                details=details,
            )
            if not confirmed:
                print("Cancelled.")
                return 0
        else:
            picked = pick_package_match(matches, query)
            if picked is None:
                print("Cancelled.")
                return 0
            chosen = picked
    else:
        # Never install silently when non-interactive and --yes was not passed.
        pref_flag = f" --prefer {chosen.route.manager}" if len(matches) > 1 else ""
        suggestion = f"Confirm by re-running: `orbo get {query}{pref_flag} --yes`"
        if args.json:
            print_json({
                "ok": False,
                "needs_confirmation": True,
                "query": query,
                "best_match": chosen.to_dict(),
                "matches": [m.to_dict() for m in matches],
                "warnings": warnings,
                "reason": "Confirmation required before installing package matched by `orbo get`.",
                "suggestion": suggestion,
            })
        else:
            print(format_package_matches(query, matches, warnings))
            print()
            print(f"{yellow('[CONFIRM]')} Refusing to install without confirmation in non-interactive mode.")
            print(f"  Suggestion: {suggestion}")
        return 1

    confirm_cb = prompt_confirm if (is_interactive() and not args.yes and not args.json) else None
    inst_res = install_route(
        chosen.route,
        paths,
        config,
        registry,
        source_url=chosen.source_url,
        name_override=args.name,
        dry_run=False,
        allow_scripts=args.allow_scripts,
        no_sudo=args.no_sudo,
        confirm_prompter=confirm_cb,
        candidates=[m.route for m in matches],
        warnings=warnings,
    )
    if args.json:
        print_json({
            "ok": inst_res.ok,
            "query": query,
            "selected": chosen.to_dict(),
            "matches": [m.to_dict() for m in matches],
            "result": inst_res.to_dict(),
        })
    else:
        print(format_install_result(inst_res))
    return 0 if inst_res.ok else 1


def _cmd_update(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime()
    query = " ".join(args.query).strip() if args.query else None
    match_note: str | None = None

    if args.select and not query:
        if args.json or not is_interactive():
            print(f"{red('[FAILED]')} Interactive selection (--select) requires a terminal and cannot be used with --json.")
            return 1
        all_records = registry.list_installs()
        if not all_records:
            print("No tracked installations to update.")
            return 0
        selected = pick_installs(all_records, title="Select installations to update", multi=True)
        if not selected:
            print("No installations selected.")
            return 0
    else:
        resolution = resolve_update_target(registry, query)
        match_note = resolution.match_note
        if resolution.error:
            if resolution.ambiguous and is_interactive() and not args.json:
                selected = pick_installs(
                    [r for _, r, _ in resolution.ambiguous],
                    title=f"Multiple matches for '{query}' — select installation(s) to update",
                    multi=True,
                )
                if not selected:
                    print("Cancelled.")
                    return 0
                match_note = f"Selected {len(selected)} installation(s) for '{query}'."
            else:
                payload = {
                    "ok": False,
                    "reason": resolution.error,
                    "suggestion": resolution.suggestion,
                    "candidates": [
                        {"id": r.id, "name": r.name, "manager": r.manager, "score": s, "match": reason}
                        for s, r, reason in resolution.ambiguous
                    ],
                }
                if args.json:
                    print_json(payload)
                else:
                    print(f"{red('[FAILED]')} {resolution.error}")
                    for s, r, reason in resolution.ambiguous:
                        print(f"  - {r.name} ({r.manager}, id={r.id}) [{reason}, score={s:.2f}]")
                    if resolution.suggestion:
                        print(f"  Suggestion: {resolution.suggestion}")
                return 1
        else:
            selected = resolution.selected

    if args.skip_verify and not args.json:
        print(yellow("[WARNING] Skipping pre-update integrity verification (--skip-verify)."))

    items = update_installs(
        selected,
        paths,
        config,
        registry,
        skip_verify=args.skip_verify,
        dry_run=args.dry_run,
        offline=args.offline,
        no_sudo=args.no_sudo,
    )
    all_ok = all(i.status not in {"failed", "skipped_integrity"} for i in items)
    if args.json:
        print_json({
            "ok": all_ok,
            "match_note": match_note,
            "items": [i.to_dict() for i in items],
        })
    else:
        print(format_update_results(items, match_note=match_note))
    return 0 if all_ok else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    _paths, config, registry = _load_runtime()
    query = " ".join(args.query).strip() if args.query else None
    records = None
    if args.select and not query:
        if args.json or not is_interactive():
            print(f"{red('[FAILED]')} Interactive selection (--select) requires a terminal and cannot be used with --json.")
            return 1
        all_records = registry.list_installs()
        if not all_records:
            print("No orbo-managed installations found to verify.")
            return 0
        records = pick_installs(all_records, title="Select installations to verify", multi=True)
        if not records:
            print("No installations selected.")
            return 0
    elif query:
        res = resolve_update_target(registry, query)
        if res.error:
            if res.ambiguous and is_interactive() and not args.json:
                records = pick_installs(
                    [r for _, r, _ in res.ambiguous],
                    title=f"Multiple matches for '{query}' — select installation(s) to verify",
                    multi=True,
                )
                if not records:
                    print("Cancelled.")
                    return 0
            else:
                if args.json:
                    print_json({"ok": False, "reason": res.error, "suggestion": res.suggestion})
                else:
                    print(f"{red('[FAILED]')} {res.error}")
                    if res.suggestion:
                        print(f"  Suggestion: {res.suggestion}")
                return 1
        else:
            records = res.selected

    report = verify_all(registry, config, records=records, check_remote=args.remote)
    if args.json:
        print_json(report.to_dict())
    else:
        print(format_verification_report(report))
    if args.strict:
        return 0 if report.strict_ok else 2
    return 0 if report.ok else 2


def _cmd_ask(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime()
    query = " ".join(args.request).strip()
    result = ask_gemini(query, paths, config, model_override=args.model)
    if args.json:
        print_json(result.to_dict())
        return 0 if result.ok else 1

    print(format_ask_result(result))
    if not result.ok:
        return 1

    if result.recommendations and is_interactive() and not args.no_prompt:
        has_actionable = any(extract_install_target_from_rec(r) is not None for r in result.recommendations)
        if not has_actionable:
            print("\nNo direct automated install route for these results. Download the installer manually, then run `orbo <path-to-file>`.")
            return 0
        should_pick = args.interactive or prompt_confirm_choice(
            "\nInstall any of these recommendations now?",
            default=False,
        )
        if should_pick:
            picked = pick_ask_recommendations(result.recommendations)
            all_ok = True
            for rec, target in picked:
                print(bold(f"\nInstalling {rec.name} ({target})…"))
                inst_res = install_target(
                    target,
                    paths,
                    config,
                    registry,
                    tie_prompter=prompt_tie_choice,
                    confirm_prompter=prompt_confirm,
                )
                print(format_install_result(inst_res))
                if not inst_res.ok:
                    all_ok = False
            return 0 if all_ok else 1
    return 0


def _cmd_auth(args: argparse.Namespace) -> int:
    paths, config, _registry = _load_runtime()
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
        cs_path = Path(args.client_secrets).expanduser() if args.client_secrets else None
        ok, msg, suggestion = run_oauth_login(
            paths,
            client_secrets_path=cs_path,
            project_id=args.project,
            open_browser=not args.no_browser,
        )
        if ok:
            print(f"{green('[OK]')} {msg}")
            return 0
        print(f"{red('[FAILED]')} {msg}")
        if suggestion:
            print(f"  Suggestion: {suggestion}")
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


def _cmd_managers(args: argparse.Namespace) -> int:
    paths, config, _registry = _load_runtime()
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
            print("  Suggestion: Run `orbo managers install <name>` or `orbo managers list`.")
            return 1
        run_interactive_managers_install(paths, config, dry_run=args.dry_run)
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
        ok, msg, suggestion = install_manager(name, dry_run=args.dry_run)
        if ok:
            if not args.dry_run:
                config.enabled_managers[name] = True
                save_config(paths, config)
            print(f"{green('[OK]')} {msg}")
            return 0
        print(f"{red('[FAILED]')} {msg}")
        if suggestion:
            print(f"  Suggestion: {suggestion}")
        return 1

    return 2


def _cmd_config(args: argparse.Namespace) -> int:
    paths, config, _registry = _load_runtime()
    action = args.cfg_action
    if action is None:
        if is_interactive():
            run_interactive_config(paths, config)
            return 0
        print(json.dumps(config.to_dict(), indent=2))
        return 0
    if action in {"interactive", "edit", "menu"}:
        if not is_interactive():
            print(f"{red('[FAILED]')} Interactive configuration requires a terminal.")
            print("  Suggestion: Use `orbo config show`, `orbo config get <key>`, or `orbo config set <key> <value>`.")
            return 1
        run_interactive_config(paths, config)
        return 0
    if action == "show":
        if args.json:
            print_json(config.to_dict())
        else:
            print(json.dumps(config.to_dict(), indent=2))
        return 0
    if action == "prompt":
        config.prompt_on_tie = args.state == "on"
        if config.prompt_on_tie:
            config.on_tie = "prompt"
        elif config.on_tie == "prompt":
            config.on_tie = "first"
        save_config(paths, config)
        print(f"{green('[OK]')} Prompting on equal routes is now {'ENABLED' if config.prompt_on_tie else 'DISABLED'}.")
        return 0
    if action == "model":
        config.default_model = args.model.strip()
        save_config(paths, config)
        print(f"{green('[OK]')} Default AI model set to '{config.default_model}'.")
        return 0
    if action == "reset":
        save_config(paths, Config())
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
            if key in {"prompt_on_tie", "verify_before_update", "auto_add_path", "prefer_user_scope", "allow_http_download", "offer_containers"}:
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
            elif key in {"default_model", "bin_dir", "apps_dir", "npm_prefix"}:
                setattr(config, key, None if value.lower() in {"null", "none"} else value)
            elif key == "tie_break_order":
                config.tie_break_order = [x.strip() for x in value.split(",") if x.strip()]
            else:
                raise ValueError(f"Unsupported or read-only config key: {key}")
        except ValueError as exc:
            print(f"{red('[FAILED]')} {exc}")
            return 1
        save_config(paths, config)
        print(f"{green('[OK]')} Set {key} = {getattr(config, key)!r}")
        return 0
    return 2


def _cmd_list(args: argparse.Namespace) -> int:
    _paths, _config, registry = _load_runtime()
    records = registry.list_installs()
    if args.json:
        print_json([r.to_dict() for r in records])
    else:
        print(format_install_list(records))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    _paths, _config, registry = _load_runtime()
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


def _cmd_remove(args: argparse.Namespace) -> int:
    _paths, _config, registry = _load_runtime()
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


def _cmd_path(args: argparse.Namespace) -> int:
    paths, _config, _registry = _load_runtime()
    if args.ensure:
        res = ensure_bin_dir_in_path(paths.bin_dir, dry_run=args.dry_run, auto_modify=True)
        if res.already_in_path:
            print(f"{green('[OK]')} {paths.bin_dir} is already on PATH.")
        else:
            for inst in res.instructions:
                print(inst)
        return 0
    present = is_in_path(paths.bin_dir)
    if present:
        print(f"{green('[OK]')} {paths.bin_dir} is on PATH.")
    else:
        print(f"{yellow('[WARN]')} {paths.bin_dir} is NOT on PATH. Run `orbo path --ensure` to add it.")
    return 0 if present else 1


def _cmd_containers(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime()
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
            from .tui import SelectOption, select_one

            return select_one(
                "Choose container runtime:",
                [SelectOption(value=r, label=r) for r in choices],
                default_index=0,
            )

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
        if args.json:
            print_json(res.to_dict())
        else:
            print(format_install_result(res))
        return 0 if res.ok else 1

    return 2


def _cmd_doctor(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime()
    auth = auth_status_summary(paths, config)
    mgrs = list_managers(config, probe_versions=False)
    enabled_count = sum(1 for m in mgrs if m.enabled)
    on_path = is_in_path(paths.bin_dir)
    tracked_count = len(registry.list_installs())
    summary = {
        "version": __version__,
        "config_file": str(paths.config_file),
        "db_file": str(paths.db_file),
        "bin_dir": str(paths.bin_dir),
        "bin_dir_on_path": on_path,
        "apps_dir": str(paths.apps_dir),
        "prompt_on_tie": config.prompt_on_tie,
        "verify_before_update": config.verify_before_update,
        "offer_containers": config.offer_containers,
        "preferred_container_runtime": config.preferred_container_runtime,
        "enabled_managers": [m.name for m in mgrs if m.enabled],
        "tracked_installs": tracked_count,
        "ai_auth": auth,
    }
    if args.json:
        print_json(summary)
        return 0
    print(bold(f"orbo {__version__} doctor:"))
    print(f"  Config:            {paths.config_file}")
    print(f"  Registry DB:       {paths.db_file} ({tracked_count} tracked)")
    print(f"  Bin dir:           {paths.bin_dir} ({green('on PATH') if on_path else yellow('NOT on PATH')})")
    print(f"  Apps dir:          {paths.apps_dir}")
    print(f"  Prompt on tie:     {'on' if config.prompt_on_tie else 'off'} (policy={config.on_tie})")
    print(f"  Verify pre-update: {'on' if config.verify_before_update else 'off'}")
    cstate = f"on ({config.preferred_container_runtime})" if config.offer_containers else "off (opt-in)"
    print(f"  Containers:        {cstate}")
    print(f"  Enabled managers:  {enabled_count} ({', '.join(summary['enabled_managers'])})")
    ai_state = green(f"{auth['active_mode']} ({auth['active_source']})") if auth["configured"] else yellow("not configured")
    print(f"  AI (ask) auth:     {ai_state} | model={auth['default_model']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbo",
        description="Install any installable filetype or URL with `orbo <path|url>`, verify integrity, bulk/single update, and ask Gemini for software recommendations.",
    )
    parser.add_argument("--version", action="version", version=f"orbo {__version__}")
    sub = parser.add_subparsers(dest="command")

    # install
    p_install = sub.add_parser("install", help="Install a local file, directory, or URL.")
    p_install.add_argument("target", help="Path or URL to install.")
    _add_install_flags(p_install)
    p_install.set_defaults(func=_cmd_install)

    # get (best-effort package search + confirm + install)
    p_get = sub.add_parser("get", help="Search enabled managers/registries for a package by name, confirm, and install.")
    p_get.add_argument("pkg", nargs="+", help="Package or app name to search for (e.g., obsidian).")
    p_get.add_argument("--name", help="Override inferred program name.")
    p_get.add_argument("--prefer", "--via", dest="prefer", help="Restrict matches to a specific package manager/installer route.")
    p_get.add_argument("-i", "--select", "--interactive", dest="select", action="store_true", help="Always show selection menu before installing.")
    p_get.add_argument("-y", "--yes", "--no-prompt", dest="yes", action="store_true", help="Skip confirmation and install the top ranked match.")
    p_get.add_argument("--limit", type=int, default=8, help="Maximum number of matches to show (default: 8).")
    p_get.add_argument("--dry-run", action="store_true", help="Show matches and preview the install without making changes.")
    p_get.add_argument("--offline", action="store_true", help="Search only local manager caches (skip network registries).")
    p_get.add_argument("--allow-scripts", action="store_true", help="Permit execution of shell installer scripts (.sh).")
    p_get.add_argument("--allow-http", action="store_true", help="Allow insecure http:// URLs for this run.")
    p_get.add_argument("--no-sudo", action="store_true", help="Do not invoke sudo; fail with manual command suggestion instead.")
    p_get.add_argument("--bin-dir", help="Override target symlink/bin directory (default ~/.local/bin).")
    p_get.add_argument("--apps-dir", help="Override AppImage storage directory (default ~/Applications).")
    p_get.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_get.set_defaults(func=_cmd_get)

    # update
    p_upd = sub.add_parser("update", help="Update all tracked installations (default) or best-effort match one by name.")
    p_upd.add_argument("query", nargs="*", help="Optional program name/ID to update individually.")
    p_upd.add_argument("-i", "--select", "--interactive", dest="select", action="store_true", help="Interactively choose tracked installations with checkboxes.")
    p_upd.add_argument("--skip-verify", action="store_true", help="Skip pre-update integrity check (not recommended).")
    p_upd.add_argument("--dry-run", action="store_true", help="Show what would be updated without making changes.")
    p_upd.add_argument("--offline", action="store_true", help="Skip remote update lookups.")
    p_upd.add_argument("--no-sudo", action="store_true", help="Do not invoke sudo.")
    p_upd.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_upd.set_defaults(func=_cmd_update)

    # verify (and aliases)
    p_ver = sub.add_parser("verify", aliases=["check", "integrity", "audit"], help="Verify integrity of all tracked installations (or one matched item).")
    p_ver.add_argument("query", nargs="*", help="Optional program name/ID.")
    p_ver.add_argument("-i", "--select", "--interactive", dest="select", action="store_true", help="Interactively choose tracked installations with checkboxes.")
    p_ver.add_argument("--remote", action="store_true", help="Cross-check upstream release checksums when available.")
    p_ver.add_argument("--strict", action="store_true", help="Exit non-zero on WARN as well as FAIL/MISSING.")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_ver.set_defaults(func=_cmd_verify)

    # ask
    p_ask = sub.add_parser("ask", help="Ask Gemini for software suggestions and install routes.")
    p_ask.add_argument("request", nargs="+", help="Natural-language request for a program type or recommendation.")
    p_ask.add_argument("--model", help=f"Override Gemini model (default: {DEFAULT_GEMINI_MODEL}).")
    p_ask.add_argument("-i", "--install", "--interactive", dest="interactive", action="store_true", help="Open checkbox install picker immediately after results.")
    p_ask.add_argument("-y", "--no-prompt", dest="no_prompt", action="store_true", help="Do not offer follow-up installation prompt.")
    p_ask.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_ask.set_defaults(func=_cmd_ask)

    # auth
    p_auth = sub.add_parser("auth", help="Manage Gemini API key, OAuth login, and default model (interactive when bare).")
    auth_sub = p_auth.add_subparsers(dest="auth_action", required=False)
    auth_sub.add_parser("setup", aliases=["interactive"], help="Interactive Gemini model & authentication wizard.")
    p_ast = auth_sub.add_parser("status", help="Show auth configuration status.")
    p_ast.add_argument("--json", action="store_true")
    p_askey = auth_sub.add_parser("set-key", help="Store a Gemini API key (mode 0600).")
    p_askey.add_argument("key", nargs="?", help="API key (omit to prompt securely without echo).")
    p_alogin = auth_sub.add_parser("login", help="Sign in via Google OAuth2 PKCE browser flow.")
    p_alogin.add_argument("--client-secrets", help="Path to Google OAuth client_secret.json file.")
    p_alogin.add_argument("--project", help="Optional Google Cloud project ID.")
    p_alogin.add_argument("--no-browser", action="store_true", help="Print login URL without opening browser.")
    auth_sub.add_parser("logout", help="Remove stored orbo API key and OAuth tokens.")
    p_amod = auth_sub.add_parser("set-model", help="Set default Gemini model.")
    p_amod.add_argument("model", help="Model ID (e.g., gemini-3.5-flash-lite, gemini-4-hydrogen).")
    p_amode = auth_sub.add_parser("mode", help="Set auth resolution mode.")
    p_amode.add_argument("mode", choices=("auto", "api_key", "oauth", "gcloud"))
    p_auth.set_defaults(func=_cmd_auth)

    # managers
    p_pm = sub.add_parser("managers", aliases=["pm"], help="List, select, enable, disable, or install package managers (interactive when bare).")
    pm_sub = p_pm.add_subparsers(dest="pm_action", required=False)
    pm_sub.add_parser("select", aliases=["toggle"], help="Interactively enable/disable installed managers with checkboxes.")
    p_pml = pm_sub.add_parser("list", help="List package managers and baseline status.")
    p_pml.add_argument("--versions", action="store_true", help="Probe installed tool versions.")
    p_pml.add_argument("--json", action="store_true")
    for act, help_txt in (
        ("enable", "Enable a manager/installer."),
        ("disable", "Disable a manager/installer."),
        ("info", "Show details for a manager/installer."),
    ):
        pp = pm_sub.add_parser(act, help=help_txt)
        pp.add_argument("name", help="Manager name (e.g., apt, flatpak, snap, uv, pipx, brew, npm).")
        if act == "info":
            pp.add_argument("--json", action="store_true")
    p_pmi = pm_sub.add_parser("install", help="Install a supported package manager (interactive picker if name omitted).")
    p_pmi.add_argument("name", nargs="?", help="Manager name to install (omit for checkbox picker).")
    p_pmi.add_argument("--dry-run", action="store_true")
    p_pm.set_defaults(func=_cmd_managers)

    # config
    p_cfg = sub.add_parser("config", help="View or modify persistent orbo configuration (interactive wizard when bare).")
    cfg_sub = p_cfg.add_subparsers(dest="cfg_action", required=False)
    cfg_sub.add_parser("interactive", aliases=["edit", "menu"], help="Open interactive configuration wizard.")
    p_cs = cfg_sub.add_parser("show", help="Show full configuration.")
    p_cs.add_argument("--json", action="store_true")
    p_cp = cfg_sub.add_parser("prompt", help="Enable or disable prompting on equal URL routes.")
    p_cp.add_argument("state", choices=("on", "off"))
    p_cm = cfg_sub.add_parser("model", help="Set default Gemini model.")
    p_cm.add_argument("model")
    p_cg = cfg_sub.add_parser("get", help="Read one configuration value.")
    p_cg.add_argument("key")
    p_cset = cfg_sub.add_parser("set", help="Set one configuration value.")
    p_cset.add_argument("key")
    p_cset.add_argument("value")
    cfg_sub.add_parser("reset", help="Reset config to defaults.")
    p_cfg.set_defaults(func=_cmd_config)

    # list / info / remove / path / doctor
    p_ls = sub.add_parser("list", aliases=["ls"], help="List all installations tracked by orbo.")
    p_ls.add_argument("--json", action="store_true")
    p_ls.set_defaults(func=_cmd_list)

    p_info = sub.add_parser("info", help="Show full details and history for a tracked installation.")
    p_info.add_argument("query", nargs="*")
    p_info.add_argument("-i", "--select", "--interactive", dest="select", action="store_true", help="Interactively choose an installation to inspect.")
    p_info.add_argument("--json", action="store_true")
    p_info.set_defaults(func=_cmd_info)

    p_rm = sub.add_parser("remove", aliases=["uninstall"], help="Uninstall and unregister tracked installation(s).")
    p_rm.add_argument("query", nargs="*")
    p_rm.add_argument("-i", "--select", "--interactive", dest="select", action="store_true", help="Interactively choose installation(s) with checkboxes.")
    p_rm.add_argument("-y", "--yes", action="store_true", help="Skip interactive confirmation prompt.")
    p_rm.add_argument("--dry-run", action="store_true")
    p_rm.add_argument("--no-sudo", action="store_true")
    p_rm.add_argument("--json", action="store_true")
    p_rm.set_defaults(func=_cmd_remove)

    p_path = sub.add_parser("path", aliases=["ensure-path"], help="Check or add orbo's bin dir to PATH.")
    p_path.add_argument("--ensure", action="store_true", help="Idempotently add bin dir to shell profile.")
    p_path.add_argument("--dry-run", action="store_true")
    p_path.set_defaults(func=_cmd_path)

    p_doc = sub.add_parser("doctor", help="Inspect orbo environment, managers, PATH, and auth status.")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    # containers (optional Podman / Docker / Kubernetes support)
    p_cnt = sub.add_parser("containers", aliases=["container"], help="Optional container build/deploy support (Podman, Docker, Kubernetes).")
    cnt_sub = p_cnt.add_subparsers(dest="c_action", required=False)
    cnt_sub.add_parser("setup", aliases=["interactive", "config"], help="Open interactive container settings menu.")
    p_cst = cnt_sub.add_parser("status", help="Show container config and detected runtimes.")
    p_cst.add_argument("--json", action="store_true")
    cnt_sub.add_parser("enable", help="Enable optional container build/deploy offers.")
    cnt_sub.add_parser("disable", help="Disable optional container build/deploy offers.")
    p_crt = cnt_sub.add_parser("runtime", help="Set preferred container runtime.")
    p_crt.add_argument("runtime", choices=("auto", "podman", "docker", "kubernetes", "k8s"))
    p_cbld = cnt_sub.add_parser("build", help="Build a Containerfile/Dockerfile/Compose or apply a K8s manifest/Helm chart.")
    p_cbld.add_argument("target", help="Path to Dockerfile, Containerfile, compose file, K8s manifest, kustomize dir, or Helm chart.")
    p_cbld.add_argument("--runtime", "--prefer", "--via", dest="runtime", choices=("podman", "docker", "kubernetes", "k8s"))
    p_cbld.add_argument("--name", help="Override tracked name / Helm release name.")
    p_cbld.add_argument("--tag", help="Container image tag (e.g., localhost/myapp:dev).")
    p_cbld.add_argument("--namespace", help="Kubernetes namespace.")
    p_cbld.add_argument("--context", dest="kube_context", help="Kubernetes context override.")
    p_cbld.add_argument("--dry-run", action="store_true")
    p_cbld.add_argument("-y", "--yes", "--no-prompt", dest="yes", action="store_true")
    p_cbld.add_argument("--json", action="store_true")
    p_cnt.set_defaults(func=_cmd_containers)

    return parser


def _looks_like_direct_install(argv: list[str]) -> bool:
    """Return True if argv should be rewritten to `install ...` for `orbo <path|url>`."""
    if not argv:
        return False
    # Inspect the first non-flag token (skipping flag values for value-taking flags)
    value_flags = {"--name", "--prefer", "--via", "--on-tie", "--bin-dir", "--apps-dir", "--tag", "--namespace", "--context"}
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok in {"-h", "--help", "--version"}:
            return False
        if tok in value_flags:
            idx += 2
            continue
        if any(tok.startswith(f + "=") for f in value_flags):
            idx += 1
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return tok not in SUBCOMMANDS
    return False


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        build_parser().print_help()
        return 0
    if _looks_like_direct_install(args_list):
        args_list = ["install", *args_list]
    parser = build_parser()
    try:
        parsed = parser.parse_args(args_list)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    func = getattr(parsed, "func", None)
    if func is None:
        parser.print_help()
        return 0
    return int(func(parsed))
