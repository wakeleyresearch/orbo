"""Command-line interface for orbo."""

from __future__ import annotations

import argparse
import concurrent.futures
import getpass
import json
import re
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .ai import (
    ask_gemini,
    auth_status_summary,
    clear_auth,
    debug_with_gemini,
    run_oauth_login,
    save_api_key,
    split_ask_queries,
)
from .config import (
    AppPaths,
    Config,
    DEFAULT_GEMINI_MODEL,
    HOOK_SPECS,
    default_hooks_dict,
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
from .detect import detect_local_file
from .hooks import (
    apply_repair_actions,
    build_install_target_summary,
    gather_system_packages,
    generate_custom_hook_with_gemini,
    record_to_system_package,
    run_custom_hooks_for_event,
    run_hook_get_auto_select,
    run_hook_package_audit,
    run_hook_warn_untrusted,
)
from .installers import install_route, install_target, remove_tracked_install
from .interactive import (
    extract_install_target_from_rec,
    pick_ask_recommendations,
    pick_installs,
    pick_package_match,
    pick_repairs,
    run_interactive_auth_setup,
    run_interactive_config,
    run_interactive_container_settings,
    run_interactive_debug_menu,
    run_interactive_hooks_settings,
    run_interactive_managers_install,
    run_interactive_managers_select,
    run_interactive_self_install,
)
from .integrity import verify_all
from .managers import (
    MANAGER_SPECS,
    execute_self_install,
    get_manager_status,
    get_self_install_overview,
    install_manager,
    list_managers,
    resolve_manager_alias,
)
from .output import (
    bold,
    format_ask_result,
    format_custom_hook_draft,
    format_custom_hook_results,
    format_debug_result,
    format_hooks_status,
    format_install_list,
    format_install_result,
    format_managers,
    format_package_audit,
    format_package_matches,
    format_repair_outcomes,
    format_retained_logs,
    format_self_install_results,
    format_system_package_list,
    format_trust_check,
    format_update_results,
    format_verification_report,
    green,
    print_json,
    prompt_confirm,
    prompt_tie_choice,
    red,
    yellow,
)
from .pathmgr import (
    ensure_bin_dir_in_path,
    ensure_path_entries,
    is_in_path,
    shell_env_for_manager,
)
from .progress import (
    InstallSession,
    clear_retained_logs,
    latest_debug_log_path,
    list_retained_logs,
    read_log_tail,
)
from .registry import Registry
from .search import search_packages
from .tui import is_interactive, prompt_confirm_choice
from .updater import resolve_update_target, self_update_orbo, update_installs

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
    "hooks",
    "hook",
    "self-install",
    "self_install",
    "config",
    "list",
    "ls",
    "info",
    "remove",
    "uninstall",
    "path",
    "ensure-path",
    "doctor",
    "debug",
}


def split_get_queries(tokens: list[str]) -> list[str]:
    """Parse `orbo get` arguments into one or more distinct package queries.

    Each whitespace-separated CLI arg is treated as a separate program
    (`orbo get ripgrep bat fd`), while quoted multi-word names (`orbo get "visual studio code"`)
    and scoped npm packages (`@scope/cli`) remain intact.
    """
    sep_tokens = {"/", "//", ",", ";"}
    queries: list[str] = []
    spaced_slash_re = re.compile(r"\s+(?://|/)\s+")
    for raw in tokens:
        tok = raw.strip()
        if not tok or tok in sep_tokens:
            continue
        for chunk in spaced_slash_re.split(tok):
            for part in chunk.split(","):
                cleaned = part.strip(" ;").strip()
                if cleaned:
                    queries.append(cleaned)
    return queries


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
    parser.add_argument("--exact-version", "--pin", dest="exact_version", action="store_true", help="Pin the exact version specified in a URL/package instead of resolving latest.")
    parser.add_argument("--no-auto-update", dest="no_auto_update", action="store_true", help="Skip automatic updates of outdated orbo-managed runtimes for this run.")
    parser.add_argument("--no-hooks", dest="no_hooks", action="store_true", help="Skip configured Gemini Lite / inventory hooks for this run.")
    parser.add_argument("--allow-untrusted", dest="allow_untrusted", action="store_true", help="Proceed even if the `warn_untrusted` hook flags an install as untrusted.")
    parser.add_argument("--container", action="store_true", help="Allow container build/apply (Dockerfile, Compose, K8s, Helm) for this run even if offer_containers is off.")
    parser.add_argument("--tag", help="Container image tag when building a Containerfile/Dockerfile (e.g., localhost/myapp:dev).")
    parser.add_argument("--namespace", help="Kubernetes namespace when applying manifests or Helm charts.")
    parser.add_argument("--context", dest="kube_context", help="Kubernetes context override.")
    parser.add_argument("--bin-dir", help="Override target symlink/bin directory (default ~/.local/bin).")
    parser.add_argument("--apps-dir", help="Override AppImage storage directory (default ~/Applications).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")


def _run_trust_guard(
    target_summary: dict[str, object],
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool,
    assume_yes: bool,
    allow_untrusted: bool,
    json_mode: bool,
    suppress_output: bool = False,
) -> tuple[bool, Any]:
    """Run `warn_untrusted` hook if enabled. Returns `(should_continue, TrustCheckResult | None)`."""
    trust = run_hook_warn_untrusted(target_summary, paths, config)
    if not json_mode and not suppress_output:
        print(format_trust_check(trust))
    if not trust.ok or trust.trust_level == "trusted" or dry_run:
        return True, trust
    if allow_untrusted:
        return True, trust
    if is_interactive() and not json_mode and not suppress_output:
        confirmed = prompt_confirm_choice(
            f"Proceed anyway with this {trust.trust_level} install (score {trust.score}/5)?",
            default=False,
        )
        if not confirmed:
            print("Cancelled.")
            return False, trust
        return True, trust
    if trust.trust_level == "caution" and assume_yes:
        return True, trust
    if not suppress_output:
        if json_mode:
            print_json({
                "ok": False,
                "blocked_by_hook": "warn_untrusted",
                "trust_check": trust.to_dict(),
                "reason": f"Install flagged as '{trust.trust_level}' (score {trust.score}/5) by Gemini Lite trust hook.",
                "suggestion": "Inspect the source carefully, or pass `--allow-untrusted` (or `--no-hooks`) to override.",
            })
        else:
            print(f"{red('[BLOCKED]')} Refusing {trust.trust_level} install without confirmation.")
            print("  Suggestion: Inspect the source carefully, or pass `--allow-untrusted` (or `--no-hooks`) to override.")
    return False, trust


def _dispatch_custom_hooks(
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

    raw_targets = args.targets if isinstance(args.targets, list) else [args.targets]
    targets = [t.strip() for t in raw_targets if t and t.strip()]
    if not targets:
        print(f"{red('[FAILED]')} No installation target provided.")
        return 1

    tie_cb = prompt_tie_choice if (sys.stdin.isatty() and not args.no_prompt and not args.json) else None
    confirm_cb = prompt_confirm if (sys.stdin.isatty() and not args.no_prompt and not args.json) else None

    def _pick_rt(choices: list[str]) -> str | None:
        from .tui import SelectOption, select_one

        return select_one(
            "Choose container runtime:",
            [SelectOption(value=r, label=r) for r in choices],
            default_index=0,
        )

    multi = len(targets) > 1
    results_payload: list[dict[str, Any]] = []
    all_ok = True
    session_label = targets[0] if not multi else f"{len(targets)} targets ({', '.join(targets[:3])})"

    with InstallSession(
        action="install",
        label=session_label,
        paths=paths,
        config=config,
        total_items=len(targets),
        json_mode=args.json,
        dry_run=args.dry_run,
    ) as session:
        for idx, tgt in enumerate(targets, start=1):
            session.start_item(idx, len(targets), Path(tgt).name if "://" not in tgt else tgt)
            install_summary: dict[str, Any] | None = None
            need_pre_summary = (not args.no_hooks) and (
                (config.hook_enabled("warn_untrusted") and not args.offline)
                or any(hk.enabled and hk.event == "pre_install" for hk in config.custom_hooks)
            )
            if need_pre_summary:
                det = None
                if not tgt.startswith(("http://", "https://", "file://")):
                    try:
                        det = detect_local_file(tgt)
                    except FileNotFoundError:
                        det = None
                install_summary = build_install_target_summary(tgt, detected=det, source_url=tgt if "://" in tgt else None)

            if config.hook_enabled("warn_untrusted") and not args.no_hooks and not args.offline and install_summary is not None:
                proceed, _trust = _run_trust_guard(
                    install_summary,
                    paths,
                    config,
                    dry_run=args.dry_run,
                    assume_yes=args.no_prompt,
                    allow_untrusted=args.allow_untrusted,
                    json_mode=args.json,
                    suppress_output=(args.json and multi),
                )
                if not proceed:
                    all_ok = False
                    session.finish_item(tgt, ok=False, summary="blocked by trust guard")
                    if not multi:
                        session.finalize(ok=False, summary="blocked by warn_untrusted")
                        return 1
                    results_payload.append({"target": tgt, "ok": False, "reason": "Blocked by warn_untrusted hook."})
                    continue

            custom_pre: list[Any] = []
            if not args.no_hooks and install_summary is not None:
                proceed_c, custom_pre = _dispatch_custom_hooks(
                    "pre_install",
                    install_summary,
                    paths,
                    config,
                    dry_run=args.dry_run,
                    offline=args.offline,
                    assume_yes=args.no_prompt,
                    json_mode=args.json,
                    suppress_output=(args.json and multi),
                )
                if not proceed_c:
                    all_ok = False
                    session.finish_item(tgt, ok=False, summary="blocked by custom hook")
                    if not multi:
                        session.finalize(ok=False, summary="blocked by pre_install hook")
                        return 1
                    results_payload.append({"target": tgt, "ok": False, "reason": "Blocked by custom pre_install hook."})
                    continue

            result = install_target(
                tgt,
                paths,
                config,
                registry,
                name_override=(args.name if not multi else None),
                prefer=args.prefer,
                prompt_on_tie=prompt_on_tie,
                on_tie=args.on_tie,
                dry_run=args.dry_run,
                offline=args.offline,
                allow_scripts=args.allow_scripts,
                no_sudo=args.no_sudo,
                exact_version=args.exact_version,
                no_auto_update=args.no_auto_update,
                tie_prompter=tie_cb,
                confirm_prompter=confirm_cb,
                enable_containers=args.container,
                image_tag=args.tag,
                kube_namespace=args.namespace,
                kube_context=args.kube_context,
                assume_yes=args.no_prompt,
                runtime_prompter=_pick_rt if (is_interactive() and not args.no_prompt and not args.json) else None,
            )
            session.finish_item(result.name or tgt, ok=result.ok, summary=result.message if result.ok else (result.reason or "failed"))
            if not result.ok:
                all_ok = False

            custom_post: list[Any] = []
            if not args.no_hooks:
                _, custom_post = _dispatch_custom_hooks(
                    "post_install",
                    {
                        "target": tgt,
                        "name": result.name,
                        "manager": result.manager,
                        "version": result.version,
                        "ok": result.ok,
                        "install_path": result.install_path,
                        "bin_paths": result.bin_paths,
                        "message": result.message,
                        "reason": result.reason,
                    },
                    paths,
                    config,
                    dry_run=args.dry_run,
                    offline=args.offline,
                    assume_yes=args.no_prompt,
                    json_mode=args.json,
                )

            item_dict = result.to_dict()
            if custom_pre or custom_post:
                item_dict["custom_hooks"] = [r.to_dict() for r in (*custom_pre, *custom_post)]
            results_payload.append(item_dict)

            if not args.json:
                if multi:
                    print(bold(f"\n[{idx}/{len(targets)}] {tgt}"))
                print(format_install_result(result))

        session.finalize(ok=all_ok, summary=f"{sum(1 for r in results_payload if r.get('ok'))}/{len(targets)} succeeded")

    if args.json:
        if not multi:
            print_json(results_payload[0])
        else:
            print_json({"ok": all_ok, "multi": True, "targets": targets, "results": results_payload})
    elif not all_ok and not args.dry_run:
        print("  Tip: Run `orbo debug` to diagnose this failure with Gemini (or `orbo debug --show` to inspect the log).")
    return 0 if all_ok else 1


def _cmd_get_multi(
    queries: list[str],
    args: argparse.Namespace,
    paths: AppPaths,
    config: Config,
    registry: Registry,
) -> int:
    """Multi-package `orbo get program1 program2 ...` with per-program pages (unless Gemini auto-select is ON)."""
    total_q = len(queries)
    if not args.json:
        sys.stderr.write(f"[orbo] Searching {total_q} packages in parallel: {', '.join(queries)}…\n")
        sys.stderr.flush()

    search_results: dict[int, tuple[str, list[Any], list[str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, total_q)) as pool:
        fut_map = {
            pool.submit(
                search_packages,
                q,
                config,
                prefer=args.prefer,
                offline=args.offline,
                limit=args.limit,
            ): (idx, q)
            for idx, q in enumerate(queries)
        }
        for fut in concurrent.futures.as_completed(fut_map):
            idx, q = fut_map[fut]
            try:
                m, w = fut.result()
            except Exception as exc:
                m, w = [], [f"Search failed for '{q}': {exc}"]
            search_results[idx] = (q, m, w)

    ordered_searches = [search_results[i] for i in range(total_q)]

    # Phase 2: Selection per program (Gemini auto-select when enabled, else own selection page per program)
    plan: list[dict[str, Any]] = []
    needs_confirm_queries: list[dict[str, Any]] = []

    for idx, (q, matches, warnings) in enumerate(ordered_searches, start=1):
        if not matches:
            plan.append({
                "query": q,
                "status": "not_found",
                "ok": False,
                "matches": [],
                "warnings": warnings,
                "reason": f"No matching packages found for '{q}'.",
            })
            if not args.json:
                print(bold(f"\n=== [{idx}/{total_q}] {q} ==="))
                print(format_package_matches(q, [], warnings))
            continue

        auto_sel_result = None
        auto_selected = False
        chosen = matches[0]
        if config.hook_enabled("get_auto_select") and not args.no_hooks and not args.offline:
            auto_sel_result = run_hook_get_auto_select(q, matches, paths, config)
            if auto_sel_result.ok and auto_sel_result.selected_index is not None:
                chosen = matches[auto_sel_result.selected_index]
                if not args.json:
                    off_tag = "official" if auto_sel_result.official else "unofficial"
                    print(
                        f"{green(f'[{idx}/{total_q} HOOK:get_auto_select]')} ({auto_sel_result.model}, {off_tag}, "
                        f"confidence={auto_sel_result.confidence}) '{q}' -> {bold(chosen.route.label)}"
                    )
                    if auto_sel_result.reason:
                        print(f"  Reason: {auto_sel_result.reason}")
                if auto_sel_result.confidence in {"high", "medium"} and auto_sel_result.official:
                    auto_selected = True
            elif not args.json:
                if auto_sel_result.error:
                    print(f"{yellow(f'[{idx}/{total_q} HOOK:WARN]')} Gemini Lite get_auto_select skipped for '{q}': {auto_sel_result.error}")
                else:
                    print(f"{yellow(f'[{idx}/{total_q} HOOK:get_auto_select]')} No clearly official candidate auto-selected for '{q}': {auto_sel_result.reason}")

        if args.dry_run or args.yes or (auto_selected and not args.select):
            plan.append({
                "query": q,
                "status": "selected",
                "chosen": chosen,
                "matches": matches,
                "warnings": warnings,
                "auto_sel": auto_sel_result,
            })
        elif is_interactive() and not args.json:
            print(bold(f"\n=== [{idx}/{total_q}] Package options for '{q}' ==="))
            print(format_package_matches(q, matches, warnings))
            print()
            if len(matches) == 1 and not args.select:
                ver = f" ({chosen.route.version})" if chosen.route.version else ""
                sudo_note = " [requires sudo]" if chosen.route.requires_sudo else ""
                details = chosen.description or (chosen.source_url or chosen.route.target)
                confirmed = prompt_confirm_choice(
                    f"[{idx}/{total_q}] Install {chosen.route.label}{ver}{sudo_note}?",
                    default=True,
                    details=details,
                )
                if not confirmed:
                    print(f"Skipped '{q}'.")
                    plan.append({"query": q, "status": "skipped", "ok": True, "matches": matches, "warnings": warnings})
                    continue
                picked = chosen
            else:
                picked = pick_package_match(matches, q, page_label=f"[{idx}/{total_q}]", allow_skip=True)
                if picked is None:
                    print(f"Skipped '{q}'.")
                    plan.append({"query": q, "status": "skipped", "ok": True, "matches": matches, "warnings": warnings})
                    continue
            plan.append({
                "query": q,
                "status": "selected",
                "chosen": picked,
                "matches": matches,
                "warnings": warnings,
                "auto_sel": auto_sel_result,
            })
        else:
            needs_confirm_queries.append({
                "query": q,
                "best_match": chosen.to_dict(),
                "matches": [m.to_dict() for m in matches],
                "warnings": warnings,
            })

    if needs_confirm_queries:
        cmd_hint = f"orbo get {' '.join(queries)} --yes"
        if args.json:
            print_json({
                "ok": False,
                "multi": True,
                "needs_confirmation": True,
                "queries": queries,
                "pending": needs_confirm_queries,
                "reason": "Confirmation required before installing multiple packages in non-interactive mode.",
                "suggestion": f"Confirm by re-running: `{cmd_hint}` (or enable `get_auto_select` hook).",
            })
        else:
            for idx, (q, matches, warnings) in enumerate(ordered_searches, start=1):
                print(bold(f"\n=== [{idx}/{total_q}] {q} ==="))
                print(format_package_matches(q, matches, warnings))
            print()
            print(f"{yellow('[CONFIRM]')} Refusing to install without confirmation in non-interactive mode.")
            print(f"  Suggestion: {cmd_hint}")
        return 1

    # Phase 3: Execute all selected installs inside a unified InstallSession (progress + ETA + log)
    to_install = [item for item in plan if item["status"] == "selected"]
    final_results: list[dict[str, Any]] = []
    all_ok = True

    if not to_install:
        for item in plan:
            q = item["query"]
            if item["status"] == "not_found":
                all_ok = False
                final_results.append({
                    "ok": False,
                    "query": q,
                    "status": "not_found",
                    "reason": item["reason"],
                    "warnings": item["warnings"],
                })
            elif item["status"] == "skipped":
                final_results.append({"ok": True, "query": q, "status": "skipped"})
        if args.json:
            print_json({"ok": all_ok, "multi": True, "dry_run": args.dry_run, "queries": queries, "results": final_results})
        else:
            skip_cnt = sum(1 for r in final_results if r.get("status") == "skipped")
            fail_cnt = sum(1 for r in final_results if not r.get("ok"))
            print(bold(f"\nMulti-get summary ({total_q} requested): ") + f"0 ok, {yellow(str(skip_cnt))} skipped, {red(str(fail_cnt))} failed")
        return 0 if all_ok else 1

    with InstallSession(
        action="get",
        label=", ".join(queries),
        paths=paths,
        config=config,
        total_items=max(1, len(to_install)),
        json_mode=args.json,
        dry_run=args.dry_run,
    ) as session:
        install_idx = 0
        for item in plan:
            q = item["query"]
            if item["status"] == "not_found":
                all_ok = False
                final_results.append({
                    "ok": False,
                    "query": q,
                    "status": "not_found",
                    "reason": item["reason"],
                    "warnings": item["warnings"],
                })
                continue
            if item["status"] == "skipped":
                final_results.append({
                    "ok": True,
                    "query": q,
                    "status": "skipped",
                })
                continue

            install_idx += 1
            chosen = item["chosen"]
            matches = item["matches"]
            warnings = item["warnings"]
            auto_sel_result = item["auto_sel"]
            session.start_item(install_idx, len(to_install), f"{q} ({chosen.route.manager})")

            trust_res = None
            get_summary = build_install_target_summary(
                chosen.route.target,
                route=chosen.route,
                source_url=chosen.source_url,
                description=chosen.description,
                verified=chosen.verified,
            )
            get_summary["query"] = q
            if config.hook_enabled("warn_untrusted") and not args.no_hooks and not args.offline:
                proceed, trust_res = _run_trust_guard(
                    get_summary,
                    paths,
                    config,
                    dry_run=args.dry_run,
                    assume_yes=args.yes,
                    allow_untrusted=args.allow_untrusted,
                    json_mode=args.json,
                    suppress_output=args.json,
                )
                if not proceed and not args.dry_run:
                    all_ok = False
                    session.finish_item(q, ok=False, summary="blocked by trust guard")
                    final_results.append({
                        "ok": False,
                        "query": q,
                        "selected": chosen.to_dict(),
                        "blocked_by_hook": "warn_untrusted",
                        "hook_trust_check": trust_res.to_dict() if trust_res else None,
                    })
                    continue

            custom_pre: list[Any] = []
            if not args.no_hooks and not args.dry_run:
                proceed_c, custom_pre = _dispatch_custom_hooks(
                    "pre_get",
                    get_summary,
                    paths,
                    config,
                    dry_run=False,
                    offline=args.offline,
                    assume_yes=args.yes,
                    json_mode=args.json,
                    suppress_output=args.json,
                )
                if not proceed_c:
                    all_ok = False
                    session.finish_item(q, ok=False, summary="blocked by pre_get hook")
                    final_results.append({
                        "ok": False,
                        "query": q,
                        "selected": chosen.to_dict(),
                        "blocked_by_custom_hook": True,
                        "custom_hooks": [r.to_dict() for r in custom_pre],
                    })
                    continue

            confirm_cb = prompt_confirm if (is_interactive() and not args.yes and not args.json and not args.dry_run) else None
            inst_res = install_route(
                chosen.route,
                paths,
                config,
                registry,
                source_url=chosen.source_url,
                name_override=None,
                dry_run=args.dry_run,
                allow_scripts=args.allow_scripts,
                no_sudo=args.no_sudo,
                no_auto_update=args.no_auto_update,
                offline=args.offline,
                confirm_prompter=confirm_cb,
                candidates=[m.route for m in matches],
                warnings=warnings,
            )
            session.finish_item(q, ok=inst_res.ok, summary=inst_res.message if inst_res.ok else (inst_res.reason or "failed"))
            if not inst_res.ok:
                all_ok = False

            custom_post: list[Any] = []
            if not args.no_hooks and not args.dry_run:
                _, custom_post = _dispatch_custom_hooks(
                    "post_get",
                    {
                        "query": q,
                        "target": chosen.route.target,
                        "name": inst_res.name,
                        "manager": inst_res.manager,
                        "version": inst_res.version,
                        "ok": inst_res.ok,
                        "install_path": inst_res.install_path,
                        "bin_paths": inst_res.bin_paths,
                        "message": inst_res.message,
                        "reason": inst_res.reason,
                    },
                    paths,
                    config,
                    dry_run=False,
                    offline=args.offline,
                    assume_yes=args.yes,
                    json_mode=args.json,
                )

            entry: dict[str, Any] = {
                "ok": inst_res.ok,
                "query": q,
                "dry_run": args.dry_run,
                "selected": chosen.to_dict(),
                "matches": [m.to_dict() for m in matches],
                "result": inst_res.to_dict(),
            }
            if auto_sel_result is not None:
                entry["hook_auto_select"] = auto_sel_result.to_dict()
            if trust_res is not None:
                entry["hook_trust_check"] = trust_res.to_dict()
            if custom_pre or custom_post:
                entry["custom_hooks"] = [r.to_dict() for r in (*custom_pre, *custom_post)]
            final_results.append(entry)

            if not args.json:
                print(bold(f"\n[{install_idx}/{len(to_install)}] {q}:"))
                print(format_install_result(inst_res))

        ok_cnt = sum(1 for r in final_results if r.get("ok") and r.get("status") != "skipped")
        skip_cnt = sum(1 for r in final_results if r.get("status") == "skipped")
        fail_cnt = sum(1 for r in final_results if not r.get("ok"))
        session.finalize(ok=all_ok, summary=f"{ok_cnt} installed, {skip_cnt} skipped, {fail_cnt} failed")

    if args.json:
        print_json({"ok": all_ok, "multi": True, "dry_run": args.dry_run, "queries": queries, "results": final_results})
    else:
        ok_cnt = sum(1 for r in final_results if r.get("ok") and r.get("status") != "skipped")
        skip_cnt = sum(1 for r in final_results if r.get("status") == "skipped")
        fail_cnt = sum(1 for r in final_results if not r.get("ok"))
        print(bold(f"\nMulti-get summary ({total_q} requested): ") + f"{green(str(ok_cnt))} ok, {yellow(str(skip_cnt))} skipped, {red(str(fail_cnt))} failed")
        if fail_cnt and not args.dry_run:
            print("  Tip: Run `orbo debug` to diagnose failures with Gemini.")
    return 0 if all_ok else 1


def _cmd_get(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime(bin_dir_override=args.bin_dir, apps_dir_override=args.apps_dir)
    if args.allow_http:
        config.allow_http_download = True
    queries = split_get_queries(args.pkg)
    if not queries:
        print(f"{red('[FAILED]')} Package name cannot be empty.")
        print("  Suggestion: Run `orbo get <pkg-name>`, e.g., `orbo get obsidian` or `orbo get ripgrep bat fd`.")
        return 1
    if len(queries) > 1:
        return _cmd_get_multi(queries, args, paths, config, registry)
    query = queries[0]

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

    auto_sel_result = None
    auto_selected_by_hook = False
    chosen = matches[0]
    if config.hook_enabled("get_auto_select") and not args.no_hooks and not args.offline:
        auto_sel_result = run_hook_get_auto_select(query, matches, paths, config)
        if auto_sel_result.ok and auto_sel_result.selected_index is not None:
            chosen = matches[auto_sel_result.selected_index]
            if not args.json:
                off_tag = "official" if auto_sel_result.official else "unofficial"
                print(
                    f"{green('[HOOK:get_auto_select]')} ({auto_sel_result.model}, {off_tag}, "
                    f"confidence={auto_sel_result.confidence}) selected: {bold(chosen.route.label)}"
                )
                if auto_sel_result.reason:
                    print(f"  Reason: {auto_sel_result.reason}")
                for w in auto_sel_result.warnings:
                    print(f"  {yellow('Note:')} {w}")
            if auto_sel_result.confidence in {"high", "medium"} and auto_sel_result.official:
                auto_selected_by_hook = True
        elif not args.json:
            if auto_sel_result.error:
                print(f"{yellow('[HOOK:WARN]')} Gemini Lite get_auto_select skipped: {auto_sel_result.error}")
            else:
                print(f"{yellow('[HOOK:get_auto_select]')} No clearly official candidate auto-selected: {auto_sel_result.reason}")

    if args.dry_run:
        trust_res = None
        if config.hook_enabled("warn_untrusted") and not args.no_hooks and not args.offline:
            summary = build_install_target_summary(
                chosen.route.target,
                route=chosen.route,
                source_url=chosen.source_url,
                description=chosen.description,
                verified=chosen.verified,
            )
            _, trust_res = _run_trust_guard(
                summary, paths, config, dry_run=True, assume_yes=args.yes, allow_untrusted=args.allow_untrusted, json_mode=args.json,
            )
        inst_res = install_route(
            chosen.route,
            paths,
            config,
            registry,
            source_url=chosen.source_url,
            name_override=args.name,
            dry_run=True,
            allow_scripts=args.allow_scripts,
            no_sudo=args.no_sudo,
            candidates=[m.route for m in matches],
            warnings=warnings,
        )
        if args.json:
            payload: dict[str, object] = {
                "ok": inst_res.ok,
                "query": query,
                "dry_run": True,
                "selected": chosen.to_dict(),
                "matches": [m.to_dict() for m in matches],
                "warnings": warnings,
                "result": inst_res.to_dict(),
            }
            if auto_sel_result is not None:
                payload["hook_auto_select"] = auto_sel_result.to_dict()
            if trust_res is not None:
                payload["hook_trust_check"] = trust_res.to_dict()
            print_json(payload)
        else:
            print(format_package_matches(query, matches, warnings))
            print()
            print(format_install_result(inst_res))
        return 0 if inst_res.ok else 1

    if args.yes or (auto_selected_by_hook and not args.select):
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

    trust_res = None
    get_summary = build_install_target_summary(
        chosen.route.target,
        route=chosen.route,
        source_url=chosen.source_url,
        description=chosen.description,
        verified=chosen.verified,
    )
    get_summary["query"] = query
    if config.hook_enabled("warn_untrusted") and not args.no_hooks and not args.offline:
        proceed, trust_res = _run_trust_guard(
            get_summary,
            paths,
            config,
            dry_run=False,
            assume_yes=args.yes,
            allow_untrusted=args.allow_untrusted,
            json_mode=args.json,
        )
        if not proceed:
            return 1

    custom_pre: list[Any] = []
    if not args.no_hooks:
        proceed_c, custom_pre = _dispatch_custom_hooks(
            "pre_get",
            get_summary,
            paths,
            config,
            dry_run=False,
            offline=args.offline,
            assume_yes=args.yes,
            json_mode=args.json,
        )
        if not proceed_c:
            return 1

    confirm_cb = prompt_confirm if (is_interactive() and not args.yes and not args.json) else None
    with InstallSession(
        action="get",
        label=query,
        paths=paths,
        config=config,
        total_items=1,
        json_mode=args.json,
        dry_run=False,
    ) as session:
        session.start_item(1, 1, f"{query} ({chosen.route.manager})")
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
            no_auto_update=args.no_auto_update,
            offline=args.offline,
            confirm_prompter=confirm_cb,
            candidates=[m.route for m in matches],
            warnings=warnings,
        )
        session.finish_item(query, ok=inst_res.ok, summary=inst_res.message if inst_res.ok else (inst_res.reason or "failed"))
        session.finalize(ok=inst_res.ok, summary=inst_res.message if inst_res.ok else (inst_res.reason or "failed"))
    custom_post: list[Any] = []
    if not args.no_hooks:
        _, custom_post = _dispatch_custom_hooks(
            "post_get",
            {
                "query": query,
                "target": chosen.route.target,
                "name": inst_res.name,
                "manager": inst_res.manager,
                "version": inst_res.version,
                "ok": inst_res.ok,
                "install_path": inst_res.install_path,
                "bin_paths": inst_res.bin_paths,
                "message": inst_res.message,
                "reason": inst_res.reason,
            },
            paths,
            config,
            dry_run=False,
            offline=args.offline,
            assume_yes=args.yes,
            json_mode=args.json,
        )
    if args.json:
        payload = {
            "ok": inst_res.ok,
            "query": query,
            "selected": chosen.to_dict(),
            "matches": [m.to_dict() for m in matches],
            "result": inst_res.to_dict(),
        }
        if auto_sel_result is not None:
            payload["hook_auto_select"] = auto_sel_result.to_dict()
        if trust_res is not None:
            payload["hook_trust_check"] = trust_res.to_dict()
        if custom_pre or custom_post:
            payload["custom_hooks"] = [r.to_dict() for r in (*custom_pre, *custom_post)]
        print_json(payload)
    else:
        print(format_install_result(inst_res))
        if not inst_res.ok:
            print("  Tip: Run `orbo debug` to diagnose this failure with Gemini (or `orbo debug --show` to inspect the log).")
    return 0 if inst_res.ok else 1


def _cmd_update(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime()
    query = " ".join(args.query).strip() if args.query else None
    match_note: str | None = None

    if query and query.lower() == "self":
        with InstallSession(
            action="update-self",
            label="orbo",
            paths=paths,
            config=config,
            total_items=1,
            json_mode=args.json,
            dry_run=args.dry_run,
        ) as session:
            session.start_item(1, 1, "orbo (self)")
            self_item = self_update_orbo(
                paths,
                config,
                dry_run=args.dry_run,
                offline=args.offline,
                force=args.force,
            )
            ok = self_item.status != "failed"
            session.finish_item("orbo", ok=ok, summary=self_item.status)
            session.finalize(ok=ok, summary=self_item.message or (self_item.reason or self_item.status))
        if args.json:
            print_json({"ok": ok, "self_update": True, "items": [self_item.to_dict()]})
        else:
            print(format_update_results([self_item]))
            if not ok and not args.dry_run:
                print("  Tip: Run `orbo debug` to diagnose this failure with Gemini.")
        return 0 if ok else 1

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
            if query and query.lower() == "orbo" and not resolution.ambiguous:
                with InstallSession(
                    action="update-self",
                    label="orbo",
                    paths=paths,
                    config=config,
                    total_items=1,
                    json_mode=args.json,
                    dry_run=args.dry_run,
                ) as session:
                    session.start_item(1, 1, "orbo (self)")
                    self_item = self_update_orbo(
                        paths,
                        config,
                        dry_run=args.dry_run,
                        offline=args.offline,
                        force=args.force,
                    )
                    ok = self_item.status != "failed"
                    session.finish_item("orbo", ok=ok, summary=self_item.status)
                    session.finalize(ok=ok, summary=self_item.message or (self_item.reason or self_item.status))
                if args.json:
                    print_json({"ok": ok, "self_update": True, "items": [self_item.to_dict()]})
                else:
                    print(format_update_results([self_item]))
                return 0 if ok else 1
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

    audit_report = None
    repair_outcomes = []
    if config.hook_enabled("update_audit") and not args.no_hooks and not args.offline and selected:
        sys_pkgs = [record_to_system_package(r) for r in selected]
        audit_report = run_hook_package_audit(
            sys_pkgs,
            paths,
            config,
            registry,
            mode="update",
            include_repairs=True,
        )
        if not args.json:
            print(format_package_audit(audit_report))
            print()
        if audit_report.repairs:
            if args.dry_run:
                repair_outcomes = apply_repair_actions(
                    audit_report.repairs, paths, config, registry, dry_run=True, no_sudo=args.no_sudo,
                )
            elif is_interactive() and not args.json:
                picked_repairs = pick_repairs(
                    audit_report.repairs,
                    title="Apply broken-updater & hook repairs before updating?",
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
            if repair_outcomes:
                if not args.json:
                    print(format_repair_outcomes(repair_outcomes))
                    print()
                if not args.dry_run:
                    # Refresh records from registry so repaired updaters are used immediately
                    refreshed = []
                    for old_rec in selected:
                        latest_rec = registry.get_install(old_rec.id)
                        if latest_rec is not None:
                            refreshed.append(latest_rec)
                    selected = refreshed

    custom_pre: list[Any] = []
    if not args.no_hooks and selected:
        proceed_c, custom_pre = _dispatch_custom_hooks(
            "pre_update",
            {
                "query": query or "all",
                "packages": [
                    {"id": r.id, "name": r.name, "manager": r.manager, "version": r.version, "source_url": r.source_url}
                    for r in selected
                ],
            },
            paths,
            config,
            dry_run=args.dry_run,
            offline=args.offline,
            assume_yes=args.yes,
            json_mode=args.json,
        )
        if not proceed_c:
            return 1

    if args.skip_verify and not args.json:
        print(yellow("[WARNING] Skipping pre-update integrity verification (--skip-verify)."))

    with InstallSession(
        action="update",
        label=query or f"{len(selected)} packages",
        paths=paths,
        config=config,
        total_items=max(1, len(selected)),
        json_mode=args.json,
        dry_run=args.dry_run,
    ) as session:
        items = update_installs(
            selected,
            paths,
            config,
            registry,
            skip_verify=args.skip_verify,
            dry_run=args.dry_run,
            offline=args.offline,
            no_sudo=args.no_sudo,
            force_unpin=args.force,
        )
        all_ok = all(i.status not in {"failed", "skipped_integrity"} for i in items)
        session.finalize(ok=all_ok, summary=f"{sum(1 for i in items if i.status == 'updated')} updated, {sum(1 for i in items if i.status == 'failed')} failed")
    custom_post: list[Any] = []
    if not args.no_hooks and items:
        _, custom_post = _dispatch_custom_hooks(
            "post_update",
            {
                "query": query or "all",
                "ok": all_ok,
                "items": [i.to_dict() for i in items],
            },
            paths,
            config,
            dry_run=args.dry_run,
            offline=args.offline,
            assume_yes=args.yes,
            json_mode=args.json,
        )
    if args.json:
        upd_payload: dict[str, object] = {
            "ok": all_ok,
            "match_note": match_note,
            "items": [i.to_dict() for i in items],
        }
        if audit_report is not None:
            upd_payload["audit"] = audit_report.to_dict()
        if repair_outcomes:
            upd_payload["repairs"] = [r.to_dict() for r in repair_outcomes]
        if custom_pre or custom_post:
            upd_payload["custom_hooks"] = [r.to_dict() for r in (*custom_pre, *custom_post)]
        print_json(upd_payload)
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
    queries = split_ask_queries(args.request)
    if not queries:
        print(f"{red('[FAILED]')} Ask request cannot be empty.")
        print('  Suggestion: Example: `orbo ask "fast markdown viewer"` or `orbo ask markdown viewer / pdf editor / terminal multiplexer`.')
        return 1

    if len(queries) == 1:
        query = queries[0]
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
                if not picked:
                    return 0
                all_ok = True
                with InstallSession(
                    action="ask-install",
                    label=", ".join(r.name for r, _ in picked),
                    paths=paths,
                    config=config,
                    total_items=len(picked),
                    json_mode=False,
                    dry_run=False,
                ) as session:
                    for idx, (rec, target) in enumerate(picked, start=1):
                        session.start_item(idx, len(picked), rec.name)
                        print(bold(f"\n[{idx}/{len(picked)}] Installing {rec.name} ({target})…"))
                        inst_res = install_target(
                            target,
                            paths,
                            config,
                            registry,
                            tie_prompter=prompt_tie_choice,
                            confirm_prompter=prompt_confirm,
                        )
                        session.finish_item(rec.name, ok=inst_res.ok, summary=inst_res.message if inst_res.ok else (inst_res.reason or "failed"))
                        print(format_install_result(inst_res))
                        if not inst_res.ok:
                            all_ok = False
                    session.finalize(ok=all_ok)
                return 0 if all_ok else 1
        return 0

    # Multi-query `orbo ask program1 / program 2 / program 3`
    total_q = len(queries)
    if not args.json:
        sys.stderr.write(f"[orbo] Running {total_q} Gemini queries in parallel…\n")
        sys.stderr.flush()

    results_by_idx: dict[int, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, total_q)) as pool:
        fut_map = {
            pool.submit(ask_gemini, q, paths, config, model_override=args.model): (idx, q)
            for idx, q in enumerate(queries)
        }
        done_cnt = 0
        for fut in concurrent.futures.as_completed(fut_map):
            idx, q = fut_map[fut]
            results_by_idx[idx] = fut.result()
            done_cnt += 1
            if not args.json:
                sys.stderr.write(f"[orbo] Completed query {done_cnt}/{total_q}: {q}\n")
                sys.stderr.flush()

    ordered_results = [results_by_idx[i] for i in range(total_q)]
    all_ask_ok = all(r.ok for r in ordered_results)

    if args.json:
        print_json({
            "ok": all_ask_ok,
            "multi": True,
            "queries": queries,
            "results": [r.to_dict() for r in ordered_results],
        })
        return 0 if all_ask_ok else 1

    for idx, res in enumerate(ordered_results, start=1):
        print(bold(f"\n=== [{idx}/{total_q}] Query: {res.query} ==="))
        print(format_ask_result(res))

    actionable_pages = [
        (idx, res)
        for idx, res in enumerate(ordered_results, start=1)
        if res.ok and any(extract_install_target_from_rec(r) is not None for r in res.recommendations)
    ]
    if actionable_pages and is_interactive() and not args.no_prompt:
        should_pick = args.interactive or prompt_confirm_choice(
            f"\nSelect recommendations to install across {len(actionable_pages)} query page(s)?",
            default=False,
        )
        if should_pick:
            all_picked: list[tuple[Any, str]] = []
            for idx, res in actionable_pages:
                picked = pick_ask_recommendations(
                    res.recommendations,
                    title=f"[{idx}/{total_q}] Select recommendations for '{res.query}'",
                )
                all_picked.extend(picked)
            if all_picked:
                all_inst_ok = True
                with InstallSession(
                    action="ask-install",
                    label=", ".join(r.name for r, _ in all_picked),
                    paths=paths,
                    config=config,
                    total_items=len(all_picked),
                    json_mode=False,
                    dry_run=False,
                ) as session:
                    for p_idx, (rec, target) in enumerate(all_picked, start=1):
                        session.start_item(p_idx, len(all_picked), rec.name)
                        print(bold(f"\n[{p_idx}/{len(all_picked)}] Installing {rec.name} ({target})…"))
                        inst_res = install_target(
                            target,
                            paths,
                            config,
                            registry,
                            tie_prompter=prompt_tie_choice,
                            confirm_prompter=prompt_confirm,
                        )
                        session.finish_item(rec.name, ok=inst_res.ok, summary=inst_res.message if inst_res.ok else (inst_res.reason or "failed"))
                        print(format_install_result(inst_res))
                        if not inst_res.ok:
                            all_inst_ok = False
                    session.finalize(ok=all_inst_ok)
                return 0 if (all_ask_ok and all_inst_ok) else 1
    return 0 if all_ask_ok else 1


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
            print(f"{green('[OK]')} {msg}")
            return 0
        print(f"{red('[FAILED]')} {msg}")
        if suggestion:
            print(f"  Suggestion: {suggestion}")
        if not args.dry_run:
            print("  Tip: Run `orbo debug` to diagnose this failure with Gemini.")
        return 1

    return 2


def _cmd_self_install(args: argparse.Namespace) -> int:
    if args.include_containers and args.no_containers:
        print(f"{red('[FAILED]')} Cannot combine --include-containers and --no-containers.")
        return 1

    paths, config, _registry = _load_runtime(bin_dir_override=args.bin_dir)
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
    paths, config, registry = _load_runtime()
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
        _, custom_post = _dispatch_custom_hooks(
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


def _cmd_hooks(args: argparse.Namespace) -> int:
    paths, config, _registry = _load_runtime()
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


def _collect_enabled_shell_env(paths: AppPaths, config: Config) -> tuple[list[Path], list]:
    all_dirs: list[Path] = [paths.bin_dir]
    all_hooks = []
    for st in list_managers(config, probe_versions=False, paths=paths):
        if not st.enabled:
            continue
        m_dirs, m_hooks = shell_env_for_manager(st.name, paths, config)
        all_dirs.extend(m_dirs)
        all_hooks.extend(m_hooks)
    return all_dirs, all_hooks


def _cmd_path(args: argparse.Namespace) -> int:
    paths, config, _registry = _load_runtime()
    all_dirs, all_hooks = _collect_enabled_shell_env(paths, config)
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


def _cmd_doctor(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime()
    auth = auth_status_summary(paths, config)
    mgrs = list_managers(config, probe_versions=False)
    enabled_count = sum(1 for m in mgrs if m.enabled)
    on_path = is_in_path(paths.bin_dir)
    all_dirs, _all_hooks = _collect_enabled_shell_env(paths, config)
    missing_mgr_paths = [
        str(d)
        for d in dict.fromkeys(all_dirs)
        if d != paths.bin_dir and not is_in_path(d)
    ]
    tracked_count = len(registry.list_installs())
    hooks_enabled = [k for k, _, _ in HOOK_SPECS if config.hook_enabled(k)]
    custom_hooks_enabled = [hk.id for hk in config.custom_hooks if hk.enabled]
    saved_logs = list_retained_logs(paths)
    summary = {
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
    }
    if args.json:
        print_json(summary)
        return 0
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
    return 0


def _cmd_debug(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime()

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbo",
        description="Install any installable filetype or URL with `orbo <path|url>`, verify integrity, bulk/single update, debug with Gemini, and ask Gemini for software recommendations.",
    )
    parser.add_argument("--version", action="version", version=f"orbo {__version__}")
    sub = parser.add_subparsers(dest="command")

    # install
    p_install = sub.add_parser("install", help="Install one or more local files, directories, or URLs.")
    p_install.add_argument("targets", nargs="+", help="One or more paths or URLs to install.")
    _add_install_flags(p_install)
    p_install.set_defaults(func=_cmd_install)

    # get (best-effort single or multi-package search + confirm + install)
    p_get = sub.add_parser("get", help="Search enabled managers/registries for one or more packages (`orbo get pkg1 pkg2 ...`), confirm per program, and install.")
    p_get.add_argument("pkg", nargs="+", help="One or more package/app names to search and install (e.g., obsidian or ripgrep bat fd).")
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
    p_get.add_argument("--no-auto-update", dest="no_auto_update", action="store_true", help="Skip automatic updates of outdated orbo-managed runtimes for this run.")
    p_get.add_argument("--no-hooks", dest="no_hooks", action="store_true", help="Skip configured Gemini Lite hooks for this run.")
    p_get.add_argument("--allow-untrusted", dest="allow_untrusted", action="store_true", help="Proceed even if the `warn_untrusted` hook flags the package as untrusted.")
    p_get.add_argument("--bin-dir", help="Override target symlink/bin directory (default ~/.local/bin).")
    p_get.add_argument("--apps-dir", help="Override AppImage storage directory (default ~/Applications).")
    p_get.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_get.set_defaults(func=_cmd_get)

    # update
    p_upd = sub.add_parser("update", help="Update all tracked installations (default), one matched program, or `self` from wakeleyresearch/orbo.")
    p_upd.add_argument("query", nargs="*", help="Optional program name/ID to update individually, or `self` to update orbo itself.")
    p_upd.add_argument("-i", "--select", "--interactive", dest="select", action="store_true", help="Interactively choose tracked installations with checkboxes.")
    p_upd.add_argument("--skip-verify", action="store_true", help="Skip pre-update integrity check (not recommended).")
    p_upd.add_argument("--force", "--unpin", dest="force", action="store_true", help="Unpin version-pinned installs (or force self-update reinstall).")
    p_upd.add_argument("-y", "--yes", "--no-prompt", dest="yes", action="store_true", help="Automatically apply safe updater repairs in non-interactive runs.")
    p_upd.add_argument("--no-hooks", dest="no_hooks", action="store_true", help="Skip configured pre-update Gemini Lite audit/repair hook.")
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
    p_ask = sub.add_parser("ask", help="Ask Gemini for software suggestions (separate multiple queries with ` / `, e.g., `orbo ask editor / viewer / git tui`).")
    p_ask.add_argument("request", nargs="+", help="Natural-language request(s); separate multiple queries with ` / ` (or ` // `, ` :: `).")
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
    p_pmi.add_argument("--no-sudo", action="store_true", help="Do not invoke sudo; use user-scope routes or report manual commands.")
    p_pmi.add_argument("--allow-scripts", action="store_true", help="Permit consent-gated official installer scripts (e.g., brew, nix fallback).")
    p_pm.set_defaults(func=_cmd_managers)

    # self-install
    p_si = sub.add_parser(
        "self-install",
        aliases=["self_install"],
        help="Interactively install all offered orbo installers/managers and ensure orbo is on PATH.",
    )
    p_si.add_argument("--include-containers", action="store_true", help="Pre-select optional container runtimes (podman, docker, kubernetes) and enable offer_containers.")
    p_si.add_argument("--no-containers", action="store_true", help="Exclude optional container runtimes from the checklist/plan.")
    p_si.add_argument("--allow-scripts", action="store_true", help="Allow consent-gated official installer scripts (e.g., brew, nix fallback) in non-interactive runs.")
    p_si.add_argument("--no-sudo", action="store_true", help="Avoid sudo; install user-scope/binary installers and skip sudo-only system packages.")
    p_si.add_argument("--skip-self", action="store_true", help="Skip installing the orbo launcher and PATH check (only manage offered installers).")
    p_si.add_argument("--bin-dir", help="Override target bin directory for orbo and verified binaries (default ~/.local/bin).")
    p_si.add_argument("--dry-run", action="store_true", help="Preview self-install actions without modifying the system.")
    p_si.add_argument("-y", "--yes", "--no-prompt", dest="yes", action="store_true", help="Install default-selected offered installers without opening the interactive checklist.")
    p_si.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_si.set_defaults(func=_cmd_self_install)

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
    p_ls = sub.add_parser("list", aliases=["ls"], help="List tracked installations (or all system packages & Gemini audits when hooks/flags enabled).")
    p_ls.add_argument("--system", "--all-sources", dest="system", action="store_true", help="Gather installed packages across all system/ecosystem sources (apt, snap, flatpak, uv, npm, cargo, etc.).")
    p_ls.add_argument("--audit", action="store_true", help="Run Gemini Lite 1-5 trustworthiness & install-method rating on listed packages.")
    p_ls.add_argument("--repair", action="store_true", help="Detect and repair broken updaters, dangling symlinks, and missing PATH/shell hooks.")
    p_ls.add_argument("--no-hooks", dest="no_hooks", action="store_true", help="Disable configured list hooks and show only orbo-tracked records.")
    p_ls.add_argument("--dry-run", action="store_true", help="Preview repairs without modifying the system.")
    p_ls.add_argument("-y", "--yes", "--no-prompt", dest="yes", action="store_true", help="Automatically apply safe repairs in non-interactive runs.")
    p_ls.add_argument("--no-sudo", action="store_true", help="Do not invoke sudo during repairs.")
    p_ls.add_argument("--json", action="store_true")
    p_ls.set_defaults(func=_cmd_list)

    # hooks (interactive config & management for optional Gemini Lite, system-list & custom hooks)
    p_hk = sub.add_parser("hooks", aliases=["hook"], help="Configure optional Gemini Lite, system-inventory & custom hooks (all disabled by default; interactive when bare).")
    hk_sub = p_hk.add_subparsers(dest="h_action", required=False)
    hk_sub.add_parser("setup", aliases=["interactive", "config"], help="Open interactive hooks configuration menu.")
    p_hks = hk_sub.add_parser("status", help="Show hook toggles, custom hooks, lite model, and Gemini auth status.")
    p_hks.add_argument("--json", action="store_true")
    for act, htxt in (("enable", "Enable a built-in/custom hook or `all`."), ("disable", "Disable a built-in/custom hook or `all`.")):
        ph = hk_sub.add_parser(act, help=htxt)
        ph.add_argument("name", help="Built-in hook name, custom hook ID, or `all`.")
    p_hkc = hk_sub.add_parser("create", aliases=["add", "new"], help="Describe a custom hook to authenticated Gemini and save it.")
    p_hkc.add_argument("description", nargs="+", help="Natural-language description of the custom hook to create.")
    p_hkc.add_argument("--enable", action="store_true", help="Enable the generated custom hook immediately after saving.")
    p_hkc.add_argument("--model", help="Override Gemini model used to author the custom hook.")
    p_hkc.add_argument("--dry-run", action="store_true", help="Draft and preview the hook without saving it.")
    p_hkc.add_argument("-y", "--yes", "--no-prompt", dest="yes", action="store_true", help="Approve shell_command hook activation in non-interactive runs.")
    p_hkc.add_argument("--json", action="store_true")
    p_hkr = hk_sub.add_parser("remove", aliases=["delete"], help="Delete a user-defined custom hook by ID.")
    p_hkr.add_argument("name", help="Custom hook ID to remove.")
    p_hkm = hk_sub.add_parser("model", help="Set the lite Gemini model used by AI hooks.")
    p_hkm.add_argument("model", help="Lite Gemini model ID (e.g., gemini-3.5-flash-lite, gemini-flash-lite-latest).")
    p_hk.set_defaults(func=_cmd_hooks)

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

    p_doc = sub.add_parser("doctor", help="Inspect orbo environment, managers, PATH, logs, and auth status.")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    # debug (Debug with Gemini & inspect/manage retained logs)
    p_dbg = sub.add_parser("debug", help="Diagnose install/update logs or errors with Gemini and manage retained debug logs.")
    p_dbg.add_argument("problem", nargs="*", help="Optional error description or question for Gemini (defaults to diagnosing latest log).")
    p_dbg.add_argument("--log", help="Path to a specific log file to analyze with Gemini.")
    p_dbg.add_argument("--model", help=f"Override Gemini model (default: {DEFAULT_GEMINI_MODEL}).")
    p_dbg.add_argument("--list-logs", "--logs", dest="list_logs", action="store_true", help="List saved install/update logs.")
    p_dbg.add_argument("--show", nargs="?", const="__latest__", default=None, help="Display latest (or named) saved log locally without calling Gemini.")
    p_dbg.add_argument("--clear-logs", dest="clear_logs", action="store_true", help="Delete all retained logs and last_failure.log.")
    p_dbg.add_argument("-i", "--interactive", action="store_true", help="Open interactive Debug with Gemini & log retention menu.")
    p_dbg.add_argument("--json", action="store_true")
    p_dbg.set_defaults(func=_cmd_debug)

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
