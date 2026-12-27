"""Command-line interface for orbo."""

from __future__ import annotations

import argparse
import concurrent.futures
import re
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .ai import ask_gemini, split_ask_queries
from .cli_commands import dispatch_custom_hooks as _dispatch_custom_hooks, load_runtime as _load_runtime
from .cli_commands.manage import (
    cmd_auth as _cmd_auth,
    cmd_config as _cmd_config,
    cmd_containers as _cmd_containers,
    cmd_hooks as _cmd_hooks,
    cmd_list as _cmd_list,
    cmd_managers as _cmd_managers,
    cmd_self_install as _cmd_self_install,
)
from .cli_commands.system import (
    cmd_completions as _cmd_completions,
    cmd_debug as _cmd_debug,
    cmd_doctor as _cmd_doctor,
    cmd_export as _cmd_export,
    cmd_history as _cmd_history,
    cmd_import as _cmd_import,
    cmd_info as _cmd_info,
    cmd_path as _cmd_path,
    cmd_remove as _cmd_remove,
    cmd_rollback as _cmd_rollback,
)
from .config import AppPaths, Config, DEFAULT_GEMINI_MODEL
from .detect import detect_local_file
from .hooks import (
    apply_repair_actions,
    build_install_target_summary,
    record_to_system_package,
    run_hook_get_auto_select,
    run_hook_package_audit,
    run_hook_warn_untrusted,
)
from .installers import install_route, install_target
from .interactive import (
    SetupPickerOutcome,
    choose_setup_none_followup_interactive,
    choose_setup_profile_interactive,
    extract_install_target_from_rec,
    pick_ask_recommendations,
    pick_installs,
    pick_package_match,
    pick_repairs,
    pick_setup_suggestions,
    prompt_refine_setup_argument,
)
from .integrity import verify_all
from .output import (
    bold,
    format_ask_result,
    format_install_result,
    format_package_audit,
    format_package_matches,
    format_repair_outcomes,
    format_setup_plan,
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
from .progress import InstallSession, clear_active_inline
from .registry import Registry
from .catalog import is_known_multiword_package
from .search import search_packages
from .setup import SETUP_PRESETS, generate_setup_plan, resolve_setup_candidates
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
    "setup",
    "history",
    "rollback",
    "export",
    "import",
    "completions",
}


_LOCAL_FILE_EXTS: tuple[str, ...] = (
    ".appimage", ".deb", ".rpm", ".flatpak", ".flatpakbundle", ".flatpakref", ".snap",
    ".whl", ".pyz", ".tar", ".gz", ".tgz", ".xz", ".txz", ".bz2", ".tbz2", ".zst",
    ".zip", ".7z", ".sh", ".exe", ".msi", ".dmg", ".pkg", ".apk", ".pdf", ".png",
    ".jpg", ".jpeg", ".mp4", ".txt", ".json", ".yaml", ".yml", ".toml", ".dockerfile",
)


def _looks_like_bare_package_name(target: str) -> bool:
    """Return True if `target` looks like a package name rather than a URL or local path."""
    raw = target.strip()
    if not raw or "://" in raw:
        return False
    if raw.startswith((".", "~", "/")) or "/" in raw or "\\" in raw:
        return False
    if Path(raw).expanduser().exists():
        return False
    low = raw.lower()
    if any(low.endswith(ext) for ext in _LOCAL_FILE_EXTS):
        return False
    if low in {"dockerfile", "containerfile", "compose.yaml", "compose.yml", "docker-compose.yml", "docker-compose.yaml"}:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9@][A-Za-z0-9._+@ -]{0,80}", raw))


def split_get_queries(tokens: list[str]) -> list[str]:
    """Parse `orbo get` arguments into one or more distinct package queries.

    - Explicit delimiters (`/`, `//`, `,`, `;`) split queries while keeping multi-word
      phrases inside each group intact (e.g., `orbo get google chrome / ripgrep`).
    - Quoted multi-word args stay intact (e.g., `orbo get "visual studio code" ripgrep`).
    - Unquoted known multi-word apps (e.g., `orbo get google chrome`) stay as one query,
      while separate bare package names (e.g., `orbo get ripgrep bat fd`) stay multi-get.
    """
    sep_tokens = {"/", "//", ",", ";"}
    has_explicit_delim = any(
        (t.strip() in sep_tokens)
        or ("," in t)
        or (";" in t)
        or bool(re.search(r"\s+(?://|/)\s+", t))
        for t in tokens
    )
    if has_explicit_delim:
        spaced_re = re.compile(r"\s+(?://|/)\s+")
        groups: list[list[str]] = []
        current: list[str] = []
        for raw in tokens:
            tok = raw.strip()
            if not tok:
                continue
            if tok in sep_tokens:
                if current:
                    groups.append(current)
                    current = []
                continue
            if tok.endswith((",", ";")):
                cleaned_tok = tok.rstrip(",;").strip()
                if cleaned_tok:
                    current.append(cleaned_tok)
                if current:
                    groups.append(current)
                    current = []
                continue
            current.append(tok)
        if current:
            groups.append(current)

        queries: list[str] = []
        for grp in groups:
            joined = " ".join(grp).strip()
            if not joined:
                continue
            for chunk in spaced_re.split(joined):
                for part in re.split(r"[,;]+", chunk):
                    cleaned = part.strip()
                    if cleaned:
                        queries.append(cleaned)
        return queries

    cleaned_tokens = [t.strip() for t in tokens if t and t.strip()]
    if not cleaned_tokens:
        return []
    if len(cleaned_tokens) > 1 and all(" " not in t for t in cleaned_tokens):
        joined = " ".join(cleaned_tokens)
        if is_known_multiword_package(joined):
            return [joined]
    return cleaned_tokens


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
        clear_active_inline()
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

    # Route bare package names (e.g., `orbo install google-chrome` or `orbo install google chrome`)
    # straight through package search/get instead of failing with "Path does not exist".
    if all(_looks_like_bare_package_name(t) for t in targets):
        get_ns = argparse.Namespace(
            pkg=targets,
            name=args.name,
            prefer=args.prefer,
            select=False,
            yes=args.no_prompt,
            limit=8,
            dry_run=args.dry_run,
            offline=args.offline,
            allow_scripts=args.allow_scripts,
            allow_http=args.allow_http,
            no_sudo=args.no_sudo,
            no_auto_update=args.no_auto_update,
            no_hooks=args.no_hooks,
            allow_untrusted=args.allow_untrusted,
            bin_dir=args.bin_dir,
            apps_dir=args.apps_dir,
            json=args.json,
        )
        return _cmd_get(get_ns)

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
    if multi and args.name:
        sys.stderr.write("[orbo] Warning: --name is ignored when installing multiple targets.\n")
        sys.stderr.flush()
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


def _run_get_selection_and_install(
    queries: list[str],
    args: argparse.Namespace,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    presearched: list[tuple[str, list[Any], list[str]]] | None = None,
    action_name: str = "get",
    extra_json: dict[str, Any] | None = None,
) -> int:
    """Unified single- and multi-package `orbo get` search, selection, hooks, and install flow."""
    multi = len(queries) > 1
    total_q = len(queries)
    name_override = getattr(args, "name", None)
    if multi and name_override:
        sys.stderr.write("[orbo] Warning: --name is ignored when installing multiple packages.\n")
        sys.stderr.flush()

    if presearched is not None:
        ordered_searches = presearched
        if not multi and ordered_searches and not ordered_searches[0][1]:
            q, _m, w = ordered_searches[0]
            if args.json:
                payload = {
                    "ok": False,
                    "query": q,
                    "matches": [],
                    "warnings": w,
                    "reason": f"No matching packages found for '{q}'.",
                    "suggestion": f'Check spelling, enable more managers (`orbo managers list`), or run `orbo ask "{q}"`.',
                }
                if extra_json:
                    payload.update(extra_json)
                print_json(payload)
            else:
                print(format_package_matches(q, [], w))
            return 1
    elif multi:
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
    else:
        q = queries[0]
        m, w = search_packages(
            q,
            config,
            prefer=args.prefer,
            offline=args.offline,
            limit=args.limit,
        )
        if not m:
            if args.json:
                print_json({
                    "ok": False,
                    "query": q,
                    "matches": [],
                    "warnings": w,
                    "reason": f"No matching packages found for '{q}'.",
                    "suggestion": f'Check spelling, enable more managers (`orbo managers list`), or run `orbo ask "{q}"`.',
                })
            else:
                print(format_package_matches(q, [], w))
            return 1
        ordered_searches = [(q, m, w)]

    # Phase 2: Selection per query (Gemini auto-select when enabled, else interactive page/confirm)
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
            prefix = f"{idx}/{total_q} " if multi else ""
            if auto_sel_result.ok and auto_sel_result.selected_index is not None:
                chosen = matches[auto_sel_result.selected_index]
                if not args.json:
                    off_tag = "official" if auto_sel_result.official else "unofficial"
                    verb = f"'{q}' ->" if multi else "selected:"
                    print(
                        f"{green(f'[{prefix}HOOK:get_auto_select]')} ({auto_sel_result.model}, {off_tag}, "
                        f"confidence={auto_sel_result.confidence}) {verb} {bold(chosen.route.label)}"
                    )
                    if auto_sel_result.reason:
                        print(f"  Reason: {auto_sel_result.reason}")
                    if not multi:
                        for w in auto_sel_result.warnings:
                            print(f"  {yellow('Note:')} {w}")
                if auto_sel_result.confidence in {"high", "medium"} and auto_sel_result.official:
                    auto_selected = True
            elif not args.json:
                if auto_sel_result.error:
                    print(f"{yellow(f'[{prefix}HOOK:WARN]')} Gemini Lite get_auto_select skipped{' for ' + repr(q) if multi else ''}: {auto_sel_result.error}")
                else:
                    print(f"{yellow(f'[{prefix}HOOK:get_auto_select]')} No clearly official candidate auto-selected{' for ' + repr(q) if multi else ''}: {auto_sel_result.reason}")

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
            if multi:
                print(bold(f"\n=== [{idx}/{total_q}] Package options for '{q}' ==="))
            print(format_package_matches(q, matches, warnings))
            print()
            if len(matches) == 1 and not args.select:
                ver = f" ({chosen.route.version})" if chosen.route.version else ""
                sudo_note = " [requires sudo]" if chosen.route.requires_sudo else ""
                details = chosen.description or (chosen.source_url or chosen.route.target)
                prompt_text = (
                    f"[{idx}/{total_q}] Install {chosen.route.label}{ver}{sudo_note}?"
                    if multi
                    else f"Install {chosen.route.label}{ver}{sudo_note}?"
                )
                if not prompt_confirm_choice(prompt_text, default=True, details=details):
                    print(f"Skipped '{q}'." if multi else "Cancelled.")
                    if not multi:
                        return 0
                    plan.append({"query": q, "status": "skipped", "ok": True, "matches": matches, "warnings": warnings})
                    continue
                picked = chosen
            else:
                picked = (
                    pick_package_match(matches, q, page_label=f"[{idx}/{total_q}]", allow_skip=True)
                    if multi
                    else pick_package_match(matches, q)
                )
                if picked is None:
                    print(f"Skipped '{q}'." if multi else "Cancelled.")
                    if not multi:
                        return 0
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
                "raw_matches": matches,
                "raw_chosen": chosen,
            })

    if needs_confirm_queries:
        if not multi:
            nc = needs_confirm_queries[0]
            nc_matches = nc["raw_matches"]
            nc_chosen = nc["raw_chosen"]
            pref_flag = f" --prefer {nc_chosen.route.manager}" if len(nc_matches) > 1 else ""
            suggestion = f"Confirm by re-running: `orbo get {nc['query']}{pref_flag} --yes`"
            if args.json:
                print_json({
                    "ok": False,
                    "needs_confirmation": True,
                    "query": nc["query"],
                    "best_match": nc["best_match"],
                    "matches": nc["matches"],
                    "warnings": nc["warnings"],
                    "reason": "Confirmation required before installing package matched by `orbo get`.",
                    "suggestion": suggestion,
                })
            else:
                print(format_package_matches(nc["query"], nc_matches, nc["warnings"]))
                print()
                print(f"{yellow('[CONFIRM]')} Refusing to install without confirmation in non-interactive mode.")
                print(f"  Suggestion: {suggestion}")
            return 1

        cmd_hint = f"orbo get {' '.join(queries)} --yes"
        if args.json:
            print_json({
                "ok": False,
                "multi": True,
                "needs_confirmation": True,
                "queries": queries,
                "pending": [
                    {k: v for k, v in item.items() if not k.startswith("raw_")}
                    for item in needs_confirm_queries
                ],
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

    # Phase 3: Execute selected installs (single dry-run skips InstallSession to keep output crisp)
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
            payload_empty: dict[str, Any] = {
                "ok": all_ok,
                "multi": True,
                "dry_run": args.dry_run,
                "queries": queries,
                "results": final_results,
            }
            if extra_json:
                payload_empty.update(extra_json)
            print_json(payload_empty)
        else:
            skip_cnt = sum(1 for r in final_results if r.get("status") == "skipped")
            fail_cnt = sum(1 for r in final_results if not r.get("ok"))
            print(bold(f"\nMulti-get summary ({total_q} requested): ") + f"0 ok, {yellow(str(skip_cnt))} skipped, {red(str(fail_cnt))} failed")
        return 0 if all_ok else 1

    def _execute_item(item: dict[str, Any], install_idx: int, session: InstallSession | None) -> int | None:
        nonlocal all_ok
        q = item["query"]
        chosen = item["chosen"]
        matches = item["matches"]
        warnings = item["warnings"]
        auto_sel_result = item["auto_sel"]

        if session is not None:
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
                suppress_output=(args.json and multi),
            )
            if not proceed and not args.dry_run:
                all_ok = False
                if session is not None:
                    session.finish_item(q, ok=False, summary="blocked by trust guard")
                if not multi:
                    return 1
                final_results.append({
                    "ok": False,
                    "query": q,
                    "selected": chosen.to_dict(),
                    "blocked_by_hook": "warn_untrusted",
                    "hook_trust_check": trust_res.to_dict() if trust_res else None,
                })
                return None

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
                suppress_output=(args.json and multi),
            )
            if not proceed_c:
                all_ok = False
                if session is not None:
                    session.finish_item(q, ok=False, summary="blocked by pre_get hook")
                if not multi:
                    return 1
                final_results.append({
                    "ok": False,
                    "query": q,
                    "selected": chosen.to_dict(),
                    "blocked_by_custom_hook": True,
                    "custom_hooks": [r.to_dict() for r in custom_pre],
                })
                return None

        confirm_cb = prompt_confirm if (is_interactive() and not args.yes and not args.json and not args.dry_run) else None
        inst_res = install_route(
            chosen.route,
            paths,
            config,
            registry,
            source_url=chosen.source_url,
            name_override=(None if multi else args.name),
            dry_run=args.dry_run,
            allow_scripts=args.allow_scripts,
            no_sudo=args.no_sudo,
            no_auto_update=args.no_auto_update,
            offline=args.offline,
            confirm_prompter=confirm_cb,
            candidates=[m.route for m in matches],
            warnings=warnings,
        )
        if session is not None:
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
            "selected": chosen.to_dict(),
            "matches": [m.to_dict() for m in matches],
            "result": inst_res.to_dict(),
        }
        if args.dry_run or multi:
            entry["dry_run"] = args.dry_run
        if not multi and args.dry_run:
            entry["warnings"] = warnings
        if auto_sel_result is not None:
            entry["hook_auto_select"] = auto_sel_result.to_dict()
        if trust_res is not None:
            entry["hook_trust_check"] = trust_res.to_dict()
        if custom_pre or custom_post:
            entry["custom_hooks"] = [r.to_dict() for r in (*custom_pre, *custom_post)]
        final_results.append(entry)

        if not args.json:
            clear_active_inline()
            if multi:
                print(bold(f"\n[{install_idx}/{len(to_install)}] {q}:"))
            elif args.dry_run:
                print(format_package_matches(q, matches, warnings))
                print()
            print(format_install_result(inst_res))
            if not multi and not inst_res.ok and not args.dry_run:
                print("  Tip: Run `orbo debug` to diagnose this failure with Gemini (or `orbo debug --show` to inspect the log).")
        return None

    if not multi and args.dry_run:
        early = _execute_item(to_install[0], 1, None)
        if early is not None:
            return early
    else:
        with InstallSession(
            action=action_name,
            label=", ".join(queries),
            paths=paths,
            config=config,
            total_items=max(1, len(to_install)),
            json_mode=args.json,
            dry_run=args.dry_run,
        ) as session:
            install_idx = 0
            for item in plan:
                if item["status"] == "not_found":
                    all_ok = False
                    final_results.append({
                        "ok": False,
                        "query": item["query"],
                        "status": "not_found",
                        "reason": item["reason"],
                        "warnings": item["warnings"],
                    })
                    continue
                if item["status"] == "skipped":
                    final_results.append({"ok": True, "query": item["query"], "status": "skipped"})
                    continue
                install_idx += 1
                early = _execute_item(item, install_idx, session)
                if early is not None:
                    session.finalize(ok=False, summary="blocked by hook")
                    return early
            if multi:
                ok_cnt = sum(1 for r in final_results if r.get("ok") and r.get("status") != "skipped")
                skip_cnt = sum(1 for r in final_results if r.get("status") == "skipped")
                fail_cnt = sum(1 for r in final_results if not r.get("ok"))
                session.finalize(ok=all_ok, summary=f"{ok_cnt} installed, {skip_cnt} skipped, {fail_cnt} failed")
            else:
                first_res = final_results[0]["result"] if final_results else {}
                session.finalize(ok=all_ok, summary=first_res.get("message") if all_ok else (first_res.get("reason") or "failed"))

    if args.json:
        if not multi:
            single_out = dict(final_results[0])
            if extra_json:
                single_out.update(extra_json)
            print_json(single_out)
        else:
            multi_out: dict[str, Any] = {
                "ok": all_ok,
                "multi": True,
                "dry_run": args.dry_run,
                "queries": queries,
                "results": final_results,
            }
            if extra_json:
                multi_out.update(extra_json)
            print_json(multi_out)
    elif multi:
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
    return _run_get_selection_and_install(queries, args, paths, config, registry)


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
                no_sudo=args.no_sudo,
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
                        no_sudo=args.no_sudo,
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
                        clear_active_inline()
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
                        clear_active_inline()
                        print(format_install_result(inst_res))
                        if not inst_res.ok:
                            all_ok = False
                    session.finalize(ok=all_ok)
                return 0 if all_ok else 1
        return 0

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
                        clear_active_inline()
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
                        clear_active_inline()
                        print(format_install_result(inst_res))
                        if not inst_res.ok:
                            all_inst_ok = False
                    session.finalize(ok=all_inst_ok)
                return 0 if (all_ask_ok and all_inst_ok) else 1
    return 0 if all_ask_ok else 1


def _cmd_setup(args: argparse.Namespace) -> int:
    paths, config, registry = _load_runtime(bin_dir_override=args.bin_dir, apps_dir_override=args.apps_dir)
    if args.allow_http:
        config.allow_http_download = True

    if args.offline:
        msg = "Offline mode cannot query Gemini for `orbo setup` planning."
        sug = "Remove `--offline` (or use `orbo get --offline <pkg>` for local package searches)."
        if args.json:
            print_json({"ok": False, "reason": msg, "suggestion": sug})
        else:
            print(f"{red('[FAILED]')} {msg}\n  Suggestion: {sug}")
        return 1

    profile = " ".join(args.profile).strip()
    if not profile:
        if is_interactive() and not args.json:
            picked_profile = choose_setup_profile_interactive(SETUP_PRESETS)
            if not picked_profile:
                print("Cancelled.")
                return 0
            profile = picked_profile
        else:
            profile = "workspace"

    cached_specs = None
    target_model = (args.model or config.default_model or DEFAULT_GEMINI_MODEL).strip()
    picked: list[Any] = []
    plan: Any = None

    while True:
        if not args.json:
            action_verb = "Probing hardware specs & installed packages, then asking" if cached_specs is None else "Refreshing suggestions with"
            sys.stderr.write(f"[orbo] {action_verb} Gemini ({target_model}) for '{profile}'…\n")
            sys.stderr.flush()

        gen_kwargs: dict[str, Any] = {
            "model_override": args.model,
            "group_count": args.groups,
        }
        if cached_specs is not None:
            gen_kwargs["specs"] = cached_specs

        plan = generate_setup_plan(
            profile,
            paths,
            config,
            registry,
            **gen_kwargs,
        )
        if not plan.ok:
            if args.json:
                print_json(plan.to_dict())
            else:
                print(format_setup_plan(plan))
            return 1

        if plan.specs is not None:
            cached_specs = plan.specs

        if not args.json:
            print(format_setup_plan(plan))

        if args.plan_only:
            if args.json:
                print_json({"ok": True, "plan_only": True, **plan.to_dict()})
            return 0

        all_sugs = plan.all_suggestions()
        if args.dry_run:
            picked = [
                s for s in all_sugs
                if not s.already_installed and (s.mandatory or args.all)
            ]
            if not picked:
                picked = [
                    g.suggestions[0]
                    for g in plan.groups
                    if g.suggestions and not g.suggestions[0].already_installed
                ][:5]
            if not picked and all_sugs:
                picked = [all_sugs[0]]
            break

        if is_interactive() and not args.yes and not args.json:
            print()
            raw_res = pick_setup_suggestions(plan, return_outcome=True)
            if isinstance(raw_res, SetupPickerOutcome):
                outcome = raw_res
            elif raw_res:
                outcome = SetupPickerOutcome(action="confirm", selections=list(raw_res))
            else:
                outcome = SetupPickerOutcome(action="cancel", selections=[])

            if outcome.action == "refresh":
                continue
            if outcome.action == "refine":
                refined = prompt_refine_setup_argument(profile)
                if not refined:
                    print("Cancelled.")
                    return 0
                profile = refined
                continue
            if outcome.action == "none":
                follow = choose_setup_none_followup_interactive(profile)
                if follow == "refresh":
                    continue
                if follow == "refine":
                    refined = prompt_refine_setup_argument(profile)
                    if not refined:
                        print("Cancelled.")
                        return 0
                    profile = refined
                    continue
                print("Cancelled.")
                return 0
            if outcome.action == "cancel" or not outcome.selections:
                print("Cancelled.")
                return 0
            picked = outcome.selections
            break

        if args.yes:
            picked = [
                s for s in all_sugs
                if not s.already_installed and (s.mandatory or args.all)
            ]
            if not picked:
                note = "No uninstalled mandatory packages are required for this setup profile. Pass `--all` with `--yes` to install all suggested options, or run interactively to pick and choose."
                if args.json:
                    print_json({
                        "ok": True,
                        "profile": plan.profile,
                        "setup_plan": plan.to_dict(),
                        "results": [],
                        "note": note,
                    })
                else:
                    print(f"\n{yellow('[NOTE]')} {note}")
                return 0
            break

        sug_cmd = f"orbo setup {profile} --yes" + (" --all" if not any(s.mandatory and not s.already_installed for s in all_sugs) else "")
        if args.json:
            print_json({
                "ok": False,
                "needs_confirmation": True,
                "profile": plan.profile,
                "setup_plan": plan.to_dict(),
                "reason": "Confirmation required before searching and installing setup selections in non-interactive mode.",
                "suggestion": f"Run interactively, preview with `orbo setup {profile} --dry-run`, or confirm via `{sug_cmd}`.",
            })
        else:
            print(f"\n{yellow('[CONFIRM]')} Non-interactive run: review the groups above and confirm with `{sug_cmd}` (or `--dry-run`).")
        return 1

    if not args.json:
        sys.stderr.write(f"[orbo] Searching {len(picked)} selected program(s) across enabled managers & registries…\n")
        sys.stderr.flush()

    resolved = resolve_setup_candidates(
        picked,
        config,
        plan.specs,
        prefer=args.prefer,
        limit=args.limit,
    )
    presearched = [
        (sug.package_query or sug.name, matches, warns)
        for sug, matches, warns in resolved
    ]
    queries = [item[0] for item in presearched]
    if args.dry_run:
        args.yes = True
    return _run_get_selection_and_install(
        queries,
        args,
        paths,
        config,
        registry,
        presearched=presearched,
        action_name="setup",
        extra_json={"profile": plan.profile, "setup_plan": plan.to_dict()},
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbo",
        description="Install any installable filetype or URL with `orbo <path|url>`, verify integrity, bulk/single update, rollback, export/import, debug with Gemini, and ask Gemini for software recommendations.",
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

    # setup
    p_setup = sub.add_parser(
        "setup",
        help="Hardware-, desktop-, and inventory-aware Gemini setup planner with grouped interactive search & select installer.",
    )
    p_setup.add_argument("profile", nargs="*", help="Optional setup focus (e.g., workspace, ai tools, statistics R/julia). Omit for interactive preset/custom menu.")
    p_setup.add_argument("--model", help=f"Override Gemini model (default: {DEFAULT_GEMINI_MODEL}).")
    p_setup.add_argument("--groups", type=int, default=0, help="Target number of categories (0 = auto, packed into up to 4 interactive pages).")
    p_setup.add_argument("--plan-only", action="store_true", help="Display the grouped setup plan and exit without installing.")
    p_setup.add_argument("--prefer", "--via", dest="prefer", help="Restrict resolved installer routes to a specific manager.")
    p_setup.add_argument("-i", "--select", "--interactive", dest="select", action="store_true", help="Always show route selection menu even when 1 match is found.")
    p_setup.add_argument("--all", dest="all", action="store_true", help="With --yes or --dry-run, include all optional suggestions in addition to mandatory items.")
    p_setup.add_argument("-y", "--yes", "--no-prompt", dest="yes", action="store_true", help="Skip confirmation and install mandatory (or --all) items using top ranked matches.")
    p_setup.add_argument("--limit", type=int, default=8, help="Maximum number of installer routes per program (default: 8).")
    p_setup.add_argument("--dry-run", action="store_true", help="Preview setup plan and resolved install routes without making changes.")
    p_setup.add_argument("--offline", action="store_true", help="Fail cleanly if offline instead of calling Gemini.")
    p_setup.add_argument("--allow-scripts", action="store_true", help="Permit execution of shell installer scripts (.sh).")
    p_setup.add_argument("--allow-http", action="store_true", help="Allow insecure http:// URLs for this run.")
    p_setup.add_argument("--no-sudo", action="store_true", help="Do not invoke sudo; fail with manual command suggestion instead.")
    p_setup.add_argument("--no-auto-update", dest="no_auto_update", action="store_true", help="Skip automatic updates of outdated orbo-managed runtimes.")
    p_setup.add_argument("--no-hooks", dest="no_hooks", action="store_true", help="Skip configured Gemini Lite hooks for this run.")
    p_setup.add_argument("--allow-untrusted", dest="allow_untrusted", action="store_true", help="Proceed even if `warn_untrusted` flags a package.")
    p_setup.add_argument("--bin-dir", help="Override target symlink/bin directory (default ~/.local/bin).")
    p_setup.add_argument("--apps-dir", help="Override AppImage storage directory (default ~/Applications).")
    p_setup.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_setup.set_defaults(func=_cmd_setup, name=None)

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

    # list / hooks / info / remove / path / doctor / debug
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

    p_doc = sub.add_parser("doctor", help="Inspect orbo environment, managers, PATH, logs, auth, and optionally apply local repairs.")
    p_doc.add_argument("--fix", action="store_true", help="Run safe local repairs (dangling symlinks, missing PATH/shell hooks, Flathub) without AI hooks.")
    p_doc.add_argument("--dry-run", action="store_true", help="Preview local doctor repairs without modifying the system.")
    p_doc.add_argument("-y", "--yes", "--no-prompt", dest="yes", action="store_true", help="Apply safe local repairs without prompting.")
    p_doc.add_argument("--no-sudo", action="store_true", help="Do not invoke sudo during repairs.")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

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

    # history
    p_hist = sub.add_parser("history", help="Show update, rollback, and verification history from the registry.")
    p_hist.add_argument("query", nargs="*", help="Optional program name/ID to filter history.")
    p_hist.add_argument("--limit", type=int, default=20, help="Maximum entries per section (default: 20).")
    p_hist.add_argument("--updates-only", action="store_true", help="Show only update and rollback events.")
    p_hist.add_argument("--verifications-only", action="store_true", help="Show only integrity verification events.")
    p_hist.add_argument("--json", action="store_true")
    p_hist.set_defaults(func=_cmd_history)

    # rollback
    p_rb = sub.add_parser("rollback", help="List or restore automatic rollback snapshots for local/managed installations.")
    p_rb.add_argument("query", nargs="*", help="Optional program name/ID to roll back or filter snapshots.")
    p_rb.add_argument("--list", action="store_true", help="List stored rollback snapshots.")
    p_rb.add_argument("--snapshot", help="Restore a specific snapshot ID.")
    p_rb.add_argument("-i", "--select", "--interactive", dest="select", action="store_true", help="Interactively choose a snapshot to restore.")
    p_rb.add_argument("-y", "--yes", "--no-prompt", dest="yes", action="store_true", help="Skip confirmation prompt when restoring.")
    p_rb.add_argument("--dry-run", action="store_true", help="Preview rollback without modifying files.")
    p_rb.add_argument("--json", action="store_true")
    p_rb.set_defaults(func=_cmd_rollback)

    # export / import
    p_exp = sub.add_parser("export", help="Export tracked installations to a portable JSON lockfile/bundle.")
    p_exp.add_argument("file", nargs="?", help="Optional output JSON path (defaults to stdout).")
    p_exp.add_argument("-o", "--output", help="Output JSON path.")
    p_exp.add_argument("--no-managers", action="store_true", help="Omit enabled_managers list from bundle.")
    p_exp.add_argument("--json", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    p_imp = sub.add_parser("import", help="Install packages from an exported orbo JSON bundle.")
    p_imp.add_argument("file", help="Path to exported JSON bundle file.")
    p_imp.add_argument("--dry-run", action="store_true", help="Preview imported installs without modifying the system.")
    p_imp.add_argument("-y", "--yes", "--no-prompt", dest="yes", action="store_true", help="Confirm bundle import in non-interactive mode.")
    p_imp.add_argument("--force", action="store_true", help="Reinstall packages that are already tracked.")
    p_imp.add_argument("--prefer", "--via", dest="prefer", help="Override package manager/installer route for imported entries.")
    p_imp.add_argument("--pin-versions", action="store_true", help="Attempt to install exact versions recorded in the bundle.")
    p_imp.add_argument("--no-sudo", action="store_true", help="Do not invoke sudo during import.")
    p_imp.add_argument("--allow-scripts", action="store_true", help="Permit shell script entries during import.")
    p_imp.add_argument("--allow-http", action="store_true", help="Allow insecure http:// URLs in the bundle.")
    p_imp.add_argument("--offline", action="store_true", help="Skip network route resolution during import.")
    p_imp.add_argument("--json", action="store_true")
    p_imp.set_defaults(func=_cmd_import)

    # completions
    p_comp = sub.add_parser("completions", help="Generate or install shell completions (`bash`, `zsh`, `fish`).")
    p_comp.add_argument("shell", choices=("bash", "zsh", "fish"), help="Target shell.")
    p_comp.add_argument("--install", action="store_true", help="Install completion script to the standard user directory.")
    p_comp.add_argument("--dry-run", action="store_true", help="Preview installation path without writing.")
    p_comp.set_defaults(func=lambda a: _cmd_completions(a, build_parser))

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
    value_flags = {"--name", "--prefer", "--via", "--on-tie", "--bin-dir", "--apps-dir", "--tag", "--namespace", "--context"}
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok in {"-h", "--help", "--version"}:
            return False
        if tok == "--":
            return True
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
