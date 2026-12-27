"""Terminal output formatting helpers (color-aware + JSON-friendly)."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, TextIO

from .ai import AskResult
from .models import (
    InstallResult,
    ManagerStatus,
    RouteCandidate,
    SelfInstallAction,
    TrackedInstall,
    UpdateItem,
    VerificationReport,
)


def _use_color(out: TextIO | None = None) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    target = out if out is not None else sys.stdout
    return bool(getattr(target, "isatty", lambda: False)())


def _paint(text: str, code: str, out: TextIO | None = None) -> str:
    if not _use_color(out):
        return text
    return f"\033[{code}m{text}\033[0m"


def green(text: str) -> str:
    return _paint(text, "32")


def yellow(text: str) -> str:
    return _paint(text, "33")


def red(text: str) -> str:
    return _paint(text, "31")


def cyan(text: str) -> str:
    return _paint(text, "36")


def bold(text: str) -> str:
    return _paint(text, "1")


def print_json(data: Any) -> None:
    print(json.dumps(data, indent=2))


def format_install_result(result: InstallResult) -> str:
    lines: list[str] = []
    if result.ok:
        prefix = yellow("[DRY-RUN]") if result.dry_run else green("[OK]")
        msg = result.message.removeprefix("[dry-run] ") if result.dry_run else result.message
        lines.append(f"{prefix} {msg}")
        if result.chosen_route:
            lines.append(f"  Route:   {result.chosen_route.label} (score {result.chosen_route.score})")
        if result.install_id:
            lines.append(f"  ID:      {result.install_id}")
        if result.version:
            lines.append(f"  Version: {result.version}")
        if result.install_path:
            lines.append(f"  Path:    {result.install_path}")
        if result.bin_paths:
            lines.append(f"  Bin:     {', '.join(result.bin_paths)}")
        for w in result.warnings:
            lines.append(f"  {yellow('Warning:')} {w}")
        if result.instructions:
            lines.append(bold("  Next steps:"))
            for inst in result.instructions:
                lines.append(f"    - {inst}")
    else:
        lines.append(f"{red('[FAILED]')} Could not complete installation.")
        if result.reason:
            lines.append(f"  {bold('Reason:')}     {result.reason}")
        for w in result.warnings:
            lines.append(f"  {yellow('Warning:')}    {w}")
        if result.suggestion:
            lines.append(f"  {bold('Suggestion:')} {result.suggestion}")
    return "\n".join(lines)


def format_verification_report(report: VerificationReport) -> str:
    if not report.items:
        return "No orbo-managed installations found to verify."
    counts = report.summary_counts()
    lines = [
        bold(f"Integrity verification ({len(report.items)} tracked item(s)):"),
        f"  OK: {green(str(counts['OK']))}  WARN: {yellow(str(counts['WARN']))}  FAIL: {red(str(counts['FAIL']))}  MISSING: {red(str(counts['MISSING']))}",
        "",
    ]
    for item in report.items:
        badge = (
            green("[OK]") if item.status == "OK"
            else yellow("[WARN]") if item.status == "WARN"
            else red(f"[{item.status}]")
        )
        lines.append(f"{badge} {bold(item.name)} ({item.manager}, id={item.install_id})")
        for finding in item.findings:
            tag = "  -" if finding.severity == "ok" else (f"  {yellow('!')}" if finding.severity == "warn" else f"  {red('x')}")
            lines.append(f"{tag} {finding.message}")
            if finding.suggestion:
                lines.append(f"    Suggestion: {finding.suggestion}")
    return "\n".join(lines)


def format_update_results(items: list[UpdateItem], match_note: str | None = None) -> str:
    lines: list[str] = []
    if match_note:
        lines.append(cyan(match_note))
    if not items:
        lines.append("No tracked installations to update.")
        return "\n".join(lines)
    for item in items:
        msg = item.message
        if msg.startswith("[dry-run] "):
            badge = yellow("[DRY-RUN]")
            msg = msg.removeprefix("[dry-run] ")
        elif item.status == "updated":
            badge = green("[UPDATED]")
        elif item.status == "up_to_date":
            badge = cyan("[UP-TO-DATE]")
        elif item.status == "skipped_integrity":
            badge = red("[BLOCKED:INTEGRITY]")
        elif item.status == "skipped_local":
            badge = yellow("[SKIPPED:LOCAL]")
        else:
            badge = red("[FAILED]")
        ver = f" (verify: {item.verification_status})" if item.verification_status else ""
        lines.append(f"{badge} {bold(item.name)} [{item.manager}]{ver}: {msg}")
        if item.reason:
            lines.append(f"  Reason:     {item.reason}")
        if item.suggestion:
            lines.append(f"  Suggestion: {item.suggestion}")
    return "\n".join(lines)


def format_managers(managers: list[ManagerStatus]) -> str:
    lines = [bold("Package managers and installers:")]
    current_cat = None
    for m in managers:
        if m.category != current_cat:
            current_cat = m.category
            lines.append(f"\n  {bold(current_cat.upper())}")
        if m.enabled:
            state = green("enabled ")
        elif m.installed:
            state = yellow("disabled")
        else:
            state = red("missing ")
        base = " (baseline)" if m.baseline and m.installed else ""
        ver = f" — {m.version}" if m.version else ""
        lines.append(f"    [{state}] {bold(m.name):<14} {m.description}{base}{ver}")
        if not m.installed and m.install_hint:
            lines.append(f"               Install: {m.install_hint}")
        elif m.notes:
            lines.append(f"               Note: {m.notes}")
    return "\n".join(lines)


def format_install_list(records: list[TrackedInstall]) -> str:
    if not records:
        return "No installations tracked yet. Run `orbo <path|url>` to install something."
    lines = [bold(f"Tracked installations ({len(records)}):")]
    for rec in records:
        ver = rec.version or "-"
        vstat = rec.last_verify_status or "unverified"
        vcolor = green(vstat) if vstat == "OK" else (yellow(vstat) if vstat == "WARN" else red(vstat) if vstat in {"FAIL", "MISSING"} else vstat)
        lines.append(f"  {bold(rec.name):<24} {ver:<14} {rec.manager:<12} verify={vcolor:<10} id={rec.id}")
        if rec.source:
            lines.append(f"    Source: {rec.source}")
    return "\n".join(lines)


def format_ask_result(result: AskResult) -> str:
    if not result.ok:
        lines = [f"{red('[FAILED]')} AI request failed (model: {result.model})."]
        if result.reason:
            lines.append(f"  {bold('Reason:')}     {result.reason}")
        if result.suggestion:
            lines.append(f"  {bold('Suggestion:')} {result.suggestion}")
        return "\n".join(lines)

    lines = [bold(f"orbo ask ({result.model} via {result.auth_mode}):")]
    if result.answer_summary:
        lines.append(f"\n{result.answer_summary}\n")
    for idx, rec in enumerate(result.recommendations, start=1):
        route = f" [{rec.install_route}]" if rec.install_route else ""
        lines.append(f"  {idx}. {bold(rec.name)}{cyan(route)}")
        if rec.summary:
            lines.append(f"     {rec.summary}")
        if rec.command and getattr(rec, "installable", True):
            lines.append(f"     Install: {green(rec.command)}")
        elif not getattr(rec, "installable", True):
            lines.append(f"     Install: {yellow('Manual download required (then run `orbo <path-to-file>`)')}")
        if rec.url:
            lines.append(f"     URL:     {rec.url}")
        if rec.notes:
            lines.append(f"     Notes:   {rec.notes}")
    return "\n".join(lines)


def prompt_tie_choice(tied: list[RouteCandidate]) -> RouteCandidate | None:
    """Interactive prompt when two or more URL installation routes have equal score."""
    if not sys.stdin.isatty():
        return None
    from .tui import SelectOption, select_one

    options = [
        SelectOption(
            value=cand,
            label=cand.label,
            description=cand.reason,
            badge="requires sudo" if cand.requires_sudo else "",
        )
        for cand in tied
    ]
    return select_one(
        "Multiple equally suited installation routes were found:",
        options,
        default_index=0,
    )


def prompt_confirm(message: str) -> bool:
    if not sys.stdin.isatty():
        return False
    from .tui import prompt_confirm_choice

    return prompt_confirm_choice("Security confirmation required:", default=False, details=message)


def format_package_matches(query: str, matches: list[Any], warnings: list[str] | None = None) -> str:
    """Format ranked `orbo get` package search matches."""
    lines: list[str] = []
    if not matches:
        lines.append(f"{red('[FAILED]')} No matching packages found for '{query}'.")
        for w in warnings or []:
            lines.append(f"  {yellow('Warning:')} {w}")
        lines.append(f"  {bold('Suggestion:')} Check spelling, enable more managers (`orbo managers list`), or run `orbo ask \"{query}\"`.")
        return "\n".join(lines)

    lines.append(bold(f"Package matches for '{query}' ({len(matches)} found):"))
    for idx, match in enumerate(matches, start=1):
        ver = f" {match.route.version}" if match.route.version else ""
        tags = [match.route.manager]
        if match.verified:
            tags.append("verified")
        if match.route.requires_sudo:
            tags.append("sudo")
        best = f" {green('(best match)')}" if idx == 1 else ""
        lines.append(f"  {idx}. {bold(match.route.label)}{ver} {cyan('[' + ', '.join(tags) + ']')}{best}")
        if match.description:
            lines.append(f"     {match.description}")
        warn = match.route.metadata.get("non_app_warning") if isinstance(match.route.metadata, dict) else None
        if warn:
            lines.append(f"     {yellow('Warning:')} {warn}")
        if match.source_url:
            lines.append(f"     Source: {match.source_url}")
        elif match.route.target:
            lines.append(f"     Target: {match.route.target}")
    for w in warnings or []:
        lines.append(f"  {yellow('Note:')} {w}")
    return "\n".join(lines)


def format_self_install_action(action: SelfInstallAction) -> str:
    """Format a single `orbo self-install` step line."""
    if action.status == "ok":
        badge = green("[OK]")
    elif action.status == "already_ready":
        badge = cyan("[READY]")
    elif action.status == "dry_run":
        badge = yellow("[DRY-RUN]")
    elif action.status == "skipped":
        badge = yellow("[SKIPPED]")
    else:
        badge = red("[FAILED]")
    msg = action.message.removeprefix("[dry-run] ") if action.status == "dry_run" else action.message
    lines = [f"{badge} {bold(action.name)}: {msg}"]
    if action.suggestion:
        lines.append(f"  Suggestion: {action.suggestion}")
    return "\n".join(lines)


def format_self_install_results(
    actions: list[SelfInstallAction],
    *,
    already_ready: list[ManagerStatus] | None = None,
    foreign_distro: list[ManagerStatus] | None = None,
    manual_only: list[ManagerStatus] | None = None,
    dry_run: bool = False,
) -> str:
    """Format a complete `orbo self-install` execution or dry-run report."""
    header = bold("orbo self-install preview (dry-run):" if dry_run else "orbo self-install summary:")
    lines = [header]
    for act in actions:
        lines.append("  " + format_self_install_action(act).replace("\n", "\n  "))

    ok_cnt = sum(1 for a in actions if a.status == "ok")
    ready_cnt = sum(1 for a in actions if a.status == "already_ready")
    dry_cnt = sum(1 for a in actions if a.status == "dry_run")
    fail_cnt = sum(1 for a in actions if a.status == "failed")
    skip_cnt = sum(1 for a in actions if a.status == "skipped")

    lines.append("")
    if dry_run:
        lines.append(f"  Planned: {yellow(str(dry_cnt))}  Already ready: {cyan(str(ready_cnt))}")
    else:
        lines.append(
            f"  Completed: {green(str(ok_cnt))}  Already ready: {cyan(str(ready_cnt))}  "
            f"Skipped: {yellow(str(skip_cnt))}  Failed: {red(str(fail_cnt))}"
        )

    if already_ready:
        names = ", ".join(m.name for m in already_ready)
        lines.append(f"  Already installed & enabled ({len(already_ready)}): {names}")
    if foreign_distro:
        names = ", ".join(m.name for m in foreign_distro)
        lines.append(f"  Skipped foreign-distro managers ({len(foreign_distro)}): {names}")
    if manual_only:
        lines.append("  Manual-only installers on this host:")
        for m in manual_only:
            lines.append(f"    - {m.name}: {m.install_hint}")
    return "\n".join(lines)


def _paint_score(score: int) -> str:
    label = f"{score}/5"
    if score >= 4:
        return green(label)
    if score == 3:
        return yellow(label)
    return red(label)


def format_hooks_status(config: Any, auth_status: dict[str, Any]) -> str:
    """Format current hook toggles, lite model, and Gemini auth readiness."""
    from .config import HOOK_SPECS

    lines = [bold("orbo hooks configuration (all disabled by default):")]
    ai_state = green(f"{auth_status['active_mode']} ({auth_status['active_source']})") if auth_status.get("configured") else yellow("not configured")
    lines.append(f"  Hooks model:  {config.hooks_model}")
    lines.append(f"  Gemini auth:  {ai_state}")
    lines.append("")
    for key, label, desc in HOOK_SPECS:
        on = config.hook_enabled(key)
        badge = green("enabled ") if on else yellow("disabled")
        lines.append(f"  [{badge}] {bold(key):<22} {label}")
        lines.append(f"             {desc}")
    custom_hooks = getattr(config, "custom_hooks", []) or []
    lines.append("")
    if not custom_hooks:
        lines.append(f"  Custom hooks: none (create one via `orbo hooks` or `orbo hooks create \"...\"`).")
    else:
        lines.append(bold(f"  Custom hooks ({len(custom_hooks)}):"))
        for hk in custom_hooks:
            badge = green("enabled ") if hk.enabled else yellow("disabled")
            lines.append(
                f"    [{badge}] {bold(hk.id):<20} {hk.name} "
                f"{cyan(f'[{hk.event} · {hk.kind} · on_failure={hk.on_failure}]')}"
            )
            if hk.description:
                lines.append(f"               {hk.description}")
            body = hk.command if hk.kind == "shell_command" else hk.prompt
            if body:
                snippet = body.replace("\n", " ")[:100]
                lbl = "Cmd:" if hk.kind == "shell_command" else "Prompt:"
                lines.append(f"               {lbl} {snippet}")
    return "\n".join(lines)


def format_custom_hook_draft(draft: Any) -> str:
    """Format a Gemini-authored CustomHook draft for review before saving."""
    if not draft.ok or draft.hook is None:
        lines = [f"{red('[FAILED]')} Could not generate custom hook ({draft.model})."]
        if draft.error:
            lines.append(f"  Reason:     {draft.error}")
        if draft.suggestion:
            lines.append(f"  Suggestion: {draft.suggestion}")
        return "\n".join(lines)
    hk = draft.hook
    lines = [
        bold(f"Draft custom hook (authored by {draft.model}):"),
        f"  ID:          {bold(hk.id)}",
        f"  Name:        {hk.name}",
        f"  Description: {hk.description}",
        f"  Event:       {cyan(hk.event)}",
        f"  Kind:        {cyan(hk.kind)}",
        f"  On failure:  {hk.on_failure}",
    ]
    if hk.kind == "gemini_prompt":
        lines.append(f"  Prompt:\n    {hk.prompt}")
    else:
        lines.append(f"  Command:\n    {yellow(hk.command)}")
        lines.append(f"  Timeout:     {hk.timeout_seconds}s")
    if draft.explanation:
        lines.append(f"  Rationale:   {draft.explanation}")
    if draft.security_notes:
        lines.append(yellow("  Security notes:"))
        for note in draft.security_notes:
            lines.append(f"    ! {note}")
    return "\n".join(lines)


def format_custom_hook_results(results: list[Any]) -> str:
    """Format execution outcomes of enabled custom hooks."""
    lines: list[str] = []
    for res in results:
        if res.status == "ok":
            badge = green(f"[HOOK:{res.hook_id}]")
        elif res.status == "dry_run":
            badge = yellow(f"[DRY-RUN:HOOK:{res.hook_id}]")
        elif res.status in {"warn", "confirm", "error"}:
            badge = yellow(f"[HOOK:{res.hook_id}]")
        else:
            badge = red(f"[BLOCKED:HOOK:{res.hook_id}]")
        lines.append(f"{badge} {res.message}")
        for det in res.details:
            lines.append(f"  - {det}")
    return "\n".join(lines)


def format_trust_check(result: Any) -> str:
    """Format `warn_untrusted` Gemini Lite hook verdict."""
    if not result.ok:
        return f"{yellow('[HOOK:WARN]')} Gemini Lite trust hook skipped: {result.error}"
    if result.trust_level == "trusted":
        return f"{green('[HOOK:TRUSTED]')} ({result.model}, {_paint_score(result.score)}) {result.summary or 'Looks official & trustworthy.'}"
    badge = red("[HOOK:UNTRUSTED]") if result.trust_level == "untrusted" else yellow("[HOOK:CAUTION]")
    lines = [f"{badge} ({result.model}, score {_paint_score(result.score)}) {result.summary or 'Questionable or unverified install source.'}"]
    for reason in result.reasons:
        lines.append(f"  - {reason}")
    if result.safer_alternative:
        lines.append(f"  {bold('Safer alternative:')} {result.safer_alternative}")
    return "\n".join(lines)


def format_system_package_list(packages: list[Any]) -> str:
    """Format system-wide packages gathered across all sources grouped by source."""
    if not packages:
        return "No installed packages discovered."
    by_source: dict[str, list[Any]] = {}
    for p in packages:
        by_source.setdefault(p.source, []).append(p)
    lines = [bold(f"Installed packages across all sources ({len(packages)} total):")]
    for src, items in by_source.items():
        broken_cnt = sum(1 for i in items if i.broken_updater)
        broken_note = f", {red(f'{broken_cnt} broken')}" if broken_cnt else ""
        lines.append(f"\n  {bold(src.upper())} ({len(items)}{broken_note})")
        for item in items:
            ver = item.version or "-"
            extra_parts = []
            if item.source == "orbo" and item.manager:
                extra_parts.append(item.manager)
            if item.verify_status:
                extra_parts.append(f"verify={item.verify_status}")
            if item.notes:
                extra_parts.append(item.notes)
            extra = f"  [{', '.join(extra_parts)}]" if extra_parts else ""
            if item.broken_updater:
                lines.append(f"    {red('!')} {bold(item.name):<24} {ver:<16}{extra}")
                if item.broken_reason:
                    lines.append(f"        {red('Broken:')} {item.broken_reason}")
            else:
                lines.append(f"    - {bold(item.name):<24} {ver:<16}{extra}")
    return "\n".join(lines)


def format_package_audit(report: Any) -> str:
    """Format Gemini Lite package method + trustworthiness (1-5) audit & proposed repairs."""
    lines: list[str] = []
    header_suffix = f" ({report.audited_count}/{report.total_count} packages via {report.model})"
    if not report.ok:
        lines.append(f"{yellow('[HOOK:AUDIT]')} {report.summary}")
        if report.error:
            lines.append(f"  Reason: {report.error}")
    else:
        lines.append(bold(f"Gemini Lite package audit{header_suffix}:"))
        if report.summary:
            lines.append(f"  {report.summary}")
    if report.system_suggestions:
        lines.append(bold("\n  System & install-method suggestions:"))
        for s in report.system_suggestions:
            lines.append(f"    - {s}")
    if report.entries:
        lines.append(bold("\n  Package ratings (1=worst, 5=best):"))
        for entry in report.entries:
            flags_str = f" [{', '.join(entry.flags)}]" if entry.flags else ""
            lines.append(
                f"    - {bold(entry.name):<22} ({entry.source})  "
                f"trust={_paint_score(entry.trust_score)}  method={_paint_score(entry.method_rating)}{cyan(flags_str)}"
            )
            if entry.reason:
                lines.append(f"        Note: {entry.reason}")
            if entry.method_suggestion:
                lines.append(f"        Method change: {yellow(entry.method_suggestion)}")
            if entry.better_alternative:
                lines.append(f"        Better alt:    {green(entry.better_alternative)}")
    if report.repairs:
        lines.append(bold(f"\n  Proposed updater & hook repairs ({len(report.repairs)}):"))
        for idx, rep in enumerate(report.repairs, start=1):
            lines.append(
                f"    {idx}. {bold(rep.target)} [{cyan(rep.action)} · {rep.source}]: {rep.reason}"
                + (f" ({rep.value})" if rep.value else "")
            )
    return "\n".join(lines)


def format_repair_outcomes(outcomes: list[Any]) -> str:
    """Format execution outcomes of applied repair proposals."""
    if not outcomes:
        return "No repairs executed."
    lines = [bold("Repair results:")]
    for out in outcomes:
        if out.status == "ok":
            badge = green("[REPAIRED]")
        elif out.status == "dry_run":
            badge = yellow("[DRY-RUN]")
        elif out.status == "skipped":
            badge = cyan("[SKIPPED]")
        else:
            badge = red("[FAILED]")
        lines.append(f"  {badge} {bold(out.proposal.target)} ({out.proposal.action}): {out.message}")
        if out.suggestion:
            lines.append(f"    Suggestion: {out.suggestion}")
    return "\n".join(lines)


def format_debug_result(result: Any) -> str:
    """Format a `DebugAnalysisResult` from `orbo debug`."""
    if not result.ok:
        lines = [f"{red('[FAILED]')} Gemini debug analysis failed (model: {result.model})."]
        if result.log_path:
            lines.append(f"  Log file:   {result.log_path}")
        if result.reason:
            lines.append(f"  {bold('Reason:')}     {result.reason}")
        if result.suggestion:
            lines.append(f"  {bold('Suggestion:')} {result.suggestion}")
        return "\n".join(lines)

    lines = [bold(f"orbo debug with Gemini ({result.model} via {result.auth_mode or 'auth'}):")]
    if result.log_path:
        lines.append(f"  Analyzed log: {cyan(result.log_path)}")
    if result.summary:
        lines.append(f"\n  {bold('Summary:')}    {result.summary}")
    if result.root_cause:
        lines.append(f"  {bold('Root cause:')} {result.root_cause}")
    if result.likely_causes:
        lines.append(bold("\n  Likely causes:"))
        for c in result.likely_causes:
            lines.append(f"    - {c}")
    if result.fix_steps:
        lines.append(bold("\n  Recommended fix steps:"))
        for idx, step in enumerate(result.fix_steps, start=1):
            lines.append(f"    {idx}. {step}")
    if result.orbo_commands:
        lines.append(bold("\n  Suggested orbo commands:"))
        for cmd in result.orbo_commands:
            lines.append(f"    $ {green(cmd)}")
    for w in result.warnings:
        lines.append(f"  {yellow('Note:')} {w}")
    return "\n".join(lines)


def format_retained_logs(logs: list[dict[str, Any]], *, retain_enabled: bool, logs_dir: str) -> str:
    """Format retained install/update logs overview."""
    state = green("enabled") if retain_enabled else yellow("disabled (only last failure kept)")
    lines = [
        bold("orbo install & debug logs:"),
        f"  Retain all logs: {state}",
        f"  Logs directory:  {logs_dir}",
    ]
    if not logs:
        lines.append("\n  No saved logs found yet.")
        if not retain_enabled:
            lines.append("  Enable full log retention with: `orbo config set retain_logs on`")
        return "\n".join(lines)
    lines.append(bold(f"\n  Available logs ({len(logs)}):"))
    for idx, entry in enumerate(logs, start=1):
        tag = yellow("[last failure]") if entry.get("kind") == "last_failure" else cyan("[retained]")
        lines.append(f"    {idx}. {bold(str(entry['name']))} {tag}  ({entry['size']} bytes, {entry['mtime']})")
    lines.append("\n  Diagnose with Gemini: `orbo debug`  |  View locally: `orbo debug --show`")
    return "\n".join(lines)


def format_history(
    history: dict[str, list[dict[str, Any]]],
    *,
    target_label: str | None = None,
) -> str:
    """Format update and verification history records."""
    updates = history.get("updates") or []
    verifications = history.get("verifications") or []
    header = f"History for '{target_label}':" if target_label else "orbo update & verification history:"
    lines = [bold(header)]
    if not updates and not verifications:
        lines.append("  No history entries recorded yet.")
        return "\n".join(lines)

    if updates:
        lines.append(bold(f"\n  Updates & rollbacks ({len(updates)}):"))
        for entry in updates:
            status = str(entry.get("status") or "")
            if status == "updated":
                badge = green("[UPDATED]")
            elif status == "rolled_back":
                badge = cyan("[ROLLED-BACK]")
            elif status == "up_to_date":
                badge = cyan("[UP-TO-DATE]")
            elif status == "skipped_integrity":
                badge = red("[BLOCKED]")
            elif status == "skipped_local":
                badge = yellow("[SKIPPED]")
            else:
                badge = red("[FAILED]")
            name = entry.get("name") or entry.get("install_id") or "-"
            mgr = f" [{entry['manager']}]" if entry.get("manager") else ""
            old_v = entry.get("old_version") or "?"
            new_v = entry.get("new_version") or "?"
            ver_part = f" ({old_v} -> {new_v})" if entry.get("old_version") or entry.get("new_version") else ""
            ran_at = entry.get("ran_at") or ""
            lines.append(f"    {badge} {bold(str(name))}{mgr}{ver_part}  {ran_at}")
            if entry.get("message"):
                lines.append(f"      {entry['message']}")

    if verifications:
        lines.append(bold(f"\n  Verifications ({len(verifications)}):"))
        for entry in verifications:
            status = str(entry.get("status") or "")
            badge = green("[OK]") if status == "OK" else (yellow(f"[{status}]") if status == "WARN" else red(f"[{status}]"))
            name = entry.get("name") or entry.get("install_id") or "-"
            mgr = f" [{entry['manager']}]" if entry.get("manager") else ""
            checked_at = entry.get("checked_at") or ""
            lines.append(f"    {badge} {bold(str(name))}{mgr}  {checked_at}")
    return "\n".join(lines)


def format_backups(snapshots: list[Any]) -> str:
    """Format stored rollback snapshots."""
    if not snapshots:
        return "No rollback snapshots stored yet. Backups are created automatically when local/managed installs are upgraded or overwritten."
    lines = [bold(f"Stored rollback snapshots ({len(snapshots)}):")]
    for idx, snap in enumerate(snapshots, start=1):
        ver = snap.version or "?"
        lines.append(
            f"  {idx}. {bold(snap.name)} {cyan(f'v{ver}')} [{snap.manager}/{snap.install_kind}]  "
            f"snapshot={snap.snapshot_id}  ({snap.created_at})"
        )
    lines.append("\n  Restore with: `orbo rollback <name>` (or `orbo rollback --snapshot <id>`).")
    return "\n".join(lines)


def format_bundle_import_result(summary: dict[str, Any]) -> str:
    """Format summary of `orbo import` bundle installation."""
    header = "orbo import preview (dry-run):" if summary.get("dry_run") else "orbo import summary:"
    lines = [bold(header)]
    for item in summary.get("results") or []:
        st = item.get("status")
        name = bold(str(item.get("name") or ""))
        mgr = item.get("manager") or ""
        mgr_tag = f" [{mgr}]" if mgr else ""
        if st == "installed":
            badge = green("[OK]")
            lines.append(f"  {badge} {name}{mgr_tag}: {item.get('message', '')}")
        elif st == "dry_run":
            badge = yellow("[DRY-RUN]")
            lines.append(f"  {badge} {name}{mgr_tag}: {item.get('message', '')}")
        elif st == "skipped":
            badge = cyan("[SKIPPED]")
            lines.append(f"  {badge} {name}{mgr_tag}: {item.get('message', '')}")
        else:
            badge = red("[FAILED]")
            lines.append(f"  {badge} {name}{mgr_tag}: {item.get('reason', 'failed')}")
            if item.get("suggestion"):
                lines.append(f"    Suggestion: {item['suggestion']}")
    lines.append(
        f"\n  Total: {summary.get('total', 0)}  "
        f"Installed/planned: {green(str(summary.get('installed', 0)))}  "
        f"Skipped: {cyan(str(summary.get('skipped', 0)))}  "
        f"Failed: {red(str(summary.get('failed', 0)))}"
    )
    return "\n".join(lines)


def format_setup_plan(plan: Any) -> str:
    """Format a `SetupPlanResult` showing hardware context, grouped suggestions, and mandatory flags."""
    if not plan.ok:
        lines = [f"{red('[FAILED]')} Setup planning failed for '{plan.profile}' (model: {plan.model})."]
        if plan.reason:
            lines.append(f"  {bold('Reason:')}     {plan.reason}")
        if plan.suggestion:
            lines.append(f"  {bold('Suggestion:')} {plan.suggestion}")
        return "\n".join(lines)

    lines = [bold(f"orbo setup plan for '{plan.profile}' ({plan.model} via {plan.auth_mode or 'auth'}):")]
    specs = getattr(plan, "specs", None)
    if specs is not None:
        gpu_desc = specs.gpu_name or specs.gpu_vendor
        if specs.cuda_available:
            gpu_desc += " (CUDA)"
        elif specs.rocm_available:
            gpu_desc += " (ROCm)"
        if specs.gpu_vram_mb:
            gpu_desc += f" {specs.gpu_vram_mb} MB"
        sess = f"{specs.desktop} · {specs.session_type}" if specs.desktop else specs.session_type
        fuse_note = "libfuse2 ok" if specs.has_libfuse2 else "no libfuse2"
        lines.append(
            f"  System:   {specs.os_name} ({specs.arch}) · {specs.cpu_cores} cores · "
            f"{specs.ram_total_gb} GB RAM · {specs.disk_free_gb} GB free · GPU: {gpu_desc} · {sess} · {fuse_note}"
        )
        lines.append(
            f"  Tracked:  {len(specs.tracked_installs)} orbo-managed, "
            f"{specs.total_discovered_packages} total discovered packages"
        )
    pages_helper = getattr(plan, "pages", None)
    num_pages = len(pages_helper()) if callable(pages_helper) else max(1, min(4, len(plan.groups)))
    if plan.overview:
        lines.append(f"\n  {plan.overview}")
    if plan.groups:
        lines.append(f"  Layout:   {len(plan.groups)} categories across {num_pages} page(s)")

    for grp in plan.groups:
        lines.append(bold(f"\n  === {grp.title} ==="))
        if grp.description:
            lines.append(f"    {grp.description}")
        for idx, s in enumerate(grp.suggestions, start=1):
            tags: list[str] = []
            if s.preferred_route:
                tags.append(s.preferred_route)
            if s.mandatory:
                tags.append("MANDATORY")
            if getattr(s, "pairing_group", ""):
                tags.append(f"pair: {s.pairing_group}")
            if s.already_installed:
                tags.append(f"installed: {s.installed_source or 'yes'}")
            badge = f" {cyan('[' + ', '.join(tags) + ']')}" if tags else ""
            marker = green("*") if s.mandatory else "-"
            lines.append(f"    {marker} {idx}. {bold(s.name)}{badge}")
            if s.summary:
                lines.append(f"         {s.summary}")
            if s.why_for_system:
                lines.append(f"         System fit: {s.why_for_system}")
            if s.mandatory and s.mandatory_reason:
                lines.append(f"         Mandatory:  {yellow(s.mandatory_reason)}")
            if s.direct_url:
                lines.append(f"         URL:        {s.direct_url}")

    for w in getattr(plan, "warnings", []) or []:
        lines.append(f"  {yellow('Note:')} {w}")
    return "\n".join(lines)
