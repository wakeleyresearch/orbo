"""Terminal output formatting helpers (color-aware + JSON-friendly)."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from .ai import AskResult
from .models import (
    InstallResult,
    ManagerStatus,
    RouteCandidate,
    TrackedInstall,
    UpdateItem,
    VerificationReport,
)


def _use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def _paint(text: str, code: str) -> str:
    if not _use_color():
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
        lines.append(f"{prefix} {result.message}")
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
        if item.status == "updated":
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
        lines.append(f"{badge} {bold(item.name)} [{item.manager}]{ver}: {item.message}")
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
