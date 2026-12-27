"""Interactive configuration wizard and pickers for orbo."""

from __future__ import annotations

import json
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

from .ai import (
    AskRecommendation,
    auth_status_summary,
    clear_auth,
    debug_with_gemini,
    run_oauth_login,
    save_api_key,
)
from .config import (
    AUTH_MODE_CHOICES,
    AppPaths,
    BOOL_SETTING_SPECS,
    CONTAINER_RUNTIME_CHOICES,
    Config,
    DEFAULT_TIE_BREAK_ORDER,
    GEMINI_MODEL_CHOICES,
    HOOK_MODEL_CHOICES,
    HOOK_SPECS,
    ON_TIE_CHOICES,
    default_hooks_dict,
    save_config,
)
from .containers import probe_container_environment
from .hooks import GeneratedHookDraft, generate_custom_hook_with_gemini
from .managers import (
    CONTAINER_MANAGERS,
    SelfInstallOverview,
    execute_self_install,
    get_manager_status,
    get_self_install_overview,
    install_manager,
    list_managers,
)
from .models import SelfInstallAction, TrackedInstall
from .output import _paint
from .setup import paginate_setup_groups
from .tui import (
    CheckItem,
    InputFn,
    KeyReader,
    SecretFn,
    SelectOption,
    _RawSession,
    _can_use_raw_mode,
    _term_size,
    _window_bounds,
    prompt_confirm_choice,
    prompt_text,
    reorder_list,
    select_one,
    toggle_many,
)


def _merge_tie_break_order(current: Sequence[str]) -> list[str]:
    """Preserve user ordering while appending any missing default routes."""
    seen: set[str] = set()
    merged: list[str] = []
    for name in current:
        if name not in seen:
            seen.add(name)
            merged.append(name)
    for name in DEFAULT_TIE_BREAK_ORDER:
        if name not in seen:
            seen.add(name)
            merged.append(name)
    return merged


def _pick_model(
    current_model: str,
    *,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> str | None:
    options: list[SelectOption] = []
    preset_names = {name for name, _ in GEMINI_MODEL_CHOICES}
    default_idx = 0
    for idx, (name, desc) in enumerate(GEMINI_MODEL_CHOICES):
        badge = "current" if name == current_model else ""
        if name == current_model:
            default_idx = idx
        options.append(SelectOption(value=name, label=name, description=desc, badge=badge))
    if current_model and current_model not in preset_names:
        default_idx = len(options)
        options.append(
            SelectOption(
                value=current_model,
                label=current_model,
                description="Currently configured custom model",
                badge="current",
            )
        )
    options.append(
        SelectOption(
            value="__custom__",
            label="Custom model ID…",
            description="Enter any Gemini model identifier manually",
        )
    )
    chosen = select_one(
        "Default Gemini model",
        options,
        default_index=default_idx,
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )
    if chosen is None:
        return None
    if chosen == "__custom__":
        custom = prompt_text(
            "Enter custom Gemini model ID",
            default=current_model,
            allow_empty=False,
            input_fn=input_fn,
            out=out,
        )
        return custom if custom else None
    return str(chosen)


def _pick_auth_mode(
    current_mode: str,
    *,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> str | None:
    default_idx = 0
    options: list[SelectOption] = []
    for idx, (mode, desc) in enumerate(AUTH_MODE_CHOICES):
        if mode == current_mode:
            default_idx = idx
        options.append(
            SelectOption(
                value=mode,
                label=mode,
                description=desc,
                badge="current" if mode == current_mode else "",
            )
        )
    chosen = select_one(
        "AI authentication mode",
        options,
        default_index=default_idx,
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )
    return str(chosen) if chosen is not None else None


def _build_manager_check_items(config: Config) -> list[CheckItem]:
    items: list[CheckItem] = []
    for st in list_managers(config, probe_versions=False):
        badge = f"{st.category}"
        if not st.installed:
            badge = f"{st.category}, missing"
            desc = f"{st.description} ({st.install_hint})" if st.install_hint else st.description
        else:
            desc = st.description
        items.append(
            CheckItem(
                value=st.name,
                label=st.name,
                checked=st.enabled,
                description=desc,
                badge=badge,
                disabled=not st.installed,
            )
        )
    return items


def _apply_manager_selection(config: Config, selected: Sequence[str]) -> None:
    selected_set = set(selected)
    for st in list_managers(config, probe_versions=False):
        if not st.installed:
            continue
        config.enabled_managers[st.name] = st.name in selected_set


def run_interactive_managers_select(
    paths: AppPaths,
    config: Config,
    *,
    persist: bool = True,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> list[str] | None:
    """Checkbox selector to enable/disable installed package managers."""
    target = out if out is not None else sys.stdout
    items = _build_manager_check_items(config)
    selected = toggle_many(
        "Enabled package managers & installers",
        items,
        subtitle="Installed tools can be toggled; missing tools are disabled (run `orbo managers install`).",
        key_reader=key_reader,
        input_fn=input_fn,
        out=target,
    )
    if selected is None:
        return None
    _apply_manager_selection(config, selected)
    if persist:
        save_config(paths, config)
        target.write(f"Saved {len(selected)} enabled manager(s) to {paths.config_file}.\n")
        target.flush()
    return [str(x) for x in selected]


def run_interactive_managers_install(
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool = False,
    no_sudo: bool = False,
    allow_scripts: bool = False,
    persist: bool = True,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
    installer_fn: Callable[..., tuple[bool, str, str | None]] = install_manager,
) -> list[str]:
    """Checkbox picker to install missing supported package managers."""
    target = out if out is not None else sys.stdout
    statuses = list_managers(config, probe_versions=False)
    missing = [s for s in statuses if not s.installed]
    auto_installable = [s for s in missing if s.install_supported]
    manual_only = [s for s in missing if not s.install_supported and not s.distro_native]

    if not auto_installable:
        target.write("No missing package managers with automatic installation were found.\n")
        if manual_only:
            target.write("Manual install options:\n")
            for m in manual_only:
                target.write(f"  - {m.name}: {m.install_hint}\n")
        target.flush()
        return []

    items = [
        CheckItem(
            value=m.name,
            label=m.name,
            checked=False,
            description=m.description,
            badge=(
                f"{m.category} · official script"
                if m.requires_script_consent
                else (f"{m.category} · binary" if m.install_method == "binary" else m.category)
            ),
        )
        for m in auto_installable
    ]
    subtitle = (
        f"{len(manual_only)} other missing manager(s) require manual installation."
        if manual_only
        else "Selected managers will be installed and enabled automatically."
    )
    chosen = toggle_many(
        "Install missing package managers",
        items,
        subtitle=subtitle,
        key_reader=key_reader,
        input_fn=input_fn,
        out=target,
    )
    if not chosen:
        return []

    if not dry_run:
        confirmed = prompt_confirm_choice(
            f"Install {len(chosen)} package manager(s): {', '.join(chosen)}?",
            default=False,
            input_fn=input_fn,
            out=target,
        )
        if not confirmed:
            target.write("Cancelled.\n")
            target.flush()
            return []

    confirm_cb = lambda msg: prompt_confirm_choice(
        "Security confirmation for official installer script:",
        default=False,
        details=msg,
        input_fn=input_fn,
        out=target,
    )
    live_tty = bool(
        key_reader is None
        and input_fn is None
        and sys.stdin.isatty()
        and getattr(target, "isatty", lambda: False)()
    )

    installed_names: list[str] = []
    from .progress import InstallSession

    with InstallSession(
        action="managers-install",
        label=", ".join(str(n) for n in chosen),
        paths=paths,
        config=config,
        total_items=len(chosen),
        json_mode=False,
        dry_run=dry_run,
        quiet=(out is not None),
    ) as session:
        for idx, name in enumerate(chosen, start=1):
            session.start_item(idx, len(chosen), str(name))
            if installer_fn is install_manager:
                ok, msg, suggestion = install_manager(
                    str(name),
                    paths=paths,
                    config=config,
                    dry_run=dry_run,
                    no_sudo=no_sudo,
                    allow_scripts=allow_scripts,
                    confirm_prompter=confirm_cb,
                    interactive_io=live_tty,
                )
            else:
                ok, msg, suggestion = installer_fn(name, dry_run=dry_run)
            session.finish_item(str(name), ok=ok, summary=msg[:80])
            prefix = "[OK]" if ok else "[FAILED]"
            target.write(f"{prefix} {msg}\n")
            if not ok and suggestion:
                target.write(f"  Suggestion: {suggestion}\n")
            if ok:
                installed_names.append(str(name))
                if not dry_run:
                    config.enabled_managers[str(name)] = True
                    if str(name) in CONTAINER_MANAGERS and not config.offer_containers:
                        config.offer_containers = True
        session.finalize(ok=(len(installed_names) == len(chosen)))
    if installed_names and not dry_run and persist:
        save_config(paths, config)
    target.flush()
    return installed_names


def _format_self_install_badge(category: str, action: str, method: str, requires_sudo: bool, requires_script_consent: bool) -> str:
    if action == "enable":
        return f"{category} · enable"
    if requires_script_consent or method == "script":
        return f"{category} · official script"
    if method == "binary":
        return f"{category} · binary"
    if requires_sudo:
        return f"{category} · sudo"
    return f"{category} · {method or 'native'}"


def run_interactive_self_install(
    paths: AppPaths,
    config: Config,
    *,
    dry_run: bool = False,
    no_sudo: bool = False,
    allow_scripts: bool = False,
    include_containers: bool = False,
    exclude_containers: bool = False,
    skip_self: bool = False,
    persist: bool = True,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
    installer_fn: Callable[..., tuple[bool, str, str | None]] = install_manager,
    overview_fn: Callable[..., SelfInstallOverview] | None = None,
) -> tuple[list[SelfInstallAction], bool]:
    """Interactive checklist to self-install orbo (launcher + PATH) and all offered installers."""
    target = out if out is not None else sys.stdout
    overview = (overview_fn or get_self_install_overview)(
        config,
        paths=paths,
        include_containers=include_containers,
        exclude_containers=exclude_containers,
        no_sudo=no_sudo,
    )

    def _emit_line(act: SelfInstallAction) -> None:
        tag = {
            "ok": "[OK]",
            "already_ready": "[READY]",
            "dry_run": "[DRY-RUN]",
            "skipped": "[SKIPPED]",
        }.get(act.status, "[FAILED]")
        msg = act.message.removeprefix("[dry-run] ") if act.status == "dry_run" else act.message
        target.write(f"{tag} {act.name}: {msg}\n")
        if act.suggestion:
            target.write(f"  Suggestion: {act.suggestion}\n")
        target.flush()

    if not overview.candidates:
        target.write("All applicable offered installers are already installed and enabled.\n")
        actions, changed = execute_self_install(
            [],
            paths,
            config,
            dry_run=dry_run,
            no_sudo=no_sudo,
            allow_scripts=allow_scripts,
            skip_self=skip_self,
            persist=persist,
            on_action=_emit_line,
        )
        if overview.foreign_distro:
            skipped = ", ".join(m.name for m in overview.foreign_distro)
            target.write(f"Skipped foreign-distro managers: {skipped}\n")
        if overview.manual_only:
            target.write("Manual-only installers on this host:\n")
            for m in overview.manual_only:
                target.write(f"  - {m.name}: {m.install_hint}\n")
        target.flush()
        return actions, changed

    items: list[CheckItem] = []
    by_name = {c.status.name: c for c in overview.candidates}
    for cand in overview.candidates:
        st = cand.status
        plan = cand.plan
        badge = _format_self_install_badge(
            st.category,
            cand.action,
            plan.method,
            plan.requires_sudo,
            plan.requires_script_consent,
        )
        if cand.action == "enable":
            desc = f"Already installed — enable in config ({st.description})"
        elif st.name == "flatpak":
            desc = f"{st.description} (+ Flathub remote)"
        else:
            desc = st.description
        items.append(
            CheckItem(
                value=st.name,
                label=st.name,
                checked=cand.default_selected,
                description=desc,
                badge=badge,
            )
        )

    subtitle_parts = [f"{len(overview.already_ready)} already ready"]
    if overview.foreign_distro:
        subtitle_parts.append(f"{len(overview.foreign_distro)} foreign-distro skipped")
    subtitle_parts.append("Space toggles · Enter proceeds · q/Esc cancels")
    chosen = toggle_many(
        "orbo self-install — offered installers",
        items,
        subtitle="  •  ".join(subtitle_parts),
        key_reader=key_reader,
        input_fn=input_fn,
        out=target,
    )
    if chosen is None:
        target.write("Cancelled.\n")
        target.flush()
        return [], False

    chosen_names = [str(x) for x in chosen]
    if not chosen_names and skip_self:
        target.write("No installers selected.\n")
        target.flush()
        return [], False

    to_install = [n for n in chosen_names if n in by_name and by_name[n].action == "install"]
    to_enable = [n for n in chosen_names if n in by_name and by_name[n].action == "enable"]
    sudo_names = [n for n in to_install if by_name[n].plan.requires_sudo]
    script_names = [n for n in to_install if by_name[n].plan.requires_script_consent]
    container_names = [n for n in chosen_names if n in CONTAINER_MANAGERS]

    if not dry_run:
        summary_lines: list[str] = []
        if not skip_self:
            summary_lines.append(f"  - Ensure `orbo` executable and {paths.bin_dir} on PATH")
        if to_install:
            summary_lines.append(f"  - Install ({len(to_install)}): {', '.join(to_install)}")
        if to_enable:
            summary_lines.append(f"  - Enable already-installed ({len(to_enable)}): {', '.join(to_enable)}")
        if sudo_names:
            summary_lines.append(f"  - Requires sudo: {', '.join(sudo_names)}")
        if script_names:
            summary_lines.append(
                f"  - Official installer script(s) (will prompt for consent): {', '.join(script_names)}"
            )
        if container_names and not config.offer_containers:
            summary_lines.append(
                f"  - Will enable optional container support (offer_containers = true) for: {', '.join(container_names)}"
            )
        confirmed = prompt_confirm_choice(
            "Self-install plan",
            default=False,
            details="\n".join(summary_lines),
            input_fn=input_fn,
            out=target,
        )
        if not confirmed:
            target.write("Cancelled.\n")
            target.flush()
            return [], False

    confirm_cb = lambda msg: prompt_confirm_choice(
        "Security confirmation for official installer script:",
        default=False,
        details=msg,
        input_fn=input_fn,
        out=target,
    )
    live_tty = bool(
        key_reader is None
        and input_fn is None
        and sys.stdin.isatty()
        and getattr(target, "isatty", lambda: False)()
    )

    from .progress import InstallSession

    with InstallSession(
        action="self-install",
        label=f"{len(chosen_names)} installers",
        paths=paths,
        config=config,
        total_items=max(1, len(chosen_names)),
        json_mode=False,
        dry_run=dry_run,
        quiet=(out is not None),
    ) as session:
        actions, changed = execute_self_install(
            chosen_names,
            paths,
            config,
            dry_run=dry_run,
            no_sudo=no_sudo,
            allow_scripts=allow_scripts,
            skip_self=skip_self,
            persist=persist,
            confirm_prompter=confirm_cb,
            interactive_io=live_tty,
            installer_fn=installer_fn,
            action_map={c.status.name: c.action for c in overview.candidates},
            on_action=_emit_line,
        )
        session.finalize(ok=all(a.status != "failed" for a in actions))

    if changed and persist and not dry_run:
        target.write(f"Saved updated installer config to {paths.config_file} (mode 0600).\n")
    if overview.manual_only:
        target.write("Manual-only installers on this host:\n")
        for m in overview.manual_only:
            target.write(f"  - {m.name}: {m.install_hint}\n")
    target.flush()
    return actions, changed


def _edit_ai_settings(
    paths: AppPaths,
    config: Config,
    *,
    persist_immediately: bool = False,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    secret_fn: SecretFn | None = None,
    out: TextIO | None = None,
) -> bool:
    """Interactive submenu for AI model, auth mode, and credentials.

    Returns True if any Config field was modified.
    """
    target = out if out is not None else sys.stdout
    changed = False
    while True:
        status = auth_status_summary(paths, config)
        auth_badge = status["active_mode"] if status["configured"] else "not configured"
        options = [
            SelectOption(
                value="model",
                label="Default Gemini model",
                badge=config.default_model,
                description="Choose from preset models or enter a custom ID",
            ),
            SelectOption(
                value="mode",
                label="Authentication mode",
                badge=config.auth_mode,
                description="auto | api_key | oauth | gcloud",
            ),
            SelectOption(
                value="set_key",
                label="Set Gemini API key",
                badge="stored" if status["has_stored_api_key"] else "unset",
                description="Saves immediately to credentials.json (mode 0600)",
            ),
            SelectOption(
                value="oauth_login",
                label="Sign in with Google OAuth",
                badge="stored" if status["has_stored_oauth_token"] else "unset",
                description="Runs PKCE browser login immediately",
            ),
            SelectOption(
                value="status",
                label="Show auth status",
                badge=str(auth_badge),
                description="Inspect active credential source (no secrets printed)",
            ),
            SelectOption(
                value="logout",
                label="Clear stored credentials",
                description="Removes stored API key and OAuth token files immediately",
                disabled=not (status["has_stored_api_key"] or status["has_stored_oauth_token"]),
            ),
            SelectOption(value="back", label="Back"),
        ]
        choice = select_one(
            "AI / Gemini Settings",
            options,
            subtitle=f"Active auth: {auth_badge}  •  Model: {config.default_model}",
            key_reader=key_reader,
            input_fn=input_fn,
            out=target,
        )
        if choice is None or choice == "back":
            break
        if choice == "model":
            picked = _pick_model(
                config.default_model,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if picked and picked != config.default_model:
                config.default_model = picked
                changed = True
                if persist_immediately:
                    save_config(paths, config)
        elif choice == "mode":
            picked = _pick_auth_mode(
                config.auth_mode,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if picked and picked != config.auth_mode:
                config.auth_mode = picked
                changed = True
                if persist_immediately:
                    save_config(paths, config)
        elif choice == "set_key":
            key = prompt_text(
                "Enter Gemini API key",
                secret=True,
                allow_empty=False,
                input_fn=input_fn,
                secret_fn=secret_fn,
                out=target,
            )
            if key:
                save_api_key(paths, key)
                target.write(f"Saved Gemini API key to {paths.credentials_file} (mode 0600).\n")
                target.flush()
        elif choice == "oauth_login":
            cs_raw = prompt_text(
                "Path to Google OAuth client_secret.json (leave blank to use ORBO_OAUTH_CLIENT_ID)",
                allow_empty=True,
                input_fn=input_fn,
                out=target,
            )
            if cs_raw is None:
                continue
            project = prompt_text(
                "Optional Google Cloud project ID (leave blank for default)",
                allow_empty=True,
                input_fn=input_fn,
                out=target,
            )
            if project is None:
                continue
            open_browser = prompt_confirm_choice(
                "Open login URL in browser automatically?",
                default=True,
                input_fn=input_fn,
                out=target,
            )
            cs_path = Path(cs_raw).expanduser() if cs_raw else None
            ok, msg, suggestion = run_oauth_login(
                paths,
                client_secrets_path=cs_path,
                project_id=project or None,
                open_browser=open_browser,
            )
            target.write(f"{'[OK]' if ok else '[FAILED]'} {msg}\n")
            if not ok and suggestion:
                target.write(f"  Suggestion: {suggestion}\n")
            target.flush()
        elif choice == "status":
            st = auth_status_summary(paths, config)
            target.write(json.dumps(st, indent=2) + "\n")
            target.flush()
        elif choice == "logout":
            if prompt_confirm_choice(
                "Remove all stored orbo auth credentials?",
                default=False,
                input_fn=input_fn,
                out=target,
            ):
                removed = clear_auth(paths)
                if removed:
                    target.write(f"Removed: {', '.join(removed)}\n")
                else:
                    target.write("No stored auth files found.\n")
                target.flush()
    return changed


def run_interactive_auth_setup(
    paths: AppPaths,
    config: Config,
    *,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    secret_fn: SecretFn | None = None,
    out: TextIO | None = None,
) -> bool:
    """Standalone interactive Gemini auth and model wizard."""
    return _edit_ai_settings(
        paths,
        config,
        persist_immediately=True,
        key_reader=key_reader,
        input_fn=input_fn,
        secret_fn=secret_fn,
        out=out,
    )


def _edit_paths_and_limits(
    config: Config,
    *,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> bool:
    target = out if out is not None else sys.stdout
    changed = False

    def _validate_positive_int(raw: str) -> str | None:
        try:
            if int(raw) <= 0:
                return "Enter a positive integer greater than 0."
        except ValueError:
            return "Enter a valid whole number (e.g., 2048)."
        return None

    while True:
        options = [
            SelectOption(
                value="max_download_mb",
                label="Max download size (MB)",
                badge=str(config.max_download_mb),
                description="Safety cap for downloaded artifacts",
            ),
            SelectOption(
                value="bin_dir",
                label="Binary / symlink directory",
                badge=config.bin_dir or "default (~/.local/bin)",
                description="Type 'default' or 'none' to clear override",
            ),
            SelectOption(
                value="apps_dir",
                label="AppImage directory",
                badge=config.apps_dir or "default (~/Applications)",
                description="Type 'default' or 'none' to clear override",
            ),
            SelectOption(
                value="npm_prefix",
                label="npm global prefix",
                badge=config.npm_prefix or "default (<bin_dir parent>)",
                description="Type 'default' or 'none' to clear override",
            ),
            SelectOption(value="back", label="Back"),
        ]
        choice = select_one(
            "Paths & Download Limits",
            options,
            key_reader=key_reader,
            input_fn=input_fn,
            out=target,
        )
        if choice is None or choice == "back":
            break
        if choice == "max_download_mb":
            raw = prompt_text(
                "Maximum download size in MB",
                default=str(config.max_download_mb),
                allow_empty=False,
                validator=_validate_positive_int,
                input_fn=input_fn,
                out=target,
            )
            if raw is not None:
                val = int(raw)
                if val != config.max_download_mb:
                    config.max_download_mb = val
                    changed = True
        else:
            current = getattr(config, choice) or ""
            raw = prompt_text(
                f"Set {choice} (type 'default' or 'none' to clear override)",
                default=current,
                allow_empty=True,
                input_fn=input_fn,
                out=target,
            )
            if raw is None:
                continue
            new_val = None if (raw == "" or raw.lower() in {"default", "none", "null"}) else raw
            if new_val != getattr(config, choice):
                setattr(config, choice, new_val)
                changed = True
    return changed


def _edit_container_settings(
    paths: AppPaths,
    config: Config,
    *,
    persist_immediately: bool = False,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
    installer_fn: Callable[..., tuple[bool, str, str | None]] = install_manager,
) -> bool:
    """Interactive submenu for optional container build/deploy settings (Podman, Docker, K8s).

    Returns True if any Config field was modified.
    """
    target = out if out is not None else sys.stdout
    changed = False
    container_names = ("podman", "docker", "kubernetes")

    while True:
        env = probe_container_environment(config)
        options = [
            SelectOption(
                value="toggle",
                label=f"{'Disable' if config.offer_containers else 'Enable'} optional container offers",
                badge="on" if config.offer_containers else "off",
                description="Let `orbo` offer Podman, Docker, and Kubernetes builds/applies",
            ),
            SelectOption(
                value="runtime",
                label="Preferred container runtime",
                badge=config.preferred_container_runtime,
                description="Choose auto, podman, docker, or kubernetes",
            ),
            SelectOption(
                value="runtimes_toggle",
                label="Enabled container runtimes (checkboxes)",
                badge=f"{len(env.enabled_runtimes)} active",
                description="Enable or disable installed podman / docker / kubernetes",
            ),
            SelectOption(
                value="runtimes_install",
                label="Install missing container runtimes",
                description="Install podman, docker, or kubernetes (kubectl)",
            ),
            SelectOption(
                value="status",
                label="Show detected container tools",
                description="Display podman, docker, buildah, kubectl, helm, kind, minikube",
            ),
            SelectOption(value="back", label="Done" if persist_immediately else "Back"),
        ]
        choice = select_one(
            "Containers (optional: Podman / Docker / Kubernetes)",
            options,
            subtitle=f"offer_containers={'on' if config.offer_containers else 'off'}  •  runtime={config.preferred_container_runtime}",
            key_reader=key_reader,
            input_fn=input_fn,
            out=target,
        )
        if choice is None or choice == "back":
            break

        if choice == "toggle":
            config.offer_containers = not config.offer_containers
            changed = True
            if persist_immediately:
                save_config(paths, config)
            target.write(
                f"[OK] Optional container support {'ENABLED' if config.offer_containers else 'DISABLED'}.\n"
            )
            target.flush()

        elif choice == "runtime":
            picked_rt = select_one(
                "Preferred container runtime",
                [
                    SelectOption(
                        value=val,
                        label=val,
                        description=desc,
                        badge="current" if val == config.preferred_container_runtime else "",
                    )
                    for val, desc in CONTAINER_RUNTIME_CHOICES
                ],
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if picked_rt and picked_rt != config.preferred_container_runtime:
                config.preferred_container_runtime = str(picked_rt)
                changed = True
                if persist_immediately:
                    save_config(paths, config)
                target.write(f"[OK] Preferred container runtime set to '{config.preferred_container_runtime}'.\n")
                target.flush()

        elif choice == "runtimes_toggle":
            items: list[CheckItem] = []
            for name in container_names:
                st = get_manager_status(name, config, probe_version=False)
                checked = name in env.enabled_runtimes
                desc = st.description if st.installed else f"Not installed — {st.install_hint}"
                items.append(
                    CheckItem(
                        value=name,
                        label=name,
                        checked=checked,
                        badge="installed" if st.installed else "missing",
                        description=desc,
                        disabled=not st.installed,
                    )
                )
            selected = toggle_many(
                "Enabled container runtimes",
                items,
                subtitle="Space to toggle installed runtimes, Enter to apply.",
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if selected is not None:
                selected_set = {str(x) for x in selected}
                for name in container_names:
                    st = get_manager_status(name, config, probe_version=False)
                    if not st.installed:
                        continue
                    want = name in selected_set
                    if config.enabled_managers.get(name) != want:
                        config.enabled_managers[name] = want
                        changed = True
                if changed and persist_immediately:
                    save_config(paths, config)

        elif choice == "runtimes_install":
            missing_items: list[CheckItem] = []
            for name in container_names:
                st = get_manager_status(name, config, probe_version=False)
                if not st.installed and st.install_supported:
                    missing_items.append(
                        CheckItem(
                            value=name,
                            label=name,
                            checked=False,
                            description=st.description,
                            badge="container",
                        )
                    )
            if not missing_items:
                target.write("All auto-installable container runtimes are already installed (or require manual install).\n")
                target.flush()
                continue
            to_install = toggle_many(
                "Install container runtimes",
                missing_items,
                subtitle="Selected runtimes will be installed and enabled.",
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if to_install and prompt_confirm_choice(
                f"Install {len(to_install)} runtime(s): {', '.join(str(x) for x in to_install)}?",
                default=False,
                input_fn=input_fn,
                out=target,
            ):
                for name in to_install:
                    ok, msg, suggestion = installer_fn(str(name), dry_run=False)
                    target.write(f"{'[OK]' if ok else '[FAILED]'} {msg}\n")
                    if not ok and suggestion:
                        target.write(f"  Suggestion: {suggestion}\n")
                    if ok:
                        config.enabled_managers[str(name)] = True
                        changed = True
                if changed and persist_immediately:
                    save_config(paths, config)
                target.flush()

        elif choice == "status":
            target.write(
                f"\n  offer_containers:  {'on' if env.offer_containers else 'off'}\n"
                f"  preferred_runtime: {env.preferred_runtime}\n"
                f"  enabled_runtimes:  {', '.join(env.enabled_runtimes) if env.enabled_runtimes else '-'}\n"
                f"  podman:            {env.podman or 'not installed'}\n"
                f"  docker:            {env.docker or 'not installed'}\n"
                f"  buildah:           {env.buildah or 'not installed'}\n"
                f"  kubectl:           {env.kubectl or 'not installed'}\n"
                f"  helm:              {env.helm or 'not installed'}\n"
                f"  kind / minikube:   {env.kind or '-'} / {env.minikube or '-'}\n"
                f"  kube context:      {env.kube_context or '-'}\n\n"
            )
            target.flush()
    return changed


def _pick_hooks_model(
    current_model: str,
    *,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> str | None:
    options: list[SelectOption] = []
    preset_names = {name for name, _ in HOOK_MODEL_CHOICES}
    default_idx = 0
    for idx, (name, desc) in enumerate(HOOK_MODEL_CHOICES):
        if name == current_model:
            default_idx = idx
        options.append(
            SelectOption(
                value=name,
                label=name,
                description=desc,
                badge="current" if name == current_model else "",
            )
        )
    if current_model and current_model not in preset_names:
        default_idx = len(options)
        options.append(
            SelectOption(
                value=current_model,
                label=current_model,
                description="Currently configured custom lite model",
                badge="current",
            )
        )
    options.append(
        SelectOption(
            value="__custom__",
            label="Custom model ID…",
            description="Enter any Gemini model identifier manually",
        )
    )
    chosen = select_one(
        "Lite Gemini model for hooks",
        options,
        default_index=default_idx,
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )
    if chosen is None:
        return None
    if chosen == "__custom__":
        custom = prompt_text(
            "Enter custom Gemini lite model ID",
            default=current_model,
            allow_empty=False,
            input_fn=input_fn,
            out=out,
        )
        return custom if custom else None
    return str(chosen)


def _create_custom_hook_interactive(
    paths: AppPaths,
    config: Config,
    *,
    persist_immediately: bool = False,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
    generator_fn: Callable[..., GeneratedHookDraft] = generate_custom_hook_with_gemini,
) -> bool:
    """Guide the user to describe a hook to authenticated Gemini, review it, and save it."""
    target = out if out is not None else sys.stdout
    auth_st = auth_status_summary(paths, config)
    if not auth_st["configured"] and generator_fn is generate_custom_hook_with_gemini:
        target.write(
            "[FAILED] Creating a custom hook with Gemini requires Gemini authentication.\n"
            "  Suggestion: Run `orbo auth` (or open AI / Gemini settings in `orbo config`) to set an API key or sign in.\n"
        )
        target.flush()
        return False

    request_text = prompt_text(
        "Describe the custom hook you want Gemini to create",
        subtitle="Examples: 'warn before installing proprietary apps', 'log every install to ~/orbo.log', 'check for duplicate tools on orbo list'",
        allow_empty=False,
        input_fn=input_fn,
        out=target,
    )
    if not request_text:
        return False

    prev_draft = None
    feedback: str | None = None

    while True:
        target.write(f"\nAsking Gemini ({config.hooks_model}) to draft your hook…\n")
        target.flush()
        draft = generator_fn(
            request_text,
            paths,
            config,
            previous_draft=prev_draft,
            feedback=feedback,
        )
        if not draft.ok or draft.hook is None:
            target.write(f"[FAILED] {draft.error or 'Could not draft custom hook.'}\n")
            if draft.suggestion:
                target.write(f"  Suggestion: {draft.suggestion}\n")
            target.flush()
            return False

        hk = draft.hook
        target.write(
            f"\nDraft custom hook ({draft.model}):\n"
            f"  ID:          {hk.id}\n"
            f"  Name:        {hk.name}\n"
            f"  Description: {hk.description}\n"
            f"  Event:       {hk.event}\n"
            f"  Kind:        {hk.kind}\n"
            f"  On failure:  {hk.on_failure}\n"
        )
        if hk.kind == "gemini_prompt":
            target.write(f"  Prompt:      {hk.prompt}\n")
        else:
            target.write(f"  Command:     {hk.command}\n")
        if draft.explanation:
            target.write(f"  Rationale:   {draft.explanation}\n")
        if draft.security_notes:
            target.write("  Security notes:\n")
            for note in draft.security_notes:
                target.write(f"    ! {note}\n")
        target.write("\n")
        target.flush()

        decision = select_one(
            f"Review custom hook '{hk.id}'",
            [
                SelectOption(value="save_enable", label="Save & enable hook", description="Add to config and activate immediately"),
                SelectOption(value="save_disabled", label="Save hook (disabled)", description="Add to config but keep turned off for now"),
                SelectOption(value="revise", label="Revise with Gemini", description="Give Gemini feedback to adjust the draft"),
                SelectOption(value="cancel", label="Cancel", description="Discard this draft"),
            ],
            default_index=0,
            key_reader=key_reader,
            input_fn=input_fn,
            out=target,
        )
        if decision is None or decision == "cancel":
            target.write("Cancelled.\n")
            target.flush()
            return False
        if decision == "revise":
            prev_draft = hk
            feedback = prompt_text(
                "What would you like Gemini to change?",
                allow_empty=False,
                input_fn=input_fn,
                out=target,
            )
            if not feedback:
                return False
            continue

        if decision == "save_enable" and hk.kind == "shell_command":
            approved = prompt_confirm_choice(
                f"Confirm you reviewed the shell command for '{hk.id}' and trust running it on '{hk.event}'?",
                default=False,
                details=hk.command,
                input_fn=input_fn,
                out=target,
            )
            if not approved:
                target.write("Did not enable shell command hook.\n")
                target.flush()
                continue

        hk.enabled = decision == "save_enable"
        config.upsert_custom_hook(hk)
        if persist_immediately:
            save_config(paths, config)
        state_lbl = "enabled" if hk.enabled else "disabled"
        target.write(f"[OK] Saved custom hook '{hk.id}' ({hk.event}, {hk.kind}, {state_lbl}).\n")
        target.flush()
        return True


def _manage_custom_hooks_interactive(
    paths: AppPaths,
    config: Config,
    *,
    persist_immediately: bool = False,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> bool:
    """Toggle, inspect, or delete user-defined custom hooks."""
    target = out if out is not None else sys.stdout
    changed = False
    while True:
        if not config.custom_hooks:
            target.write("No custom hooks configured.\n")
            target.flush()
            break
        options = [
            SelectOption(
                value=hk.id,
                label=f"{hk.id} ({hk.name})",
                badge=f"{'on' if hk.enabled else 'off'} · {hk.event} · {hk.kind}",
                description=hk.description,
            )
            for hk in config.custom_hooks
        ]
        options.append(SelectOption(value="__back__", label="Back"))
        picked_id = select_one(
            "Manage custom hooks",
            options,
            key_reader=key_reader,
            input_fn=input_fn,
            out=target,
        )
        if picked_id is None or picked_id == "__back__":
            break
        hk = config.get_custom_hook(str(picked_id))
        if hk is None:
            continue
        act = select_one(
            f"Custom hook '{hk.id}'",
            [
                SelectOption(
                    value="toggle",
                    label=f"{'Disable' if hk.enabled else 'Enable'} hook",
                    badge="on" if hk.enabled else "off",
                ),
                SelectOption(value="inspect", label="Inspect prompt / command"),
                SelectOption(value="delete", label="Delete custom hook"),
                SelectOption(value="back", label="Back"),
            ],
            key_reader=key_reader,
            input_fn=input_fn,
            out=target,
        )
        if act == "toggle":
            hk.enabled = not hk.enabled
            changed = True
            if persist_immediately:
                save_config(paths, config)
            target.write(f"[OK] Custom hook '{hk.id}' is now {'ENABLED' if hk.enabled else 'DISABLED'}.\n")
            target.flush()
        elif act == "inspect":
            body = hk.command if hk.kind == "shell_command" else hk.prompt
            target.write(
                f"\n  ID:         {hk.id}\n"
                f"  Name:       {hk.name}\n"
                f"  Event:      {hk.event}\n"
                f"  Kind:       {hk.kind}\n"
                f"  Enabled:    {'yes' if hk.enabled else 'no'}\n"
                f"  On failure: {hk.on_failure}\n"
                f"  Body:       {body}\n\n"
            )
            target.flush()
        elif act == "delete":
            if prompt_confirm_choice(
                f"Delete custom hook '{hk.id}'?",
                default=False,
                input_fn=input_fn,
                out=target,
            ):
                config.remove_custom_hook(hk.id)
                changed = True
                if persist_immediately:
                    save_config(paths, config)
                target.write(f"[OK] Deleted custom hook '{hk.id}'.\n")
                target.flush()
    return changed


def _edit_hooks_settings(
    paths: AppPaths,
    config: Config,
    *,
    persist_immediately: bool = False,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
    generator_fn: Callable[..., GeneratedHookDraft] = generate_custom_hook_with_gemini,
) -> bool:
    """Interactive submenu for optional Gemini Lite & system-list hooks (all disabled by default)."""
    target = out if out is not None else sys.stdout
    changed = False
    hook_category = {
        "get_auto_select": "orbo get · lite Gemini",
        "warn_untrusted": "install guard · lite Gemini",
        "update_audit": "orbo update · lite Gemini",
        "list_system_packages": "orbo list · local",
        "list_trust_audit": "orbo list · lite Gemini",
        "list_repair_hooks": "orbo list · lite Gemini",
    }

    while True:
        enabled_cnt = sum(1 for key, _, _ in HOOK_SPECS if config.hook_enabled(key))
        custom_cnt = len(config.custom_hooks)
        custom_on = sum(1 for hk in config.custom_hooks if hk.enabled)
        auth_st = auth_status_summary(paths, config)
        auth_badge = auth_st["active_mode"] if auth_st["configured"] else "no Gemini auth"

        options = [
            SelectOption(
                value="toggle",
                label="Toggle built-in hooks (checkboxes)",
                badge=f"{enabled_cnt}/{len(HOOK_SPECS)} on",
                description="Choose individual hooks for get, install, update, and list",
            ),
            SelectOption(
                value="create_custom",
                label="Add custom hook with Gemini",
                badge=str(auth_badge),
                description="Tell authenticated Gemini what hook you want to create",
            ),
            SelectOption(
                value="manage_custom",
                label="Manage custom hooks (toggle / inspect / delete)",
                badge=f"{custom_on}/{custom_cnt} on" if custom_cnt else "none",
                description="Enable, disable, inspect, or remove custom hooks",
                disabled=custom_cnt == 0,
            ),
            SelectOption(
                value="preset_safety",
                label="Quick preset: Gemini Lite get + untrusted guard",
                description="Enable `get_auto_select` and `warn_untrusted`",
            ),
            SelectOption(
                value="preset_all",
                label="Quick preset: Enable all built-in hooks",
                description="Enable get auto-select, untrusted guard, update audit/repair, system list & list audit/repair",
            ),
            SelectOption(
                value="disable_all",
                label="Disable all hooks (defaults)",
                description="Turn every built-in and custom hook off",
                disabled=(enabled_cnt + custom_on) == 0,
            ),
            SelectOption(
                value="model",
                label="Lite Gemini model for hooks",
                badge=config.hooks_model,
                description="Fast lite Gemini model used by AI hooks",
            ),
            SelectOption(
                value="status",
                label="Show hook status & Gemini auth",
                badge=str(auth_badge),
                description="Inspect active hooks and credential readiness",
            ),
            SelectOption(value="back", label="Done" if persist_immediately else "Back"),
        ]
        choice = select_one(
            "Hooks (Gemini Lite & system inventory — disabled by default)",
            options,
            subtitle=f"{enabled_cnt}/{len(HOOK_SPECS)} built-in · {custom_on}/{custom_cnt} custom  •  model={config.hooks_model}  •  auth={auth_badge}",
            key_reader=key_reader,
            input_fn=input_fn,
            out=target,
        )
        if choice is None or choice == "back":
            break

        if choice == "toggle":
            items = [
                CheckItem(
                    value=key,
                    label=label,
                    checked=config.hook_enabled(key),
                    description=desc,
                    badge=hook_category.get(key, key),
                )
                for key, label, desc in HOOK_SPECS
            ]
            selected = toggle_many(
                "Enable or disable orbo hooks",
                items,
                subtitle="All hooks default to off. Space toggles, Enter applies.",
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if selected is not None:
                selected_set = {str(x) for x in selected}
                new_hooks = {key: (key in selected_set) for key, _, _ in HOOK_SPECS}
                if new_hooks != config.hooks:
                    config.hooks = new_hooks
                    changed = True
                    if persist_immediately:
                        save_config(paths, config)
                    target.write(f"[OK] Updated hooks ({len(selected_set)}/{len(HOOK_SPECS)} enabled).\n")
                    target.flush()

        elif choice == "create_custom":
            if _create_custom_hook_interactive(
                paths,
                config,
                persist_immediately=persist_immediately,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
                generator_fn=generator_fn,
            ):
                changed = True

        elif choice == "manage_custom":
            if _manage_custom_hooks_interactive(
                paths,
                config,
                persist_immediately=persist_immediately,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            ):
                changed = True

        elif choice == "preset_safety":
            for k in ("get_auto_select", "warn_untrusted"):
                if not config.hook_enabled(k):
                    config.hooks[k] = True
                    changed = True
            if changed and persist_immediately:
                save_config(paths, config)
            target.write("[OK] Enabled Gemini Lite get auto-selector and untrusted-install warning hooks.\n")
            target.flush()

        elif choice == "preset_all":
            new_hooks = {key: True for key, _, _ in HOOK_SPECS}
            if new_hooks != config.hooks:
                config.hooks = new_hooks
                changed = True
                if persist_immediately:
                    save_config(paths, config)
            target.write(f"[OK] Enabled all {len(HOOK_SPECS)} built-in hooks.\n")
            target.flush()

        elif choice == "disable_all":
            new_hooks = default_hooks_dict()
            if new_hooks != config.hooks:
                config.hooks = new_hooks
                changed = True
            for hk in config.custom_hooks:
                if hk.enabled:
                    hk.enabled = False
                    changed = True
            if changed and persist_immediately:
                save_config(paths, config)
            target.write("[OK] Disabled all hooks.\n")
            target.flush()

        elif choice == "model":
            picked = _pick_hooks_model(
                config.hooks_model,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if picked and picked != config.hooks_model:
                config.hooks_model = picked
                changed = True
                if persist_immediately:
                    save_config(paths, config)
                target.write(f"[OK] Hooks Gemini model set to '{config.hooks_model}'.\n")
                target.flush()

        elif choice == "status":
            target.write("\n")
            for key, label, _ in HOOK_SPECS:
                state = "on " if config.hook_enabled(key) else "off"
                target.write(f"  [{state}] {key:<22} {label}\n")
            for hk in config.custom_hooks:
                state = "on " if hk.enabled else "off"
                target.write(f"  [{state}] {hk.id:<22} [custom:{hk.event}] {hk.name}\n")
            target.write(f"  hooks_model: {config.hooks_model}\n")
            target.write(f"  gemini_auth: {auth_badge}\n\n")
            target.flush()
    return changed


def run_interactive_hooks_settings(
    paths: AppPaths,
    config: Config,
    *,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
    generator_fn: Callable[..., GeneratedHookDraft] = generate_custom_hook_with_gemini,
) -> bool:
    """Standalone interactive setup wizard for orbo hooks."""
    return _edit_hooks_settings(
        paths,
        config,
        persist_immediately=True,
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
        generator_fn=generator_fn,
    )


def pick_repairs(
    proposals: Sequence[Any],
    *,
    title: str = "Select updater & hook repairs to apply",
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> list[Any]:
    """Checkbox picker over validated RepairProposals (safe repairs pre-selected)."""
    actionable = [p for p in proposals if p.action != "manual_advice"]
    if not actionable:
        return []
    items = [
        CheckItem(
            value=prop,
            label=f"{prop.target} ({prop.action})",
            checked=bool(prop.safe_auto),
            badge=prop.source,
            description=f"{prop.reason}" + (f" -> {prop.value}" if prop.value else ""),
        )
        for prop in actionable
    ]
    chosen = toggle_many(
        title,
        items,
        subtitle="Safe updater/symlink/PATH repairs are pre-checked; Space toggles, Enter applies, q/Esc skips.",
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )
    return list(chosen) if chosen else []


def run_interactive_container_settings(
    paths: AppPaths,
    config: Config,
    *,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> bool:
    """Standalone interactive setup wizard for optional container support."""
    return _edit_container_settings(
        paths,
        config,
        persist_immediately=True,
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )


def run_interactive_config(
    paths: AppPaths,
    config: Config,
    *,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    secret_fn: SecretFn | None = None,
    out: TextIO | None = None,
) -> bool:
    """Full interactive configuration wizard covering all orbo settings.

    Returns True if changes were saved to disk, False otherwise.
    """
    target = out if out is not None else sys.stdout
    working = Config.from_dict(config.to_dict())
    dirty = False

    while True:
        bool_on = sum(1 for key, _, _ in BOOL_SETTING_SPECS if getattr(working, key))
        mgr_statuses = list_managers(working, probe_versions=False)
        mgr_enabled = sum(1 for s in mgr_statuses if s.enabled)
        mgr_installed = sum(1 for s in mgr_statuses if s.installed)
        actionable_self = sum(
            1
            for s in mgr_statuses
            if (not s.installed and s.install_supported)
            or (s.installed and not s.enabled and s.category != "container")
        )
        hooks_on = sum(1 for key, _, _ in HOOK_SPECS if working.hook_enabled(key))
        custom_hooks_on = sum(1 for hk in working.custom_hooks if hk.enabled)
        hooks_badge = f"{hooks_on}/{len(HOOK_SPECS)} on" + (f" (+{custom_hooks_on} custom)" if custom_hooks_on else "") + f" · {working.hooks_model}"
        title = "orbo Interactive Configuration" + (" *" if dirty else "")
        subtitle = f"File: {paths.config_file}" + ("  •  unsaved changes" if dirty else "")

        options = [
            SelectOption(
                value="booleans",
                label="Boolean settings (checkboxes)",
                badge=f"{bool_on}/{len(BOOL_SETTING_SPECS)} on",
                description="prompt_on_tie, verify_before_update, auto_add_path, prefer_user_scope, allow_http_download",
            ),
            SelectOption(
                value="on_tie",
                label="Tie-breaking policy (on_tie)",
                badge=working.on_tie,
                description="Choose prompt, first, or fail when URL routes tie",
            ),
            SelectOption(
                value="managers",
                label="Enabled package managers (checkboxes)",
                badge=f"{mgr_enabled}/{mgr_installed} enabled",
                description="Enable or disable installed package managers & installers",
            ),
            SelectOption(
                value="tie_order",
                label="Tie-break priority order",
                badge=f"{len(working.tie_break_order)} routes",
                description="Reorder automatic route preference used when not prompting",
            ),
            SelectOption(
                value="ai",
                label="AI / Gemini settings",
                badge=f"{working.default_model} ({working.auth_mode})",
                description="Model preset/custom, auth mode, API key, OAuth login",
            ),
            SelectOption(
                value="paths",
                label="Paths & download limits",
                badge=f"{working.max_download_mb} MB",
                description="max_download_mb, bin_dir, apps_dir, npm_prefix",
            ),
            SelectOption(
                value="containers",
                label="Containers (optional: Podman / Docker / K8s)",
                badge=f"{'on' if working.offer_containers else 'off'} · {working.preferred_container_runtime}",
                description="Opt-in container build & Kubernetes manifest/Helm support",
            ),
            SelectOption(
                value="install_missing",
                label="Self-install offered installers",
                badge=f"{actionable_self} available" if actionable_self else "all ready",
                description="Install offered package managers/installers & ensure orbo is on PATH",
            ),
            SelectOption(
                value="hooks",
                label="Hooks (Gemini Lite & system inventory)",
                badge=hooks_badge,
                description="Optional get auto-select, untrusted guard, update audit/repair, system list, custom Gemini hooks",
            ),
            SelectOption(
                value="debug_logs",
                label="Debug with Gemini & log retention",
                badge="retain on" if working.retain_logs else "retain off",
                description="Retain install logs on disk, view logs, or diagnose issues with Gemini",
            ),
            SelectOption(
                value="show",
                label="Preview config JSON",
                description="Display current in-memory configuration",
            ),
            SelectOption(
                value="reset",
                label="Reset to defaults",
                description="Restore default Config values (saved when you select Save & Exit)",
            ),
            SelectOption(
                value="save",
                label="Save & exit" if dirty else "Exit",
                badge="unsaved" if dirty else "",
                description="Write changes to config.json (mode 0600)" if dirty else "No unsaved changes",
            ),
        ]
        if dirty:
            options.append(
                SelectOption(
                    value="discard",
                    label="Exit without saving",
                    description="Discard unsaved configuration edits",
                )
            )

        choice = select_one(
            title,
            options,
            subtitle=subtitle,
            key_reader=key_reader,
            input_fn=input_fn,
            out=target,
        )

        if choice is None:
            if dirty and not prompt_confirm_choice(
                "Discard unsaved configuration changes?",
                default=False,
                input_fn=input_fn,
                out=target,
            ):
                continue
            return False

        if choice == "booleans":
            items = [
                CheckItem(
                    value=key,
                    label=label,
                    checked=bool(getattr(working, key)),
                    description=desc,
                    badge=key,
                )
                for key, label, desc in BOOL_SETTING_SPECS
            ]
            selected = toggle_many(
                "Boolean settings",
                items,
                subtitle="Toggle options with Space, then press Enter to apply.",
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if selected is not None:
                selected_set = set(selected)
                for key, _, _ in BOOL_SETTING_SPECS:
                    new_val = key in selected_set
                    if getattr(working, key) != new_val:
                        setattr(working, key, new_val)
                        dirty = True
                # Keep prompt_on_tie and on_tie consistent.
                if working.prompt_on_tie and working.on_tie != "prompt":
                    working.on_tie = "prompt"
                    dirty = True
                elif not working.prompt_on_tie and working.on_tie == "prompt":
                    working.on_tie = "first"
                    dirty = True

        elif choice == "on_tie":
            default_idx = 0
            tie_opts: list[SelectOption] = []
            for idx, (mode, desc) in enumerate(ON_TIE_CHOICES):
                if mode == working.on_tie:
                    default_idx = idx
                tie_opts.append(
                    SelectOption(
                        value=mode,
                        label=mode,
                        description=desc,
                        badge="current" if mode == working.on_tie else "",
                    )
                )
            picked = select_one(
                "Tie-breaking policy (on_tie)",
                tie_opts,
                default_index=default_idx,
                subtitle="Also updates prompt_on_tie to stay in sync.",
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if picked is not None and picked != working.on_tie:
                working.on_tie = str(picked)
                working.prompt_on_tie = working.on_tie == "prompt"
                dirty = True

        elif choice == "managers":
            items = _build_manager_check_items(working)
            selected = toggle_many(
                "Enabled package managers & installers",
                items,
                subtitle="Space to toggle installed tools; Enter to apply.",
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if selected is not None:
                before = dict(working.enabled_managers)
                _apply_manager_selection(working, selected)
                if working.enabled_managers != before:
                    dirty = True

        elif choice == "tie_order":
            merged = _merge_tie_break_order(working.tie_break_order)
            reordered = reorder_list(
                "Tie-break priority order",
                merged,
                subtitle="Higher items win automatic tie-breaks when not prompting.",
                defaults=DEFAULT_TIE_BREAK_ORDER,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if reordered is not None and reordered != working.tie_break_order:
                working.tie_break_order = reordered
                dirty = True

        elif choice == "ai":
            if _edit_ai_settings(
                paths,
                working,
                persist_immediately=False,
                key_reader=key_reader,
                input_fn=input_fn,
                secret_fn=secret_fn,
                out=target,
            ):
                dirty = True

        elif choice == "paths":
            if _edit_paths_and_limits(
                working,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            ):
                dirty = True

        elif choice == "containers":
            if _edit_container_settings(
                paths,
                working,
                persist_immediately=False,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            ):
                dirty = True

        elif choice == "install_missing":
            _actions, changed_now = run_interactive_self_install(
                paths,
                working,
                persist=False,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if changed_now:
                dirty = True

        elif choice == "hooks":
            if _edit_hooks_settings(
                paths,
                working,
                persist_immediately=False,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            ):
                dirty = True

        elif choice == "debug_logs":
            if _edit_debug_and_logs(
                paths,
                working,
                persist_immediately=False,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            ):
                dirty = True

        elif choice == "show":
            target.write("\n" + json.dumps(working.to_dict(), indent=2) + "\n\n")
            target.flush()

        elif choice == "reset":
            if prompt_confirm_choice(
                "Reset all in-memory settings to defaults?",
                default=False,
                input_fn=input_fn,
                out=target,
            ):
                working = Config()
                dirty = True

        elif choice == "save":
            if dirty:
                save_config(paths, working)
                for key, val in working.to_dict().items():
                    setattr(config, key, val)
                target.write(f"Saved configuration to {paths.config_file} (mode 0600).\n")
                target.flush()
                return True
            return False

        elif choice == "discard":
            target.write("Discarded unsaved configuration changes.\n")
            target.flush()
            return False


def pick_installs(
    records: Sequence[TrackedInstall],
    *,
    title: str,
    multi: bool = True,
    subtitle: str | None = None,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> list[TrackedInstall]:
    """Interactive single- or multi-select picker for tracked installations."""
    if not records:
        return []
    if multi:
        items = [
            CheckItem(
                value=rec,
                label=rec.name,
                checked=False,
                badge=rec.manager,
                description=f"v{rec.version or '-'} • verify={rec.last_verify_status or 'unverified'} • id={rec.id}",
            )
            for rec in records
        ]
        chosen = toggle_many(
            title,
            items,
            subtitle=subtitle,
            key_reader=key_reader,
            input_fn=input_fn,
            out=out,
        )
        return list(chosen) if chosen else []

    options = [
        SelectOption(
            value=rec,
            label=rec.name,
            badge=rec.manager,
            description=f"v{rec.version or '-'} • verify={rec.last_verify_status or 'unverified'} • id={rec.id}",
        )
        for rec in records
    ]
    picked = select_one(
        title,
        options,
        subtitle=subtitle,
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )
    return [picked] if picked is not None else []


def _is_actionable_install_target(target: str) -> bool:
    """Return True if target looks like a direct file/path or a known installable registry URL."""
    import re
    import urllib.parse
    from .detect import KNOWN_URL_DOWNLOAD_EXTS

    raw = target.strip()
    if not raw:
        return False
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        return True
    parsed = urllib.parse.urlsplit(raw)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    path_lower = path.lower()
    if parsed.scheme.lower() == "file":
        return True
    if any(path_lower.endswith(ext) for ext in KNOWN_URL_DOWNLOAD_EXTS):
        return True
    if host in {"github.com", "www.github.com"} and re.match(r"^/[^/]+/[^/]+", path):
        return True
    if host in {"flathub.org", "www.flathub.org"} and re.match(r"^/(?:[a-z-]+/)?apps/(?:details/)?[A-Za-z0-9._-]+", path):
        return True
    if host in {"snapcraft.io", "www.snapcraft.io"} and re.match(r"^/[A-Za-z0-9-]+/?$", path):
        return True
    if host in {"pypi.org", "www.pypi.org"} and re.match(r"^/project/[A-Za-z0-9._-]+", path):
        return True
    if host in {"npmjs.com", "www.npmjs.com"} and re.match(r"^/package/(?:@[^/]+/)?[^/]+", path):
        return True
    if host in {"crates.io", "www.crates.io"} and re.match(r"^/crates/[A-Za-z0-9_-]+", path):
        return True
    if host == "formulae.brew.sh" and re.match(r"^/formula/[A-Za-z0-9@._+-]+", path):
        return True
    if host in {"nodejs.org", "www.nodejs.org"}:
        return True
    return False


def extract_install_target_from_rec(rec: AskRecommendation) -> str | None:
    """Extract an actionable install target (URL/path) from an `orbo ask` recommendation."""
    if not getattr(rec, "installable", True):
        return None
    value_flags = {"--name", "--prefer", "--via", "--on-tie", "--bin-dir", "--apps-dir"}
    cmd = (rec.command or "").strip()
    if cmd:
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()
        if tokens and Path(tokens[0]).name == "orbo":
            idx = 1
            while idx < len(tokens):
                tok = tokens[idx]
                if tok == "install":
                    idx += 1
                    continue
                if tok in value_flags:
                    idx += 2
                    continue
                if any(tok.startswith(f + "=") for f in value_flags) or tok.startswith("-"):
                    idx += 1
                    continue
                return tok if _is_actionable_install_target(tok) else None
    if rec.url and rec.url.strip() and _is_actionable_install_target(rec.url.strip()):
        return rec.url.strip()
    return None


def _edit_debug_and_logs(
    paths: AppPaths,
    config: Config,
    *,
    persist_immediately: bool = False,
    registry: Any | None = None,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
    debug_fn: Callable[..., Any] = debug_with_gemini,
) -> bool:
    """Interactive submenu for log retention and Debugging with Gemini."""
    from .output import format_debug_result
    from .progress import clear_retained_logs, list_retained_logs, read_log_tail

    target = out if out is not None else sys.stdout
    changed = False

    while True:
        logs = list_retained_logs(paths)
        auth_st = auth_status_summary(paths, config)
        auth_badge = auth_st["active_mode"] if auth_st["configured"] else "no Gemini auth"
        options = [
            SelectOption(
                value="toggle_retain",
                label=f"{'Disable' if config.retain_logs else 'Enable'} retained install & update logs",
                badge="on" if config.retain_logs else "off",
                description="Save secret-redacted logs under ~/.local/state/orbo/logs/ for debugging",
            ),
            SelectOption(
                value="gemini_debug",
                label="Debug with Gemini",
                badge=str(auth_badge),
                description="Analyze the latest failure/install log (or a problem you describe) with Gemini",
            ),
            SelectOption(
                value="view_logs",
                label="Inspect retained logs",
                badge=f"{len(logs)} file(s)" if logs else "none",
                description="View recent install/update logs locally",
                disabled=len(logs) == 0,
            ),
            SelectOption(
                value="clear_logs",
                label="Clear retained logs",
                description="Delete saved log files from disk",
                disabled=len(logs) == 0,
            ),
            SelectOption(value="back", label="Done" if persist_immediately else "Back"),
        ]
        choice = select_one(
            "Debug with Gemini & Log Retention",
            options,
            subtitle=f"retain_logs={'on' if config.retain_logs else 'off'}  •  logs={len(logs)}  •  auth={auth_badge}",
            key_reader=key_reader,
            input_fn=input_fn,
            out=target,
        )
        if choice is None or choice == "back":
            break

        if choice == "toggle_retain":
            config.retain_logs = not config.retain_logs
            changed = True
            if persist_immediately:
                save_config(paths, config)
            target.write(
                f"[OK] Retained install logging is now {'ENABLED' if config.retain_logs else 'DISABLED'}.\n"
            )
            target.flush()

        elif choice == "gemini_debug":
            problem = prompt_text(
                "Describe the issue to debug (leave blank to diagnose latest log)",
                allow_empty=True,
                input_fn=input_fn,
                out=target,
            )
            if problem is None:
                continue
            target.write(f"\nAsking Gemini ({config.default_model}) to diagnose…\n")
            target.flush()
            res = debug_fn(problem, paths, config, registry=registry)
            target.write("\n" + format_debug_result(res) + "\n\n")
            target.flush()

        elif choice == "view_logs":
            log_opts = [
                SelectOption(
                    value=entry["path"],
                    label=str(entry["name"]),
                    badge=str(entry["kind"]),
                    description=f"{entry['size']} bytes · {entry['mtime']}",
                )
                for entry in logs[:15]
            ]
            log_opts.append(SelectOption(value="__back__", label="Back"))
            picked = select_one(
                "Select a log file to inspect",
                log_opts,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if picked and picked != "__back__":
                content = read_log_tail(Path(str(picked)), max_chars=8000)
                target.write(f"\n--- {picked} ---\n{content}\n---\n\n")
                target.flush()

        elif choice == "clear_logs":
            if prompt_confirm_choice(
                f"Delete all {len(logs)} saved debug log file(s)?",
                default=False,
                input_fn=input_fn,
                out=target,
            ):
                count = clear_retained_logs(paths)
                target.write(f"[OK] Removed {count} log file(s).\n")
                target.flush()
    return changed


def run_interactive_debug_menu(
    paths: AppPaths,
    config: Config,
    *,
    registry: Any | None = None,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
    debug_fn: Callable[..., Any] = debug_with_gemini,
) -> bool:
    """Standalone interactive menu for Debug with Gemini & log retention."""
    return _edit_debug_and_logs(
        paths,
        config,
        persist_immediately=True,
        registry=registry,
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
        debug_fn=debug_fn,
    )


def pick_ask_recommendations(
    recommendations: Sequence[AskRecommendation],
    *,
    title: str | None = None,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> list[tuple[AskRecommendation, str]]:
    """Checkbox picker over actionable `orbo ask` recommendations."""
    items: list[CheckItem] = []
    for rec in recommendations:
        target = extract_install_target_from_rec(rec)
        badge = rec.install_route or ("url" if target else "manual")
        desc = rec.summary or (target or "No direct install target")
        if target is None:
            desc = f"{desc} (no direct orbo install target)"
        items.append(
            CheckItem(
                value=(rec, target),
                label=rec.name,
                checked=False,
                badge=badge,
                description=desc,
                disabled=target is None,
            )
        )
    if not any(not i.disabled for i in items):
        return []
    chosen = toggle_many(
        title or "Select recommendations to install",
        items,
        subtitle="Space to check one or more apps, Enter to install, q/Esc to skip.",
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )
    if not chosen:
        return []
    return [(rec, str(target)) for rec, target in chosen if target is not None]


def pick_package_match(
    matches: Sequence[Any],
    query: str,
    *,
    page_label: str | None = None,
    allow_skip: bool = False,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> Any | None:
    """Interactive radio selector for `orbo get` package search matches."""
    if not matches:
        return None
    options: list[SelectOption] = []
    for idx, match in enumerate(matches):
        ver = f" {match.route.version}" if match.route.version else ""
        badge_parts = [match.route.manager]
        if match.verified:
            badge_parts.append("verified")
        if match.route.requires_sudo:
            badge_parts.append("sudo")
        if idx == 0:
            badge_parts.append("best match")
        desc = match.description or match.match_reason
        warn = match.route.metadata.get("non_app_warning") if isinstance(match.route.metadata, dict) else None
        if warn:
            badge_parts.append("non-app")
            desc = f"WARNING: {warn} — {desc}" if desc else f"WARNING: {warn}"
        if match.source_url:
            desc = f"{desc} — {match.source_url}" if desc else match.source_url
        options.append(
            SelectOption(
                value=match,
                label=f"{match.route.label}{ver}",
                description=desc,
                badge=" · ".join(badge_parts),
            )
        )
    if allow_skip:
        options.append(
            SelectOption(
                value="__skip__",
                label=f"Skip '{query}'",
                description="Do not install this program and continue to the next page",
            )
        )
    prefix = f"{page_label} " if page_label else ""
    picked = select_one(
        f"{prefix}Confirm package to install for '{query}'",
        options,
        subtitle="Enter installs the highlighted match, ↑/↓ switches, q/Esc skips/cancels.",
        default_index=0,
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )
    if picked == "__skip__":
        return None
    return picked


def choose_setup_profile_interactive(
    presets: Sequence[tuple[str, str, str]],
    *,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> str | None:
    """Interactive setup focus chooser when running `orbo setup` with no argument."""
    options = [
        SelectOption(value=key, label=label, description=desc, badge="preset")
        for key, label, desc in presets
    ]
    options.append(
        SelectOption(
            value="__custom__",
            label="Custom setup focus (describe to Gemini)…",
            description="Enter any domain, stack, or workflow (e.g., 'embedded Rust ESP32', 'video editing KDE')",
            badge="custom",
        )
    )
    chosen = select_one(
        "Choose a workstation / domain setup profile",
        options,
        subtitle="Gemini will tailor program groups to your hardware specs and what is already installed.",
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )
    if chosen is None:
        return None
    if chosen == "__custom__":
        custom = prompt_text(
            "Describe what you want to set up",
            allow_empty=False,
            input_fn=input_fn,
            out=out,
        )
        return custom.strip() if custom else None
    return str(chosen)


@dataclass(slots=True)
class SetupPickerOutcome:
    """Result from interactive `orbo setup` grouped page selector."""

    action: str  # confirm | refresh | refine | none | cancel
    selections: list[Any] = field(default_factory=list)


def choose_setup_none_followup_interactive(
    profile: str,
    *,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> str:
    """Prompt for next action when the user selects none / clears all setup items."""
    choice = select_one(
        f"No programs selected for '{profile}'. What would you like to do next?",
        [
            SelectOption(
                value="refresh",
                label="Refresh suggestions",
                description="Ask Gemini for a fresh batch of varied software recommendations",
                badge="r",
            ),
            SelectOption(
                value="refine",
                label="Refine setup argument",
                description="Edit or narrow your setup profile / prompt and regenerate categories",
                badge="f",
            ),
            SelectOption(
                value="cancel",
                label="Cancel setup",
                description="Exit without installing anything",
                badge="q",
            ),
        ],
        subtitle="Choose how to proceed after selecting none.",
        default_index=0,
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )
    return str(choice) if choice in {"refresh", "refine", "cancel"} else "cancel"


def prompt_refine_setup_argument(
    current_profile: str,
    *,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> str | None:
    """Prompt the user to edit or refine their `orbo setup` profile/argument."""
    refined = prompt_text(
        "Refine setup argument",
        default=current_profile,
        subtitle="Adjust or narrow what Gemini should plan for (enter '!cancel' to abort).",
        allow_empty=False,
        input_fn=input_fn,
        out=out,
    )
    return refined.strip() if refined else None


def _build_setup_pages_state(
    plan: Any,
    *,
    max_pages: int = 4,
) -> tuple[
    list[list[Any]],
    list[list[CheckItem]],
    list[Any],
    dict[int, bool],
    dict[int, int],
]:
    """Convert `plan.groups` into <=4 UI pages while preserving category and pairing cohesion."""
    pages = paginate_setup_groups(plan.groups, max_pages=max_pages)
    ordered_suggestions: list[Any] = []
    checked_by_id: dict[int, bool] = {}
    global_num_by_id: dict[int, int] = {}
    page_rows: list[list[CheckItem]] = []

    for page_groups in pages:
        rows: list[CheckItem] = []
        for grp in page_groups:
            rows.append(
                CheckItem(
                    value=None,
                    label=f"── {grp.title} ──",
                    checked=False,
                    description=grp.description or "category",
                    badge="group",
                    disabled=True,
                )
            )
            for s in grp.suggestions:
                ordered_suggestions.append(s)
                sid = id(s)
                global_num_by_id[sid] = len(ordered_suggestions)
                checked_by_id[sid] = bool(s.mandatory) and not bool(s.already_installed)
                tags: list[str] = []
                if s.preferred_route:
                    tags.append(s.preferred_route)
                if s.mandatory:
                    tags.append("MANDATORY")
                if getattr(s, "pairing_group", ""):
                    tags.append(f"pair: {s.pairing_group}")
                if s.already_installed:
                    tags.append("installed")
                desc = s.why_for_system or s.summary
                if s.already_installed and s.installed_source:
                    desc = f"[already present: {s.installed_source}] {desc}"
                rows.append(
                    CheckItem(
                        value=s,
                        label=s.name,
                        checked=checked_by_id[sid],
                        badge=" · ".join(tags),
                        description=desc,
                        disabled=False,
                    )
                )
        page_rows.append(rows)

    return pages, page_rows, ordered_suggestions, checked_by_id, global_num_by_id


def _apply_select_all_setup(
    ordered_suggestions: Sequence[Any],
    checked_by_id: dict[int, bool],
) -> int:
    """Select all net-new items across all pages (or all items if all are already present)."""
    net_new = [s for s in ordered_suggestions if not bool(s.already_installed)]
    targets = net_new if net_new else list(ordered_suggestions)
    for s in targets:
        checked_by_id[id(s)] = True
    return len(targets)


def _fallback_pick_setup_suggestions(
    plan: Any,
    pages: list[list[Any]],
    page_rows: list[list[CheckItem]],
    ordered_suggestions: list[Any],
    checked_by_id: dict[int, bool],
    global_num_by_id: dict[int, int],
    *,
    input_fn: InputFn,
    out: TextIO,
) -> SetupPickerOutcome:
    current_page = 0
    total_pages = len(pages)
    while True:
        total_sel = sum(1 for s in ordered_suggestions if checked_by_id.get(id(s), False))
        out.write(
            f"\n{_paint(f'Pick programs for {plan.profile!r}', '1', out)}  "
            f"[Page {current_page + 1}/{total_pages}]  ({total_sel} selected across all pages)\n"
        )
        if total_pages > 1:
            tab_labels = []
            for p_idx, p_grps in enumerate(pages):
                titles = " + ".join(g.title for g in p_grps)
                mark = "*" if p_idx == current_page else ""
                tab_labels.append(f"{mark}{p_idx + 1}:{titles}{mark}")
            out.write(f"Pages: {' | '.join(tab_labels)}\n")
        out.write("Only missing mandatory runtimes/pairings are pre-checked.\n")

        for row in page_rows[current_page]:
            if row.disabled:
                desc = f" — {row.description}" if row.description else ""
                out.write(f"  [-] {row.label}{desc}\n")
                continue
            sid = id(row.value)
            gnum = global_num_by_id[sid]
            box = "[x]" if checked_by_id.get(sid, False) else "[ ]"
            badge = f" [{row.badge}]" if row.badge else ""
            desc = f" — {row.description}" if row.description else ""
            out.write(f"  {gnum:>2}. {box} {row.label}{badge}{desc}\n")

        out.write(
            "Commands: numbers toggle (e.g. '1 3'), '['/']' or 'prev'/'next' page, "
            "'all', 'none'/'0', 'r' refresh, 'f' refine argument, Enter confirm/next-step, or 'q' cancel.\n"
        )
        out.flush()
        try:
            raw = input_fn("> ").strip()
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            out.flush()
            return SetupPickerOutcome(action="cancel")

        low = raw.lower()
        if low == "":
            chosen = [s for s in ordered_suggestions if checked_by_id.get(id(s), False)]
            if chosen:
                return SetupPickerOutcome(action="confirm", selections=chosen)
            return SetupPickerOutcome(action="none", selections=[])
        if low in {"q", "quit", "cancel"}:
            return SetupPickerOutcome(action="cancel")
        if low in {"r", "refresh"}:
            return SetupPickerOutcome(action="refresh")
        if low in {"f", "refine"}:
            return SetupPickerOutcome(action="refine")
        if low in {"a", "all"}:
            cnt = _apply_select_all_setup(ordered_suggestions, checked_by_id)
            out.write(f"Selected {cnt} program(s) across {total_pages} page(s).\n")
            out.flush()
            continue
        if low in {"n", "none", "0"}:
            for sid in list(checked_by_id):
                checked_by_id[sid] = False
            out.write("Cleared all selections (press Enter for refresh/refine/cancel follow-up).\n")
            out.flush()
            continue
        if low in {">", "]", "next"} and total_pages > 1:
            current_page = (current_page + 1) % total_pages
            continue
        if low in {"<", "[", "prev", "back"} and total_pages > 1:
            current_page = (current_page - 1) % total_pages
            continue
        if (low.startswith("p") and low[1:].isdigit()) or (low.startswith("page ") and low[5:].strip().isdigit()):
            pnum = int(low[1:] if low.startswith("p") else low[5:].strip())
            if 1 <= pnum <= total_pages:
                current_page = pnum - 1
                continue

        tokens = low.replace(",", " ").split()
        bad = False
        for tok in tokens:
            if not tok.isdigit() or not (1 <= int(tok) <= len(ordered_suggestions)):
                out.write(f"Invalid selection or command: {tok!r}\n")
                out.flush()
                bad = True
                break
            sug = ordered_suggestions[int(tok) - 1]
            checked_by_id[id(sug)] = not checked_by_id.get(id(sug), False)
        if bad:
            continue


def pick_setup_suggestions(
    plan: Any,
    *,
    return_outcome: bool = False,
    max_pages: int = 4,
    key_reader: KeyReader | None = None,
    input_fn: InputFn | None = None,
    out: TextIO | None = None,
) -> Any:
    """Grouped, paged (up to 4 pages) setup selector with all/none/refresh/refine keypresses."""
    target = out if out is not None else sys.stdout
    pages, page_rows, ordered_suggestions, checked_by_id, global_num_by_id = _build_setup_pages_state(
        plan,
        max_pages=max_pages,
    )
    if not ordered_suggestions:
        empty = SetupPickerOutcome(action="none", selections=[])
        return empty if return_outcome else []

    if key_reader is None and (input_fn is not None or not _can_use_raw_mode(target)):
        outcome = _fallback_pick_setup_suggestions(
            plan,
            pages,
            page_rows,
            ordered_suggestions,
            checked_by_id,
            global_num_by_id,
            input_fn=input_fn or input,
            out=target,
        )
        return outcome if return_outcome else outcome.selections

    enabled_per_page: list[list[int]] = [
        [idx for idx, row in enumerate(rows) if not row.disabled]
        for rows in page_rows
    ]
    cursors = [idxs[0] if idxs else 0 for idxs in enabled_per_page]
    current_page = 0
    total_pages = len(pages)
    _, term_rows = _term_size()
    max_visible = max(6, term_rows - 9)
    notice = ""

    with _RawSession(target, key_reader=key_reader) as session:
        while True:
            rows = page_rows[current_page]
            enabled_idxs = enabled_per_page[current_page]
            cursor = cursors[current_page]
            start, end = _window_bounds(cursor, len(rows), max_visible)
            if start > 0 and cursor == start and rows[start - 1].disabled:
                start -= 1
                end = min(len(rows), start + max_visible)

            total_sel = sum(1 for s in ordered_suggestions if checked_by_id.get(id(s), False))
            lines = [
                _paint(
                    f"Pick programs for '{plan.profile}'  [Page {current_page + 1}/{total_pages}]  ({total_sel} selected)",
                    "1",
                    target,
                )
            ]
            if total_pages > 1:
                tabs: list[str] = []
                for p_idx, p_grps in enumerate(pages):
                    p_title = " + ".join(g.title for g in p_grps)
                    p_sel = sum(
                        1
                        for g in p_grps
                        for s in g.suggestions
                        if checked_by_id.get(id(s), False)
                    )
                    suffix = f" ({p_sel})" if p_sel else ""
                    chunk = f"[{p_idx + 1}: {p_title}{suffix}]" if p_idx == current_page else f"{p_idx + 1}: {p_title}{suffix}"
                    tabs.append(_paint(chunk, "36;1", target) if p_idx == current_page else _paint(chunk, "2", target))
                lines.append("  " + "  ".join(tabs))
            lines.append(_paint("  Only missing mandatory runtimes/pairings are pre-checked.", "36", target))
            page_hint = "←/→ or [/] page  •  " if total_pages > 1 else ""
            lines.append(
                _paint(
                    f"  ↑/↓ move  •  Space toggle  •  {page_hint}a all  •  n none  •  r refresh  •  f refine  •  Enter confirm  •  q cancel",
                    "2",
                    target,
                )
            )
            if start > 0:
                lines.append(f"  ▲ {start} more above")
            for idx in range(start, end):
                item = rows[idx]
                active = idx == cursor
                marker = _paint(">", "36", target) if active else " "
                if item.disabled:
                    box = _paint("[-]", "2", target)
                    label = _paint(item.label, "2", target)
                elif checked_by_id.get(id(item.value), False):
                    box = _paint("[x]", "32", target)
                    label = _paint(item.label, "1", target) if active else item.label
                else:
                    box = "[ ]"
                    label = _paint(item.label, "1", target) if active else item.label
                badge = f" {_paint(f'[{item.badge}]', '33', target)}" if item.badge else ""
                desc = f" — {item.description}" if item.description else ""
                lines.append(f"  {marker} {box} {label}{badge}{desc}")
            if end < len(rows):
                lines.append(f"  ▼ {len(rows) - end} more below")
            if notice:
                lines.append(_paint(f"  ! {notice}", "33", target))
            session.render(lines)

            notice = ""
            key = session.read_key()
            if key in {"CTRL_C", "EOF", "ESC", "q", "Q"}:
                session.clear()
                outcome = SetupPickerOutcome(action="cancel")
                return outcome if return_outcome else []
            if key in {"r", "R"}:
                session.clear()
                outcome = SetupPickerOutcome(action="refresh")
                return outcome if return_outcome else []
            if key in {"f", "F"}:
                session.clear()
                outcome = SetupPickerOutcome(action="refine")
                return outcome if return_outcome else []
            if key in {"LEFT", "h", "H", "[", "PGUP"} and total_pages > 1:
                current_page = (current_page - 1) % total_pages
                continue
            if key in {"RIGHT", "l", "L", "]", "PGDN"} and total_pages > 1:
                current_page = (current_page + 1) % total_pages
                continue
            if key in {"UP", "k", "K"} and enabled_idxs:
                pos = enabled_idxs.index(cursor) if cursor in enabled_idxs else 0
                cursors[current_page] = enabled_idxs[(pos - 1) % len(enabled_idxs)]
            elif key in {"DOWN", "j", "J"} and enabled_idxs:
                pos = enabled_idxs.index(cursor) if cursor in enabled_idxs else 0
                cursors[current_page] = enabled_idxs[(pos + 1) % len(enabled_idxs)]
            elif key == "HOME" and enabled_idxs:
                cursors[current_page] = enabled_idxs[0]
            elif key == "END" and enabled_idxs:
                cursors[current_page] = enabled_idxs[-1]
            elif key == "SPACE" and enabled_idxs:
                cur_item = rows[cursor]
                if not cur_item.disabled and cur_item.value is not None:
                    sid = id(cur_item.value)
                    checked_by_id[sid] = not checked_by_id.get(sid, False)
            elif key in {"a", "A"}:
                cnt = _apply_select_all_setup(ordered_suggestions, checked_by_id)
                notice = f"Selected all {cnt} available program(s) across {total_pages} page(s)."
            elif key in {"n", "N"}:
                for sid in list(checked_by_id):
                    checked_by_id[sid] = False
                notice = "Cleared all selections (press Enter for refresh/refine/cancel options)."
            elif key == "ENTER":
                chosen = [s for s in ordered_suggestions if checked_by_id.get(id(s), False)]
                session.clear()
                if chosen:
                    outcome = SetupPickerOutcome(action="confirm", selections=chosen)
                    return outcome if return_outcome else chosen
                outcome = SetupPickerOutcome(action="none", selections=[])
                return outcome if return_outcome else []
