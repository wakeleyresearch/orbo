"""Interactive configuration wizard and pickers for orbo."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

from .ai import (
    AskRecommendation,
    auth_status_summary,
    clear_auth,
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
    ON_TIE_CHOICES,
    save_config,
)
from .containers import probe_container_environment
from .managers import get_manager_status, install_manager, list_managers
from .models import TrackedInstall
from .tui import (
    CheckItem,
    InputFn,
    KeyReader,
    SecretFn,
    SelectOption,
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
    manual_only = [s for s in missing if not s.install_supported]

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
            badge=m.category,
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

    installed_names: list[str] = []
    for name in chosen:
        ok, msg, suggestion = installer_fn(name, dry_run=dry_run)
        prefix = "[OK]" if ok else "[FAILED]"
        target.write(f"{prefix} {msg}\n")
        if not ok and suggestion:
            target.write(f"  Suggestion: {suggestion}\n")
        if ok:
            installed_names.append(str(name))
            if not dry_run:
                config.enabled_managers[str(name)] = True
    if installed_names and not dry_run and persist:
        save_config(paths, config)
    target.flush()
    return installed_names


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
        missing_auto = sum(1 for s in mgr_statuses if not s.installed and s.install_supported)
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
                label="Install missing package managers",
                badge=f"{missing_auto} available",
                description="Pick missing auto-installable managers to install now",
                disabled=missing_auto == 0,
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
            installed_now = run_interactive_managers_install(
                paths,
                working,
                persist=False,
                key_reader=key_reader,
                input_fn=input_fn,
                out=target,
            )
            if installed_now:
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


def pick_ask_recommendations(
    recommendations: Sequence[AskRecommendation],
    *,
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
        "Select recommendations to install",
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
    return select_one(
        f"Confirm package to install for '{query}'",
        options,
        subtitle="Enter installs the highlighted match, ↑/↓ switches, q/Esc cancels.",
        default_index=0,
        key_reader=key_reader,
        input_fn=input_fn,
        out=out,
    )
