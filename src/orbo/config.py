"""Configuration and XDG path management for orbo."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_FALLBACK_MODELS = ("gemini-flash-lite-latest", "gemini-3.8-flash")
DEFAULT_HOOKS_MODEL = DEFAULT_GEMINI_MODEL

HOOK_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "get_auto_select",
        "orbo get: Gemini Lite official source auto-selector",
        "Confirm `orbo get <pkg>` candidates with lite Gemini and automatically select the latest, most secure, official source",
    ),
    (
        "warn_untrusted",
        "Install guard: Gemini Lite untrusted/questionable warning",
        "Screen installs (`orbo <target>` & `orbo get`) with lite Gemini and warn/gate questionable or untrusted sources",
    ),
    (
        "update_audit",
        "orbo update: Pre-update Gemini Lite audit & updater repair",
        "Before updating, rate install methods & trustworthiness (1-5), suggest system-aware changes, and repair broken updaters",
    ),
    (
        "list_system_packages",
        "orbo list: Gather all system packages (all sources)",
        "Include installed packages across apt/dpkg, snap, flatpak, uv, pipx, npm, cargo, brew, pixi, nix, and user bins",
    ),
    (
        "list_trust_audit",
        "orbo list: Gemini Lite trustworthiness rating (1-5)",
        "Run lite Gemini 1-5 security / better-alternative / unused / broken rating on listed packages",
    ),
    (
        "list_repair_hooks",
        "orbo list: Gemini Lite updater & hook repair",
        "Detect and repair broken updaters, dangling symlinks, and missing PATH/shell hooks via lite Gemini",
    ),
)

HOOK_MODEL_CHOICES: tuple[tuple[str, str], ...] = (
    ("gemini-3.5-flash-lite", "Default lite model — fast, low-cost structured JSON (recommended)"),
    ("gemini-flash-lite-latest", "Latest lightweight flash-lite model"),
    ("gemini-3.1-flash-lite", "Ultra-lightweight flash-lite model"),
    ("gemini-3.8-flash", "Higher-capability flash model for deeper package audits"),
)

CUSTOM_HOOK_EVENTS: tuple[str, ...] = (
    "pre_get",
    "post_get",
    "pre_install",
    "post_install",
    "pre_update",
    "post_update",
    "post_list",
)
CUSTOM_HOOK_KINDS: tuple[str, ...] = ("gemini_prompt", "shell_command")
CUSTOM_HOOK_ON_FAILURE: tuple[str, ...] = ("warn", "confirm", "block")


def default_hooks_dict() -> dict[str, bool]:
    """Return all supported hooks disabled by default."""
    return {key: False for key, _, _ in HOOK_SPECS}


@dataclass(slots=True)
class CustomHook:
    """A user-defined hook (authored via authenticated Gemini or config.json)."""

    id: str
    name: str
    description: str
    event: str  # pre_get | post_get | pre_install | post_install | pre_update | post_update | post_list
    kind: str  # gemini_prompt | shell_command
    enabled: bool = False
    prompt: str = ""
    command: str = ""
    on_failure: str = "warn"  # warn | confirm | block
    model: str | None = None
    timeout_seconds: int = 30
    created_by: str = "gemini"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "event": self.event,
            "kind": self.kind,
            "enabled": bool(self.enabled),
            "prompt": self.prompt,
            "command": self.command,
            "on_failure": self.on_failure,
            "model": self.model,
            "timeout_seconds": int(self.timeout_seconds),
            "created_by": self.created_by,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CustomHook | None:
        if not isinstance(data, dict):
            return None
        raw_id = str(data.get("id") or "").strip()
        event = str(data.get("event") or "").strip().lower()
        kind = str(data.get("kind") or "").strip().lower()
        if not raw_id or event not in CUSTOM_HOOK_EVENTS or kind not in CUSTOM_HOOK_KINDS:
            return None
        on_fail = str(data.get("on_failure") or "warn").strip().lower()
        if on_fail not in CUSTOM_HOOK_ON_FAILURE:
            on_fail = "warn"
        prompt = str(data.get("prompt") or "").strip()
        command = str(data.get("command") or "").strip()
        if kind == "gemini_prompt" and not prompt:
            return None
        if kind == "shell_command" and not command:
            return None
        try:
            timeout = max(1, min(300, int(data.get("timeout_seconds", 30))))
        except (TypeError, ValueError):
            timeout = 30
        raw_model = data.get("model")
        model = str(raw_model).strip() if isinstance(raw_model, str) and raw_model.strip() else None
        return cls(
            id=raw_id,
            name=str(data.get("name") or raw_id).strip(),
            description=str(data.get("description") or "").strip(),
            event=event,
            kind=kind,
            enabled=bool(data.get("enabled", False)),
            prompt=prompt,
            command=command,
            on_failure=on_fail,
            model=model,
            timeout_seconds=timeout,
            created_by=str(data.get("created_by") or "gemini").strip(),
        )

BOOL_SETTING_SPECS: tuple[tuple[str, str, str], ...] = (
    ("prompt_on_tie", "Prompt on route ties", "Ask you to choose when URL installation routes score equally"),
    ("verify_before_update", "Verify before update", "Run local integrity checks before updating tracked installs"),
    ("auto_add_path", "Auto-add bin dir to PATH", "Idempotently add orbo's bin directory to your shell profile"),
    ("prefer_user_scope", "Prefer user-scope installs", "Install per-user (e.g., Flatpak --user, user npm prefix) when possible"),
    ("allow_http_download", "Allow insecure HTTP downloads", "Permit plain http:// URLs instead of requiring HTTPS (not recommended)"),
    ("offer_containers", "Offer container builds (optional)", "Offer Podman, Docker, and Kubernetes build/deploy workflows for Containerfiles, Compose, and K8s manifests"),
    ("auto_update", "Auto-update & prefer latest versions", "Resolve URLs to latest stable releases and auto-update outdated orbo-managed runtimes unless pinned"),
    ("retain_logs", "Retain install & update logs for debugging", "Save timestamped secret-redacted logs under ~/.local/state/orbo/logs/ for `orbo debug`"),
)

CONTAINER_RUNTIME_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "Prefer configured/available runtime (podman, docker, or kubernetes)"),
    ("podman", "Podman (rootless-friendly OCI container builder/runtime)"),
    ("docker", "Docker Engine / Buildx"),
    ("kubernetes", "Kubernetes (kubectl / kustomize / Helm, plus kind/minikube image loads)"),
)

ON_TIE_CHOICES: tuple[tuple[str, str], ...] = (
    ("prompt", "Ask interactively when multiple URL routes score equally"),
    ("first", "Automatically pick the highest-priority route from tie_break_order"),
    ("fail", "Abort with an error instead of auto-picking on ties"),
)

AUTH_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "Try API key, then stored OAuth token, then gcloud ADC"),
    ("api_key", "Use GEMINI_API_KEY / GOOGLE_API_KEY or stored credentials.json"),
    ("oauth", "Use orbo Google OAuth2 browser token"),
    ("gcloud", "Use gcloud application-default credentials (ADC)"),
)

GEMINI_MODEL_CHOICES: tuple[tuple[str, str], ...] = (
    ("gemini-3.5-flash-lite", "Current orbo default — fast, reliable structured output (1M ctx)"),
    ("gemini-flash-lite-latest", "Latest lightweight flash-lite model (low latency)"),
    ("gemini-3.8-flash", "Higher-capability flash model for engineering & general chat"),
    ("gemini-4-hydrogen", "Strong everyday reasoning, coding, and agents (1M ctx)"),
    ("gemini-4-neon", "Frontier-level intelligence with fast end-to-end completion (1M ctx)"),
    ("gemini-4-carbon", "Strongest frontier reasoning for complex coding & research (1M ctx)"),
    ("gemini-3.1-flash-lite", "Cost-efficient, fast model for lightweight tasks"),
)

DEFAULT_TIE_BREAK_ORDER = [
    "apt",
    "flatpak",
    "appimage",
    "deb",
    "snap",
    "uv",
    "pipx",
    "cargo",
    "npm",
    "pixi",
    "brew",
    "archive",
    "binary",
    "wheel",
    "node_pkg",
    "rpm",
    "nix",
    "shell_script",
]


@dataclass(slots=True)
class AppPaths:
    """Filesystem locations used by orbo (respects XDG and ORBO_* overrides)."""

    config_dir: Path
    data_dir: Path
    state_dir: Path
    cache_dir: Path
    bin_dir: Path
    apps_dir: Path

    @property
    def config_file(self) -> Path:
        return self.config_dir / "config.json"

    @property
    def credentials_file(self) -> Path:
        return self.config_dir / "credentials.json"

    @property
    def oauth_token_file(self) -> Path:
        return self.config_dir / "oauth_token.json"

    @property
    def db_file(self) -> Path:
        return self.state_dir / "orbo.db"

    @property
    def managed_apps_dir(self) -> Path:
        return self.data_dir / "apps"

    @property
    def venvs_dir(self) -> Path:
        return self.data_dir / "venvs"

    @property
    def staging_dir(self) -> Path:
        return self.cache_dir / "staging"

    @property
    def backup_dir(self) -> Path:
        return self.state_dir / "backups"

    @property
    def logs_dir(self) -> Path:
        return self.state_dir / "logs"

    @property
    def last_failure_log(self) -> Path:
        return self.state_dir / "last_failure.log"

    @property
    def applications_dir(self) -> Path:
        """FreeDesktop user .desktop launcher directory (KDE/GNOME/XDG)."""
        override = os.environ.get("ORBO_APPLICATIONS_DIR")
        if override:
            return Path(override).expanduser()
        if os.environ.get("ORBO_DATA_DIR"):
            return self.data_dir / "applications"
        xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        return xdg_data.expanduser() / "applications"

    def ensure_dirs(self) -> None:
        for path in (
            self.config_dir,
            self.data_dir,
            self.state_dir,
            self.cache_dir,
            self.managed_apps_dir,
            self.venvs_dir,
            self.staging_dir,
            self.backup_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_paths(
    *,
    bin_dir_override: str | Path | None = None,
    apps_dir_override: str | Path | None = None,
) -> AppPaths:
    """Resolve orbo filesystem directories using env vars and XDG conventions."""
    home = Path.home()
    xdg_config = Path(os.environ.get("XDG_CONFIG_HOME") or (home / ".config"))
    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (home / ".local" / "share"))
    xdg_state = Path(os.environ.get("XDG_STATE_HOME") or (home / ".local" / "state"))
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME") or (home / ".cache"))

    config_dir = Path(os.environ.get("ORBO_CONFIG_DIR") or (xdg_config / "orbo")).expanduser()
    data_dir = Path(os.environ.get("ORBO_DATA_DIR") or (xdg_data / "orbo")).expanduser()
    state_dir = Path(os.environ.get("ORBO_STATE_DIR") or (xdg_state / "orbo")).expanduser()
    cache_dir = Path(os.environ.get("ORBO_CACHE_DIR") or (xdg_cache / "orbo")).expanduser()

    bin_dir = (
        Path(bin_dir_override).expanduser()
        if bin_dir_override
        else Path(os.environ.get("ORBO_BIN_DIR") or (home / ".local" / "bin")).expanduser()
    )
    apps_dir = (
        Path(apps_dir_override).expanduser()
        if apps_dir_override
        else Path(os.environ.get("ORBO_APPS_DIR") or (home / "Applications")).expanduser()
    )
    return AppPaths(
        config_dir=config_dir,
        data_dir=data_dir,
        state_dir=state_dir,
        cache_dir=cache_dir,
        bin_dir=bin_dir,
        apps_dir=apps_dir,
    )


@dataclass(slots=True)
class Config:
    """Persistent user configuration for orbo."""

    prompt_on_tie: bool = True
    on_tie: str = "prompt"  # prompt | first | fail
    verify_before_update: bool = True
    auto_add_path: bool = True
    auto_update: bool = True
    retain_logs: bool = False
    prefer_user_scope: bool = True
    default_model: str = DEFAULT_GEMINI_MODEL
    hooks_model: str = DEFAULT_HOOKS_MODEL
    hooks: dict[str, bool] = field(default_factory=default_hooks_dict)
    custom_hooks: list[CustomHook] = field(default_factory=list)
    auth_mode: str = "auto"  # auto | api_key | oauth | gcloud
    allow_http_download: bool = False
    offer_containers: bool = False
    preferred_container_runtime: str = "auto"  # auto | podman | docker | kubernetes
    max_download_mb: int = 2048
    enabled_managers: dict[str, bool] = field(default_factory=dict)
    tie_break_order: list[str] = field(default_factory=lambda: list(DEFAULT_TIE_BREAK_ORDER))
    bin_dir: str | None = None
    apps_dir: str | None = None
    npm_prefix: str | None = None

    def hook_enabled(self, name: str) -> bool:
        return bool(self.hooks.get(name, False))

    def get_custom_hook(self, hook_id: str) -> CustomHook | None:
        norm = hook_id.strip().lower()
        for hk in self.custom_hooks:
            if hk.id.lower() == norm:
                return hk
        return None

    def upsert_custom_hook(self, hook: CustomHook) -> None:
        for idx, existing in enumerate(self.custom_hooks):
            if existing.id.lower() == hook.id.lower():
                self.custom_hooks[idx] = hook
                return
        self.custom_hooks.append(hook)

    def remove_custom_hook(self, hook_id: str) -> bool:
        norm = hook_id.strip().lower()
        before = len(self.custom_hooks)
        self.custom_hooks = [hk for hk in self.custom_hooks if hk.id.lower() != norm]
        return len(self.custom_hooks) < before

    def to_dict(self) -> dict[str, Any]:
        merged_hooks = default_hooks_dict()
        for k, v in self.hooks.items():
            if k in merged_hooks:
                merged_hooks[k] = bool(v)
        return {
            "prompt_on_tie": self.prompt_on_tie,
            "on_tie": self.on_tie,
            "verify_before_update": self.verify_before_update,
            "auto_add_path": self.auto_add_path,
            "auto_update": self.auto_update,
            "retain_logs": self.retain_logs,
            "prefer_user_scope": self.prefer_user_scope,
            "default_model": self.default_model,
            "hooks_model": self.hooks_model,
            "hooks": merged_hooks,
            "custom_hooks": [hk.to_dict() for hk in self.custom_hooks],
            "auth_mode": self.auth_mode,
            "allow_http_download": self.allow_http_download,
            "offer_containers": self.offer_containers,
            "preferred_container_runtime": self.preferred_container_runtime,
            "max_download_mb": self.max_download_mb,
            "enabled_managers": dict(self.enabled_managers),
            "tie_break_order": list(self.tie_break_order),
            "bin_dir": self.bin_dir,
            "apps_dir": self.apps_dir,
            "npm_prefix": self.npm_prefix,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        cfg = cls()
        if not isinstance(data, dict):
            return cfg
        if "prompt_on_tie" in data:
            cfg.prompt_on_tie = bool(data["prompt_on_tie"])
        if data.get("on_tie") in {"prompt", "first", "fail"}:
            cfg.on_tie = data["on_tie"]
        if "verify_before_update" in data:
            cfg.verify_before_update = bool(data["verify_before_update"])
        if "auto_add_path" in data:
            cfg.auto_add_path = bool(data["auto_add_path"])
        if "auto_update" in data:
            cfg.auto_update = bool(data["auto_update"])
        if "retain_logs" in data:
            cfg.retain_logs = bool(data["retain_logs"])
        if "prefer_user_scope" in data:
            cfg.prefer_user_scope = bool(data["prefer_user_scope"])
        if isinstance(data.get("default_model"), str) and data["default_model"].strip():
            cfg.default_model = data["default_model"].strip()
        if isinstance(data.get("hooks_model"), str) and data["hooks_model"].strip():
            cfg.hooks_model = data["hooks_model"].strip()
        if isinstance(data.get("hooks"), dict):
            merged = default_hooks_dict()
            for k, v in data["hooks"].items():
                if k in merged:
                    merged[k] = bool(v)
            cfg.hooks = merged
        if isinstance(data.get("custom_hooks"), list):
            loaded_custom: list[CustomHook] = []
            seen_ids: set[str] = set()
            for raw_hk in data["custom_hooks"]:
                parsed = CustomHook.from_dict(raw_hk)
                if parsed is not None and parsed.id.lower() not in seen_ids:
                    seen_ids.add(parsed.id.lower())
                    loaded_custom.append(parsed)
            cfg.custom_hooks = loaded_custom
        if data.get("auth_mode") in {"auto", "api_key", "oauth", "gcloud"}:
            cfg.auth_mode = data["auth_mode"]
        if "allow_http_download" in data:
            cfg.allow_http_download = bool(data["allow_http_download"])
        if "offer_containers" in data:
            cfg.offer_containers = bool(data["offer_containers"])
        if data.get("preferred_container_runtime") in {"auto", "podman", "docker", "kubernetes"}:
            cfg.preferred_container_runtime = data["preferred_container_runtime"]
        if isinstance(data.get("max_download_mb"), int) and data["max_download_mb"] > 0:
            cfg.max_download_mb = data["max_download_mb"]
        if isinstance(data.get("enabled_managers"), dict):
            cfg.enabled_managers = {
                str(k): bool(v) for k, v in data["enabled_managers"].items()
            }
        if isinstance(data.get("tie_break_order"), list) and data["tie_break_order"]:
            cfg.tie_break_order = [str(x) for x in data["tie_break_order"]]
        if isinstance(data.get("bin_dir"), str) or data.get("bin_dir") is None:
            cfg.bin_dir = data.get("bin_dir")
        if isinstance(data.get("apps_dir"), str) or data.get("apps_dir") is None:
            cfg.apps_dir = data.get("apps_dir")
        if isinstance(data.get("npm_prefix"), str) or data.get("npm_prefix") is None:
            cfg.npm_prefix = data.get("npm_prefix")
        return cfg


def atomic_write_json(path: Path, payload: Any, *, mode: int | None = None) -> None:
    """Atomically write JSON to `path`, optionally enforcing file permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        if mode is not None:
            os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        if mode is not None:
            os.chmod(path, mode)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_config(paths: AppPaths) -> Config:
    """Load config from disk, returning defaults if missing."""
    if not paths.config_file.exists():
        return Config()
    try:
        raw = json.loads(paths.config_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return Config()
    return Config.from_dict(raw)


def save_config(paths: AppPaths, config: Config) -> None:
    """Persist configuration atomically."""
    atomic_write_json(paths.config_file, config.to_dict(), mode=0o600)


def parse_bool_value(raw: str) -> bool:
    """Parse common CLI boolean strings."""
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on", "enable", "enabled"}:
        return True
    if lowered in {"0", "false", "no", "off", "disable", "disabled"}:
        return False
    raise ValueError(f"Expected boolean value (on/off, true/false, yes/no), got: {raw!r}")
