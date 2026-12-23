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

BOOL_SETTING_SPECS: tuple[tuple[str, str, str], ...] = (
    ("prompt_on_tie", "Prompt on route ties", "Ask you to choose when URL installation routes score equally"),
    ("verify_before_update", "Verify before update", "Run local integrity checks before updating tracked installs"),
    ("auto_add_path", "Auto-add bin dir to PATH", "Idempotently add orbo's bin directory to your shell profile"),
    ("prefer_user_scope", "Prefer user-scope installs", "Install per-user (e.g., Flatpak --user, user npm prefix) when possible"),
    ("allow_http_download", "Allow insecure HTTP downloads", "Permit plain http:// URLs instead of requiring HTTPS (not recommended)"),
    ("offer_containers", "Offer container builds (optional)", "Offer Podman, Docker, and Kubernetes build/deploy workflows for Containerfiles, Compose, and K8s manifests"),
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
    prefer_user_scope: bool = True
    default_model: str = DEFAULT_GEMINI_MODEL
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_on_tie": self.prompt_on_tie,
            "on_tie": self.on_tie,
            "verify_before_update": self.verify_before_update,
            "auto_add_path": self.auto_add_path,
            "prefer_user_scope": self.prefer_user_scope,
            "default_model": self.default_model,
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
        if "prefer_user_scope" in data:
            cfg.prefer_user_scope = bool(data["prefer_user_scope"])
        if isinstance(data.get("default_model"), str) and data["default_model"].strip():
            cfg.default_model = data["default_model"].strip()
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
