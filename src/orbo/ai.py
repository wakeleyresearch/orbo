"""Gemini AI recommendation component (`orbo ask`) with API key & OAuth login auth."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import (
    AppPaths,
    Config,
    DEFAULT_GEMINI_FALLBACK_MODELS,
    DEFAULT_GEMINI_MODEL,
    atomic_write_json,
)
from .managers import system_summary_for_ai
from .net import safe_urlopen

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
DEFAULT_OAUTH_SCOPES = [
    "https://www.googleapis.com/auth/generative-language",
    "https://www.googleapis.com/auth/cloud-platform",
]
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

HttpPostJson = Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]]


@dataclass(slots=True)
class AuthResolution:
    mode: str  # api_key | oauth | gcloud
    source: str  # human-readable origin (never includes secret value!)
    api_key: str | None = None
    bearer_token: str | None = None
    project_id: str | None = None
    location: str = "global"
    use_vertex: bool = False


@dataclass(slots=True)
class AskRecommendation:
    name: str
    summary: str
    install_route: str = ""
    command: str = ""
    url: str = ""
    notes: str = ""
    installable: bool = True


@dataclass(slots=True)
class AskResult:
    ok: bool
    query: str
    model: str
    auth_mode: str | None = None
    auth_source: str | None = None
    answer_summary: str = ""
    recommendations: list[AskRecommendation] = field(default_factory=list)
    raw_text: str = ""
    reason: str | None = None
    suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "query": self.query,
            "model": self.model,
            "auth_mode": self.auth_mode,
            "auth_source": self.auth_source,
            "answer_summary": self.answer_summary,
            "recommendations": [
                {
                    "name": r.name,
                    "summary": r.summary,
                    "install_route": r.install_route,
                    "command": r.command,
                    "url": r.url,
                    "notes": r.notes,
                    "installable": r.installable,
                }
                for r in self.recommendations
            ],
            "raw_text": self.raw_text,
            "reason": self.reason,
            "suggestion": self.suggestion,
        }


def save_api_key(paths: AppPaths, api_key: str) -> None:
    cleaned = api_key.strip()
    if not cleaned:
        raise ValueError("API key cannot be empty.")
    atomic_write_json(
        paths.credentials_file,
        {"gemini_api_key": cleaned, "updated_at": int(time.time())},
        mode=0o600,
    )


def clear_auth(paths: AppPaths) -> list[str]:
    removed: list[str] = []
    for p in (paths.credentials_file, paths.oauth_token_file):
        if p.exists():
            p.unlink()
            removed.append(str(p))
    return removed


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _default_post_form(url: str, form_data: dict[str, str]) -> dict[str, Any]:
    encoded = urllib.parse.urlencode(form_data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=encoded,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with safe_urlopen(
        req,
        allow_http=False,
        allow_file=False,
        timeout=20,
        allowed_auth_hosts={"oauth2.googleapis.com", "generativelanguage.googleapis.com"},
    ) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _default_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: int = 20,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    with safe_urlopen(
        req,
        allow_http=False,
        allow_file=False,
        timeout=timeout,
        allowed_auth_hosts={"oauth2.googleapis.com", "generativelanguage.googleapis.com"},
    ) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _refresh_oauth_token(
    paths: AppPaths,
    token_data: dict[str, Any],
    *,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    refresh_token = token_data.get("refresh_token")
    client_id = token_data.get("client_id")
    client_secret = token_data.get("client_secret")
    if not (refresh_token and client_id):
        return None
    form = {
        "grant_type": "refresh_token",
        "refresh_token": str(refresh_token),
        "client_id": str(client_id),
    }
    if client_secret:
        form["client_secret"] = str(client_secret)
    sender = post_form or _default_post_form
    refreshed = sender(GOOGLE_TOKEN_URL, form)
    if not isinstance(refreshed, dict) or not refreshed.get("access_token"):
        return None
    updated = {
        **token_data,
        "access_token": refreshed["access_token"],
        "expires_at": int(time.time()) + int(refreshed.get("expires_in", 3600)) - 60,
    }
    if refreshed.get("refresh_token"):
        updated["refresh_token"] = refreshed["refresh_token"]
    atomic_write_json(paths.oauth_token_file, updated, mode=0o600)
    return updated


def _load_gcloud_adc_token() -> tuple[str | None, str | None]:
    gcloud = shutil.which("gcloud")
    if not gcloud:
        return None, None
    try:
        proc = subprocess.run(
            [gcloud, "auth", "application-default", "print-access-token"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        token = proc.stdout.strip()
        if proc.returncode == 0 and token:
            project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCLOUD_PROJECT")
            return token, project
    except (OSError, subprocess.SubprocessError):
        pass
    return None, None


def resolve_auth(
    paths: AppPaths,
    config: Config,
    *,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> AuthResolution | None:
    """Resolve Gemini credentials from API key, orbo OAuth token, or gcloud ADC."""
    mode = config.auth_mode

    def _check_api_key() -> AuthResolution | None:
        for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = os.environ.get(env_name, "").strip()
            if val:
                return AuthResolution(mode="api_key", source=f"env:{env_name}", api_key=val)
        creds = _read_json(paths.credentials_file)
        if creds and isinstance(creds.get("gemini_api_key"), str) and creds["gemini_api_key"].strip():
            return AuthResolution(mode="api_key", source=str(paths.credentials_file), api_key=creds["gemini_api_key"].strip())
        return None

    def _check_oauth() -> AuthResolution | None:
        tok = _read_json(paths.oauth_token_file)
        if not tok:
            return None
        access = tok.get("access_token")
        expires_at = int(tok.get("expires_at", 0) or 0)
        if not access or (expires_at and expires_at <= int(time.time())):
            try:
                tok = _refresh_oauth_token(paths, tok, post_form=post_form)
            except (urllib.error.URLError, json.JSONDecodeError, OSError):
                return None
            if not tok:
                return None
            access = tok.get("access_token")
        if access:
            project = os.environ.get("GOOGLE_CLOUD_PROJECT") or tok.get("project_id")
            use_vertex = bool(os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"})
            return AuthResolution(
                mode="oauth",
                source=str(paths.oauth_token_file),
                bearer_token=str(access),
                project_id=project,
                location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
                use_vertex=use_vertex,
            )
        return None

    def _check_gcloud() -> AuthResolution | None:
        token, project = _load_gcloud_adc_token()
        if not token:
            return None
        use_vertex = bool(
            project and (
                os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
                or os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE", "").lower() in {"1", "true", "yes"}
            )
        )
        return AuthResolution(
            mode="gcloud",
            source="gcloud ADC",
            bearer_token=token,
            project_id=project,
            location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
            use_vertex=use_vertex,
        )

    order = {
        "api_key": [_check_api_key],
        "oauth": [_check_oauth],
        "gcloud": [_check_gcloud],
        "auto": [_check_api_key, _check_oauth, _check_gcloud],
    }.get(mode, [_check_api_key, _check_oauth, _check_gcloud])

    for checker in order:
        resolved = checker()
        if resolved is not None:
            return resolved
    return None


def auth_status_summary(paths: AppPaths, config: Config) -> dict[str, Any]:
    """Return non-secret auth status overview."""
    resolved = resolve_auth(paths, config)
    return {
        "configured": resolved is not None,
        "auth_mode_preference": config.auth_mode,
        "active_mode": resolved.mode if resolved else None,
        "active_source": resolved.source if resolved else None,
        "default_model": os.environ.get("ORBO_MODEL") or config.default_model or DEFAULT_GEMINI_MODEL,
        "has_stored_api_key": paths.credentials_file.exists(),
        "has_stored_oauth_token": paths.oauth_token_file.exists(),
        "has_gcloud": shutil.which("gcloud") is not None,
    }


def load_oauth_client_config(client_secrets_path: Path | None = None) -> tuple[str, str | None]:
    """Load OAuth client_id / optional client_secret from JSON file or environment."""
    if client_secrets_path:
        data = _read_json(client_secrets_path)
        if not data:
            raise ValueError(f"Could not read OAuth client secrets file: {client_secrets_path}")
        section = data.get("installed") or data.get("web") or data
        cid = section.get("client_id")
        csec = section.get("client_secret")
        if not cid:
            raise ValueError("OAuth client secrets JSON is missing 'client_id'.")
        return str(cid), str(csec) if csec else None

    cid = os.environ.get("ORBO_OAUTH_CLIENT_ID", "").strip()
    csec = os.environ.get("ORBO_OAUTH_CLIENT_SECRET", "").strip() or None
    if cid:
        return cid, csec
    raise ValueError(
        "No OAuth client ID configured. Pass `--client-secrets /path/to/client_secret.json`, "
        "set ORBO_OAUTH_CLIENT_ID, or run `gcloud auth application-default login`."
    )


def describe_signin_error(code: str) -> tuple[str, str]:
    """Map a static OAuth sign-in error code to safe static message and suggestion literals."""
    if code == "missing_client_config":
        return (
            "No OAuth client ID configured or client secrets JSON is invalid.",
            "Pass `--client-secrets /path/to/client_secret.json`, set ORBO_OAUTH_CLIENT_ID, or use `orbo auth set-key` / `gcloud auth application-default login`.",
        )
    if code == "timeout":
        return (
            "Timed out waiting for OAuth browser callback.",
            "Re-run `orbo auth login` and complete sign-in within 3 minutes.",
        )
    if code == "denied":
        return (
            "OAuth sign-in was denied by the authorization server.",
            "Try again or use `orbo auth set-key`.",
        )
    if code == "state_mismatch":
        return (
            "OAuth state mismatch (CSRF protection triggered).",
            "Re-run `orbo auth login`.",
        )
    if code == "missing_code":
        return (
            "OAuth callback did not contain an authorization code.",
            "Re-run `orbo auth login`.",
        )
    if code == "token_exchange_failed":
        return (
            "OAuth token exchange failed.",
            "Verify your OAuth client credentials and network connection.",
        )
    if code == "missing_access_token":
        return (
            "OAuth token endpoint returned no access token.",
            "Re-run `orbo auth login`.",
        )
    return (
        "OAuth sign-in could not be completed.",
        "Try again or use `orbo auth set-key`.",
    )


def perform_browser_signin(
    paths: AppPaths,
    *,
    config_file_path: Path | None = None,
    project_id: str | None = None,
    open_browser: bool = True,
    timeout_seconds: int = 180,
) -> tuple[bool, str]:
    """Perform OAuth2 Authorization Code + PKCE login flow, returning `(ok, static_status_code)`."""
    try:
        client_id, client_secret = load_oauth_client_config(config_file_path)
    except ValueError:
        return False, "missing_client_config"

    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    state = secrets.token_urlsafe(24)

    result_box: dict[str, str | None] = {"code": None, "error": None, "state": None}
    done = threading.Event()

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            result_box["code"] = (qs.get("code") or [None])[0]
            result_box["error"] = (qs.get("error") or [None])[0]
            result_box["state"] = (qs.get("state") or [None])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            body = (
                "<html><body><h2>orbo login complete</h2>"
                "<p>You may close this browser window and return to the terminal.</p></body></html>"
                if result_box["code"]
                else f"<html><body><h2>orbo login failed</h2><p>{result_box['error'] or 'Unknown error'}</p></body></html>"
            )
            self.wfile.write(body.encode("utf-8"))
            done.set()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _CallbackHandler)
    port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/callback"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    auth_params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(DEFAULT_OAUTH_SCOPES),
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
        "access_type": "offline",
        "prompt": "consent",
    }
    auth_url = f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(auth_params)}"
    print(f"Open this URL to sign in with Google:\n  {auth_url}\n", flush=True)
    if open_browser:
        try:
            webbrowser.open(auth_url)
        except Exception:
            # Browser auto-open is optional; the user already has the URL above.
            pass

    got_callback = done.wait(timeout=timeout_seconds)
    server.shutdown()
    server.server_close()

    if not got_callback:
        return False, "timeout"
    if result_box["error"]:
        return False, "denied"
    if result_box["state"] != state:
        return False, "state_mismatch"
    if not result_box["code"]:
        return False, "missing_code"

    form = {
        "grant_type": "authorization_code",
        "code": result_box["code"],
        "redirect_uri": redirect_uri,
        "client_id": client_id,
        "code_verifier": verifier,
    }
    if client_secret:
        form["client_secret"] = client_secret
    try:
        tok = _default_post_form(GOOGLE_TOKEN_URL, form)
    except (urllib.error.URLError, json.JSONDecodeError, OSError):
        return False, "token_exchange_failed"

    if not tok.get("access_token"):
        return False, "missing_access_token"

    stored = {
        "access_token": tok["access_token"],
        "refresh_token": tok.get("refresh_token"),
        "expires_at": int(time.time()) + int(tok.get("expires_in", 3600)) - 60,
        "client_id": client_id,
        "client_secret": client_secret,
        "project_id": project_id or os.environ.get("GOOGLE_CLOUD_PROJECT"),
    }
    atomic_write_json(paths.oauth_token_file, stored, mode=0o600)
    return True, "ok"


def run_oauth_login(
    paths: AppPaths,
    *,
    client_secrets_path: Path | None = None,
    project_id: str | None = None,
    open_browser: bool = True,
    timeout_seconds: int = 180,
) -> tuple[bool, str, str | None]:
    """Perform OAuth2 Authorization Code + PKCE login flow via loopback callback."""
    ok, code = perform_browser_signin(
        paths,
        config_file_path=client_secrets_path,
        project_id=project_id,
        open_browser=open_browser,
        timeout_seconds=timeout_seconds,
    )
    if ok:
        return True, "Signed in via Google OAuth. Credentials saved securely (mode 0600).", None
    msg, suggestion = describe_signin_error(code)
    return False, msg, suggestion


def _build_ask_prompt(query: str, config: Config) -> tuple[str, str]:
    sys_info = system_summary_for_ai(config)
    system_instruction = (
        "You are orbo's embedded software installation advisor. "
        f"User system: {sys_info['os']} ({sys_info['arch']}). "
        f"Enabled orbo package managers/installers: {', '.join(sys_info['enabled_managers'])}. "
        "Recommend trustworthy, actively maintained software suited to this exact OS and architecture. "
        "Prefer routes orbo supports directly (`orbo <url>` for GitHub repos/releases, Flathub, Snapcraft, PyPI, npm, crates.io, Homebrew formulae, Node.js https://nodejs.org/dist/latest/, or direct .deb/.AppImage/.tar.gz/.whl URLs). "
        "NEVER hardcode outdated or pinned version numbers in download URLs (use floating latest URLs like https://github.com/owner/repo, https://nodejs.org/dist/latest/, https://pypi.org/project/<pkg>/, https://www.npmjs.com/package/<pkg>) unless the user explicitly asks for a specific version. "
        "CRITICAL: ONLY set \"installable\": true and emit `command: \"orbo <url>\"` when the URL is a real public installable route (never a vendor homepage, login console, or paywalled portal). "
        "For commercial/enterprise/login-gated software (e.g., CrowdStrike Falcon Sensor) or anything needing manual browser download/tokens, set \"installable\": false, \"command\": \"\", put the portal/docs URL in \"url\", and explain in \"notes\" to download the installer and run `orbo ~/Downloads/<file>`. "
        "Respond ONLY with valid JSON matching this schema:\n"
        '{"answer_summary": "concise overview", '
        '"recommendations": [{"name": "App", "summary": "Why it fits", '
        '"install_route": "apt|flatpak|appimage|deb|snap|uv|npm|manual|...", '
        '"installable": true, '
        '"command": "orbo <direct-or-registry-url>", "url": "https://...", "notes": "tradeoffs/security"}]}. '
        "Keep recommendations focused (1 to 5 options) and honest about tradeoffs."
    )
    return system_instruction, query.strip()


def _extract_response_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates")
    if isinstance(candidates, list) and candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
        if texts:
            return "\n".join(texts).strip()
    if isinstance(payload.get("output_text"), str):
        return payload["output_text"].strip()
    return ""


def _parse_ask_json(raw_text: str) -> tuple[str, list[AskRecommendation]]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    data = json.loads(cleaned)
    summary = str(data.get("answer_summary") or "").strip()
    recs: list[AskRecommendation] = []
    for item in data.get("recommendations") or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        raw_inst = item.get("installable")
        installable = bool(raw_inst) if isinstance(raw_inst, bool) else (str(item.get("install_route", "")).lower() != "manual")
        recs.append(
            AskRecommendation(
                name=str(item.get("name", "")),
                summary=str(item.get("summary", "")),
                install_route=str(item.get("install_route", "")),
                command=str(item.get("command", "")),
                url=str(item.get("url", "")),
                notes=str(item.get("notes", "")),
                installable=installable,
            )
        )
    return summary, recs


def _build_endpoint(model: str, auth: AuthResolution) -> str:
    if auth.use_vertex and auth.project_id:
        host = "aiplatform.googleapis.com" if auth.location == "global" else f"{auth.location}-aiplatform.googleapis.com"
        return (
            f"https://{host}/v1/projects/{urllib.parse.quote(auth.project_id)}"
            f"/locations/{urllib.parse.quote(auth.location)}/publishers/google/models/{urllib.parse.quote(model)}:generateContent"
        )
    return f"{GEMINI_API_BASE}/models/{urllib.parse.quote(model)}:generateContent"


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in {404, 429, 500, 502, 503, 504}
    return isinstance(exc, (TimeoutError, urllib.error.URLError))


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


@dataclass(slots=True)
class GeminiJsonResponse:
    """Structured response from `call_gemini_json` used by Gemini Lite hooks."""

    ok: bool
    model: str
    data: dict[str, Any] | None = None
    raw_text: str = ""
    auth_mode: str | None = None
    reason: str | None = None
    suggestion: str | None = None


def call_gemini_json(
    system_instruction: str,
    user_prompt: str,
    paths: AppPaths,
    config: Config,
    *,
    model_override: str | None = None,
    temperature: float = 0.1,
    timeout: int = 45,
    allow_fallback: bool = True,
    post_json: HttpPostJson | None = None,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> GeminiJsonResponse:
    """Invoke a Gemini model expecting a strict JSON object response (shared by hooks)."""
    primary_model = (
        model_override
        or os.environ.get("ORBO_HOOKS_MODEL")
        or config.hooks_model
        or DEFAULT_GEMINI_MODEL
    ).strip()
    auth = resolve_auth(paths, config, post_form=post_form)
    if auth is None:
        return GeminiJsonResponse(
            ok=False,
            model=primary_model,
            reason="No Gemini authentication credentials found (API key or OAuth login).",
            suggestion="Configure auth with `orbo auth` or disable Gemini hooks with `orbo hooks`.",
        )

    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": temperature,
        },
    }
    headers: dict[str, str] = {}
    if auth.mode == "api_key" and auth.api_key:
        headers["x-goog-api-key"] = auth.api_key
    elif auth.bearer_token:
        headers["Authorization"] = f"Bearer {auth.bearer_token}"
        if auth.project_id:
            headers["x-goog-user-project"] = auth.project_id

    models_to_try: list[str] = [primary_model]
    if allow_fallback:
        for fb in DEFAULT_GEMINI_FALLBACK_MODELS:
            if fb not in models_to_try:
                models_to_try.append(fb)

    resp_json: dict[str, Any] | None = None
    model = primary_model
    last_exc: Exception | None = None

    for idx, candidate_model in enumerate(models_to_try):
        model = candidate_model
        endpoint = _build_endpoint(candidate_model, auth)
        try:
            if post_json is not None:
                resp_json = post_json(endpoint, payload, headers)
            else:
                resp_json = _default_post_json(endpoint, payload, headers, timeout=timeout)
            last_exc = None
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError):
                if not _is_transient_error(exc) or idx == len(models_to_try) - 1:
                    break
                try:
                    exc.close()
                except Exception:
                    pass
                continue
            if not _is_transient_error(exc) or idx == len(models_to_try) - 1:
                break

    if last_exc is not None or resp_json is None:
        exc = last_exc
        if isinstance(exc, urllib.error.HTTPError):
            try:
                exc.close()
            except Exception:
                pass
            if exc.code in {401, 403}:
                return GeminiJsonResponse(
                    ok=False, model=model, auth_mode=auth.mode,
                    reason=f"Gemini authentication failed (HTTP {exc.code}).",
                    suggestion="Verify credentials with `orbo auth status` or `orbo auth`.",
                )
            if exc.code == 429:
                return GeminiJsonResponse(
                    ok=False, model=model, auth_mode=auth.mode,
                    reason="Gemini rate limit or quota exceeded (HTTP 429).",
                    suggestion="Retry later or run with `--no-hooks`.",
                )
            return GeminiJsonResponse(
                ok=False, model=model, auth_mode=auth.mode,
                reason=f"Gemini request failed (HTTP {exc.code}).",
                suggestion="Check model availability via `orbo hooks model <model>` or run with `--no-hooks`.",
            )
        return GeminiJsonResponse(
            ok=False, model=model, auth_mode=auth.mode,
            reason=f"Could not reach Gemini API: {exc}",
            suggestion="Check connectivity or run with `--no-hooks`.",
        )

    raw_text = _extract_response_text(resp_json)
    if not raw_text:
        return GeminiJsonResponse(
            ok=False, model=model, auth_mode=auth.mode,
            reason="Gemini returned an empty response.",
            suggestion="Retry or run with `--no-hooks`.",
        )
    try:
        parsed = json.loads(_strip_json_fences(raw_text))
        if not isinstance(parsed, dict):
            raise TypeError("Expected JSON object")
    except (json.JSONDecodeError, TypeError) as exc:
        return GeminiJsonResponse(
            ok=False, model=model, raw_text=raw_text, auth_mode=auth.mode,
            reason=f"Gemini returned invalid JSON: {exc}",
            suggestion="Retry or choose a different lite model via `orbo hooks model <model>`.",
        )
    return GeminiJsonResponse(ok=True, model=model, data=parsed, raw_text=raw_text, auth_mode=auth.mode)


def ask_gemini(
    query: str,
    paths: AppPaths,
    config: Config,
    *,
    model_override: str | None = None,
    post_json: HttpPostJson | None = None,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> AskResult:
    """Ask Gemini for software suggestions using API key or OAuth login auth."""
    primary_model = (model_override or os.environ.get("ORBO_MODEL") or config.default_model or DEFAULT_GEMINI_MODEL).strip()
    if not query.strip():
        return AskResult(
            ok=False,
            query=query,
            model=primary_model,
            reason="Empty request provided to `orbo ask`.",
            suggestion='Example: `orbo ask "fast terminal markdown viewer for Ubuntu"`',
        )

    auth = resolve_auth(paths, config, post_form=post_form)
    if auth is None:
        return AskResult(
            ok=False,
            query=query,
            model=primary_model,
            reason="No Gemini authentication credentials found (API key or OAuth login).",
            suggestion=(
                "Authenticate with one of:\n"
                "  1) API key: `export GEMINI_API_KEY=...` or `orbo auth set-key`\n"
                "  2) Google OAuth login: `orbo auth login --client-secrets <client_secret.json>`\n"
                "  3) gcloud ADC login: `gcloud auth application-default login`"
            ),
        )

    sys_instruction, user_text = _build_ask_prompt(query, config)
    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": sys_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.3,
        },
    }

    headers: dict[str, str] = {}
    if auth.mode == "api_key" and auth.api_key:
        headers["x-goog-api-key"] = auth.api_key
    elif auth.bearer_token:
        headers["Authorization"] = f"Bearer {auth.bearer_token}"
        if auth.project_id:
            headers["x-goog-user-project"] = auth.project_id

    # Only fall back automatically when the caller did not pin --model explicitly.
    models_to_try: list[str] = [primary_model]
    if not model_override:
        for fb in DEFAULT_GEMINI_FALLBACK_MODELS:
            if fb not in models_to_try:
                models_to_try.append(fb)

    sender = post_json or _default_post_json
    resp_json: dict[str, Any] | None = None
    model = primary_model
    last_exc: Exception | None = None

    for idx, candidate_model in enumerate(models_to_try):
        model = candidate_model
        endpoint = _build_endpoint(candidate_model, auth)
        try:
            resp_json = sender(endpoint, payload, headers)
            last_exc = None
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                last_exc = exc
                if not _is_transient_error(exc) or idx == len(models_to_try) - 1:
                    break
                try:
                    exc.close()
                except Exception:
                    pass
                continue
            last_exc = exc
            if not _is_transient_error(exc) or idx == len(models_to_try) - 1:
                break

    if last_exc is not None or resp_json is None:
        exc = last_exc
        if isinstance(exc, urllib.error.HTTPError):
            body_text = ""
            try:
                body_text = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            if exc.code in {401, 403}:
                return AskResult(
                    ok=False, query=query, model=model, auth_mode=auth.mode, auth_source=auth.source,
                    reason=f"Gemini authentication failed (HTTP {exc.code}).",
                    suggestion="Verify your API key (`orbo auth set-key`) or re-login (`orbo auth login` / `gcloud auth application-default login`).",
                )
            if exc.code == 404:
                return AskResult(
                    ok=False, query=query, model=model, auth_mode=auth.mode, auth_source=auth.source,
                    reason=f"Model '{model}' was not found on this endpoint (HTTP 404).",
                    suggestion=f"Try setting a supported model with `--model {DEFAULT_GEMINI_MODEL}` or `orbo auth set-model <model>`.",
                )
            if exc.code == 429:
                return AskResult(
                    ok=False, query=query, model=model, auth_mode=auth.mode, auth_source=auth.source,
                    reason="Gemini rate limit or quota exceeded (HTTP 429).",
                    suggestion="Wait a moment and retry, or check your Gemini API quota.",
                )
            detail = body_text.strip() or exc.reason
            return AskResult(
                ok=False, query=query, model=model, auth_mode=auth.mode, auth_source=auth.source,
                reason=f"Gemini request failed (HTTP {exc.code}): {detail}",
                suggestion="Check your network, model name, and API project configuration.",
            )
        return AskResult(
            ok=False, query=query, model=model, auth_mode=auth.mode, auth_source=auth.source,
            reason=f"Could not reach Gemini API: {exc}",
            suggestion="Check internet connectivity and proxy settings, then retry.",
        )

    raw_text = _extract_response_text(resp_json)
    if not raw_text:
        return AskResult(
            ok=False, query=query, model=model, auth_mode=auth.mode, auth_source=auth.source,
            reason="Gemini returned an empty response.",
            suggestion="Try rephrasing your request or selecting another model (e.g., `--model gemini-4-hydrogen`).",
        )

    try:
        summary, recs = _parse_ask_json(raw_text)
        return AskResult(
            ok=True,
            query=query,
            model=model,
            auth_mode=auth.mode,
            auth_source=auth.source,
            answer_summary=summary,
            recommendations=recs,
            raw_text=raw_text,
        )
    except (json.JSONDecodeError, KeyError, TypeError):
        return AskResult(
            ok=True,
            query=query,
            model=model,
            auth_mode=auth.mode,
            auth_source=auth.source,
            answer_summary=raw_text,
            recommendations=[],
            raw_text=raw_text,
        )


def split_ask_queries(tokens: list[str]) -> list[str]:
    """Split multi-query `orbo ask` arguments into individual Gemini queries.

    Supports shell-friendly spaced delimiters (` / `, ` // `, ` :: `, `;`, `|`)
    without breaking URLs (`https://...`), filesystem paths (`/usr/bin`), or
    compound words (`CLI/TUI`, `Linux/macOS`).
    """
    import re

    sep_tokens = {"/", "//", "::", ";", "|"}
    groups: list[list[str]] = []
    current: list[str] = []
    for raw in tokens:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped in sep_tokens:
            if current:
                groups.append(current)
                current = []
            continue
        current.append(stripped)
    if current:
        groups.append(current)

    spaced_delim_re = re.compile(r"\s+(?://|/|::|;|\|)\s+")
    queries: list[str] = []
    for grp in groups:
        joined = " ".join(grp).strip()
        if not joined:
            continue
        for part in spaced_delim_re.split(joined):
            cleaned = part.strip(" ;|").strip()
            if cleaned:
                queries.append(cleaned)
    return queries


@dataclass(slots=True)
class DebugAnalysisResult:
    """Structured diagnostic output from `orbo debug` (Debug with Gemini)."""

    ok: bool
    model: str
    auth_mode: str | None = None
    summary: str = ""
    root_cause: str = ""
    likely_causes: list[str] = field(default_factory=list)
    fix_steps: list[str] = field(default_factory=list)
    orbo_commands: list[str] = field(default_factory=list)
    log_path: str | None = None
    warnings: list[str] = field(default_factory=list)
    reason: str | None = None
    suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "model": self.model,
            "auth_mode": self.auth_mode,
            "summary": self.summary,
            "root_cause": self.root_cause,
            "likely_causes": list(self.likely_causes),
            "fix_steps": list(self.fix_steps),
            "orbo_commands": list(self.orbo_commands),
            "log_path": self.log_path,
            "warnings": list(self.warnings),
            "reason": self.reason,
            "suggestion": self.suggestion,
        }


def debug_with_gemini(
    problem: str,
    paths: AppPaths,
    config: Config,
    *,
    registry: Any | None = None,
    log_path: Path | None = None,
    model_override: str | None = None,
    post_json: HttpPostJson | None = None,
    post_form: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> DebugAnalysisResult:
    """Diagnose an installation/update failure or orbo issue using authenticated Gemini."""
    from . import __version__
    from .pathmgr import is_in_path
    from .progress import latest_debug_log_path, read_log_tail, redact_secrets
    from .security import has_libfuse2

    primary_model = (model_override or os.environ.get("ORBO_MODEL") or config.default_model or DEFAULT_GEMINI_MODEL).strip()
    target_log = log_path if log_path is not None else latest_debug_log_path(paths, prefer_failure=True)
    log_excerpt = ""
    warnings: list[str] = []

    if log_path is not None and not log_path.is_file():
        return DebugAnalysisResult(
            ok=False,
            model=primary_model,
            log_path=str(log_path),
            reason=f"Specified log file does not exist: {log_path}",
            suggestion="Run `orbo debug --list-logs` to see retained log files.",
        )

    if target_log is not None and target_log.is_file():
        log_excerpt = read_log_tail(target_log, max_chars=14000)
    elif not problem.strip():
        warnings.append("No retained install logs or recent failure log found; running general environment diagnosis.")

    sys_info = system_summary_for_ai(config)
    recent_issues: list[dict[str, Any]] = []
    if registry is not None:
        try:
            for rec in registry.list_installs():
                if rec.last_verify_status in {"FAIL", "MISSING", "WARN"}:
                    recent_issues.append({
                        "name": rec.name,
                        "manager": rec.manager,
                        "version": rec.version,
                        "verify_status": rec.last_verify_status,
                        "install_path": rec.install_path,
                    })
        except Exception:
            pass

    diag_payload: dict[str, Any] = {
        "orbo_version": __version__,
        "system": {
            **sys_info,
            "bin_dir_on_path": is_in_path(paths.bin_dir),
            "has_libfuse2": has_libfuse2(),
            "retain_logs": config.retain_logs,
            "auto_add_path": config.auto_add_path,
            "auto_update": config.auto_update,
        },
        "user_problem": redact_secrets(problem.strip()) if problem.strip() else "Diagnose the most recent orbo install/update log and environment.",
        "log_file": str(target_log) if target_log else None,
        "log_excerpt": log_excerpt,
        "flagged_installs": recent_issues[:20],
    }

    system_instruction = (
        "You are orbo's expert Linux installation & packaging debugger. "
        "Analyze the provided system context, user problem description, and secret-redacted install log. "
        "Identify the exact root cause and give clear, safe, actionable fix steps tailored to this Linux host "
        "(respecting missing libfuse2, PATH configuration, sudo requirements, Node/Python runtime mismatches, broken symlinks, etc.). "
        "Never recommend destructive commands (`rm -rf /`, `curl | sh` from untrusted domains, disabling SSL verification). "
        "Respond ONLY with valid JSON matching:\n"
        '{"summary": "one-line diagnosis", "root_cause": "concise technical root cause", '
        '"likely_causes": ["bullet causes"], "fix_steps": ["ordered concrete fix steps"], '
        '"orbo_commands": ["optional exact safe orbo commands the user can run"], '
        '"warnings": ["optional caveats"]}'
    )

    resp = call_gemini_json(
        system_instruction,
        json.dumps(diag_payload, indent=2),
        paths,
        config,
        model_override=primary_model,
        temperature=0.1,
        post_json=post_json,
        post_form=post_form,
    )
    if not resp.ok or not isinstance(resp.data, dict):
        return DebugAnalysisResult(
            ok=False,
            model=resp.model,
            auth_mode=resp.auth_mode,
            log_path=str(target_log) if target_log else None,
            warnings=warnings,
            reason=resp.reason or "Gemini debug analysis failed.",
            suggestion=resp.suggestion or "Configure Gemini auth via `orbo auth` or inspect logs locally with `orbo debug --show`.",
        )

    data = resp.data
    extra_warnings = [str(w).strip() for w in (data.get("warnings") or []) if str(w).strip()]
    return DebugAnalysisResult(
        ok=True,
        model=resp.model,
        auth_mode=resp.auth_mode,
        summary=str(data.get("summary") or "").strip(),
        root_cause=str(data.get("root_cause") or "").strip(),
        likely_causes=[str(x).strip() for x in (data.get("likely_causes") or []) if str(x).strip()],
        fix_steps=[str(x).strip() for x in (data.get("fix_steps") or []) if str(x).strip()],
        orbo_commands=[str(x).strip() for x in (data.get("orbo_commands") or []) if str(x).strip()],
        log_path=str(target_log) if target_log else None,
        warnings=[*warnings, *extra_warnings],
    )
