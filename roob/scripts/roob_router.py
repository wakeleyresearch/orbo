"""Standalone Ollama runtime for `roob` with conditional `gemini-flash-lite-latest` advisor calls.

Runs locally through Ollama (`http://127.0.0.1:11434`) by default for routine `orbo` tasks,
and automatically raises an advisor call to `gemini-flash-lite-latest` when:
  1) the task is `setup` (unless `offline=True` or `local_only=True`),
  2) `roob` emits `{"escalate_to_advisor": true, ...}`,
  3) `roob` output fails strict schema/safety validation after local repair retry, or
  4) task confidence / risk gates trigger (`low` confidence on `get_auto_select`, empty `ask`,
     or optional caution-level `warn_untrusted` escalation).

Usage:
  python3 roob/scripts/roob_router.py --task warn_untrusted --input-json '{"target":"https://github.com/sharkdp/bat","verified":true}'
  python3 roob/scripts/roob_router.py --task setup --input-json '{"requested_profile":"ai tools"}'
  python3 roob/scripts/roob_router.py --serve --port 11439
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from schemas import (
    ADVISOR_MODEL,
    SUPPORTED_TASKS,
    TASK_SCHEMA_INSTRUCTIONS,
    is_advisor_escalation,
    parse_json_object,
    validate_task_output,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_ROOB_MODEL = "roob"
GEMINI_ADVISOR_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{ADVISOR_MODEL}:generateContent"
)
_ADVISOR_ALLOWED_HOSTS: frozenset[str] = frozenset({"generativelanguage.googleapis.com"})
_SENSITIVE_AUTH_HEADERS: frozenset[str] = frozenset(
    {"authorization", "proxy-authorization", "x-goog-api-key", "cookie"}
)
MAX_REQUEST_BYTES = 1024 * 1024  # 1 MiB cap for local HTTP router requests

LocalChatFn = Callable[[str, list[dict[str, str]]], str]
AdvisorFn = Callable[[str, str, str], dict[str, Any]]


@dataclass(slots=True)
class RouterOutcome:
    """Result from `route_orbo_task` including backend provenance and validation state."""

    ok: bool
    task: str
    backend: str  # "roob" | "gemini-flash-lite-latest"
    data: dict[str, Any] | None = None
    escalated: bool = False
    escalation_reason: str = ""
    validation_errors: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "task": self.task,
            "backend": self.backend,
            "escalated": self.escalated,
            "escalation_reason": self.escalation_reason,
            "validation_errors": list(self.validation_errors),
            "error": self.error,
            "data": self.data,
        }


def _strip_sensitive_headers(req: urllib.request.Request) -> None:
    for hdr_map in (req.headers, req.unredirected_hdrs):
        for key in list(hdr_map.keys()):
            if key.lower() in _SENSITIVE_AUTH_HEADERS:
                hdr_map.pop(key, None)


def _reject_control_chars(url: str) -> str:
    cleaned = url.strip()
    if not cleaned or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ValueError("URL contains empty, whitespace, or control characters.")
    return cleaned


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP redirects (used for local loopback Ollama calls)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        fp.close()
        raise ValueError(f"Refusing HTTP redirect ({code}) from local endpoint.")


class _SafeAdvisorRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce HTTPS, reject control chars, and strip auth headers cross-host on redirects."""

    def __init__(self, allowed_auth_hosts: frozenset[str]) -> None:
        super().__init__()
        self._allowed_auth_hosts = allowed_auth_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        try:
            cleaned = _reject_control_chars(resolved)
            parsed = urllib.parse.urlsplit(cleaned)
            host = (parsed.hostname or "").lower()
            if parsed.scheme.lower() != "https" or not host:
                raise ValueError(f"Refusing non-HTTPS or empty-host redirect: {cleaned!r}")
        except ValueError:
            fp.close()
            raise
        new_req = super().redirect_request(req, fp, code, msg, headers, cleaned)
        if new_req is None:
            return None
        old_host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
        if host != old_host or host not in self._allowed_auth_hosts:
            _strip_sensitive_headers(new_req)
        return new_req


def _validate_loopback_ollama_url(url: str) -> str:
    cleaned = _reject_control_chars(url)
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(f"Unsupported Ollama URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(f"Refusing non-loopback Ollama host {host!r}; set a local loopback URL.")
    return cleaned.rstrip("/")


def _load_gemini_api_key() -> str | None:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(name, "").strip()
        if val:
            return val
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    creds = Path(os.environ.get("ORBO_CONFIG_DIR") or (xdg / "orbo")) / "credentials.json"
    if creds.is_file():
        try:
            data = json.loads(creds.read_text(encoding="utf-8"))
            raw = data.get("gemini_api_key")
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        except (OSError, json.JSONDecodeError):
            return None
    return None


def _default_ollama_chat(
    ollama_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    timeout: int = 30,
) -> str:
    base = _validate_loopback_ollama_url(ollama_url)
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_ctx": 4096},
    }
    req = urllib.request.Request(
        f"{base}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:
        final_url = resp.geturl()
        _validate_loopback_ollama_url(final_url)
        body = json.loads(resp.read().decode("utf-8"))
    msg = body.get("message") or {}
    return str(msg.get("content") or "").strip()


def _default_gemini_advisor(
    system_instruction: str,
    user_prompt: str,
    api_key: str,
    *,
    timeout: int = 45,
) -> dict[str, Any]:
    cleaned_ep = _reject_control_chars(GEMINI_ADVISOR_ENDPOINT)
    parsed_ep = urllib.parse.urlsplit(cleaned_ep)
    if parsed_ep.scheme.lower() != "https" or (parsed_ep.hostname or "").lower() not in _ADVISOR_ALLOWED_HOSTS:
        raise ValueError("Invalid Gemini advisor endpoint.")
    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
    }
    req = urllib.request.Request(
        cleaned_ep,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    opener = urllib.request.build_opener(_SafeAdvisorRedirectHandler(_ADVISOR_ALLOWED_HOSTS))
    with opener.open(req, timeout=timeout) as resp:
        final_parsed = urllib.parse.urlsplit(_reject_control_chars(resp.geturl()))
        if final_parsed.scheme.lower() != "https" or not final_parsed.hostname:
            raise ValueError(f"Unsafe Gemini advisor final URL scheme: {final_parsed.scheme!r}")
        raw = json.loads(resp.read().decode("utf-8"))
    cands = raw.get("candidates") or []
    parts = (cands[0].get("content") or {}).get("parts") or [] if cands else []
    text = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
    obj, errs = parse_json_object(text)
    if obj is None:
        raise ValueError("; ".join(errs))
    return obj


def task_system_prompt(
    task: str,
    *,
    offline_standalone: bool = False,
    include_schema: bool = False,
) -> str:
    """Return compact task instruction consistent with `roob` fine-tuning format."""
    esc_note = (
        "Running strictly offline: answer directly matching the exact task JSON schema without escalating."
        if offline_standalone
        else f"If uncertain or high-risk ambiguity exists, output `{{\"escalate_to_advisor\": true, \"advisor_model\": \"{ADVISOR_MODEL}\", \"task\": \"{task}\", \"reason\": \"...\"}}`."
    )
    base = (
        f"You are roob. Task={task}. Respond ONLY with a single valid JSON object matching the exact `orbo` schema. "
        "Never use `apt:`/`flatpak:` pseudo-URLs, placeholder URLs, `http://`, or `file://`. "
    )
    schema_hint = f"{TASK_SCHEMA_INSTRUCTIONS[task]} " if include_schema and task in TASK_SCHEMA_INSTRUCTIONS else ""
    return base + schema_hint + esc_note


def should_escalate_to_advisor(
    task: str,
    data: dict[str, Any] | None,
    validation_errors: list[str],
    *,
    raise_on_caution: bool = True,
) -> tuple[bool, str]:
    """Decide whether `roob` local output requires a `gemini-flash-lite-latest` advisor call."""
    if data is None or validation_errors:
        return True, f"Local validation failed: {'; '.join(validation_errors) or 'non-JSON response'}"
    if is_advisor_escalation(data):
        return True, str(data.get("reason") or "Model requested advisor escalation.")
    if task == "get_auto_select":
        if data.get("confidence") == "low" or data.get("selected_index") is None:
            return True, "Low confidence or no official candidate identified locally."
    elif task == "warn_untrusted":
        raw_score = data.get("score", 3)
        is_borderline = isinstance(raw_score, int) and not isinstance(raw_score, bool) and raw_score == 3
        if raise_on_caution and data.get("trust_level") == "caution" and is_borderline:
            return True, "Borderline trust score (3/5 caution); confirming with advisor."
    elif task == "ask":
        recs = data.get("recommendations") or []
        if not recs:
            return True, "Local model produced zero recommendations."
    elif task == "debug":
        if not (data.get("fix_steps") or []):
            return True, "Local diagnosis produced no actionable fix_steps."
    return False, ""


def route_orbo_task(
    task: str,
    user_payload: str | dict[str, Any],
    *,
    roob_model: str = DEFAULT_ROOB_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    offline: bool = False,
    local_only: bool = False,
    raise_on_caution: bool = True,
    offline_standalone_prompt: bool | None = None,
    local_chat_fn: LocalChatFn | None = None,
    advisor_fn: AdvisorFn | None = None,
) -> RouterOutcome:
    """Execute `task` using `roob` on Ollama and escalate to `gemini-flash-lite-latest` when needed."""
    if task not in SUPPORTED_TASKS:
        return RouterOutcome(ok=False, task=task, backend="roob", error=f"Unsupported task: {task!r}")

    user_text = (
        json.dumps(user_payload, indent=2)
        if isinstance(user_payload, dict)
        else str(user_payload)
    )
    can_advise = (not offline) and (not local_only)
    api_key = _load_gemini_api_key() if (can_advise and advisor_fn is None) else None
    has_advisor = can_advise and (advisor_fn is not None or api_key is not None)

    def _call_advisor(reason: str) -> RouterOutcome:
        sys_inst = task_system_prompt(task, offline_standalone=True, include_schema=True)
        try:
            if advisor_fn is not None:
                adv_obj = advisor_fn(sys_inst, user_text, ADVISOR_MODEL)
            else:
                assert api_key is not None
                adv_obj = _default_gemini_advisor(sys_inst, user_text, api_key)
        except Exception as exc:
            return RouterOutcome(
                ok=False,
                task=task,
                backend=ADVISOR_MODEL,
                escalated=True,
                escalation_reason=reason,
                error=f"Advisor call failed: {exc}",
            )
        adv_errs = validate_task_output(task, adv_obj)
        return RouterOutcome(
            ok=not adv_errs,
            task=task,
            backend=ADVISOR_MODEL,
            data=adv_obj,
            escalated=True,
            escalation_reason=reason,
            validation_errors=adv_errs,
            error=("; ".join(adv_errs) if adv_errs else None),
        )

    # Setup tasks route directly to advisor unless offline/local_only forces standalone local fallback.
    if task == "setup" and has_advisor:
        return _call_advisor("`setup` requires fresh ecosystem discovery and balanced multi-page planning.")

    # Call local `roob` via Ollama (1 retry on schema failure before considering advisor).
    prompt_offline = (not has_advisor) if offline_standalone_prompt is None else offline_standalone_prompt
    sys_prompt = task_system_prompt(task, offline_standalone=prompt_offline)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_text},
    ]

    local_obj: dict[str, Any] | None = None
    local_errs: list[str] = []
    for attempt in range(2):
        try:
            raw = (
                local_chat_fn(roob_model, messages)
                if local_chat_fn is not None
                else _default_ollama_chat(ollama_url, roob_model, messages)
            )
        except (OSError, urllib.error.URLError, ValueError, json.JSONDecodeError) as exc:
            if has_advisor:
                return _call_advisor(f"Local Ollama unavailable ({exc}); failing over to advisor.")
            return RouterOutcome(ok=False, task=task, backend=roob_model, error=f"Local Ollama error: {exc}")

        local_obj, parse_errs = parse_json_object(raw)
        local_errs = parse_errs if local_obj is None else validate_task_output(task, local_obj)
        if not local_errs:
            break
        if attempt == 0:
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"Fix these JSON/schema errors and output ONLY valid JSON: {'; '.join(local_errs)}",
            })

    need_esc, esc_reason = should_escalate_to_advisor(
        task,
        local_obj,
        local_errs,
        raise_on_caution=raise_on_caution,
    )
    if need_esc and has_advisor:
        return _call_advisor(esc_reason)

    # Standalone local result (even offline or when advisor is disabled).
    if local_obj is not None and is_advisor_escalation(local_obj) and not has_advisor:
        return RouterOutcome(
            ok=False,
            task=task,
            backend=roob_model,
            data=local_obj,
            escalated=False,
            escalation_reason=esc_reason,
            error="Model requested advisor escalation (`gemini-flash-lite-latest`), but offline/local-only or no Gemini credentials configured.",
        )

    return RouterOutcome(
        ok=not local_errs and local_obj is not None,
        task=task,
        backend=roob_model,
        data=local_obj,
        escalated=False,
        validation_errors=local_errs,
        error=("; ".join(local_errs) if local_errs else None),
    )


def _serve_http(
    host: str,
    port: int,
    *,
    roob_model: str,
    ollama_url: str,
    offline: bool = False,
    local_only: bool = False,
) -> None:
    """Optional loopback JSON microservice exposing `POST /v1/orbo-route`."""

    class _Handler(http.server.BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/orbo-route":
                self.send_error(404, "Use POST /v1/orbo-route")
                return
            try:
                raw_len = self.headers.get("Content-Length")
                try:
                    length = int(raw_len) if raw_len is not None else 0
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "Invalid Content-Length header."})
                    return
                if length < 0:
                    self._send_json(400, {"ok": False, "error": "Negative Content-Length header."})
                    return
                if length > MAX_REQUEST_BYTES:
                    self._send_json(413, {"ok": False, "error": f"Request body exceeds {MAX_REQUEST_BYTES} bytes."})
                    return
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    self._send_json(400, {"ok": False, "error": "Request body must be a JSON object."})
                    return
                task = str(body.get("task") or "")
                payload = body.get("payload", "")
                res = route_orbo_task(
                    task,
                    payload,
                    roob_model=roob_model,
                    ollama_url=ollama_url,
                    offline=offline,
                    local_only=local_only,
                )
                self._send_json(200 if res.ok else 422, res.to_dict())
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.HTTPServer((host, port), _Handler)
    print(
        f"roob advisor router listening on http://{host}:{port}/v1/orbo-route "
        f"(ollama={ollama_url}, model={roob_model}, offline={offline}, local_only={local_only})",
        flush=True,
    )
    server.serve_forever()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run `roob` via local Ollama with conditional `gemini-flash-lite-latest` advisor routing.")
    parser.add_argument("--task", choices=sorted(SUPPORTED_TASKS), help="orbo task name")
    parser.add_argument("--input-json", help="User payload as JSON string or plain text")
    parser.add_argument("--roob-model", default=DEFAULT_ROOB_MODEL, help="Local Ollama model name (default: roob)")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Local Ollama loopback URL (default: http://127.0.0.1:11434)")
    parser.add_argument("--offline", action="store_true", help="Disable Gemini advisor escalation")
    parser.add_argument("--local-only", action="store_true", help="Force local Ollama even for `setup`")
    parser.add_argument("--serve", action="store_true", help="Run loopback HTTP routing server")
    parser.add_argument("--port", type=int, default=11439, help="Loopback server port (default: 11439)")
    args = parser.parse_args(argv)

    if args.serve:
        _serve_http(
            "127.0.0.1",
            args.port,
            roob_model=args.roob_model,
            ollama_url=args.ollama_url,
            offline=args.offline,
            local_only=args.local_only,
        )
        return 0
    if not args.task or args.input_json is None:
        parser.error("--task and --input-json are required unless --serve is set.")

    out = route_orbo_task(
        args.task,
        args.input_json,
        roob_model=args.roob_model,
        ollama_url=args.ollama_url,
        offline=args.offline,
        local_only=args.local_only,
    )
    print(json.dumps(out.to_dict(), indent=2))
    return 0 if out.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
