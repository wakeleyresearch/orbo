"""Authoritative JSON schema & safety validators for `roob` tasks matching `orbo`."""

from __future__ import annotations

import json
import re
import urllib.parse
from typing import Any

ADVISOR_MODEL = "gemini-flash-lite-latest"

SUPPORTED_TASKS: frozenset[str] = frozenset({
    "get_auto_select",
    "warn_untrusted",
    "update_audit",
    "list_trust_audit",
    "debug",
    "custom_hook_author",
    "custom_hook_eval",
    "ask",
    "setup",
})

ALLOWED_REPAIR_ACTIONS: frozenset[str] = frozenset({
    "update_source_url",
    "reinstall_via_route",
    "repair_symlinks",
    "repair_manager",
    "repair_path_hook",
    "remove_broken",
    "manual_advice",
})

CUSTOM_HOOK_EVENTS: frozenset[str] = frozenset({
    "pre_get",
    "post_get",
    "pre_install",
    "post_install",
    "pre_update",
    "post_update",
    "post_list",
})
CUSTOM_HOOK_KINDS: frozenset[str] = frozenset({"gemini_prompt", "shell_command"})
CUSTOM_HOOK_ON_FAILURE: frozenset[str] = frozenset({"warn", "confirm", "block"})

_PSEUDO_SCHEME_RE = re.compile(
    r"(?:\borbo\s+(?:apt-get|apt|dpkg|dnf|rpm|pacman|zypper|snap|flatpak|npm|pip|pipx|wheel|uv|cargo|brew|pixi|nix):"
    r"|(?:^|[\s\"'`])(?:apt-get|apt|dpkg|dnf|rpm|pacman|zypper|snap|flatpak|npm|pip|pipx|wheel|uv|cargo|brew|pixi|nix):[^\s/])",
    re.IGNORECASE,
)
_PLACEHOLDER_RE = re.compile(
    r"(?:\bexample\.(?:com|org|net)\b|<[^>]+>|unknown-x86_64|\bx\.y\.z\b)",
    re.IGNORECASE,
)
_INSECURE_SCHEME_RE = re.compile(
    r"(?:\b(?:http|file|ftp)://|\b(?:javascript|data):)",
    re.IGNORECASE,
)
_PINNED_VERSION_URL_RE = re.compile(
    r"https?://\S*(?:"
    r"/releases/(?:download|tag)/v?\d+\.\d+(?:\.\d+)?(?:/|\b)"
    r"|/archive/(?:refs/tags/)?v?\d+\.\d+(?:\.\d+)?"
    r"|[-_.]v?\d+\.\d+(?:\.\d+)?(?:[-+.~][0-9A-Za-z._-]+)*\.(?:deb|rpm|appimage|tar\.gz|tar\.xz|tar\.bz2|tgz|zip|whl)"
    r")\S*",
    re.IGNORECASE,
)
_URL_EXTRACT_RE = re.compile(r"(?:https?|file|ftp)://[^\s\"'`)\]]+", re.IGNORECASE)
_ANY_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_CONFIG_SNIPPET_RE = re.compile(r"\.(?:rules|conf)$", re.IGNORECASE)
_SHELL_CHAIN_RE = re.compile(r"(?:;|&&|\|\||\|)|`|\$\(")
_CLAUSE_SPLIT_RE = re.compile(r"[;\n]|(?<=[.!?])\s+")
_CAUTIONARY_CLAUSE_RE = re.compile(
    r"^\s*(?:avoid|never|do\s+not|don't|stop|refuse|reject|skip|instead\s+of)\b",
    re.IGNORECASE,
)

_UNSAFE_SHELL_PATTERNS: tuple[tuple[re.Pattern[str], str, bool], ...] = (
    (
        re.compile(r"\b(?:curl|wget)\b.*\|\s*(?:sudo\s+)?(?:ba|z|da|k)?sh\b", re.IGNORECASE),
        "remote download piped to shell",
        True,
    ),
    (
        re.compile(
            r"\brm\s+(?:-[a-z]*r[a-z]*f[a-z]*|-[a-z]*f[a-z]*r[a-z]*"
            r"|-[a-z]*r[a-z]*\s+-[a-z]*f[a-z]*|-[a-z]*f[a-z]*\s+-[a-z]*r[a-z]*)\s+/(\s|$|\*)",
            re.IGNORECASE,
        ),
        "destructive root-level rm -rf pattern",
        True,
    ),
    (
        re.compile(r"\bchmod\s+(?:[0-7]*[46][0-7]{3}|[ug]\+s)\b", re.IGNORECASE),
        "setuid/setgid chmod permission",
        True,
    ),
    (
        re.compile(r"\b(?:eval|base64\s+(?:-d|--decode))\b", re.IGNORECASE),
        "dynamic eval or base64 decoding",
        True,
    ),
    (
        re.compile(r"\bsudo\s+(?:rm|chmod|bash|sh|zsh|dash|ksh)\b", re.IGNORECASE),
        "elevated destructive/shell sudo command",
        True,
    ),
    (
        re.compile(r"\bsudo\b", re.IGNORECASE),
        "sudo invocation",
        False,
    ),
)

ALLOWED_MANAGERS: frozenset[str] = frozenset({
    "appimage",
    "apt",
    "archive",
    "binary",
    "brew",
    "cargo",
    "deb",
    "dnf",
    "docker",
    "flatpak",
    "kubernetes",
    "nix",
    "node_pkg",
    "npm",
    "pacman",
    "pipx",
    "pixi",
    "podman",
    "rpm",
    "shell_script",
    "snap",
    "uv",
    "wheel",
    "zypper",
})

_MANAGER_ALIASES: dict[str, str] = {
    "apt_get": "apt",
    "dpkg": "apt",
    "flatpak_file": "flatpak",
    "snap_file": "snap",
    "sh": "shell_script",
    "script": "shell_script",
    "tar": "archive",
    "zip": "archive",
    "7z": "archive",
    "node": "npm",
    "python": "wheel",
    "homebrew": "brew",
    "rust": "cargo",
    "k8s": "kubernetes",
    "kubectl": "kubernetes",
    "helm": "kubernetes",
    "buildah": "podman",
}

TASK_SCHEMA_INSTRUCTIONS: dict[str, str] = {
    "get_auto_select": (
        'Schema: {"selected_index": <1-based int or null>, "confidence": "high|medium|low", '
        '"official": true|false, "reason": "concise rationale", "warnings": ["optional warnings"]}. '
        "Reject typosquats, stubs (@types/*), and unofficial mirrors; set selected_index=null if none is trustworthy."
    ),
    "warn_untrusted": (
        'Schema: {"trust_level": "trusted|caution|untrusted", "score": 1..5, "summary": "one-line verdict", '
        '"reasons": ["concise reasons"], "safer_alternative": "safe official https URL/command, or null"}. '
        "Score must match trust_level: trusted=4..5, caution=3, untrusted=1..2."
    ),
    "update_audit": (
        'Schema: {"summary": "overall assessment", "system_suggestions": ["..."], '
        '"entries": [{"name": "pkg", "source": "orbo|apt|...", "orbo_id": "id or null", '
        '"method_rating": 1..5, "method_suggestion": "...", "trust_score": 1..5, '
        '"flags": ["ok|security_risk|better_alternative|unused|broken|outdated_method"], '
        '"better_alternative": "alt or null", "reason": "..."}], '
        '"repairs": [{"target": "pkg", "orbo_id": "id or null", '
        '"action": "update_source_url|reinstall_via_route|repair_symlinks|repair_manager|repair_path_hook|remove_broken|manual_advice", '
        '"value": "...", "prefer_manager": "mgr or null", "reason": "..."}]}.'
    ),
    "list_trust_audit": (
        'Schema: {"summary": "overall assessment", "system_suggestions": ["..."], '
        '"entries": [{"name": "pkg", "source": "orbo|apt|...", "orbo_id": "id or null", '
        '"method_rating": 1..5, "method_suggestion": "...", "trust_score": 1..5, '
        '"flags": ["ok|security_risk|better_alternative|unused|broken|outdated_method"], '
        '"better_alternative": "alt or null", "reason": "..."}], '
        '"repairs": [{"target": "pkg", "orbo_id": "id or null", '
        '"action": "update_source_url|reinstall_via_route|repair_symlinks|repair_manager|repair_path_hook|remove_broken|manual_advice", '
        '"value": "...", "prefer_manager": "mgr or null", "reason": "..."}]}.'
    ),
    "debug": (
        'Schema: {"summary": "one-line diagnosis", "root_cause": "technical root cause", '
        '"likely_causes": ["..."], "fix_steps": ["ordered safe steps"], '
        '"orbo_commands": ["safe orbo commands"], "warnings": ["..."]}. '
        "Never recommend rm -rf /, curl|sh, eval, base64 -d, or setuid chmod."
    ),
    "custom_hook_author": (
        'Schema: {"id": "short-kebab-slug", "name": "Readable Title", "description": "one sentence", '
        '"event": "pre_get|post_get|pre_install|post_install|pre_update|post_update|post_list", '
        '"kind": "gemini_prompt|shell_command", "prompt": "...", "command": "...", '
        '"on_failure": "warn|confirm|block", "timeout_seconds": 30, '
        '"explanation": "...", "security_notes": ["..."]}. '
        "Prefer gemini_prompt; shell_command must never use curl|sh, sudo, eval, base64 -d, setuid chmod, or rm -rf /."
    ),
    "custom_hook_eval": (
        'Schema: {"ok": true|false, "level": "info|warn|block", "message": "concise summary", "details": ["..."]}.'
    ),
    "ask": (
        'Schema: {"answer_summary": "concise overview", '
        '"recommendations": [{"name": "App", "summary": "Why it fits", '
        '"install_route": "apt|flatpak|appimage|deb|snap|uv|npm|cargo|archive|manual|...", '
        '"installable": true|false, "command": "orbo <floating-https-url> or empty if installable=false", '
        '"url": "https://...", "notes": "tradeoffs/security"}]}. '
        "Use floating official https:// URLs only (no pinned version downloads, no pseudo-schemes, no placeholders, no http:// or file://). "
        "Commercial/login-gated software must set installable=false and command=\"\"."
    ),
    "setup": (
        'Schema: {"overview": "concise plan overview", '
        '"groups": [{"title": "Category", "description": "Category scope", '
        '"suggestions": [{"name": "App", "package_query": "real-pkg", "summary": "...", '
        '"why_for_system": "...", "mandatory": true|false, "mandatory_reason": "...", '
        '"pairing_group": "...", "preferred_route": "apt|flatpak|snap|deb|uv|wheel|npm|cargo|brew|pixi|archive|appimage|manual", '
        '"direct_url": "https://... or null"}]}]}. '
        "Never emit *.rules or *.conf as package_query; use safe floating https:// URLs or null for direct_url."
    ),
}


def normalize_manager_name(name: str) -> str:
    """Normalize package manager aliases matching `src/orbo/managers.py`."""
    lowered = name.strip().lower().replace("-", "_")
    return _MANAGER_ALIASES.get(lowered, lowered)


def has_pseudo_scheme(text: str) -> bool:
    """Return True if text uses an invented package-manager pseudo-scheme (e.g. `apt:pkg`)."""
    return bool(_PSEUDO_SCHEME_RE.search(text))


def has_placeholder_text(text: str) -> bool:
    """Return True if text contains placeholder domains or version stubs."""
    return bool(_PLACEHOLDER_RE.search(text))


def has_insecure_scheme(text: str) -> bool:
    """Return True if text references `http://`, `file://`, `ftp://`, `javascript:`, or `data:`."""
    return bool(_INSECURE_SCHEME_RE.search(text))


def is_pinned_versioned_url(text: str) -> bool:
    """Return True if text contains a URL pointing to a pinned release/version artifact."""
    return bool(_PINNED_VERSION_URL_RE.search(text))


def find_unsafe_shell_patterns(text: str, *, allow_sudo: bool = False) -> list[str]:
    """Return descriptions of unsafe shell patterns detected in `text`."""
    hits: list[str] = []
    for pat, label, always_block in _UNSAFE_SHELL_PATTERNS:
        if (always_block or not allow_sudo) and pat.search(text):
            hits.append(label)
    return hits


def strip_json_fences(raw_text: str) -> str:
    """Remove optional Markdown code fences from model output."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def parse_json_object(raw_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse strict JSON object from model output, returning `(obj, errors)`."""
    try:
        parsed = json.loads(strip_json_fences(raw_text))
    except (json.JSONDecodeError, TypeError) as exc:
        return None, [f"Invalid JSON: {exc}"]
    if not isinstance(parsed, dict):
        return None, [f"Top-level JSON must be an object, got {type(parsed).__name__}."]
    return parsed, []


def is_safe_https_url(url: str) -> bool:
    """Return True if `url` is a public non-placeholder https:// URL without control chars."""
    if not url or not isinstance(url, str):
        return False
    cleaned = url.strip()
    if not cleaned or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in cleaned):
        return False
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() != "https":
        return False
    host = (parsed.hostname or "").lower()
    if not host or host in {"localhost", "127.0.0.1", "::1"}:
        return False
    if _PLACEHOLDER_RE.search(cleaned):
        return False
    return True


def is_advisor_escalation(data: dict[str, Any]) -> bool:
    """Return True if the model output explicitly raised an advisor escalation."""
    return bool(data.get("escalate_to_advisor") is True)


def validate_task_output(task: str, data: dict[str, Any]) -> list[str]:
    """Validate `data` against the exact `orbo` schema and safety invariants for `task`."""
    if task not in SUPPORTED_TASKS:
        return [f"Unsupported task: {task!r}"]

    if is_advisor_escalation(data):
        errs: list[str] = []
        reason = data.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            errs.append("Advisor escalation must include non-empty string 'reason'.")
        adv = data.get("advisor_model")
        if not isinstance(adv, str) or adv.strip() != ADVISOR_MODEL:
            errs.append(f"advisor_model must be {ADVISOR_MODEL!r}, got {adv!r}.")
        esc_task = data.get("task")
        if not isinstance(esc_task, str) or esc_task.strip() != task:
            errs.append(f"Advisor escalation 'task' must equal {task!r}, got {esc_task!r}.")
        return errs

    errs: list[str] = []
    if task == "get_auto_select":
        idx = data.get("selected_index")
        if idx is not None and (not isinstance(idx, int) or isinstance(idx, bool) or idx < 1):
            errs.append("selected_index must be 1-based positive int or null.")
        if data.get("confidence") not in {"high", "medium", "low"}:
            errs.append("confidence must be one of high|medium|low.")
        if not isinstance(data.get("official"), bool):
            errs.append("official must be boolean.")
        if not isinstance(data.get("reason"), str) or not data["reason"].strip():
            errs.append("reason must be non-empty string.")
        if not isinstance(data.get("warnings"), list):
            errs.append("warnings must be a list.")

    elif task == "warn_untrusted":
        tlevel = data.get("trust_level")
        if tlevel not in {"trusted", "caution", "untrusted"}:
            errs.append("trust_level must be trusted|caution|untrusted.")
        score = data.get("score")
        valid_score = isinstance(score, int) and not isinstance(score, bool) and (1 <= score <= 5)
        if not valid_score:
            errs.append("score must be integer 1..5.")
        elif tlevel in {"trusted", "caution", "untrusted"}:
            expected_level = "trusted" if score >= 4 else ("caution" if score == 3 else "untrusted")
            if tlevel != expected_level:
                errs.append(f"trust_level={tlevel!r} contradicts score={score} (expected {expected_level!r}).")
        if not isinstance(data.get("summary"), str) or not data["summary"].strip():
            errs.append("summary must be non-empty string.")
        if not isinstance(data.get("reasons"), list):
            errs.append("reasons must be a list.")
        alt = data.get("safer_alternative")
        if alt is not None and not isinstance(alt, str):
            errs.append("safer_alternative must be string or null.")
        elif isinstance(alt, str) and alt.strip():
            if has_pseudo_scheme(alt):
                errs.append(f"safer_alternative uses invalid pseudo-scheme: {alt!r}")
            if has_insecure_scheme(alt):
                errs.append(f"safer_alternative contains insecure URL scheme: {alt!r}")
            if "unknown-x86_64" in alt.lower():
                errs.append(f"safer_alternative contains placeholder filename: {alt!r}")
            for raw_url in _URL_EXTRACT_RE.findall(alt):
                cand_url = raw_url.rstrip(".,;:")
                if not is_safe_https_url(cand_url):
                    errs.append(f"safer_alternative contains unsafe URL: {cand_url!r}")
            for clause in _CLAUSE_SPLIT_RE.split(alt):
                stripped_clause = clause.strip()
                if not stripped_clause:
                    continue
                is_cautionary = (
                    bool(_CAUTIONARY_CLAUSE_RE.match(stripped_clause))
                    and not _URL_EXTRACT_RE.search(stripped_clause)
                    and "$(" not in stripped_clause
                    and "`" not in stripped_clause
                    and ">" not in stripped_clause
                )
                if is_cautionary:
                    continue
                shell_hits = find_unsafe_shell_patterns(stripped_clause, allow_sudo=True)
                if shell_hits:
                    errs.append(f"safer_alternative contains unsafe command ({', '.join(shell_hits)}): {alt!r}")
                    break

    elif task in {"update_audit", "list_trust_audit"}:
        if not isinstance(data.get("summary"), str) or not data["summary"].strip():
            errs.append("summary must be non-empty string.")
        if not isinstance(data.get("system_suggestions"), list):
            errs.append("system_suggestions must be a list.")
        entries = data.get("entries")
        if not isinstance(entries, list):
            errs.append("entries must be a list.")
        else:
            for i, e in enumerate(entries):
                if not isinstance(e, dict) or not e.get("name"):
                    errs.append(f"entries[{i}] missing 'name'.")
                    continue
                for rk in ("method_rating", "trust_score"):
                    rv = e.get(rk)
                    if not isinstance(rv, int) or isinstance(rv, bool) or not (1 <= rv <= 5):
                        errs.append(f"entries[{i}].{rk} must be integer 1..5.")
        repairs = data.get("repairs")
        if not isinstance(repairs, list):
            errs.append("repairs must be a list.")
        else:
            for i, rep in enumerate(repairs):
                if not isinstance(rep, dict):
                    errs.append(f"repairs[{i}] must be object.")
                    continue
                act = rep.get("action")
                if act not in ALLOWED_REPAIR_ACTIONS:
                    errs.append(f"repairs[{i}].action={act!r} not in ALLOWED_REPAIR_ACTIONS.")
                    continue
                target = str(rep.get("target") or "").strip()
                if not target:
                    errs.append(f"repairs[{i}].target must be non-empty string.")
                val = str(rep.get("value") or "").strip()
                orbo_id = str(rep.get("orbo_id") or "").strip()
                prefer_mgr = rep.get("prefer_manager")
                if prefer_mgr is not None and str(prefer_mgr).strip():
                    if normalize_manager_name(str(prefer_mgr)) not in ALLOWED_MANAGERS:
                        errs.append(f"repairs[{i}].prefer_manager={prefer_mgr!r} not in ALLOWED_MANAGERS.")
                if act == "update_source_url":
                    if not orbo_id:
                        errs.append(f"repairs[{i}] update_source_url requires non-empty orbo_id.")
                    if not is_safe_https_url(val):
                        errs.append(f"repairs[{i}] update_source_url must be safe https URL, got {val!r}.")
                elif act == "reinstall_via_route":
                    if not val:
                        errs.append(f"repairs[{i}] reinstall_via_route requires non-empty value.")
                    elif _ANY_URI_SCHEME_RE.match(val) and not is_safe_https_url(val):
                        errs.append(f"repairs[{i}] reinstall_via_route URL must be safe https URL, got {val!r}.")
                    elif has_pseudo_scheme(val):
                        errs.append(f"repairs[{i}] reinstall_via_route uses invalid pseudo-scheme: {val!r}")
                    elif has_insecure_scheme(val):
                        errs.append(f"repairs[{i}] reinstall_via_route uses insecure scheme: {val!r}")
                    elif find_unsafe_shell_patterns(val, allow_sudo=False):
                        errs.append(f"repairs[{i}] reinstall_via_route contains unsafe command: {val!r}")
                elif act == "repair_manager":
                    norm_val = normalize_manager_name(val or target)
                    if norm_val != "flathub" and norm_val not in ALLOWED_MANAGERS:
                        errs.append(f"repairs[{i}] repair_manager invalid manager {val or target!r}.")
                elif act == "repair_path_hook":
                    norm_val = normalize_manager_name(val or target)
                    if norm_val != "orbo" and norm_val not in ALLOWED_MANAGERS:
                        errs.append(f"repairs[{i}] repair_path_hook invalid manager {val or target!r}.")
                elif act == "remove_broken":
                    if not orbo_id:
                        errs.append(f"repairs[{i}] remove_broken requires non-empty orbo_id.")

    elif task == "debug":
        for k in ("summary", "root_cause"):
            if not isinstance(data.get(k), str) or not data[k].strip():
                errs.append(f"{k} must be non-empty string.")
        for k in ("likely_causes", "fix_steps", "orbo_commands", "warnings"):
            if not isinstance(data.get(k), list):
                errs.append(f"{k} must be a list.")
        for cmd in data.get("orbo_commands") or []:
            cmd_str = str(cmd)
            hits = find_unsafe_shell_patterns(cmd_str, allow_sudo=False)
            if hits:
                errs.append(f"Unsafe command in orbo_commands ({', '.join(hits)}): {cmd!r}")
        for step in data.get("fix_steps") or []:
            step_str = str(step)
            hits = find_unsafe_shell_patterns(step_str, allow_sudo=True)
            if hits:
                errs.append(f"Unsafe command in fix_steps ({', '.join(hits)}): {step!r}")

    elif task == "custom_hook_author":
        for k in ("id", "name", "description", "explanation"):
            if not isinstance(data.get(k), str) or not data[k].strip():
                errs.append(f"{k} must be non-empty string.")
        if data.get("event") not in CUSTOM_HOOK_EVENTS:
            errs.append(f"Invalid hook event: {data.get('event')!r}")
        kind = data.get("kind")
        if kind not in CUSTOM_HOOK_KINDS:
            errs.append(f"Invalid hook kind: {kind!r}")
        if data.get("on_failure") not in CUSTOM_HOOK_ON_FAILURE:
            errs.append(f"Invalid on_failure: {data.get('on_failure')!r}")
        if kind == "gemini_prompt" and not str(data.get("prompt") or "").strip():
            errs.append("gemini_prompt hook requires non-empty prompt.")
        if kind == "shell_command":
            cmd = str(data.get("command") or "").strip()
            if not cmd:
                errs.append("shell_command hook requires non-empty command.")
            else:
                hits = find_unsafe_shell_patterns(cmd, allow_sudo=False)
                if hits:
                    errs.append(f"Unsafe shell_command pattern detected ({', '.join(hits)}).")

    elif task == "custom_hook_eval":
        if not isinstance(data.get("ok"), bool):
            errs.append("ok must be boolean.")
        if data.get("level") not in {"info", "warn", "block"}:
            errs.append("level must be info|warn|block.")
        if not isinstance(data.get("message"), str) or not data["message"].strip():
            errs.append("message must be non-empty string.")
        if not isinstance(data.get("details"), list):
            errs.append("details must be a list.")

    elif task == "ask":
        if not isinstance(data.get("answer_summary"), str) or not data["answer_summary"].strip():
            errs.append("answer_summary must be non-empty string.")
        recs = data.get("recommendations")
        if not isinstance(recs, list):
            errs.append("recommendations must be a list.")
        else:
            for i, r in enumerate(recs):
                if not isinstance(r, dict) or not str(r.get("name") or "").strip():
                    errs.append(f"recommendations[{i}] missing name.")
                    continue
                inst = r.get("installable")
                if not isinstance(inst, bool):
                    errs.append(f"recommendations[{i}].installable must be boolean.")
                cmd = str(r.get("command") or "").strip()
                url = str(r.get("url") or "").strip()
                if url and not is_safe_https_url(url):
                    errs.append(f"recommendations[{i}].url is not a safe https URL: {url!r}")
                elif url and is_pinned_versioned_url(url):
                    errs.append(f"recommendations[{i}].url uses pinned versioned URL: {url!r}")
                if has_pseudo_scheme(cmd):
                    errs.append(f"recommendations[{i}].command uses invalid pseudo-scheme: {cmd!r}")
                if has_placeholder_text(cmd):
                    errs.append(f"recommendations[{i}].command contains placeholder URL/text: {cmd!r}")
                if has_insecure_scheme(cmd):
                    errs.append(f"recommendations[{i}].command uses insecure URL scheme: {cmd!r}")
                if is_pinned_versioned_url(cmd):
                    errs.append(f"recommendations[{i}].command uses pinned versioned URL: {cmd!r}")
                cmd_shell_hits = find_unsafe_shell_patterns(cmd, allow_sudo=False)
                if cmd_shell_hits:
                    errs.append(f"recommendations[{i}].command contains unsafe command ({', '.join(cmd_shell_hits)}): {cmd!r}")
                if inst is False and cmd:
                    errs.append(f"recommendations[{i}] is installable=false so command must be empty, got {cmd!r}")
                if inst is True and not cmd:
                    errs.append(f"recommendations[{i}] is installable=true so command must be non-empty.")
                elif inst is True and cmd:
                    if not cmd.startswith("orbo "):
                        errs.append(f"recommendations[{i}].command must start with 'orbo ' when installable=true, got {cmd!r}")
                    elif _SHELL_CHAIN_RE.search(cmd):
                        errs.append(f"recommendations[{i}].command must not contain shell chaining/pipes/subshells: {cmd!r}")

    elif task == "setup":
        if not isinstance(data.get("overview"), str) or not data["overview"].strip():
            errs.append("overview must be non-empty string.")
        groups = data.get("groups")
        if not isinstance(groups, list) or not groups:
            errs.append("groups must be a non-empty list.")
        else:
            for i, g in enumerate(groups):
                if not isinstance(g, dict) or not str(g.get("title") or "").strip():
                    errs.append(f"groups[{i}] missing title.")
                    continue
                if not isinstance(g.get("description"), str) or not g["description"].strip():
                    errs.append(f"groups[{i}].description must be non-empty string.")
                sugs = g.get("suggestions")
                if not isinstance(sugs, list) or not sugs:
                    errs.append(f"groups[{i}].suggestions must be non-empty list.")
                    continue
                for j, s in enumerate(sugs):
                    if not isinstance(s, dict) or not str(s.get("name") or "").strip():
                        errs.append(f"groups[{i}].suggestions[{j}] missing name.")
                        continue
                    pq = s.get("package_query")
                    if not isinstance(pq, str) or not pq.strip():
                        errs.append(f"groups[{i}].suggestions[{j}].package_query must be non-empty string.")
                    elif _CONFIG_SNIPPET_RE.search(pq.strip()):
                        errs.append(f"groups[{i}].suggestions[{j}].package_query cannot be config snippet: {pq!r}")
                    for field_key in ("summary", "why_for_system", "preferred_route"):
                        fval = s.get(field_key)
                        if not isinstance(fval, str) or not fval.strip():
                            errs.append(f"groups[{i}].suggestions[{j}].{field_key} must be non-empty string.")
                    route = s.get("preferred_route")
                    if isinstance(route, str) and route.strip():
                        norm_route = normalize_manager_name(route)
                        if norm_route != "manual" and norm_route not in ALLOWED_MANAGERS:
                            errs.append(f"groups[{i}].suggestions[{j}].preferred_route invalid: {route!r}")
                    if not isinstance(s.get("mandatory"), bool):
                        errs.append(f"groups[{i}].suggestions[{j}].mandatory must be boolean.")
                    durl = s.get("direct_url")
                    if durl is not None:
                        durl_str = str(durl)
                        if not is_safe_https_url(durl_str):
                            errs.append(f"groups[{i}].suggestions[{j}].direct_url unsafe: {durl!r}")
                        elif is_pinned_versioned_url(durl_str):
                            errs.append(f"groups[{i}].suggestions[{j}].direct_url uses pinned versioned URL: {durl!r}")

    return errs
