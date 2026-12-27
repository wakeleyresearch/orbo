# Harness & Agent Surface Compatibility

Per [`README.md`](../README.md), **Gemini is the single built-in default AI provider** for the official `wakeleyresearch/orbo` repository (`orbo ask`, `orbo hooks`, `orbo debug`). `orbo` does **not** bundle native adapters for third-party coding agents or harnesses.

However, because every core `orbo` command supports deterministic `--json` output and non-interactive flags (`--yes`, `--no-prompt`, `--dry-run`, `--no-hooks`), external agent harnesses can invoke `orbo` safely as a standard CLI subprocess without custom adapters.

Machine-readable matrix: [`tests/fixtures/harness_compatibility.json`](../tests/fixtures/harness_compatibility.json).

| Surface | Built-in Adapter | CLI `--json` Compatible | Status & Notes |
| --- | --- | --- | --- |
| **Gemini** (`gemini-3.5-flash-lite` default) | Yes | Yes | Single default AI provider for `orbo ask`, `orbo hooks`, custom Gemini-authored hooks, and `orbo debug` (API key, OAuth2 PKCE, or `gcloud` ADC). |
| **Generic Shell / CI / Subprocess** | N/A | Yes | All install/search/update/verify/debug/hooks commands emit machine-readable JSON with `--json` and keep live progress on `stderr` (silenced in `--json` mode). |
| **Claude** (Claude Code / Desktop) | No | Yes | Not bundled. Can run `orbo <cmd> --json` via shell/tool calls. Fork to add native provider support. |
| **Codex** | No | Yes | Not bundled. Can run `orbo <cmd> --json` via shell/tool calls. Fork to add native provider support. |
| **OpenCode** | No | Yes | Not bundled. Can run `orbo <cmd> --json` via shell/tool calls. Fork to add native provider support. |
| **Zed** | No | Yes | Not bundled. Can run `orbo <cmd> --json` from terminal tasks/agents. Fork to add native provider support. |
| **dmux** | No | Yes | Not bundled. Can run `orbo <cmd> --json` inside terminal panes/sessions. Fork to add native provider support. |

## Subprocess Contract for External Harnesses

- Pass `--json` to suppress ANSI color/progress bars on `stderr` and receive valid JSON on `stdout`.
- Pass `--dry-run` first when previewing filesystem/manager mutations.
- Expect non-zero exit codes whenever confirmation is required in non-interactive mode (e.g., `orbo get <pkg>` without `--yes` exits `1` with `"needs_confirmation": true`).
- `orbo list --json` stays a plain JSON array when no system/audit/repair flags or list hooks are active.
- `orbo` never stores API keys or tokens in the repository and scrubs known secret formats before logging.

## Adding Your Own Agent Support

`orbo` is MIT-licensed open-source software. Forks are encouraged to replace or extend [`src/orbo/ai.py`](../src/orbo/ai.py) with custom local/remote LLM providers or harness adapters while keeping upstream `wakeleyresearch/orbo` focused on Gemini as its single lean default.
