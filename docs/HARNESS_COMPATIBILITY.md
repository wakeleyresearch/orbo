# Harness & Agent Surface Compatibility

Per [`README.md`](../README.md), **Gemini is the single built-in default AI provider** for the official `wakeleyresearch/orbo` repository (`orbo ask`, `orbo hooks`, `orbo debug`). `orbo` does **not** bundle native adapters for third-party coding agents or harnesses.

External agent harnesses can invoke supported `orbo` subcommands as standard CLI subprocesses without custom adapters. JSON output and non-interactive flags are available on a per-subcommand basis; check each command's help before relying on an option.

Machine-readable matrix: [`tests/fixtures/harness_compatibility.json`](../tests/fixtures/harness_compatibility.json).

| Surface | Built-in Adapter | Can Call JSON-Capable Commands | Status & Notes |
| --- | --- | --- | --- |
| **Gemini** (`gemini-3.5-flash-lite` default) | Yes | Yes | Single default AI provider for `orbo ask`, `orbo hooks`, custom Gemini-authored hooks, and `orbo debug` (API key, OAuth2 PKCE, or `gcloud` ADC). |
| **Generic Shell / CI / Subprocess** | N/A | Yes | JSON support is subcommand-specific. For hooks, only `hooks status` and `hooks create` accept `--json`; `create` has `add`/`new` aliases, and `hook` is an alias for `hooks`. Check each command's help for supported flags. |
| **Claude** (Claude Code / Desktop) | No | Yes | Not bundled. Can invoke subcommands that document `--json` via shell/tool calls. Fork to add native provider support. |
| **Codex** | No | Yes | Not bundled. Can invoke subcommands that document `--json` via shell/tool calls. Fork to add native provider support. |
| **OpenCode** | No | Yes | Not bundled. Can invoke subcommands that document `--json` via shell/tool calls. Fork to add native provider support. |
| **Zed** | No | Yes | Not bundled. Can invoke subcommands that document `--json` from terminal tasks/agents. Fork to add native provider support. |
| **dmux** | No | Yes | Not bundled. Can invoke subcommands that document `--json` inside terminal panes/sessions. Fork to add native provider support. |

## Subprocess Contract for External Harnesses

- Pass `--json` only to subcommands that list it in their help. Supported commands generally emit JSON on `stdout` and suppress ANSI color/progress bars on `stderr`, but failures can produce plain text instead. Check the exit status and handle non-JSON output rather than assuming it can always be decoded; for example, `orbo info missing-package --json` can print a plain-text error and exit `1`.
- Hooks JSON output is supported only by `hooks status` and `hooks create`; `create` also has `add` and `new` aliases, and `hook` is an alias for `hooks`.
- Flags such as `--dry-run`, `--yes`, `--no-prompt`, and `--no-hooks` are also subcommand-specific. Check each subcommand's `--help` for its supported options.
- Expect non-zero exit codes whenever confirmation is required in non-interactive mode (e.g., `orbo get <pkg>` without `--yes` exits `1` with `"needs_confirmation": true`).
- `orbo list --json` stays a plain JSON array when no system/audit/repair flags or list hooks are active.
- `orbo` never stores API keys or tokens in the repository and scrubs known secret formats from log entries. Saved-log headers can contain raw target URLs; inspect and redact raw log files before sharing.

## Adding Your Own Agent Support

`orbo` is MIT-licensed open-source software. Forks are encouraged to replace or extend [`src/orbo/ai.py`](../src/orbo/ai.py) with custom local/remote LLM providers or harness adapters while keeping upstream `wakeleyresearch/orbo` focused on Gemini as its single lean default.
