# Security Policy

## Supported Versions

Security fixes are released for the current major line on `main`.

| Version | Supported | Notes |
| --- | --- | --- |
| `2.x` | Yes | Current major line (`main` declares version `2.1.1`); upgrade to the latest `2.x` release |
| `1.0.x` | No | Legacy baseline branch (`v1.0.0`); upgrade to the latest `2.x` release |
| `< 1.0` | No | Superseded pre-release (`v0.1.0`) |

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security vulnerabilities.

1. Use **GitHub Private Vulnerability Reporting** on [`wakeleyresearch/orbo`](https://github.com/wakeleyresearch/orbo/security/advisories/new).
2. Include the `orbo` version (`orbo --version`), OS/architecture, exact reproduction steps, and any relevant **secret-redacted** log excerpt (`orbo debug --show`).
3. Never include real Gemini API keys, OAuth tokens, GitHub tokens, or personal install history in a report. Inspect and redact raw log files before sharing them; saved-log headers can contain the raw target URL.

### What to Expect

- **Initial acknowledgement:** within 72 hours.
- **Triage & assessment:** within 7 days (severity, affected versions, and whether a fix is planned).
- **Remediation & disclosure:** coordinated fix and release advisory on the current `2.x` major line, crediting reporters who wish to be acknowledged.

## Security Design & Guarantees

- **Zero bundled secrets or history:** Clean defaults live in [`config.example.json`](config.example.json). Runtime credentials (`credentials.json`, `oauth_token.json`) and logs (`last_failure.log`, `logs/*.log`) are stored locally with mode `0600` and never committed.
- **Secret redaction:** [`src/orbo/progress.py`](src/orbo/progress.py) scrubs known Gemini API keys, OAuth access tokens, client secrets, GitHub tokens, and auth headers from log entries and summaries before saving or displaying logs and sending them to Gemini (`orbo debug`). Saved-log headers can contain raw target URLs, so inspect and redact raw log files before sharing them.
- **Safe artifact handling:** HTTPS enforced by default (`allow_http_download: false`), Zip-Slip / Tar-Slip / symlink-escape / setuid checks in [`src/orbo/security.py`](src/orbo/security.py), SHA-256 verification when digests are available, and consent-gated `.sh` execution.
- **Integrity-gated updates:** Updates to tracked installations run integrity verification before applying changes when `verify_before_update` is enabled. This check can be bypassed with `orbo config set verify_before_update off` or `orbo update --skip-verify`. `orbo update self` follows a separate self-update path and is not covered by the tracked-install verifier.
- **Automated scanning:** CodeQL (`python` + `actions`, `security-extended,security-and-quality`), Dependabot (`pip` + `github-actions`), and the `Protect main` branch ruleset (`required_signatures`, pull requests, and strict required status checks).
