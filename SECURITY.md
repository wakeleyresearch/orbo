# Security Policy

## Supported Versions

Security fixes are released for the current major line on `main`.

| Version | Supported | Notes |
| --- | --- | --- |
| `2.0.x` | Yes | Current release line (`main`, latest tag [v2.0.1](https://github.com/wakeleyresearch/orbo/releases/tag/v2.0.1)) |
| `1.0.x` | No | Legacy baseline branch (`v1.0.0`); upgrade to `2.0.x` |
| `< 1.0` | No | Superseded pre-release (`v0.1.0`) |

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security vulnerabilities.

1. Use **GitHub Private Vulnerability Reporting** on [`wakeleyresearch/orbo`](https://github.com/wakeleyresearch/orbo/security/advisories/new).
2. Include the `orbo` version (`orbo --version`), OS/architecture, exact reproduction steps, and any relevant **secret-redacted** log excerpt (`orbo debug --show`).
3. Never include real Gemini API keys, OAuth tokens, GitHub tokens, or personal install history in a report.

### What to Expect

- **Initial acknowledgement:** within 72 hours.
- **Triage & assessment:** within 7 days (severity, affected versions, and whether a fix is planned).
- **Remediation & disclosure:** coordinated fix and release advisory on `2.0.x`, crediting reporters who wish to be acknowledged.

## Security Design & Guarantees

- **Zero bundled secrets or history:** Clean defaults live in [`config.example.json`](config.example.json). Runtime credentials (`credentials.json`, `oauth_token.json`) and logs (`last_failure.log`, `logs/*.log`) are stored locally with mode `0600` and never committed.
- **Secret redaction:** [`src/orbo/progress.py`](src/orbo/progress.py) scrubs Gemini API keys, OAuth access tokens, client secrets, GitHub tokens, and auth headers before displaying, saving, or sending logs to Gemini (`orbo debug`).
- **Safe artifact handling:** HTTPS enforced by default (`allow_http_download: false`), Zip-Slip / Tar-Slip / symlink-escape / setuid checks in [`src/orbo/security.py`](src/orbo/security.py), SHA-256 verification when digests are available, and consent-gated `.sh` execution.
- **Integrity-gated updates:** `orbo update` runs integrity verification before applying updates unless `--skip-verify` is explicitly passed.
- **Automated scanning:** CodeQL (`python` + `actions`, `security-extended,security-and-quality`), Dependabot (`pip` + `github-actions`), and the `Protect main` branch ruleset (`required_signatures`, pull requests, and strict required status checks).
