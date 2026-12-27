# CI & Workflow Troubleshooting

This guide documents common failure modes for `wakeleyresearch/orbo`'s GitHub workflows, ruleset checks, and test suite. Structured reference fixtures live in [`tests/fixtures/ci_failure_modes.json`](../tests/fixtures/ci_failure_modes.json).

## 1. Ruleset: Unsigned Commits Rejected (`required_signatures`)

**Symptom:** Pushing or merging to `main` fails with a signature verification requirement error.

**Cause:** The `Protect main` ruleset enforces `required_signatures`.

**Fix:**
- Configure SSH or GPG commit signing locally (`git config --global gpg.format ssh` + `user.signingkey`, or GPG), or create commits via GitHub's signed web/PR merge flow.
- Re-sign unpushed commits on your feature branch with `git rebase --exec 'git commit --amend --no-edit -S' origin/main`.

## 2. Ruleset: Required Status Check Not Up to Date / Pending

**Symptom:** A PR cannot be merged even though `Analyze (python)` and `Analyze (actions)` passed earlier.

**Cause:** `strict_required_status_checks_policy` is enabled on `Protect main`, so PR branches must be current with `main`.

**Fix:**
- Click **Update branch** on the PR or run `git fetch origin && git rebase origin/main` and push the branch so CodeQL re-runs against the latest `main`.

## 3. CodeQL Alert in `src/orbo/` (`security-extended` / `security-and-quality`)

**Symptom:** `Analyze (python)` or `Analyze (actions)` reports an alert or fails on a PR.

**Cause:** CodeQL scans `src/` and `.github/workflows/` (excluding `tests/**`) with `security-extended,security-and-quality`.

**Fix:**
- Inspect the alert under **Security → Code scanning alerts**.
- For Python subprocess/archive/URL findings, reuse `validate_url()`, `safe_extract_tar()`/`safe_extract_zip()`, and `run_logged_subprocess()` rather than bypassing guards.
- For Actions findings, keep top-level `permissions: {}`, least-privilege job permissions, and `persist-credentials: false`.

## 4. Dependabot PR Opens Against Optional or Build Dependencies

**Symptom:** Dependabot opens PRs bumping `setuptools`, `google-genai`, or `google-auth-oauthlib` in `pyproject.toml`.

**Cause:** `orbo` has `dependencies = []` (zero required runtime dependencies), so Dependabot's `pip` ecosystem tracks `[build-system]` and `[project.optional-dependencies].ai`.

**Fix:**
- Verify the core CLI stays zero-dependency (`pyproject.toml` `dependencies = []`).
- Confirm all `unittest` checks pass and merge/group minor-and-patch updates normally.

## 5. `config.example.json` Drift Check Fails in `Tests` Workflow

**Symptom:** The `Verify config.example.json matches Config() defaults` step fails with `AssertionError: config.example.json drift`.

**Fix:**
- Regenerate or update `config.example.json` whenever a field or default value changes in `src/orbo/config.py::Config`.
- Keep all optional hooks (`hooks.*`) disabled (`false`) and `custom_hooks` empty (`[]`) in defaults.

## 6. Python `ResourceWarning` or Local Environment Leakage in Tests

**Symptom:** Running `python3 -W default -m unittest discover -s tests` emits `ResourceWarning: unclosed database` or mutates `~/.config/orbo/`.

**Fix:**
- Always open SQLite through `Registry._connect()` context manager in `src/orbo/registry.py`.
- Always isolate `HOME`, `ORBO_CONFIG_DIR`, `ORBO_DATA_DIR`, `ORBO_STATE_DIR`, `ORBO_CACHE_DIR`, `ORBO_BIN_DIR`, `ORBO_APPS_DIR`, and `ORBO_APPLICATIONS_DIR` inside `tempfile.TemporaryDirectory()` in tests.

## 7. Secret Scanner False Positive on Test Fixtures

**Symptom:** A regex or secret scanner flags strings like `AIza...` or `ghp_...` in `tests/`.

**Fix:**
- Never commit real keys or tokens.
- Prefer constructing synthetic redaction-test strings dynamically (e.g., `"AIza" + "Sy..."`) so regex scanners don't emit false positives.
- For runtime failures on a user machine, run `orbo debug` (uses secret-redacted logs from `~/.local/state/orbo/last_failure.log` or `~/.local/state/orbo/logs/`).
