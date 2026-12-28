# Test Fixtures & Reference Corpora

All files in this directory are validated automatically by [`tests/test_corpora.py`](../test_corpora.py).

| File | Category | What It Validates |
| --- | --- | --- |
| `analyzer_corpus.json` | **Executable golden corpus** | Real `orbo.detect.analyze_url_routes()` routing/scoring (including `libfuse.so.2` missing vs present, GitHub floating-latest vs `--exact-version`, `nodejs.org` prerelease filtering) and `orbo.hooks.inspect_command_risks()` shell-risk detection. |
| `ranking_corpus.json` | **Executable golden corpus** | Real `orbo.search.search_packages()` ranking order (penalizing `@types/*`, no-bin npm packages, and library-only PyPI stubs; preferring Linux tarball over AppImage when `libfuse.so.2` is missing; `--prefer` filtering). Note: `orbo` does not use RAG or embeddings; this corpus evaluates its package-search and route-ranking engine. |
| `ci_failure_modes.json` | **Reference corpus** | Common GitHub Actions / CodeQL / Dependabot / ruleset / `unittest` failure modes paired with remediation links to [`docs/CI_TROUBLESHOOTING.md`](../../docs/CI_TROUBLESHOOTING.md). |
| `pr_triage_corpus.json` | **Governance reference corpus** | Representative PR/review-queue classifications (`approve`, `needs_changes`, `salvage`, `close`, `reopen`) aligned with `Protect main`, zero-runtime-deps, and Gemini-default policies. |
| `discussion_triage_corpus.json` | **Governance reference corpus** | Representative public discussion/issue triage classifications (`informational`, `answered`, `no-response`) for common `orbo` topics. |
| `harness_compatibility.json` | **Compatibility matrix** | Machine-readable surface status for Gemini (built-in default), generic callers of supported subcommand-specific `--json` options, and external harnesses (`claude`, `codex`, `opencode`, `zed`, `dmux` explicitly marked `adapter_bundled: false`). Cross-checked against `pyproject.toml` and `config.example.json`. |
