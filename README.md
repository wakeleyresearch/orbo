# orbo (v2.2.0)

Universal Linux CLI installer, package finder, group/individual & self updater, integrity verifier, rollback/history/bundle manager, optional container builder, and Gemini-powered software advisor, debugger, setup architect & hook engine.

Zero required runtime dependencies — built entirely on the Python 3.11+ standard library with interactive terminal UI menus (`orbo setup`, `orbo config`, `orbo self-install`, `orbo hooks`, `orbo debug -i`, `orbo managers`, `orbo auth`, `orbo containers`, `orbo get`, `orbo ask`).

> **Public & clean by default — no secrets or install history are bundled.** All configuration starts from clean defaults (see [`config.example.json`](config.example.json)). API keys, OAuth tokens, logs, and package history are stored strictly locally at runtime under `$XDG_CONFIG_HOME/orbo/` (`chmod 0600`) and `$XDG_STATE_HOME/orbo/`.

## What's New in Orbo v2.2.0

- **Hardware- & inventory-aware `orbo setup` planner:** Probes CPU/RAM/disk, NVIDIA CUDA / AMD ROCm / Intel GPU, desktop session, `libfuse2`, enabled managers, and installed applications across all sources (including `/usr/bin`-backed `apt` tools and `.desktop` entries), asks Gemini for neutral, varied program categories (no strict per-category cap, required stack pairings clustered via `pairing_group`), presents up to 4 interactive pages (`a` select all, `n` select none, `r` refresh, `f` refine argument, `←`/`→` pages, plus empty-selection `refresh` / `refine` / `cancel` follow-up), and resolves isolated Python wheel installs (`python_lib`, e.g., CUDA/ROCm/CPU PyTorch wheels).
- **Multi-channel `orbo` distribution & upgrades:** Added reproducible `.deb` packaging (`packaging/build_release.py` with `bash`/`zsh`/`fish` completions), static/GPG-signed APT repository generator (`packaging/build_apt_repo.py`), single-file `.pyz` zipapp, wheel/sdist, `debian/` Launchpad PPA source packaging, zero-clone `curl | bash` / `pip` / PEP 668 / `--deb` / `--zipapp` support in [`install.sh`](install.sh), automated GitHub Release + GitHub Pages APT + PyPI Trusted Publishing workflow ([`.github/workflows/release.yml`](.github/workflows/release.yml)), and `.deb`/APT/zipapp/venv-aware `orbo update self`.
- **Low-parameter local specialist model scaffold (`roob/`):** Added [`roob/`](roob/README.md) with QLoRA SFT + DPO reliability configs, schema/safety validators, dataset builder/distiller, GGUF/Ollama `Modelfile`, evaluator, and standalone Ollama + conditional `gemini-flash-lite-latest` advisor router.

## What's New in Orbo v2.1.1

- **CodeQL security hardening:** Refactored Google OAuth browser sign-in (`src/orbo/ai.py`, `src/orbo/cli_commands/manage.py`) to return static status codes mapped via `describe_signin_error()` so `orbo auth login` prints only static literals with zero clear-text logging of exceptions, paths, or sensitive OAuth data.
- **Code quality cleanup:** Resolved all CodeQL empty-`except` and unused-import notices across `src/orbo/backups.py`, `src/orbo/net.py`, `src/orbo/search.py`, `src/orbo/tui.py`, `src/orbo/managers.py`, `src/orbo/updater.py`, and `src/orbo/security.py`.

## What's New in Orbo v2.1.0

- **Self-healing local diagnostics (`orbo doctor --fix`):** Always reports local repairable issues (dangling `orbo` symlinks, missing `PATH`/shell hooks, missing Flathub remote) in text and `--json` output, and repairs them safely with `--fix [--dry-run] [-y|--yes] [--no-sudo]` — no Gemini API key or AI hooks required.
- **Automatic backup snapshots & rollback (`orbo rollback`):** Automatically snapshots local/managed installs (`AppImage`, binary, archive, extracted RPM, `.pyz`, venv `.whl`, and AppImage→archive migrations) into `~/.local/state/orbo/backups/` (keeping the 3 most recent per app) and restores them safely via `orbo rollback [query]`, `--list`, `--snapshot <id>`, and `--dry-run`.
- **Update, rollback & verification history (`orbo history`):** Inspect recent updates, rollbacks, and integrity verification runs across all tracked installs or one matched app (`--limit`, `--updates-only`, `--verifications-only`, `--json`).
- **Portable declarative bundles (`orbo export` / `orbo import`):** Export tracked installs into a portable `schema_version: 1` JSON lockfile/bundle (excluding secrets and machine-local paths) and replay them on another Linux host with progress/ETA, URL safety checks, and skip-installed defaults (`--dry-run`, `--force`, `--prefer`, `--pin-versions`, `--yes`).
- **Dynamic shell completions (`orbo completions bash|zsh|fish`):** Introspects the CLI parser directly so completions stay in sync with every command and flag; prints to stdout or installs cleanly via `--install [--dry-run]`.
- **Expanded official Linux vendor catalog + checksummed user catalog (`catalog.json`):** Built-in verified HTTPS/Flathub/Snap entries for Google Chrome (stable/beta/dev), VS Code, Brave, Signal, Discord, Slack, Spotify, Zoom, 1Password, Microsoft Edge, OBS Studio, MarkText, and Sublime Text (offline mode skips remote `.deb` URLs), plus optional SHA-256-verified `~/.config/orbo/catalog.json` (`catalog.json.sha256`).
- **Search, CLI & progress UX improvements:** `orbo install <bare-name>` (including `--offline`) delegates cleanly to package search; multi-word phrases like `orbo get google chrome` stay unified while explicit delimiters (`/`, `,`, `;`) split multi-get; progress bar clears cleanly before prompts/`sudo`; duplicate `[dry-run]` prefixes eliminated; `orbo -- -file` direct-install support; `--name` warnings on multi-target runs; strict `tie_break_order` manager validation.
- **Security & architecture hardening:** Redirect-hop URL validation and cross-host auth header stripping (`src/orbo/net.py`), tar/zip symlink-chain and hardlink-to-symlink blocking, `safe_remove_managed_dir` guards, shell-RC path validation for Homebrew/Nix hooks, CLI `--` option-injection guards, shared `sudo_prefix`/`run_captured_cmd`/color helpers, merged single/multi `orbo get` flow, and modular `cli_commands/` package (`cli.py` reduced from 3,036 to 1,706 lines).

## What's New in Orbo v2.0.1

- **Live progress bar, ETA & rolling log on every install command:** Unified progress/ETA and live log streaming across `orbo <path|url>`, `orbo install`, `orbo get`, `orbo ask` follow-up installs, `orbo update` / `orbo update self`, `orbo managers install`, `orbo self-install`, and `orbo containers build`. Displays download speed + ETA (`Content-Length` aware), parses subprocess progress hints (`%` and `[k/n]`), tracks multi-package progress, and redacts any secrets before printing or saving logs.
- **Optional log retention for debugging (`retain_logs`):** Toggle via `orbo config` → **Boolean settings** / **Debug with Gemini & log retention** or `orbo config set retain_logs on` to retain timestamped secret-redacted logs (`chmod 0600`, auto-rotated up to 50 logs) under `~/.local/state/orbo/logs/`. Even when disabled, the latest failure log is kept at `~/.local/state/orbo/last_failure.log` so you can debug immediately after an error.
- **Debug with Gemini (`orbo debug`):** Analyze the latest failure or any retained log (or describe an error directly) with authenticated Gemini to pinpoint root causes and concrete fix steps (`orbo debug`, `orbo debug --list-logs`, `orbo debug --show`, `orbo debug --clear-logs`, `orbo debug -i`, or inside `orbo config` → **Debug with Gemini & log retention**).
- **Multi-package install (`orbo get program1 program2 program3`):** Searches all requested programs in parallel, gives **each program its own selection page** (with skip support) unless the `get_auto_select` Gemini hook is enabled (which automatically picks the latest official source per program), and installs all selected packages sequentially with unified progress/ETA and logging. Also supports multi-target `orbo install <target1> <target2> ...`.
- **Multi-query advisor (`orbo ask program1 / program 2 / program 3`):** Separate multiple natural-language software queries with ` / ` (or ` // `, ` :: `, `;`, `|`) to run independent Gemini queries concurrently, preserve query order, browse each query's recommendations on its own picker page, and install selected tools with progress/ETA and logging (without splitting URLs, filesystem paths, or terms like `CLI/TUI`).

## What's New in Orbo v2.0.0

- **`orbo self-install` (and inside `orbo config`):** Interactive checklist to install all offered package managers and verified installers (`apt`/`dnf`/`pacman`/`zypper`, `flatpak` + Flathub remote, verified HTTPS+SHA-256 `uv`, `pixi`, `kubectl`, latest Node.js, consent-gated `brew`/`nix`, and optional containers) while ensuring `orbo` itself is installed and on `PATH`.
- **Automatic `PATH` & shell config wiring for all installs:** Whenever an installer doesn't add its binary directory or shell hook itself (`~/.local/bin`, `~/.cargo/bin`, `~/.pixi/bin`, custom `npm_prefix/bin`, Flatpak/Snap bin paths, Homebrew `shellenv`, Nix profile, `.sh` installer bin dirs, `/opt/*/bin` from `.deb`), `orbo` idempotently wires it into your shell profile (POSIX & fish) with timestamped backups.
- **Latest-by-default & runtime auto-updates:** Resolves URLs and package specs (`nodejs.org`, GitHub Releases, `npm @latest`, `uv --upgrade`, `pipx --force`) to the latest stable version by default and automatically updates outdated `orbo`-managed runtimes (e.g., Node.js for `npm` packages requiring newer engines) unless you explicitly pin a version with `--exact-version` / `--pin`.
- **No-FUSE2 desktop app support & KDE/GNOME `.desktop` launchers:** Accurately checks for `libfuse.so.2` (not just `fusermount`). On modern distros without `libfuse2` (e.g., Ubuntu 24.04+/26.04+), `orbo` prefers portable Linux tarballs (`.tar.gz`/`.tar.xz`) over AppImages when a release ships both, extracts Type 2 AppImages via `--appimage-extract` when needed (no FUSE2 or sudo required), filters internal Electron/Chromium helper binaries out of `~/.local/bin`, and automatically installs & tracks FreeDesktop `.desktop` launchers in `~/.local/share/applications/` for KDE Plasma / GNOME menus.
- **Interactive Hooks Menu + Custom Gemini-Authored Hooks (`orbo hooks`):** All hooks are **disabled by default** and configurable via `orbo hooks` or `orbo config` → **Hooks**:
  - Built-in Gemini Lite & system-inventory hooks for `orbo get`, untrusted install guards, pre-update method/trustworthiness audits & broken-updater repair, and system-wide `orbo list` inventory/audit/repair.
  - **Add custom hook with Gemini:** Describe any custom hook you want to an authenticated Gemini model (via the interactive menu or `orbo hooks create "..."`), review/revise the generated `gemini_prompt` or `shell_command` hook, and toggle or delete it anytime.
- **Self-update (`orbo update self`):** Updates `orbo` itself directly from [`wakeleyresearch/orbo`](https://github.com/wakeleyresearch/orbo) (supports local git checkouts, `uv tool`, `pipx`, and `pip --user`).

## Open Source & Customization

`orbo` is MIT-licensed open-source software — **feel free to fork, modify, and adapt it however you want**, including adding support for your own preferred LLM providers, local models, or custom AI agents.

For the official `wakeleyresearch/orbo` repository, **Gemini remains the single default AI provider** to keep the core tool lean, dependency-free, and straightforward to maintain.

## Features

- **Drop-in install (`orbo <path|url>`):** Detects local filetypes by both extension and magic bytes (AppImage, `.deb`, `.rpm`, Flatpak bundles, `.snap`, `.tar.*`/`.tgz`/`.zip`/`.7z`, ELF executables, shebang scripts, Python `.whl`/`.pyz`/`pyproject.toml`, Node `.tgz`/`package.json`, and consent-gated `.sh` scripts). Resolves URLs across direct downloads, GitHub Releases (arch-filtered + SHA-256 digests), `nodejs.org`, Flathub, Snapcraft, PyPI, npm, crates.io, Homebrew formulae, and HTML download links.
- **Desktop GUI app integration:** Extracts portable Linux GUI tarballs (Electron, Qt, GTK) and AppImages cleanly into user space without FUSE2 or sudo, symlinks user-facing CLI commands into `~/.local/bin` (excluding internal helpers like `chrome-sandbox` / `chrome_crashpad_handler`), and creates tracked FreeDesktop `.desktop` launchers in `~/.local/share/applications/` for KDE Plasma, GNOME, and other XDG desktops.
- **Equal-route tie handling:** Prompts interactively when enabled routes score equally (e.g., `.deb` vs `.AppImage`, `uv` vs `pipx`), or auto-resolves/fails cleanly via `--no-prompt`, `--prefer`, `--on-tie fail`, or `orbo config prompt off`.
- **Package search & confirmed install (`orbo get <pkg>`):** Searches enabled local managers (`flatpak`, `snap`, `apt`, `brew`) and public registries (GitHub Releases, PyPI, npm, crates.io) in parallel, penalizes non-app/type-definition/theme packages, caches GitHub API responses briefly, supports `GITHUB_TOKEN`/`GH_TOKEN`, and always confirms before installing.
- **Group, individual & self updates (`orbo update [query|self]`):** Tracks every install in SQLite (`~/.local/state/orbo/orbo.db`). Updates all tracked installs by default, best-effort matches a single program by name/alias/binary/fuzzy similarity, or updates `orbo` itself with `orbo update self`.
- **Integrity verification (`orbo verify [query]`):** Standalone security check (aliases: `check`, `integrity`, `audit`) verifying file existence, sizes, SHA-256 digests, unsafe permissions (setuid/setgid/world-writable), symlink targets, native package manager state (`dpkg -V`, `snap list`, `flatpak info`, `uv tool list`, `npm ls`, `pixi global list`), and container image IDs. Runs automatically before `orbo update` and blocks tampered/missing installs unless `--skip-verify` is explicitly passed.
- **Gemini advisor (`orbo ask <request>`):** Defaults to `gemini-3.5-flash-lite` with automatic transient failover (`gemini-flash-lite-latest`, `gemini-3.8-flash`). Supports API key auth (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `orbo auth set-key`) and login auth (Google OAuth2 PKCE browser flow via `orbo auth login` or `gcloud` ADC). Distinguishes real public install routes from enterprise/login-gated portals requiring manual download.
- **Optional container support (opt-in):** Off by default (`offer_containers: false`). Enable via `orbo config` → **Containers** or `orbo containers` to build `Containerfile`/`Dockerfile`/Compose stacks with **Podman** or **Docker** and apply Kustomize/Helm/Kubernetes manifests with **kubectl**/`helm` (showing active kube context and requiring confirmation).
- **Safe defaults:** Prevents Zip-Slip / Tar-Slip / symlink escapes / setuid preservation, enforces HTTPS by default, refuses unconsented `.sh` scripts, and never stores secrets in the repo or logs.

## Installation

Requires Python 3.11+ (zero third-party runtime dependencies).

### Zero-clone quick installer (`curl | bash`)

```bash
curl -fsSL https://raw.githubusercontent.com/wakeleyresearch/orbo/main/install.sh | bash
```

Optional installer modes:

```bash
# Install native Debian/Ubuntu .deb via apt-get:
curl -fsSL https://raw.githubusercontent.com/wakeleyresearch/orbo/main/install.sh | bash -s -- --deb

# Install via pip (active venv, --user, or automatic PEP 668 isolated venv):
curl -fsSL https://raw.githubusercontent.com/wakeleyresearch/orbo/main/install.sh | bash -s -- --method pip

# Install single-file standalone zipapp directly to ~/.local/bin/orbo:
curl -fsSL https://raw.githubusercontent.com/wakeleyresearch/orbo/main/install.sh | bash -s -- --zipapp
```

### APT Repository (Ubuntu / Debian)

Once GitHub Pages APT deployment runs from [`.github/workflows/release.yml`](.github/workflows/release.yml), users can add the APT repository and upgrade natively with `apt`:

```bash
curl -fsSL https://wakeleyresearch.github.io/orbo/apt/setup.sh | sudo sh
sudo apt-get install -y orbo
```

*(Or download `orbo_<version>_all.deb` from [GitHub Releases](https://github.com/wakeleyresearch/orbo/releases) and run `sudo apt-get install -y ./orbo_*.deb`.)*

### With `pip`, `uv`, or `pipx`

```bash
# uv / pipx (recommended for isolated CLI tools):
uv tool install orbo                  # once PyPI publishing is enabled
uv tool install git+https://github.com/wakeleyresearch/orbo.git
pipx install git+https://github.com/wakeleyresearch/orbo.git

# pip (inside an active virtualenv or with --user on non-PEP-668 systems):
python3 -m pip install --upgrade git+https://github.com/wakeleyresearch/orbo.git
```

### Single-file zipapp (`orbo.pyz`)

Download `orbo-<version>.pyz` from [GitHub Releases](https://github.com/wakeleyresearch/orbo/releases), verify `SHA256SUMS`, and run directly:

```bash
chmod +x ./orbo-*.pyz
mv ./orbo-*.pyz ~/.local/bin/orbo
```

### From source / local packaging

```bash
git clone https://github.com/wakeleyresearch/orbo.git
cd orbo
./install.sh

# Build .deb, .pyz, .whl, .tar.gz, and SHA256SUMS locally:
python3 packaging/build_release.py --out-dir dist
# Build static APT repo (and optionally sign with --gpg-key <fpr>):
python3 packaging/build_apt_repo.py --dist-dir dist --apt-dir dist/apt
```

Source packaging files for Ubuntu Launchpad PPAs / Debian (`debian/control`, `debian/rules`, `debian/changelog`, `debian/copyright`) are also included under [`debian/`](debian/).

Verify your setup:

```bash
orbo doctor
```

## Quick Start

### Search and install by name (single or multiple programs)

```bash
orbo get obsidian
orbo get ripgrep bat fd               # multi-install: each program gets its own selection page (or auto-selects when `get_auto_select` is on)
orbo get ripgrep bat fd --yes         # non-interactive multi-install
orbo get marktext
orbo get obsidian --prefer flatpak
orbo get ripgrep --dry-run
orbo get vlc --yes                    # required in non-interactive runs
```

### Install from a local file or URL

```bash
orbo ~/Downloads/MyApp-1.2.3-x86_64.AppImage
orbo ~/Downloads/tool_1.0.0_amd64.deb
orbo ~/Downloads/cli-linux-x86_64.tar.gz
orbo ~/Downloads/helper.whl
orbo https://github.com/BurntSushi/ripgrep
orbo https://github.com/marktext/marktext
orbo https://flathub.org/apps/md.obsidian.Obsidian
orbo https://pypi.org/project/ruff/
orbo https://www.npmjs.com/package/prettier
```

Useful flags (accepted before or after the target):

- `--dry-run` — preview routes, commands, and `PATH` updates without changing the system
- `--prefer <manager>` / `--via <manager>` — select a specific installer route
- `--no-prompt` / `-y` — skip interactive prompts (auto-picks tie-break priority order)
- `--on-tie fail` — abort instead of auto-picking on equal-score ties
- `--allow-scripts` — explicitly permit `.sh` installer execution
- `--allow-http` — allow plain `http://` downloads for this run
- `--no-sudo` — never invoke `sudo`; print the manual command instead
- `--exact-version` / `--pin` — pin the exact version in a URL/package instead of resolving latest
- `--no-auto-update` — skip automatic updates of outdated `orbo`-managed runtimes for this run
- `--no-hooks` — skip configured built-in & custom hooks for this run
- `--allow-untrusted` — proceed even if `warn_untrusted` flags an install
- `--json` — machine-readable output

### Interactive configuration, self-install & managers

```bash
orbo self-install                       # interactive checklist to install all offered installers + ensure orbo is on PATH
orbo self-install --dry-run             # preview planned installers and PATH/launcher actions
orbo self-install --include-containers  # pre-select optional podman/docker/kubectl too
orbo self-install --no-sudo --yes       # non-interactive user-scope/binary installers only
orbo self-install --yes --allow-scripts # non-interactive including consent-gated official scripts (brew/nix)

orbo config                             # full interactive configuration wizard (includes Self-install & Hooks)
orbo config prompt off|on               # toggle equal-route prompting
orbo config set <key> <value>           # set individual options
orbo config reset                       # reset to defaults

orbo managers                           # interactive checkbox manager selector
orbo managers list --versions           # inspect installed & baseline managers
orbo managers enable|disable <name>
orbo managers install <name>            # e.g., flatpak (+ Flathub), uv, pixi, pipx, cargo, rpm, nix, brew, docker, kubernetes
```

### Update, self-update & verify integrity

```bash
orbo update                      # verify and update all tracked installs
orbo update ripgrep              # best-effort match for one install
orbo update self                 # update orbo itself from wakeleyresearch/orbo
orbo update self --dry-run       # check for a newer orbo release without changing files
orbo update --dry-run
orbo update --force              # unpin explicitly version-pinned installs (or force self-update)
orbo update --skip-verify        # bypass integrity gate (prints warning)

orbo verify                      # verify all tracked installs
orbo verify myapp --remote       # cross-check upstream digests
orbo verify --strict             # exit non-zero on WARN as well as FAIL/MISSING
```

### Doctor self-repair, history & rollback

```bash
orbo doctor                      # check config, PATH, managers, logs, auth, and local repairable issues
orbo doctor --fix --dry-run      # preview local repairs (no Gemini key or AI hooks needed)
orbo doctor --fix --yes          # clean dangling symlinks, add missing PATH/shell hooks, configure Flathub

orbo history                     # view recent updates, rollbacks, and integrity verification runs
orbo history myapp --updates-only --limit 10
orbo history --verifications-only --json

orbo rollback --list             # list automatic backup snapshots (up to 3 most recent per app)
orbo rollback myapp --dry-run    # preview rollback
orbo rollback myapp --yes        # restore previous version and record rollback in history
orbo rollback --snapshot <id>    # restore a specific snapshot ID
```

### Export & import portable bundles

```bash
orbo export -o orbo-bundle.json            # portable schema_version: 1 bundle (no secrets or local-only paths)
orbo export                                # print bundle JSON to stdout
orbo import orbo-bundle.json --dry-run     # preview installs (skips already-tracked entries by default)
orbo import orbo-bundle.json --yes         # install missing packages from the bundle
orbo import orbo-bundle.json --force --pin-versions --prefer flatpak --yes
```

### Shell completions & optional user catalog

```bash
orbo completions bash                      # print bash completion script to stdout
orbo completions bash --install            # install to ~/.local/share/bash-completion/completions/orbo
orbo completions zsh --install             # install to ~/.local/share/zsh/site-functions/_orbo
orbo completions fish --install            # install to ~/.config/fish/completions/orbo.fish
```

To extend the built-in official vendor catalog locally, place a JSON file at `~/.config/orbo/catalog.json` alongside a matching SHA-256 checksum file `~/.config/orbo/catalog.json.sha256` (all URLs must use `https://`; files missing or failing the SHA-256 check are ignored with a warning).

### Ask Gemini (`orbo ask`)

Authenticate with either an API key or Google login auth (stored with mode `0600`, never printed):

```bash
# Option 1: API key
export GEMINI_API_KEY="your-key"
# or store locally in ~/.config/orbo/credentials.json (mode 0600):
orbo auth set-key

# Option 2: Google OAuth2 PKCE browser login
orbo auth login --client-secrets /path/to/client_secret.json

# Option 3: Google Cloud ADC login
gcloud auth application-default login

# Interactive setup / status / model selection
orbo auth
orbo auth status
orbo auth set-model gemini-4-hydrogen
```

Then ask for recommendations (single query or multiple queries separated by ` / `):

```bash
orbo ask "fast terminal markdown viewer for Ubuntu"
orbo ask markdown viewer / lightweight pdf editor / modern git tui
orbo ask --model gemini-4-hydrogen "lightweight PDF editor with Flatpak or AppImage"
orbo ask --json "modern replacement for grep"
```

### Adaptive Gemini Setup (`orbo setup`)

Generate a grouped, system-aware setup plan with Gemini (`orbo setup [profile]`, e.g., `workspace`, `ai tools`, `statistics R/julia`) and install your picks through the interactive route selector:

- **Environment & inventory aware**: probes OS, CPU, RAM, disk, NVIDIA/AMD/Intel GPUs (CUDA/ROCm), desktop vs. headless session, `libfuse2`, enabled package managers, and currently installed software so suggestions target net-new gaps.
- **Varied & balanced**: varies optional alternatives across runs, omits strict per-category caps so each category can show several strong options, groups required pairings together, and leaves optional choices unchecked by default (`[MANDATORY]` items only appear when strictly required, such as a hardware-matched PyTorch wheel for `ai tools` or `R`/`Julia` for `statistics R/julia`).
- **Up to 4 interactive pages**: browse across pages (`←`/`→` or `[`/`]`), press `a` to select all net-new items, `n` to select none (opening a follow-up menu to **refresh suggestions**, **refine the setup argument**, or **cancel**), `r` to refresh immediately, or `f` to refine your prompt on the spot.
- **Scriptable too**: use `--plan-only` to inspect the grouped plan without installing, `--dry-run` to preview routes, or `-y` / `-y --all` for non-interactive installs.

```bash
orbo setup                          # Interactive profile picker (or custom prompt)
orbo setup workspace                # Net-new productivity / workspace apps
orbo setup "ai tools"               # AI tooling + hardware-matched PyTorch wheel
orbo setup "statistics R/julia"     # Mandatory R/Julia runtimes + stats tools
orbo setup workspace --plan-only    # Print grouped suggestions without installing
```

### Debug with Gemini & Install Logs (`orbo debug`)

Every install/update command renders live progress, ETA, and rolling logs on stderr (silenced in `--json` mode). Enable persistent log retention or diagnose any failure with Gemini:

```bash
orbo config set retain_logs on         # retain secret-redacted logs under ~/.local/state/orbo/logs/
orbo debug                             # diagnose the latest failure/install log & environment with Gemini
orbo debug "npm failed with EBADENGINE"
orbo debug --log ~/.local/state/orbo/logs/<file>.log
orbo debug --list-logs                 # list saved logs
orbo debug --show                      # inspect latest log locally without calling Gemini
orbo debug --clear-logs                # delete saved logs
orbo debug -i                          # interactive Debug with Gemini & log retention menu
```

### Optional Hooks & Custom Gemini-Authored Hooks (off by default)

All built-in and custom hooks are **disabled by default** and managed via `orbo config` → **Hooks** or standalone `orbo hooks`:

```bash
orbo hooks                                  # interactive hooks menu (built-in checkboxes, custom Gemini hook builder, presets, model)
orbo hooks status                           # inspect built-in hooks, custom hooks & Gemini auth readiness
orbo hooks enable get_auto_select           # lite Gemini official/latest/most-secure source selector for `orbo get`
orbo hooks enable warn_untrusted            # lite Gemini warning/confirmation guard on questionable/untrusted installs
orbo hooks enable update_audit              # pre-update audit: method rating, 1-5 trust score, broken-updater repair
orbo hooks enable list_system_packages      # gather all installed packages across apt/snap/flatpak/uv/pipx/npm/cargo/brew/pixi/nix/bins
orbo hooks enable list_trust_audit          # lite Gemini 1-5 trustworthiness & method audit on `orbo list`
orbo hooks enable list_repair_hooks         # lite Gemini + local repair of broken updaters, symlinks & PATH hooks
orbo hooks model gemini-flash-lite-latest   # choose the lite Gemini model used by hooks

# Create & manage custom hooks by describing what you want to authenticated Gemini:
orbo hooks create "Warn me before installing closed-source or proprietary apps" --enable
orbo hooks create "Log every completed install to ~/orbo-installs.log" --dry-run
orbo hooks enable <custom-hook-id>
orbo hooks disable <custom-hook-id>
orbo hooks remove <custom-hook-id>

# One-off overrides (without changing saved config):
orbo list --system --audit --repair --dry-run
orbo update --no-hooks
orbo get obsidian --no-hooks
```

Custom hooks support lifecycle events `pre_get`, `post_get`, `pre_install`, `post_install`, `pre_update`, `post_update`, and `post_list`, in either `gemini_prompt` (AI policy check) or `shell_command` (local command receiving JSON on stdin + `ORBO_HOOK_*` environment variables) mode with `warn`, `confirm`, or `block` policies.

### Optional container support (Podman, Docker, Kubernetes)

Disabled by default (`offer_containers: false`). Configure via the existing interactive wizard (`orbo config` → **Containers**) or standalone:

```bash
orbo containers                        # interactive container settings menu
orbo containers status                 # detect podman, docker, buildah, kubectl, helm, kind, minikube
orbo containers enable                 # or: orbo config set offer_containers on
orbo containers runtime podman         # auto | podman | docker | kubernetes
orbo containers build ./Dockerfile --tag localhost/myapp:dev --dry-run
orbo ./deploy.yaml --container --namespace default
```

## Default Configuration

See [`config.example.json`](config.example.json). Key defaults:

| Key | Default | Description |
|---|---|---|
| `prompt_on_tie` | `true` | Prompt when multiple URL routes score equally |
| `on_tie` | `"prompt"` | Tie policy: `prompt`, `first`, or `fail` |
| `verify_before_update` | `true` | Run integrity verification before `orbo update` |
| `auto_add_path` | `true` | Automatically add missing install bin dirs / shell hooks to shell rc with backup |
| `auto_update` | `true` | Resolve URLs to latest stable releases and auto-update outdated `orbo`-managed runtimes unless pinned |
| `retain_logs` | `false` | Retain secret-redacted install/update logs under `~/.local/state/orbo/logs/` for debugging (latest failure is always saved to `last_failure.log`) |
| `prefer_user_scope` | `true` | Prefer user-scope installs (e.g., Flatpak `--user`) |
| `default_model` | `"gemini-3.5-flash-lite"` | Default Gemini model for `orbo ask` |
| `hooks_model` | `"gemini-3.5-flash-lite"` | Lite Gemini model used by optional AI hooks |
| `hooks` | all `false` | Optional built-in hook toggles (`get_auto_select`, `warn_untrusted`, `update_audit`, `list_system_packages`, `list_trust_audit`, `list_repair_hooks`) |
| `custom_hooks` | `[]` | User-defined hooks (created via Gemini in `orbo hooks` or `orbo hooks create`) |
| `auth_mode` | `"auto"` | `auto`, `api_key`, `oauth`, or `gcloud` |
| `allow_http_download` | `false` | Require HTTPS unless opted in |
| `max_download_mb` | `2048` | Streaming download cap |
| `offer_containers` | `false` | Opt-in Podman / Docker / Kubernetes support |
| `preferred_container_runtime` | `"auto"` | `auto`, `podman`, `docker`, or `kubernetes` |
| `enabled_managers` | `{}` | Auto-uses detected baseline managers for host OS |

State and config locations (overrideable with `ORBO_CONFIG_DIR`, `ORBO_DATA_DIR`, `ORBO_STATE_DIR`, `ORBO_CACHE_DIR`, `ORBO_BIN_DIR`, `ORBO_APPS_DIR`, `ORBO_APPLICATIONS_DIR`):

- Config & auth: `~/.config/orbo/` (`config.json`, `credentials.json`, `oauth_token.json` — mode `0600`, plus optional checksummed `catalog.json` + `catalog.json.sha256`)
- Managed apps/venvs: `~/.local/share/orbo/` and `~/Applications/`
- Desktop launchers (KDE/GNOME/XDG): `~/.local/share/applications/`
- Registry database, backups & logs: `~/.local/state/orbo/orbo.db`, `~/.local/state/orbo/backups/`, `~/.local/state/orbo/last_failure.log`, `~/.local/state/orbo/logs/`
- Download/search cache: `~/.cache/orbo/`

## Development & Tests

```bash
python3 -m unittest discover -s tests -v
```

### Build wheel & sdist

```bash
uv build
```

## Notes

- On Ubuntu 24.04+/26.04+ (where `fuse3` is installed without `libfuse.so.2`), `orbo` automatically prefers portable Linux tarballs over AppImages when available, or extracts Type 2 AppImages via `--appimage-extract` with zero FUSE2 or sudo requirements. If you still want kernel FUSE2 mounting for third-party AppImages, install `sudo apt-get install -y libfuse2t64`.
- To raise GitHub API rate limits during `orbo get` searches, export `GITHUB_TOKEN` or `GH_TOKEN`.
- Licensed under the [MIT License](LICENSE).
