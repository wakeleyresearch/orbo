#!/usr/bin/env bash
# Installer for `orbo` — works both from a local git clone and zero-clone via curl|bash.
# Examples:
#   ./install.sh
#   curl -fsSL https://raw.githubusercontent.com/wakeleyresearch/orbo/main/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/wakeleyresearch/orbo/main/install.sh | bash -s -- --deb
#   curl -fsSL https://raw.githubusercontent.com/wakeleyresearch/orbo/main/install.sh | bash -s -- --method pip
set -euo pipefail

REPO="wakeleyresearch/orbo"
GIT_URL="https://github.com/${REPO}.git"
API_LATEST="https://api.github.com/repos/${REPO}/releases/latest"

METHOD="${ORBO_INSTALL_METHOD:-auto}"
REQ_VERSION="${ORBO_VERSION:-latest}"
BIN_DIR="${ORBO_BIN_DIR:-${HOME}/.local/bin}"

usage() {
    cat <<EOF
Usage: install.sh [--method auto|deb|uv|pipx|pip|zipapp|source] [--version vX.Y.Z|latest] [--bin-dir DIR]

Options:
  --method M      Choose install method (default: auto).
  --deb           Shorthand for --method deb (installs native .deb via apt-get).
  --pip           Shorthand for --method pip.
  --zipapp        Shorthand for --method zipapp (single-file ~/.local/bin/orbo).
  --version VER   Install specific release tag (default: latest).
  --bin-dir DIR   Target user bin directory (default: ~/.local/bin).
  -h, --help      Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --method)
            METHOD="${2:?Missing value for --method}"
            shift 2
            ;;
        --deb)
            METHOD="deb"
            shift
            ;;
        --pip)
            METHOD="pip"
            shift
            ;;
        --zipapp)
            METHOD="zipapp"
            shift
            ;;
        --version)
            REQ_VERSION="${2:?Missing value for --version}"
            shift 2
            ;;
        --bin-dir)
            BIN_DIR="${2:?Missing value for --bin-dir}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

PROJECT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
    CAND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    if [[ -f "${CAND_DIR}/pyproject.toml" && -d "${CAND_DIR}/src/orbo" ]]; then
        PROJECT_DIR="$CAND_DIR"
    fi
elif [[ -f "./pyproject.toml" && -d "./src/orbo" ]]; then
    PROJECT_DIR="$(pwd)"
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 (>= 3.11) is required to run orbo." >&2
    exit 1
fi

python3 - <<'PY'
import sys
if sys.version_info < (3, 11):
    raise SystemExit(f"Error: Python >= 3.11 required (found {sys.version.split()[0]}).")
PY

_fetch_release_info() {
    local req_ver="$1"
    python3 - "$API_LATEST" "$REPO" "$req_ver" <<'PY'
import json, sys, urllib.request
api_latest, repo, req_ver = sys.argv[1], sys.argv[2], sys.argv[3]
url = api_latest if req_ver == "latest" else f"https://api.github.com/repos/{repo}/releases/tags/{req_ver}"
req = urllib.request.Request(url, headers={"User-Agent": "orbo-installer", "Accept": "application/vnd.github+json"})
try:
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
except Exception:
    data = {}
tag = str(data.get("tag_name") or ("" if req_ver == "latest" else req_ver))
assets = {str(a.get("name") or ""): str(a.get("browser_download_url") or "") for a in (data.get("assets") or []) if isinstance(a, dict)}
deb_url = next((u for n, u in assets.items() if n.endswith(".deb")), "")
pyz_url = next((u for n, u in assets.items() if n.endswith(".pyz")), "")
whl_url = next((u for n, u in assets.items() if n.endswith(".whl")), "")
sums_url = assets.get("SHA256SUMS", "")
print(f"{tag}\t{deb_url}\t{pyz_url}\t{whl_url}\t{sums_url}")
PY
}

_download_and_verify() {
    local url="$1"
    local dest="$2"
    local sums_url="${3:-}"
    local asset_name
    asset_name="$(basename "${url%%\?*}")"
    curl -fsSL "$url" -o "$dest"
    if [[ -n "$sums_url" ]]; then
        local tmp_sums
        tmp_sums="$(mktemp)"
        if curl -fsSL "$sums_url" -o "$tmp_sums" 2>/dev/null; then
            python3 - "$tmp_sums" "$dest" "$asset_name" <<'PY'
import hashlib, pathlib, sys
sums_path, file_path, asset_name = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
expected = None
for line in sums_path.read_text(encoding="utf-8", errors="replace").splitlines():
    parts = line.strip().split()
    if len(parts) >= 2 and pathlib.Path(parts[-1].lstrip("*")).name == asset_name:
        expected = parts[0].lower()
        break
if expected:
    actual = hashlib.sha256(file_path.read_bytes()).hexdigest().lower()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch for {asset_name}: expected {expected}, got {actual}")
    print(f"Verified SHA-256 for {asset_name}.")
PY
        fi
        rm -f "$tmp_sums"
    fi
}

_install_via_pip() {
    if [[ -n "${VIRTUAL_ENV:-}" || -n "${CONDA_PREFIX:-}" ]]; then
        python3 -m pip install --upgrade "$@"
        return 0
    fi
    if python3 -m pip install --user --upgrade "$@" 2>/dev/null; then
        return 0
    fi
    # PEP 668 fallback (Ubuntu 24.04+/26.04+, Debian 12+): isolated venv linked into BIN_DIR.
    local venv_dir="${XDG_DATA_HOME:-${HOME}/.local/share}/orbo/self-venv"
    echo "System Python is PEP 668 externally-managed; installing into isolated venv at ${venv_dir}..."
    python3 -m venv "$venv_dir"
    "${venv_dir}/bin/python" -m pip install --upgrade "$@"
    mkdir -p "$BIN_DIR"
    ln -sf "${venv_dir}/bin/orbo" "${BIN_DIR}/orbo"
}

_write_local_wrapper() {
    mkdir -p "$BIN_DIR"
    cat > "${BIN_DIR}/orbo" <<EOF
#!/usr/bin/env bash
PYTHONPATH="${PROJECT_DIR}/src\${PYTHONPATH:+:\$PYTHONPATH}" exec python3 -m orbo "\$@"
EOF
    chmod +x "${BIN_DIR}/orbo"
    echo "Installed launcher wrapper to ${BIN_DIR}/orbo"
}

_ensure_path_hint() {
    case ":${PATH}:" in
        *":${BIN_DIR}:"*) ;;
        *)
            if [[ -x "${BIN_DIR}/orbo" ]]; then
                echo "Adding ${BIN_DIR} to shell PATH via 'orbo path'..."
                "${BIN_DIR}/orbo" path || true
            fi
            ;;
    esac
}

if [[ "$METHOD" == "deb" ]]; then
    if [[ -n "$PROJECT_DIR" ]]; then
        echo "Building native .deb package from ${PROJECT_DIR}..."
        tmp_dist="$(mktemp -d)"
        trap 'rm -rf "$tmp_dist"' EXIT
        python3 "${PROJECT_DIR}/packaging/build_release.py" --out-dir "$tmp_dist" --skip-pyz --skip-python-dist
        deb_file="$(find "$tmp_dist" -maxdepth 1 -name '*.deb' | head -n1)"
    else
        IFS=$'\t' read -r TAG DEB_URL PYZ_URL WHL_URL SUMS_URL < <(_fetch_release_info "$REQ_VERSION")
        if [[ -z "$DEB_URL" ]]; then
            echo "Error: No .deb release asset found for ${REPO} (${REQ_VERSION})." >&2
            exit 1
        fi
        tmp_dist="$(mktemp -d)"
        trap 'rm -rf "$tmp_dist"' EXIT
        deb_file="${tmp_dist}/$(basename "${DEB_URL%%\?*}")"
        echo "Downloading ${DEB_URL}..."
        _download_and_verify "$DEB_URL" "$deb_file" "$SUMS_URL"
    fi
    if [[ "$(id -u)" -eq 0 ]]; then
        apt-get install -y "$deb_file"
    else
        sudo apt-get install -y "$deb_file"
    fi
    echo "Done! Installed system-wide via apt-get. Run 'orbo doctor' to verify."
    exit 0
fi

# Local source checkout mode
if [[ -n "$PROJECT_DIR" && "$METHOD" != "zipapp" ]]; then
    if [[ "$METHOD" == "auto" ]]; then
        if [[ -n "${VIRTUAL_ENV:-}" || -n "${CONDA_PREFIX:-}" ]]; then
            _install_via_pip -e "$PROJECT_DIR"
        elif command -v uv >/dev/null 2>&1; then
            echo "Installing orbo with uv tool install..."
            uv tool install --editable "$PROJECT_DIR" --force
        elif command -v pipx >/dev/null 2>&1; then
            echo "Installing orbo with pipx..."
            pipx install --editable "$PROJECT_DIR" --force
        else
            _write_local_wrapper
        fi
    elif [[ "$METHOD" == "uv" ]]; then
        uv tool install --editable "$PROJECT_DIR" --force
    elif [[ "$METHOD" == "pipx" ]]; then
        pipx install --editable "$PROJECT_DIR" --force
    elif [[ "$METHOD" == "pip" ]]; then
        _install_via_pip "$PROJECT_DIR"
    elif [[ "$METHOD" == "source" ]]; then
        _write_local_wrapper
    else
        echo "Unsupported --method: $METHOD" >&2
        exit 2
    fi
    _ensure_path_hint
    echo "Done! Run 'orbo doctor' to verify your setup."
    exit 0
fi

# Zero-clone remote or zipapp mode
IFS=$'\t' read -r TAG DEB_URL PYZ_URL WHL_URL SUMS_URL < <(_fetch_release_info "$REQ_VERSION")
INSTALL_SPEC="git+${GIT_URL}"
if [[ -n "$TAG" && "$REQ_VERSION" != "latest" && -z "$WHL_URL" ]]; then
    INSTALL_SPEC="git+${GIT_URL}@${TAG}"
fi
if [[ -n "$WHL_URL" ]]; then
    INSTALL_SPEC="$WHL_URL"
fi

if [[ "$METHOD" == "auto" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" || -n "${CONDA_PREFIX:-}" ]]; then
        METHOD="pip"
    elif command -v uv >/dev/null 2>&1; then
        METHOD="uv"
    elif command -v pipx >/dev/null 2>&1; then
        METHOD="pipx"
    elif [[ -n "$PYZ_URL" ]]; then
        METHOD="zipapp"
    else
        METHOD="pip"
    fi
fi

case "$METHOD" in
    uv)
        echo "Installing orbo (${TAG:-latest}) via uv..."
        uv tool install --force --upgrade "$INSTALL_SPEC"
        ;;
    pipx)
        echo "Installing orbo (${TAG:-latest}) via pipx..."
        pipx install --force "$INSTALL_SPEC"
        ;;
    pip)
        echo "Installing orbo (${TAG:-latest}) via pip..."
        _install_via_pip "$INSTALL_SPEC"
        ;;
    zipapp)
        if [[ -z "$PYZ_URL" ]]; then
            if [[ -n "$PROJECT_DIR" ]]; then
                echo "Building local orbo zipapp directly into ${BIN_DIR}/orbo..."
                tmp_pyz="$(mktemp -d)"
                trap 'rm -rf "$tmp_pyz"' EXIT
                python3 "${PROJECT_DIR}/packaging/build_release.py" --out-dir "$tmp_pyz" --skip-deb --skip-python-dist
                pyz_built="$(find "$tmp_pyz" -maxdepth 1 -name '*.pyz' | head -n1)"
                mkdir -p "$BIN_DIR"
                install -m 0755 "$pyz_built" "${BIN_DIR}/orbo"
            else
                echo "Error: No .pyz zipapp asset published on ${REPO} (${REQ_VERSION}); try --method uv|pipx|pip." >&2
                exit 1
            fi
        else
            tmp_pyz="$(mktemp -d)"
            trap 'rm -rf "$tmp_pyz"' EXIT
            pyz_dl="${tmp_pyz}/orbo.pyz"
            echo "Downloading ${PYZ_URL}..."
            _download_and_verify "$PYZ_URL" "$pyz_dl" "$SUMS_URL"
            mkdir -p "$BIN_DIR"
            install -m 0755 "$pyz_dl" "${BIN_DIR}/orbo"
            echo "Installed standalone zipapp to ${BIN_DIR}/orbo"
        fi
        ;;
    *)
        echo "Unsupported --method: $METHOD" >&2
        exit 2
        ;;
esac

_ensure_path_hint
echo "Done! Run 'orbo doctor' to verify your setup."
