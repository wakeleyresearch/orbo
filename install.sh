#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if command -v uv >/dev/null 2>&1; then
    echo "Installing orbo with uv tool install..."
    uv tool install --editable "$PROJECT_DIR" --force
elif command -v pipx >/dev/null 2>&1; then
    echo "Installing orbo with pipx..."
    pipx install --editable "$PROJECT_DIR" --force
else
    BIN_DIR="${HOME}/.local/bin"
    mkdir -p "$BIN_DIR"
    cat > "${BIN_DIR}/orbo" <<EOF
#!/usr/bin/env bash
PYTHONPATH="${PROJECT_DIR}/src\${PYTHONPATH:+:\$PYTHONPATH}" exec python3 -m orbo "\$@"
EOF
    chmod +x "${BIN_DIR}/orbo"
    echo "Installed launcher wrapper to ${BIN_DIR}/orbo"
fi

echo "Done! Run 'orbo doctor' to verify your setup."
