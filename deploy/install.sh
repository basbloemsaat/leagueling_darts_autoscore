#!/bin/sh
# Installs leagueling darts autoscore and its service, or updates them, and (re)starts it.
# Run it as yourself, not as root: it uses sudo where needed. See docs/setup.md.
set -eu
cd "$(dirname "$0")/.."
uv=$(command -v uv) || { echo "uv isn't installed; see docs/setup.md" >&2; exit 1; }

# The exact versions in uv.lock, which "uv tool install" doesn't look at.
versions=$(mktemp)
trap 'rm -f "$versions"' EXIT
"$uv" export --quiet --locked --no-dev --no-emit-project --no-hashes --output-file "$versions"

sudo env UV_TOOL_DIR=/opt/leagueling_darts_autoscore/tools UV_TOOL_BIN_DIR=/opt/leagueling_darts_autoscore/bin \
    UV_PYTHON_INSTALL_DIR=/opt/leagueling_darts_autoscore/python \
    "$uv" tool install --reinstall --managed-python --python 3.12 --constraints "$versions" .

sudo cp deploy/leagueling_darts_autoscore.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable leagueling_darts_autoscore
sudo systemctl restart leagueling_darts_autoscore
echo "Installed the version of $(git log -1 --format=%cd 2>/dev/null || echo 'an unknown date')."
