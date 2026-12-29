#!/bin/sh
# Installs leagueling darts autoscore and its service, or updates them, and (re)starts it.
# Run it as yourself, not as root: it uses sudo where needed. See docs/setup.md.
set -eu

usage() {
    cat <<'EOF'
Usage: deploy/install.sh [--board-id GUID | --new-board-id]

The first time, the Board gets a new Board ID. After that it keeps the one it
has, unless you ask for another:
  --board-id GUID   use this Board ID, such as that of a computer this one replaces
  --new-board-id    make a new Board ID
EOF
}
wrong() { echo "$1" >&2; usage >&2; exit 2; }

make_id() { cat /proc/sys/kernel/random/uuid; }

board_id=
while [ $# -gt 0 ]; do
    case $1 in
        --board-id | --board-id=*)
            [ -z "$board_id" ] || wrong "give only one Board ID"
            if [ "$1" = --board-id ]; then
                [ $# -ge 2 ] || wrong "--board-id needs a GUID"
                shift
            fi
            board_id=$(printf '%s' "${1#--board-id=}" | tr 'A-F' 'a-f')
            hex='[0-9a-f]'
            printf '%s\n' "$board_id" | grep -Eqx "$hex{8}-$hex{4}-$hex{4}-$hex{4}-$hex{12}" ||
                wrong "not a GUID: '$board_id'" ;;
        --new-board-id)
            [ -z "$board_id" ] || wrong "give only one Board ID"
            board_id=$(make_id) ;;
        -h | --help) usage; exit ;;
        *) wrong "unknown option: $1" ;;
    esac
    shift
done

cd "$(dirname "$0")/.."
uv=$(command -v uv) || { echo "uv isn't installed; see docs/setup.md" >&2; exit 1; }

# The exact versions in uv.lock, which "uv tool install" doesn't look at.
versions=$(mktemp)
new_id=$(mktemp)
trap 'rm -f "$versions" "$new_id"' EXIT
"$uv" export --quiet --locked --no-dev --no-emit-project --no-hashes --output-file "$versions"

sudo env UV_TOOL_DIR=/opt/leagueling_darts_autoscore/tools UV_TOOL_BIN_DIR=/opt/leagueling_darts_autoscore/bin \
    UV_PYTHON_INSTALL_DIR=/opt/leagueling_darts_autoscore/python \
    "$uv" tool install --reinstall --managed-python --python 3.12 --constraints "$versions" .

# The Board ID is kept in /etc, where the service can read it but not change it.
id_file=/etc/leagueling_darts_autoscore/board-id
old_id=
if sudo test -e "$id_file"; then
    old_id=$(sudo cat "$id_file")
fi
if [ -z "$board_id" ] && [ -z "$old_id" ]; then
    board_id=$(make_id)
fi
if [ -n "$board_id" ] && [ "$board_id" != "$old_id" ]; then
    echo "$board_id" > "$new_id"
    sudo install -D -m 644 "$new_id" "$id_file"
fi

sudo cp deploy/leagueling_darts_autoscore.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable leagueling_darts_autoscore
sudo systemctl restart leagueling_darts_autoscore
echo "Installed the version of $(git log -1 --format=%cd 2>/dev/null || echo 'an unknown date')."
if [ -z "$board_id" ] || [ "$board_id" = "$old_id" ]; then
    echo "The Board ID is still $old_id."
elif [ -n "$old_id" ]; then
    echo "The Board ID is now $board_id; it was $old_id."
else
    echo "The Board ID is $board_id."
fi
