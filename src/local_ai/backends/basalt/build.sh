#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/../versions.env"

BASALT_URL="https://github.com/jesdga95/basalt/releases/download/${BASALT_VERSION}/basalt-${BASALT_VERSION}-linux-x64.tar.gz"

BASALT_DIR="$1"
ENGINE="$BASALT_DIR/bin/basalt"
SERVER="$BASALT_DIR/serve/server.py"
SERVE_PYTHON="$BASALT_DIR/.venv/bin/python"
if [[ -x "$ENGINE" && -f "$SERVER" && -x "$SERVE_PYTHON" ]]; then
  exit 0
fi
for tool in curl tar sha256sum uv; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    printf 'Missing %s, required to provision Basalt.\n' "$tool" >&2
    exit 127
  fi
done

if [[ ! -x "$ENGINE" || ! -f "$SERVER" ]]; then
  printf 'Fetching Basalt %s...\n' "$BASALT_VERSION"
  archive=$(mktemp)
  trap 'rm -f "$archive"' EXIT
  curl -fL --retry 5 --retry-delay 2 --connect-timeout 15 "$BASALT_URL" -o "$archive"
  printf '%s  %s\n' "$BASALT_SHA256" "$archive" | sha256sum -c -
  mkdir -p "$BASALT_DIR"
  tar -xzf "$archive" --strip-components=1 -C "$BASALT_DIR"
  rm -f "$archive"
  trap - EXIT
fi

if [[ ! -x "$SERVE_PYTHON" ]]; then
  printf 'Preparing the server environment...\n'
  uv venv --python 3.12 --allow-existing "$BASALT_DIR/.venv"
  uv pip install --python "$SERVE_PYTHON" -r "$BASALT_DIR/requirements.txt"
fi
