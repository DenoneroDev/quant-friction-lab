#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -x "$ROOT_DIR/.venv/bin/streamlit" ]]; then
  echo "Fehler: .venv nicht gefunden. Bitte zuerst Setup ausführen (siehe README.md)." >&2
  exit 1
fi

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT_DIR/.venv/bin/streamlit" run ui/app.py "$@"
