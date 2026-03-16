#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "Creating .venv..."
  python3.11 -m venv .venv
fi

PYTHON=".venv/bin/python"
PIP=".venv/bin/pip"

if ! "$PYTHON" - <<'PY' >/dev/null 2>&1
import importlib.util
import sys

required = ("numpy", "whisperx")
missing = [name for name in required if importlib.util.find_spec(name) is None]
sys.exit(0 if not missing else 1)
PY
then
  echo "Installing missing server dependencies into .venv..."
  "$PIP" install numpy whisperx
fi

exec "$PYTHON" server.py "$HOST" "$PORT"
