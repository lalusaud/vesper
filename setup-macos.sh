#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 was not found. Install it with: brew install python" >&2
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "FFmpeg was not found. Install it with: brew install ffmpeg" >&2
  exit 1
fi
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "Node.js 22+ and npm are required for the desktop UI. Install Node.js, then rerun this script." >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[test]'
npm install

cat <<'EOF'

Setup complete. Start the app with:
  npm run dev

For the legacy PySide6 interface:
  .venv/bin/vesper

Or activate the Python environment first:
  source .venv/bin/activate
  vesper
EOF
