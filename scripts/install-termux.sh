#!/usr/bin/env bash
# Install amo-agent-gr in Termux (or any Linux with Python 3.12+).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -n "${TERMUX_VERSION:-}" ] || [ -d /data/data/com.termux/files/usr ]; then
  echo "== Termux detected =="
  command -v pkg >/dev/null 2>&1 && pkg update -y || true
  command -v pkg >/dev/null 2>&1 && pkg install -y python git clang rust libffi openssl || true
fi

command -v python3 >/dev/null 2>&1 || { echo "python3 is required" >&2; exit 1; }
PYTHON=python3
if [ -x .venv/bin/python ]; then
  echo "== Reusing .venv =="
else
  echo "== Creating .venv =="
  "$PYTHON" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e .

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example (fill in your keys)."
fi

python main.py config init
echo
echo "Installed. Start with:"
echo "  source .venv/bin/activate"
echo "  amo-agent-gr            # TUI"
echo "  amo-agent-gr --help     # CLI"
