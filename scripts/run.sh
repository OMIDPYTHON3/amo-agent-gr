#!/usr/bin/env bash
# Run amo-agent-gr from the project checkout, using .venv when present.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -x .venv/bin/python ]; then
  exec .venv/bin/python main.py "$@"
fi
exec python3 main.py "$@"
