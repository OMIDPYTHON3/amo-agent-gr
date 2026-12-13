#!/usr/bin/env bash
# Update the checkout and the local virtualenv without touching global config.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Pulling latest source =="
git pull --ff-only

echo "== Updating dependencies =="
if [ -x .venv/bin/python ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
pip install -e .

echo "== Verifying =="
python main.py doctor

echo
echo "Updated. Runtime data in your data directory was not touched."
