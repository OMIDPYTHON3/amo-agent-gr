#!/usr/bin/env bash
# Environment diagnostics for Termux/Linux.
set -uo pipefail
cd "$(dirname "$0")/.."

echo "== system =="
uname -a
python3 --version || true
echo "TERM=${TERM:-unset}  LANG=${LANG:-unset}  PREFIX=${PREFIX:-unset}"

echo
echo "== paths =="
./scripts/run.sh config paths || true

echo
echo "== doctor =="
./scripts/run.sh doctor
status=$?
echo
if [ "$status" -eq 0 ]; then
  echo "Diagnostics passed."
else
  echo "Diagnostics reported failures (see above)."
fi
exit "$status"
