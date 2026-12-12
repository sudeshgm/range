#!/usr/bin/env bash
# One entry point for running the pending Range laps on your own T4 / A100. See RUN_LOCAL.md.
#   bash gpu_jobs/mars-three/run_all_local.sh setup | plan | run | status   [options, --help]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
STATE="${RANGE_LOCAL_HOME:-$REPO/.local-run}"
if [ -n "${RANGE_PYTHON:-}" ]; then
  PY="$RANGE_PYTHON"
elif [ -x "$STATE/venv/bin/python" ]; then
  PY="$STATE/venv/bin/python"
else
  PY="$(command -v python3)"
fi
exec "$PY" "$HERE/run_all_local.py" "$@"
