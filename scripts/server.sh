#!/usr/bin/env bash
# Run after allocating GPUs and activating the serving environment.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-$REPO_ROOT/benchmarks/configs/baseline.yaml}"
if [[ $# -gt 0 && "$1" != --* ]]; then shift; else CONFIG="$REPO_ROOT/benchmarks/configs/baseline.yaml"; fi
# Opt in with AFD_PROFILE=1; AFD_PROFILE_OUTPUT is an optional report prefix.
# A dry run must never start the profiler or create artifacts.
PROFILE="${AFD_PROFILE:-0}"
for arg in "$@"; do
  if [[ "$arg" == --dry-run ]]; then PROFILE=0; fi
done
if [[ "$PROFILE" == 0 ]]; then
  exec python3 "$REPO_ROOT/benchmarks/serve.py" --config "$CONFIG" "$@"
elif [[ "$PROFILE" != 1 ]]; then
  echo "AFD_PROFILE must be 0 or 1" >&2
  exit 2
fi
if ! command -v nsys >/dev/null 2>&1; then
  echo "Profiling requires nsys; load the site's Nsight Systems module first." >&2
  exit 127
fi

CONFIG_NAME="$(basename -- "$CONFIG")"
REPORT="${AFD_PROFILE_OUTPUT:-${AFD_WORK:-$REPO_ROOT/results}/profiles/${CONFIG_NAME%.*}-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
mkdir -p -- "$(dirname -- "$REPORT")"
echo "Nsight report prefix: $REPORT"

# Keep this shell alive after Ctrl-C so it can export the finalized report.
# The foreground profiler and serving process tree also receive Ctrl-C.
trap ':' INT
STATUS=0
if nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --trace-fork-before-exec=true --output="$REPORT" \
    python3 "$REPO_ROOT/benchmarks/serve.py" --config "$CONFIG" "$@"; then
  STATUS=0
else
  STATUS=$?
fi
trap - INT

if [[ -f "$REPORT.nsys-rep" ]]; then
  if nsys export --type=sqlite --output="$REPORT.sqlite" "$REPORT.nsys-rep"; then
    echo "CCL-Bench SQLite export: $REPORT.sqlite"
  else
    echo "SQLite export failed; raw report retained at $REPORT.nsys-rep" >&2
    if [[ "$STATUS" == 0 ]]; then STATUS=1; fi
  fi
else
  echo "No Nsight report produced at $REPORT.nsys-rep; skipping export." >&2
  if [[ "$STATUS" == 0 ]]; then STATUS=1; fi
fi
exit "$STATUS"
