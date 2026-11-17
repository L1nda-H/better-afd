#!/usr/bin/env bash
# Run after allocating GPUs and activating the serving environment.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-$REPO_ROOT/benchmarks/configs/baseline.yaml}"
if [[ $# -gt 0 && "$1" != --* ]]; then shift; else CONFIG="$REPO_ROOT/benchmarks/configs/baseline.yaml"; fi
# Opt in with AFD_PROFILE=1; AFD_PROFILE_OUTPUT is an optional report prefix.
PROFILE="${AFD_PROFILE:-0}"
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
REPORT="$(cd -- "$(dirname -- "$REPORT")" && pwd)/$(basename -- "$REPORT")"
export AFD_PROFILE_REPORT_PREFIX="$REPORT"
echo "Nsight report prefix: $REPORT"

# Preserve the existing single-node capture. For explicit multinode placement,
# serve.py instead wraps each remote role process with nsys on its worker node.
PROFILE_MODE=$(AFD_PROFILE=0 python3 "$REPO_ROOT/benchmarks/serve.py" \
  --config "$CONFIG" "$@" --profile-mode)
trap ':' INT
STATUS=0
if [[ "$PROFILE_MODE" == workers ]]; then
  PROFILE_COMMAND=(python3 "$REPO_ROOT/benchmarks/serve.py" --config "$CONFIG" "$@")
elif [[ "$PROFILE_MODE" == launcher ]]; then
  PROFILE_COMMAND=(nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
    --trace-fork-before-exec=true --output="$REPORT"
    python3 "$REPO_ROOT/benchmarks/serve.py" --config "$CONFIG" "$@")
else
  echo "Unknown profiling mode: $PROFILE_MODE" >&2
  exit 2
fi
if "${PROFILE_COMMAND[@]}"; then
  STATUS=0
else
  STATUS=$?
fi
trap - INT

shopt -s nullglob
REPORTS=()
[[ -f "$REPORT.nsys-rep" ]] && REPORTS+=("$REPORT.nsys-rep")
for ROLE_REPORT in "$REPORT"-*.nsys-rep; do
  REPORTS+=("$ROLE_REPORT")
done
if [[ ${#REPORTS[@]} -eq 0 ]]; then
  echo "No Nsight reports produced for prefix $REPORT" >&2
  if [[ "$STATUS" == 0 ]]; then STATUS=1; fi
else
  for ROLE_REPORT in "${REPORTS[@]}"; do
    SQLITE="${ROLE_REPORT%.nsys-rep}.sqlite"
    if nsys export --type=sqlite --output="$SQLITE" "$ROLE_REPORT"; then
      echo "CCL-Bench SQLite export: $SQLITE"
    else
      echo "SQLite export failed; raw report retained at $ROLE_REPORT" >&2
      if [[ "$STATUS" == 0 ]]; then STATUS=1; fi
    fi
  done
fi
exit "$STATUS"
