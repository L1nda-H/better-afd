#!/usr/bin/env bash
# Same YAML as server.sh; only this process generates benchmark traffic.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-$REPO_ROOT/benchmarks/configs/baseline.yaml}"
if [[ $# -gt 0 && "$1" != --* ]]; then shift; else CONFIG="$REPO_ROOT/benchmarks/configs/baseline.yaml"; fi
exec python3 "$REPO_ROOT/benchmarks/run_benchmark.py" --config "$CONFIG" "$@"
