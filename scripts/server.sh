#!/usr/bin/env bash
# Run after allocating GPUs and activating the serving environment.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-$REPO_ROOT/benchmarks/configs/baseline.yaml}"
if [[ $# -gt 0 && "$1" != --* ]]; then shift; else CONFIG="$REPO_ROOT/benchmarks/configs/baseline.yaml"; fi
exec python3 "$REPO_ROOT/benchmarks/serve.py" --config "$CONFIG" "$@"
