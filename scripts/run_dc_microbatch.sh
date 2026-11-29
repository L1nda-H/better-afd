#!/usr/bin/env bash
# Run the matched systems on one four-GPU Perlmutter node.
set -eo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source env.sh serve
module load cudatoolkit/12.9
set -u

config=benchmarks/configs/dc_microbatch.yaml
run_system() (
    system=$1
    shift
    python3 benchmarks/serve.py --config "$config" --system "$system" &
    server_pid=$!
    trap 'kill -TERM "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
    python3 benchmarks/run_benchmark.py --config "$config" --system "$system" --server-pid "$server_pid" "$@"
)

run_system dc_microbatch "$@"
run_system dc_baseline "$@"
