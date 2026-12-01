#!/usr/bin/env bash
# Run the named systems sequentially on one four-GPU Perlmutter node.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source env.sh serve
module load cudatoolkit/12.9
unset VLLM_TUNED_CONFIG_FOLDER VLLM_BATCH_INVARIANT
export AFD_PROFILE=0
export AFD_ABLATION_RUN_DIR="${AFD_ABLATION_RUN_DIR:-$PWD/results/component_ablation/${SLURM_JOB_ID:?Run inside a GPU allocation}}"
set -u

config=benchmarks/configs/component_ablation.yaml
run_system() (
    system=$1
    printf 'Starting %s on %s\n' "$system" "$(hostname)"
    python3 benchmarks/serve.py --config "$config" --system "$system" &
    server_pid=$!
    trap 'kill -TERM "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
    for point in 'decode_heavy 128' 'prefill_heavy 48'; do
        read -r workload rate <<< "$point"
        python3 benchmarks/run_benchmark.py --config "$config" --system "$system" \
            --server-pid "$server_pid" --workload "$workload" --request-rate "$rate"
    done
)

if [[ $# -eq 0 ]]; then
    set -- stock_afd dispatch mla mailbox fused tuned_moe
fi
for system in "$@"; do
    run_system "$system"
done
