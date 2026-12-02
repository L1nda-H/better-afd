#!/usr/bin/env bash
#SBATCH -N 2
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 04:00:00
#SBATCH -A m4999
#SBATCH -J afd-multinode-ablation
#SBATCH -o results/run_multinode_ablation-%j.out
# What crossing the network costs AFD, in one two-node allocation. Every system
# in benchmarks/configs/multinode_ablation.yaml runs in turn, each one-node
# control (on the batch node, all four GPUs) right before its two-node twin
# (2 Attention GPUs on node 0, 2 FFN GPUs on node 1): server up,
# decode_heavy@16, decode_heavy@128 and prefill_heavy@48 x 2 repeats, server
# down. Then scripts/ablation_matrix.py writes ablation_matrix.{csv,md}.
#
#   sbatch scripts/run_multinode_ablation.sh                       # all systems
#   sbatch scripts/run_multinode_ablation.sh stock_afd stock_afd_2node
#   AFD_MULTINODE_RUN_DIR=results/multinode_ablation/<old job> sbatch scripts/run_multinode_ablation.sh
#                                                                  # resume: finished cases are skipped
#
# Submit from the repo root. A system whose server or client fails is logged
# and the sweep moves on; the matrix lists what is missing.
set -eo pipefail
cd -- "${SLURM_SUBMIT_DIR:-$(dirname -- "${BASH_SOURCE[0]}")/..}"
source env.sh serve
module load cudatoolkit/12.9
unset VLLM_TUNED_CONFIG_FOLDER VLLM_BATCH_INVARIANT
export AFD_PROFILE=0
export AFD_MULTINODE_RUN_DIR="${AFD_MULTINODE_RUN_DIR:-$PWD/results/multinode_ablation/${SLURM_JOB_ID:?Run inside a GPU allocation}}"
set -u
(( SLURM_JOB_NUM_NODES >= 2 )) || { echo "Needs a two-node allocation" >&2; exit 2; }
echo "Nodes: $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')"

config=benchmarks/configs/multinode_ablation.yaml
run_system() (
    system=$1
    printf '%s Starting %s on %s\n' "$(date +%T)" "$system" "$(hostname)"
    python3 benchmarks/serve.py --config "$config" --system "$system" &
    server_pid=$!
    trap 'kill -TERM "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
    # Called under ||, where set -e is off: track failures by hand.
    rc=0
    for point in 'decode_heavy 16' 'decode_heavy 128' 'prefill_heavy 48'; do
        read -r workload rate <<< "$point"
        python3 benchmarks/run_benchmark.py --config "$config" --system "$system" \
            --server-pid "$server_pid" --workload "$workload" --request-rate "$rate" || rc=1
    done
    exit "$rc"
)

if [[ $# -eq 0 ]]; then
    set -- stock_afd stock_afd_2node afd_dbo afd_dbo_2node mla_only mla_only_2node
fi
failed=()
for system in "$@"; do
    run_system "$system" || { echo "FAILED: $system (continuing)"; failed+=("$system"); }
done

python3 scripts/ablation_matrix.py "$AFD_MULTINODE_RUN_DIR"
if (( ${#failed[@]} )); then
    echo "Failed systems: ${failed[*]}"
    exit 1
fi
