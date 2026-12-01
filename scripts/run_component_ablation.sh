#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 03:00:00
#SBATCH -A m4999
#SBATCH -J afd-component-ablation
#SBATCH -o results/run_component_ablation-%j.out
# The whole ablation matrix in one allocation: every system in
# benchmarks/configs/component_ablation.yaml runs sequentially on the same node
# (server up, decode_heavy@128 and prefill_heavy@48 x 2 repeats, server down),
# then scripts/ablation_matrix.py writes ablation_matrix.{csv,md} into the run
# directory.
#
#   sbatch scripts/run_component_ablation.sh                  # all systems
#   sbatch scripts/run_component_ablation.sh mla eb_wait0     # some systems
#   sbatch scripts/run_component_ablation.sh leave_one_out    # pingpong, tuned_moe and
#                                                             # the three pingpong_no_* systems
#   sbatch scripts/run_component_ablation.sh head_to_head     # mla, eb_wait0, eb_wait0_tuned,
#                                                             # fused, tuned_moe, pingpong
#   AFD_ABLATION_RUN_DIR=results/component_ablation/<old job> sbatch scripts/run_component_ablation.sh
#                                                             # resume: finished cases are skipped
#
# Submit from the repo root. A system whose server or client fails is logged
# and the sweep moves on; the matrix lists what is missing.
set -eo pipefail
cd -- "${SLURM_SUBMIT_DIR:-$(dirname -- "${BASH_SOURCE[0]}")/..}"
source env.sh serve
module load cudatoolkit/12.9
unset VLLM_TUNED_CONFIG_FOLDER VLLM_BATCH_INVARIANT
export AFD_PROFILE=0
export AFD_ABLATION_RUN_DIR="${AFD_ABLATION_RUN_DIR:-$PWD/results/component_ablation/${SLURM_JOB_ID:?Run inside a GPU allocation}}"
set -u

config=benchmarks/configs/component_ablation.yaml
run_system() (
    system=$1
    printf '%s Starting %s on %s\n' "$(date +%T)" "$system" "$(hostname)"
    python3 benchmarks/serve.py --config "$config" --system "$system" &
    server_pid=$!
    trap 'kill -TERM "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
    # Called under ||, where set -e is off: track failures by hand.
    rc=0
    for point in 'decode_heavy 128' 'prefill_heavy 48'; do
        read -r workload rate <<< "$point"
        python3 benchmarks/run_benchmark.py --config "$config" --system "$system" \
            --server-pid "$server_pid" --workload "$workload" --request-rate "$rate" || rc=1
    done
    exit "$rc"
)

if [[ $# -eq 0 ]]; then
    set -- stock_afd dispatch mla mailbox fused tuned_moe pingpong eb_wait0
elif [[ $# -eq 1 && $1 == leave_one_out ]]; then
    set -- pingpong tuned_moe pingpong_no_mla pingpong_no_fused pingpong_untuned
elif [[ $# -eq 1 && $1 == head_to_head ]]; then
    set -- mla eb_wait0 eb_wait0_tuned fused tuned_moe pingpong
fi
failed=()
for system in "$@"; do
    run_system "$system" || { echo "FAILED: $system (continuing)"; failed+=("$system"); }
done

python3 scripts/ablation_matrix.py "$AFD_ABLATION_RUN_DIR"
if (( ${#failed[@]} )); then
    echo "Failed systems: ${failed[*]}"
    exit 1
fi
