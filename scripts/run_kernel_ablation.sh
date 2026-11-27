#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 02:30:00
#SBATCH -A m4999
#SBATCH -J afd-kernel-ablation
#SBATCH -o results/run_kernel_ablation-%j.out
# Kernel-tuning ablation (benchmarks/configs/kernel_tuning.yaml): colocated and
# AFD 2A/2F, each with vLLM-default kernels, tuned fused-MoE tiles, the
# batch-aware MLA split count, and both. For each system, start the server
# once, run every workload at its rates, stop the server.
#
#   sbatch scripts/run_kernel_ablation.sh                 # all 8, saturation points only
#   sbatch scripts/run_kernel_ablation.sh --latency       # also one moderate-load point each
#   sbatch scripts/run_kernel_ablation.sh afd afd_both    # some systems
#   sbatch -q debug -t 00:30:00 scripts/run_kernel_ablation.sh --pilot colocated_both afd_both
#
# Submit from the repo root. Completed points are skipped, so resubmitting
# after a timeout resumes.
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

CONFIG=benchmarks/configs/kernel_tuning.yaml
ALL_SYSTEMS=(colocated colocated_moe colocated_splits colocated_both afd afd_moe afd_splits afd_both)

# Saturation points from the existing sweeps (runs/baseline colocated,
# runs/ffn-split a2_f2): every system is past its knee here, so these measure
# peak throughput. --latency adds a moderate load where AFD 2/2 still meets
# the interactive SLO and colocated does not (TPOT is where splits matter).
declare -A RATES=(
  [chat]="160"
  [prefill_heavy]="48"
  [decode_heavy]="128"
)
declare -A LATENCY_RATES=(
  [chat]="48"
  [prefill_heavy]=""
  [decode_heavy]="32"
)
WORKLOADS=(chat prefill_heavy decode_heavy)

umask 002
pilot=0
latency=0
systems=()
for arg in "$@"; do
  case "$arg" in
    --pilot) pilot=1 ;;
    --latency) latency=1 ;;
    colocated|colocated_moe|colocated_splits|colocated_both|afd|afd_moe|afd_splits|afd_both) systems+=("$arg") ;;
    *) echo "Unknown argument: $arg (systems: ${ALL_SYSTEMS[*]})" >&2; exit 2 ;;
  esac
done
[[ ${#systems[@]} -gt 0 ]] || systems=("${ALL_SYSTEMS[@]}")
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run inside a GPU allocation (sbatch or salloc)" >&2; exit 1; }

set +u; source env.sh serve; set -u
set +u; module load cudatoolkit/12.9; set -u
[[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME" ]] || { echo "cudatoolkit/12.9 did not set CUDA_HOME" >&2; exit 1; }

stop_vllm() {
  for _ in $(seq 60); do
    pgrep -u "$USER" -f 'vllm serve|VLLM::' >/dev/null || return 0
    sleep 2
  done
  echo "killing leftover vLLM processes" >&2
  pkill -KILL -u "$USER" -f 'vllm serve|VLLM::' || true
  sleep 5
}

run_system() {
  local system=$1 server_pid status=0 workload rate
  echo "===== $system: starting server ($(date))"
  python3 benchmarks/serve.py --config "$CONFIG" --system "$system" &
  server_pid=$!
  for workload in "${WORKLOADS[@]}"; do
    local args=(--config "$CONFIG" --system "$system" --server-pid "$server_pid" --workload "$workload")
    if [[ $pilot -eq 1 ]]; then
      args+=(--pilot)
    else
      local rates="${RATES[$workload]}"
      [[ $latency -eq 1 ]] && rates="${LATENCY_RATES[$workload]} $rates"
      for rate in $rates; do args+=(--request-rate "$rate"); done
    fi
    echo "===== $system / $workload: rates ${RATES[$workload]} ($(date))"
    python3 benchmarks/run_benchmark.py "${args[@]}" &
    local client_pid=$!
    while kill -0 "$client_pid" 2>/dev/null; do
      if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "===== $system: server exited early; see the server/ logs" >&2
        kill -TERM "$client_pid" 2>/dev/null || true
        break
      fi
      sleep 5
    done
    wait "$client_pid" || status=1
    kill -0 "$server_pid" 2>/dev/null || { status=1; break; }
    [[ $pilot -eq 1 ]] && break  # one workload is enough to smoke-test a split
  done
  echo "===== $system: done, status $status ($(date))"
  kill -TERM "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  stop_vllm
  return "$status"
}

failed=()
for system in "${systems[@]}"; do
  run_system "$system" || failed+=("$system")
done
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "FAILED: ${failed[*]}. Resubmit the same command to retry missing points." >&2
  exit 1
fi
echo "Done: ${systems[*]}. Results: /global/cfs/cdirs/m4999/team11/runs/kernel-tuning"
