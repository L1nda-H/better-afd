#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 04:00:00
#SBATCH -A m4999
#SBATCH -J afd-ffn-split
#SBATCH -o results/run_ffn_split-%j.out
# FFN ratio sweep (benchmarks/configs/ffn_split.yaml): for each split, start
# the server once, run every workload at its own rates, stop the server.
#
#   sbatch scripts/run_ffn_split.sh                    # a1_f3 a2_f2 a3_f1
#   sbatch scripts/run_ffn_split.sh a3_f1              # some splits
#   sbatch -q debug -t 00:30:00 scripts/run_ffn_split.sh --pilot
#   bash scripts/run_ffn_split.sh a1_f3                # inside an salloc shell
#
# Submit from the repo root. Completed points are skipped, so resubmitting
# after a timeout resumes.
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

CONFIG=benchmarks/configs/ffn_split.yaml
ALL_SYSTEMS=(a1_f3 a2_f2 a3_f1)

# Rates per workload, from the 2/2 baseline (runs/baseline/afd_a2_f2_*, n=2000):
#   prefill_heavy saturates between 16 and 32 req/s (plateau 18.6 stock,
#     22.6 DBO, 30.6 colocated), so 48 is past the knee for every system.
#   chat still gains 7% from 96 to 128 (TTFT p50 1.5 s at 128): add 160 in
#     case a split has more headroom.
#   decode_heavy plateaus at about 35 req/s by 96 to 128, where ~1000
#     requests are in flight against the 1024-sequence cap.
declare -A RATES=(
  [chat]="16 32 48 64 96 128 160"
  [prefill_heavy]="8 16 24 32 48"
  [decode_heavy]="16 32 48 64 96 128"
)
WORKLOADS=(chat prefill_heavy decode_heavy)

umask 002
pilot=0
systems=()
for arg in "$@"; do
  case "$arg" in
    --pilot) pilot=1 ;;
    a1_f3|a2_f2|a3_f1) systems+=("$arg") ;;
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
      for rate in ${RATES[$workload]}; do args+=(--request-rate "$rate"); done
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
echo "Done: ${systems[*]}. Results: /global/cfs/cdirs/m4999/team11/runs/ffn-split"
