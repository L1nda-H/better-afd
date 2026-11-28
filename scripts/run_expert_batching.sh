#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 04:30:00
#SBATCH -A m4999
#SBATCH -J afd-expert-batching
#SBATCH -o results/run_expert_batching-%j.out
# Route 2 expert-batching sweep (benchmarks/configs/expert_batching.yaml):
# AFD 2A/2F with dispatch_combine + mla_splits, varying only the FFN wave
# policy. For each system, start the server once, run every workload at its
# rates, stop the server.
#
#   sbatch scripts/run_expert_batching.sh                       # all timing systems
#   sbatch scripts/run_expert_batching.sh a2_f2_eb_wait200      # some systems
#   sbatch -q debug -t 00:30:00 scripts/run_expert_batching.sh --pilot a2_f2_eb_lockstep a2_f2_eb_wait50_stats
#   sbatch scripts/run_expert_batching.sh --repeats 3 --point prefill_heavy:48 --point chat:160 a2_f2_eb_tok1024
#
# Submit from the repo root. Completed points are skipped, so resubmitting
# after a timeout resumes.
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

CONFIG=benchmarks/configs/expert_batching.yaml
ALL_SYSTEMS=(a2_f2_eb_lockstep a2_f2_eb_wait0 a2_f2_eb_wait200 a2_f2_eb_wait1000
             a2_f2_eb_tok1024 a2_f2_eb_tok2048)
# Only when named. wait50 left the default sweep: the stats pilots showed the
# two Attention sources usually arrive 200 us-1 ms apart, so wait50 splits ~97%
# of passes and behaves like wait0. The *_stats systems are diagnostics;
# *_graphs also run waves in CUDA-graph decode (in_graphs: true);
# a2_f2_dc_base is the lockstep reference.
EXTRA_SYSTEMS=(a2_f2_dc_base a2_f2_eb_tok1024_graphs a2_f2_eb_wait200_graphs a2_f2_eb_wait50 a2_f2_eb_wait50_stats a2_f2_eb_wait200_stats a2_f2_eb_wait1000_stats)

# Waves act on eager (prefill/mixed) steps, so prefill_heavy gets a moderate
# and a saturation point (kernel ablation: 48 saturates a2_f2); chat likewise.
# decode_heavy at saturation checks graph decode is unaffected.
declare -A RATES=(
  [prefill_heavy]="16 48"
  [chat]="48 160"
  [decode_heavy]="128"
)
WORKLOADS=(prefill_heavy chat decode_heavy)

umask 002
pilot=0
repeats=()
points=()
systems=()
while [[ $# -gt 0 ]]; do
  arg=$1; shift
  case "$arg" in
    --pilot) pilot=1 ;;
    --repeats) [[ $# -gt 0 ]] || { echo "--repeats needs a count" >&2; exit 2; }; repeats=(--repeats "$1"); shift ;;
    --point) [[ ${1:-} == *:* ]] || { echo "--point needs workload:rate" >&2; exit 2; }; points+=("$1"); shift ;;
    *)
      if [[ " ${ALL_SYSTEMS[*]} ${EXTRA_SYSTEMS[*]} " == *" $arg "* ]]; then systems+=("$arg")
      else echo "Unknown argument: $arg (systems: ${ALL_SYSTEMS[*]} ${EXTRA_SYSTEMS[*]})" >&2; exit 2; fi ;;
  esac
done
# --point workload:rate (repeatable) replaces the default workloads and rates.
if [[ ${#points[@]} -gt 0 ]]; then
  RATES=()
  WORKLOADS=()
  for point in "${points[@]}"; do
    workload=${point%%:*}
    [[ -n "${RATES[$workload]:-}" ]] || WORKLOADS+=("$workload")
    RATES[$workload]="${RATES[$workload]:-} ${point#*:}"
  done
fi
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
    local args=(--config "$CONFIG" --system "$system" --server-pid "$server_pid" --workload "$workload" "${repeats[@]}")
    if [[ $pilot -eq 1 ]]; then
      args+=(--pilot)
    else
      local rates="${RATES[$workload]}"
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
    [[ $pilot -eq 1 ]] && break  # prefill_heavy alone exercises the waves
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
echo "Done: ${systems[*]}. Results: /global/cfs/cdirs/m4999/team11/runs/expert-batching"
