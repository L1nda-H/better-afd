#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 03:30:00
#SBATCH -A m4999
#SBATCH -J afd-wait-hybrid
#SBATCH -o results/run_dc_wait_hybrid-%j.out
# Three-way FFN schedule comparison on 2A2F (benchmarks/configs/dc_wait_hybrid.yaml):
# dc_pingpong vs expert_batching wait0 vs dc_wait_hybrid. Per system: start the
# server, run the discarded warmup point (chat r64, 1 repeat), a 16-prompt greedy
# output check, then every measured point with the config's repeats.
#
#   sbatch scripts/run_dc_wait_hybrid.sh                 # every system in CONFIG
#   CONFIG=benchmarks/configs/afd_vs_colocated.yaml sbatch scripts/run_dc_wait_hybrid.sh
#   sbatch scripts/run_dc_wait_hybrid.sh a2_f2_hybrid    # some systems
#   sbatch -q debug -t 00:30:00 scripts/run_dc_wait_hybrid.sh --pilot a2_f2_hybrid
# GSM8K=1 also runs scripts/gsm8k_eval.py (8-shot, full test set) after the greedy check.
# Completed points are skipped, so resubmitting after a timeout resumes.
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

CONFIG=${CONFIG:-benchmarks/configs/dc_wait_hybrid.yaml}
# Light load (chat 48), wait0's best case (prefill_heavy 48, saturated), chat at
# and past saturation, and graph decode at saturation.
read -r -a POINTS <<< "${POINTS:-prefill_heavy:48 chat:48 chat:160 chat:256 decode_heavy:128}"
WARMUP=chat:64

umask 002
pilot=0
systems=()
for arg in "$@"; do
  case "$arg" in
    --pilot) pilot=1 ;;
    *) systems+=("$arg") ;;
  esac
done
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run inside a GPU allocation (sbatch or salloc)" >&2; exit 1; }

set +u; source env.sh serve; set -u
set +u; module load cudatoolkit/12.9; set -u
[[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME" ]] || { echo "cudatoolkit/12.9 did not set CUDA_HOME" >&2; exit 1; }
OUT=$(python3 -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))['client']['output_dir'])" "$CONFIG")
mkdir -p "$OUT/greedy" "$OUT/gsm8k"
# Systems default to every entry of the config's systems: section, in order.
read -r -a ALL_SYSTEMS <<< "$(python3 -c "import yaml,sys;print(*yaml.safe_load(open(sys.argv[1]))['systems'])" "$CONFIG")"
for s in "${systems[@]}"; do
  [[ " ${ALL_SYSTEMS[*]} " == *" $s "* ]] || { echo "Unknown system $s" >&2; exit 2; }
done
[[ ${#systems[@]} -gt 0 ]] || systems=("${ALL_SYSTEMS[@]}")

stop_vllm() {
  for _ in $(seq 60); do
    pgrep -u "$USER" -f 'vllm serve|VLLM::' >/dev/null || return 0
    sleep 2
  done
  echo "killing leftover vLLM processes" >&2
  pkill -KILL -u "$USER" -f 'vllm serve|VLLM::' || true
  sleep 5
}

# client <server_pid> <workload:rate> [extra run_benchmark args]
client() {
  local server_pid=$1 point=$2; shift 2
  local args=(--config "$CONFIG" --system "$system" --server-pid "$server_pid"
              --workload "${point%%:*}" --request-rate "${point#*:}" "$@")
  [[ $pilot -eq 1 ]] && args+=(--pilot)
  echo "===== $system / $point $* ($(date))"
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
  wait "$client_pid"
}

run_system() {
  local server_pid status=0 point
  echo "===== $system: starting server ($(date))"
  python3 benchmarks/serve.py --config "$CONFIG" --system "$system" &
  server_pid=$!
  # Warmup is discarded: a few dropped requests there are not fatal, a dead server is.
  client "$server_pid" "$WARMUP" --repeats 1 || echo "===== $system: warmup had failures (ignored)"
  kill -0 "$server_pid" 2>/dev/null || status=1
  if [[ $status -eq 0 ]]; then
    python3 scripts/greedy_check.py --out "$OUT/greedy/$system-$SLURM_JOB_ID.json" || status=1
  fi
  if [[ $status -eq 0 && "${GSM8K:-0}" == 1 ]]; then
    python3 scripts/gsm8k_eval.py --out "$OUT/gsm8k/$system-$SLURM_JOB_ID.json" || status=1
  fi
  if [[ $status -eq 0 && $pilot -eq 0 ]]; then
    for point in "${POINTS[@]}"; do
      client "$server_pid" "$point" || status=1
      kill -0 "$server_pid" 2>/dev/null || { status=1; break; }
    done
  fi
  echo "===== $system: done, status $status ($(date))"
  kill -TERM "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  stop_vllm
  return "$status"
}

failed=()
for system in "${systems[@]}"; do
  run_system || failed+=("$system")
done
shopt -s nullglob
greedy=("$OUT"/greedy/*-"$SLURM_JOB_ID".json)
[[ ${#greedy[@]} -gt 1 ]] && python3 scripts/greedy_check.py --compare "${greedy[@]}"
gsm=("$OUT"/gsm8k/*-"$SLURM_JOB_ID".json)
[[ ${#gsm[@]} -gt 0 ]] && python3 scripts/gsm8k_eval.py --compare "${gsm[@]}"
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "FAILED: ${failed[*]}. Resubmit the same command to retry missing points." >&2
  exit 1
fi
echo "Done: ${systems[*]}. Results: $OUT"
