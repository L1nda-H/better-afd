#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 06:00:00
#SBATCH -A m4999
#SBATCH -J afd-baseline
#SBATCH -o results/run_baseline-%j.out
# Run baseline systems on one 4-GPU node: for each system in
# benchmarks/configs/baseline.yaml, start the server, run every point, stop
# the server. Results go to client.output_dir (the team's shared folder).
# Comparing systems is a separate step: scripts/compare_baseline.sh.
#
#   sbatch -t 03:00:00 scripts/run_baseline.sh afd afd_dbo   # some systems
#   sbatch scripts/run_baseline.sh                           # all three (about 4 h)
#   bash scripts/run_baseline.sh afd                         # inside an salloc shell
#   sbatch -q debug -t 00:30:00 scripts/run_baseline.sh --pilot
#                                                            # 5 requests per system
#
# Submit from the repo root (Slurm writes the job log under results/).
# Completed points are skipped, so rerunning after a timeout resumes.
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
# BASELINE_CONFIG overrides the spec, for testing the scripts on a small config.
CONFIG=${BASELINE_CONFIG:-benchmarks/configs/baseline.yaml}
ALL_SYSTEMS=(colocated afd afd_dbo)
# Files in the shared folder stay writable by the whole team.
umask 002

pilot=()
systems=()
for arg in "$@"; do
  case "$arg" in
    --pilot) pilot=(--pilot) ;;
    colocated|afd|afd_dbo) systems+=("$arg") ;;
    *) echo "Unknown argument: $arg (systems: ${ALL_SYSTEMS[*]})" >&2; exit 2 ;;
  esac
done
[[ ${#systems[@]} -gt 0 ]] || systems=("${ALL_SYSTEMS[@]}")
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run inside a GPU allocation (sbatch or salloc)" >&2; exit 1; }

# Must run before `set -u` sees conda's unset variables.
set +u; source env.sh serve; set -u
# DBO's CUDA-graph capture JIT-compiles DeepGEMM kernels, which needs
# CUDA_HOME. 12.9 matches the vLLM wheel (cu129). Without it, afd_dbo fails
# at startup with "not home_path.empty()".
set +u; module load cudatoolkit/12.9; set -u
[[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME" ]] || { echo "cudatoolkit/12.9 did not set CUDA_HOME" >&2; exit 1; }

run_system() {
  local system=$1 server_pid client_pid status
  echo "===== $system: starting server ($(date))"
  python3 benchmarks/serve.py --config "$CONFIG" --system "$system" &
  server_pid=$!
  # Wait for this server's manifest before checking model readiness. An old
  # manifest from an earlier run must not satisfy the startup wait.
  python3 benchmarks/run_benchmark.py --config "$CONFIG" --system "$system" \
    --server-pid "$server_pid" ${pilot[@]+"${pilot[@]}"} &
  client_pid=$!
  # Stop the client at once if the server dies (e.g. a startup crash) instead
  # of letting it wait out the ready timeout.
  while kill -0 "$client_pid" 2>/dev/null; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "===== $system: server exited early; see the server/ logs printed above" >&2
      kill -TERM "$client_pid" 2>/dev/null || true
      break
    fi
    sleep 5
  done
  set +e
  wait "$client_pid"
  status=$?
  set -e
  echo "===== $system: client exit $status ($(date))"
  kill -TERM "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  # Let every vLLM process (API servers, engines, workers) exit and free its
  # GPU memory and ports before the next system starts.
  for _ in $(seq 60); do
    pgrep -u "$USER" -f 'vllm serve|VLLM::' >/dev/null || break
    sleep 2
  done
  if pgrep -u "$USER" -f 'vllm serve|VLLM::' >/dev/null; then
    echo "===== $system: killing leftover vLLM processes" >&2
    pkill -KILL -u "$USER" -f 'vllm serve|VLLM::' || true
    sleep 5
  fi
  return "$status"
}

failed=()
for system in "${systems[@]}"; do
  run_system "$system" || failed+=("$system")
done
if [[ ${#pilot[@]} -gt 0 ]]; then
  [[ ${#failed[@]} -eq 0 ]] || { echo "Pilot FAILED for: ${failed[*]}" >&2; exit 1; }
  echo "Pilot passed for: ${systems[*]}"
  exit 0
fi
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Some points failed for: ${failed[*]}. Resubmit the same command to retry them." >&2
  exit 1
fi
echo "Done: ${systems[*]}. Next: bash scripts/collect_results.sh ${systems[*]}"
