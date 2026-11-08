#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 06:00:00
#SBATCH -A m4999
#SBATCH -J afd-baseline
#SBATCH -o results/run_baseline-%j.out
# Run the matched baseline end to end on one 4-GPU node: for each system in
# benchmarks/configs/baseline.yaml, start the server, run every case, stop the
# server; then write the comparison to results/comparison/.
#
#   sbatch scripts/run_baseline.sh                 # all three systems (about 4 h)
#   sbatch scripts/run_baseline.sh afd_dbo         # only some systems
#   bash scripts/run_baseline.sh                   # same, inside an salloc shell
#   sbatch -q debug -t 00:30:00 scripts/run_baseline.sh --pilot
#                                                  # 5 requests per system, setup check
#   bash scripts/run_baseline.sh --compare-only    # just redo the comparison
#
# Submit from the repo root (Slurm writes the log under results/). Completed
# cases are skipped, so rerunning after a timeout resumes where it stopped.
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
CONFIG=benchmarks/configs/baseline.yaml
ALL_SYSTEMS=(colocated afd afd_dbo)

compare_only=false
pilot=()
systems=()
for arg in "$@"; do
  case "$arg" in
    --compare-only) compare_only=true ;;
    --pilot) pilot=(--pilot) ;;
    colocated|afd|afd_dbo) systems+=("$arg") ;;
    *) echo "Unknown argument: $arg (systems: ${ALL_SYSTEMS[*]})" >&2; exit 2 ;;
  esac
done
[[ ${#systems[@]} -gt 0 ]] || systems=("${ALL_SYSTEMS[@]}")

# Must run before `set -u` sees conda's unset variables.
set +u; source env.sh serve; set -u
if ! $compare_only; then
  # DBO's CUDA-graph capture JIT-compiles DeepGEMM kernels, which needs
  # CUDA_HOME. 12.9 matches the vLLM wheel (cu129). Without it, afd_dbo fails
  # at startup with "not home_path.empty()".
  set +u; module load cudatoolkit/12.9; set -u
  [[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME" ]] || { echo "cudatoolkit/12.9 did not set CUDA_HOME" >&2; exit 1; }
fi

experiment_dir() {
  python3 - "$CONFIG" "$1" <<'EOF'
import sys
sys.path.insert(0, "benchmarks")
from configuration import load_config, server_state_path
print(server_state_path(load_config(sys.argv[1], sys.argv[2])).parents[1])
EOF
}

run_system() {
  local system=$1 server_pid client_pid status
  echo "===== $system: starting server ($(date))"
  python3 benchmarks/serve.py --config "$CONFIG" --system "$system" &
  server_pid=$!
  # The client waits up to client.ready_timeout_s for the server to load.
  python3 benchmarks/run_benchmark.py --config "$CONFIG" --system "$system" ${pilot[@]+"${pilot[@]}"} &
  client_pid=$!
  # Stop the client at once if the server dies (e.g. a startup crash) instead
  # of letting it wait out the ready timeout.
  while kill -0 "$client_pid" 2>/dev/null; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "===== $system: server exited early; see its logs under results/*/server/" >&2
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

if ! $compare_only; then
  [[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run inside a GPU allocation (sbatch or salloc)" >&2; exit 1; }
  failed=()
  for system in "${systems[@]}"; do
    run_system "$system" || failed+=("$system")
  done
  [[ ${#failed[@]} -eq 0 ]] || echo "WARNING: some cases failed for: ${failed[*]} (see logs above)" >&2
  if [[ ${#pilot[@]} -gt 0 ]]; then
    [[ ${#failed[@]} -eq 0 ]] && echo "Pilot passed for: ${systems[*]}" || { echo "Pilot FAILED for: ${failed[*]}" >&2; exit 1; }
    exit 0
  fi
fi

colocated=$(experiment_dir colocated)
afd=$(experiment_dir afd)
afd_dbo=$(experiment_dir afd_dbo)
out=results/comparison
num_requests=$(python3 -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['num_requests'])")
# Compare only once every system has full-size results (pilot cases don't count).
missing=()
for system in colocated afd afd_dbo; do
  dir=$(experiment_dir "$system")
  compgen -G "$dir/*_n${num_requests}_*/summary.json" >/dev/null || missing+=("$system")
done
if [[ ${#missing[@]} -gt 0 ]]; then
  echo "Skipping comparison; no full results yet for: ${missing[*]}"
  exit 0
fi

set +u; source env.sh analysis; set -u
mkdir -p "$out"
python3 analyze.py "$colocated" "$afd" "$afd_dbo" --labels colocated afd afd_dbo -o "$out/plots"
compare() {  # compare <label-a> <dir-a> <label-b> <dir-b>
  local dir="$out/$1_vs_$3"
  mkdir -p "$dir"
  python3 scripts/compare.py "$2" "$4" --labels "$1" "$3" -n "$num_requests" -o "$dir" | tee "$dir/summary.txt"
}
compare afd "$afd" colocated "$colocated"
compare afd_dbo "$afd_dbo" colocated "$colocated"
compare afd_dbo "$afd_dbo" afd "$afd"
echo "Comparison written to $out"
