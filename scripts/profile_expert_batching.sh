#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 01:30:00
#SBATCH -A m4999
#SBATCH -J afd-eb-nsys
#SBATCH -o results/profile_expert_batching-%j.out
# Nsight profiles of expert batching: wait0 vs its lockstep reference (= dc_base),
# at the points where waves act (eager steps): prefill_heavy:48 and chat:160.
# Uses benchmarks/configs/expert_batching_nsys.yaml (400 requests, separate
# output_dir), so the timing sweep is neither skipped nor overwritten.
#   sbatch scripts/profile_expert_batching.sh                     # from the repo root
#   SYSTEMS=a2_f2_eb_wait0 REPEATS=2 sbatch scripts/profile_expert_batching.sh
# Inside an salloc, run it under srun -n1 -c 128 --cpu-bind=none.
# Analyse with scripts/nsys_afd_breakdown.py PROFILES/<system>.sqlite.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/global/u2/a/atu2/better-afd}"
CONFIG=$PWD/benchmarks/configs/expert_batching_nsys.yaml
# nsys cannot create its .nsys-rep on CFS (DVS returns errno 524, ENOTSUPP), so
# write the reports to scratch and copy the finished files to CFS at the end.
PROFILES=${PSCRATCH:?PSCRATCH not set}/better-afd-work/expert-batching-nsys/profiles
SHARED_PROFILES=/global/cfs/cdirs/m4999/team11/runs/expert-batching-nsys/profiles
# Override to profile a subset, e.g. SYSTEMS=a2_f2_eb_wait0 sbatch ...
SYSTEMS=${SYSTEMS:-a2_f2_eb_wait0 a2_f2_eb_lockstep}
# Completed cases are skipped, so a rerun needs a new repeat: REPEATS=2 runs repeat2.
REPEATS=${REPEATS:-1}
echo "host $(hostname) job ${SLURM_JOB_ID:-} start $(date) commit $(git rev-parse --short HEAD)"

set +u; source env.sh serve; module load cudatoolkit/12.9; set -u
command -v nsys >/dev/null || { echo "nsys not on PATH" >&2; exit 1; }
mkdir -p "$PROFILES" "$SHARED_PROFILES"

stop_vllm() {
  for _ in $(seq 60); do
    pgrep -u "$USER" -f 'vllm serve|VLLM::' >/dev/null || return 0
    sleep 2
  done
  pkill -KILL -u "$USER" -f 'vllm serve|VLLM::' || true
  sleep 5
}

status=0
for system in $SYSTEMS; do
  echo "===== $system: profiled server ($(date))"
  # The client accepts only the manifest whose pid matches --server-pid, and
  # under profiling that is serve.py (below nsys), not server.sh. So read the
  # pid from the manifest serve.py writes, after clearing any stale one.
  experiment=$(python3 benchmarks/run_benchmark.py --config "$CONFIG" --system "$system" \
    --workload chat --request-rate 160 --dry-run | sed -n 's/^Experiment: //p')
  manifest="$experiment/server/manifest.json"
  rm -f "$manifest"
  # nsys refuses to overwrite a report, so move an earlier capture aside.
  if compgen -G "$PROFILES/$system.*" >/dev/null; then
    old="$PROFILES/old-$(date +%Y%m%dT%H%M%S)"
    mkdir -p "$old" && mv "$PROFILES/$system".* "$old/"
    echo "===== $system: moved the previous capture to $old"
  fi
  AFD_PROFILE=1 AFD_PROFILE_OUTPUT="$PROFILES/$system" \
    bash scripts/server.sh "$CONFIG" --system "$system" &
  wrapper_pid=$!
  server_pid=
  for _ in $(seq 600); do
    [[ -f "$manifest" ]] && server_pid=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pid"])' "$manifest" 2>/dev/null || true)
    [[ -n "$server_pid" ]] && break
    kill -0 "$wrapper_pid" 2>/dev/null || break
    sleep 1
  done
  [[ -n "$server_pid" ]] || { echo "===== $system: no manifest at $manifest" >&2; status=1; wait "$wrapper_pid" || true; stop_vllm; continue; }
  echo "===== $system: serve.py PID $server_pid (from manifest)"
  python3 benchmarks/run_benchmark.py --config "$CONFIG" --system "$system" \
    --server-pid "$server_pid" --repeats "$REPEATS" --workload prefill_heavy --request-rate 48 || status=1
  python3 benchmarks/run_benchmark.py --config "$CONFIG" --system "$system" \
    --server-pid "$server_pid" --repeats "$REPEATS" --workload chat --request-rate 160 || status=1
  # Stop serve.py itself (not nsys) so nsys finalizes the report, then
  # server.sh exports the .sqlite next to it.
  # Under AFD_PROFILE=1, serve.py shuts vLLM down gracefully (see
  # stop_processes) so workers exit normally and nsys keeps their trace tails.
  kill -TERM "$server_pid" 2>/dev/null || true
  # serve.py exits 130 when stopped by a signal, which is the normal end here.
  rc=0; wait "$wrapper_pid" || rc=$?
  [[ $rc == 0 || $rc == 130 ]] || { echo "===== $system: server exited $rc" >&2; status=1; }
  stop_vllm
  if [[ -f "$PROFILES/$system.nsys-rep" ]]; then
    cp -f "$PROFILES/$system".{nsys-rep,sqlite} "$PROFILES/$system.metadata.json" "$SHARED_PROFILES/" 2>/dev/null \
      || { echo "===== $system: copy to $SHARED_PROFILES failed" >&2; status=1; }
    chmod g+rw "$SHARED_PROFILES/$system".* 2>/dev/null || true
    rm -f "$SHARED_PROFILES/$system.qdstrm"
  else
    echo "===== $system: no report at $PROFILES/$system.nsys-rep" >&2; status=1
  fi
done
ls -lh "$PROFILES" "$SHARED_PROFILES"
echo "exit $status $(date)"
exit "$status"
