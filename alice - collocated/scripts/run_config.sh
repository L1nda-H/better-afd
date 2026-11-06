#!/bin/bash
# Start one server config, run one or more sweeps against it, stop it. Run on the compute node.
#   CONFIG=c3_dp4ep SWEEPS="sharegpt:conc:42 sharegpt:conc:43" bash "alice - collocated/scripts/run_config.sh"
# SWEEPS: space-separated workload:mode:seed. LEVELS/PROMPT_FLOOR/knob variables pass through.
# RESULTS_ROOT defaults to $AFD_WORK/results/colocation. Server failure does not abort a campaign:
# the exit code is reported and the next config can still run.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
export CONFIG="${CONFIG:-c1_tp4}" PORT="${PORT:-8000}"
SWEEPS="${SWEEPS:-sharegpt:conc:42}"
RESULTS_ROOT="${RESULTS_ROOT:-$PSCRATCH/better-afd-work/results/colocation}"
KNOBTAG=""; [ -n "${MAX_NUM_SEQS:-}${MAX_BATCHED_TOKENS:-}${API_SERVERS:-}" ] && KNOBTAG="-q${MAX_NUM_SEQS:-d}b${MAX_BATCHED_TOKENS:-d}${API_SERVERS:+a$API_SERVERS}"
JOB="${SLURM_JOB_ID:-nojob}"
SRVDIR="$RESULTS_ROOT/_servers"; mkdir -p "$SRVDIR"
SRVLOG="$SRVDIR/$CONFIG$KNOBTAG-$JOB-$(date +%H%M%S).log"
export AFD_LOCAL_CACHE="${AFD_LOCAL_CACHE:-/tmp/${USER}-afd-$JOB}"; mkdir -p "$AFD_LOCAL_CACHE"

# One run per node. A second run would share the GPUs and port, and its cleanup would kill this server.
exec 9> "/tmp/${USER}-colocation.lock"
flock -n 9 || { echo "[$(date -Is)] another run_config.sh holds the lock on $(hostname), refusing to start"; exit 5; }
if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health")" = 200 ]; then
  echo "[$(date -Is)] a server is already answering on port $PORT, refusing to start"; exit 5
fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
[ "${USED:-0}" -lt 1000 ] || { echo "[$(date -Is)] GPUs not empty (${USED} MiB in use), refusing to start"; exit 5; }

echo "[$(date -Is)] start $CONFIG$KNOBTAG log=$SRVLOG"
setsid bash "$HERE/serve.sh" > "$SRVLOG" 2>&1 9>&- &
SPID=$!
stop_server() {
  kill -TERM -- "-$SPID" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$SPID" 2>/dev/null
  pkill -KILL -u "$USER" -f 'vllm serve|VLLM::|EngineCore|DPEngine' 2>/dev/null
  sleep 5
}
trap stop_server EXIT

ok=0
for _ in $(seq 1 "${START_TIMEOUT_POLLS:-180}"); do    # 5 s polls = 15 min
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health")" = 200 ] && { ok=1; break; }
  kill -0 "$SPID" 2>/dev/null || break
  sleep 5
done
if [ "$ok" != 1 ]; then echo "[$(date -Is)] $CONFIG$KNOBTAG FAILED TO START; tail:"; tail -15 "$SRVLOG" | cut -c1-240; exit 3; fi
echo "[$(date -Is)] $CONFIG$KNOBTAG healthy"

rc=0
for s in $SWEEPS; do
  IFS=: read -r W M SEED <<< "$s"
  OUT="$RESULTS_ROOT/$CONFIG$KNOBTAG-$W-$M-s$SEED-$JOB"
  WORKLOAD="$W" MODE="$M" SEED="$SEED" OUT="$OUT" bash "$HERE/sweep.sh" | grep -E '^(===|done=|server not|point failed)' 
  cp "$SRVLOG" "$OUT/server.log"
  # Re-summarize now that server.log is present, so the prefix-cache check is populated.
  "$PSCRATCH/better-afd-work/envs/serve/bin/python" "$HERE/summarize.py" "$OUT" > "$OUT/summary.csv"
  kill -0 "$SPID" 2>/dev/null || { echo "[$(date -Is)] server died during $s"; rc=4; break; }
done
exit $rc
