#!/bin/bash
# usage: run_graph_sweep.sh <config_dir> <name> [name ...]; run on the compute node.
# For each name: start one server, run a pilot, run every <name>__r*.yaml highest rate first, stop it.
set -uo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"; D=$1; shift; cd "$REPO"
set +u; source env.sh serve >/dev/null 2>&1; module load cudatoolkit/12.9 >/dev/null 2>&1; set -u
export CUDA_HOME="${CUDA_HOME:-$CUDATOOLKIT_HOME}" CUDA_PATH="${CUDA_HOME:-$CUDATOOLKIT_HOME}" PYTHONUNBUFFERED=1
mkdir -p "/tmp/$USER-afd-$SLURM_JOB_ID"

stop() {
  [ -n "${SPID:-}" ] || return 0
  kill -TERM -- "-$SPID" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$SPID" 2>/dev/null; pkill -KILL -u "$USER" -f 'vllm serve|VLLM::|EngineCore|DPEngine' 2>/dev/null
  SPID=; sleep 5
}
trap stop EXIT

for NAME in "$@"; do
  mapfile -t YS < <(ls -r "$D/$NAME"__r*.yaml); FIRST=${YS[0]}
  sleep 90   # Let port 8000 leave TIME_WAIT from the previous server.
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  echo "[$(date -Is)] $NAME host=$(hostname) gpu_mem_total=$MEM used=$USED commit=$(git rev-parse --short HEAD)"
  [ "$MEM" -gt 70000 ] || { echo "not an 80GB node"; exit 6; }
  [ "$USED" -lt 1000 ] || { echo "GPUs not empty"; exit 5; }
  setsid bash scripts/server.sh "$FIRST" > "$D/$NAME.server.out" 2>&1 &
  SPID=$!
  ok=0
  for _ in $(seq 1 240); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8000/health)" = 200 ] && { ok=1; break; }
    kill -0 "$SPID" 2>/dev/null || break; sleep 5
  done
  [ "$ok" = 1 ] || { echo "[$(date -Is)] $NAME FAILED TO START"; tail -20 "$D/$NAME.server.out"; exit 3; }
  echo "[$(date -Is)] $NAME healthy"
  bash scripts/client.sh "$FIRST" --pilot || { echo "[$(date -Is)] $NAME PILOT FAILED"; exit 7; }
  for Y in "${YS[@]}"; do
    kill -0 "$SPID" 2>/dev/null || { echo "[$(date -Is)] $NAME SERVER DIED before $Y"; exit 4; }
    bash scripts/client.sh "$Y"; echo "[$(date -Is)] $(basename "$Y") client rc=$?"
  done
  stop; echo "[$(date -Is)] $NAME DONE"
done
