#!/bin/bash
# One sweep against a running server; run_config.sh calls this for you.
#   WORKLOAD=sharegpt MODE=conc LEVELS="1 2 4 8" SEED=42 OUT=/path bash "alice - collocated/scripts/sweep.sh"
# WORKLOAD: sharegpt | w2 (1024/128) | w3 (128/1024) | w4 (2048/512)
# MODE:     conc (closed loop, --request-rate inf + --max-concurrency) | rate (Poisson arrivals)
# Prompt count per point scales with load:
#   conc: max(PROMPT_FLOOR, 10 x concurrency)     rate: max(PROMPT_FLOOR, 120 s x rate)
# Rate sweeps stop after the first point with p50 TTFT over 10 s (the queue is growing). Achieved/offered
# is not usable here: it counts the drain tail, so it reads below 90% well before saturation.
# Overridable: PROMPT_FLOOR (500), NUM_PROMPTS (fixed count), WARMUPS (32), PORT (8000), POINT_TIMEOUT (1500 s)
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set +u
# shellcheck disable=SC1091
source "$REPO/env.sh" serve >/dev/null 2>&1
set -u

WORKLOAD="${WORKLOAD:-sharegpt}"; MODE="${MODE:-conc}"; SEED="${SEED:-42}"; PORT="${PORT:-8000}"
PROMPT_FLOOR="${PROMPT_FLOOR:-500}"; WARMUPS="${WARMUPS:-32}"; POINT_TIMEOUT="${POINT_TIMEOUT:-1500}"
CONFIG="${CONFIG:-c1_tp4}"
if [ "$MODE" = conc ]; then LEVELS="${LEVELS:-1 2 4 8 16 32 64 128 256 512}"; else LEVELS="${LEVELS:-1 2 4 8 12 16 24 32 48 64}"; fi
LEVELS="${LEVELS//,/ }"   # campaign.sh passes comma-separated levels
OUT="${OUT:-$AFD_WORK/results/colocation/${CONFIG}-${WORKLOAD}-${MODE}-s${SEED}-${SLURM_JOB_ID:-nojob}}"
BASE_URL="http://127.0.0.1:${PORT}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/sweep.log") 2>&1

case "$WORKLOAD" in
  sharegpt) DATA=(--dataset-name sharegpt --dataset-path "$SHAREGPT_PATH") ;;
  w2) DATA=(--dataset-name random --random-input-len 1024 --random-output-len 128 --random-range-ratio 0) ;;
  w3) DATA=(--dataset-name random --random-input-len 128 --random-output-len 1024 --random-range-ratio 0) ;;
  w4) DATA=(--dataset-name random --random-input-len 2048 --random-output-len 512 --random-range-ratio 0) ;;
  *) echo "sweep.sh: unknown WORKLOAD '$WORKLOAD'"; exit 2 ;;
esac

echo "host=$(hostname) job=${SLURM_JOB_ID:-} config=$CONFIG workload=$WORKLOAD mode=$MODE seed=$SEED levels=[$LEVELS] start=$(date -Is)"
echo "repo_commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$BASE_URL/health")
[ "$code" = 200 ] || { echo "server not healthy at $BASE_URL (code=$code), aborting"; exit 1; }
curl -s "$BASE_URL/v1/models" > "$OUT/models.json"

for lv in $LEVELS; do
  if [ "$MODE" = conc ]; then
    n=$(( lv * 10 )); LOAD=(--request-rate inf --max-concurrency "$lv"); name="$WORKLOAD-c$lv"
  else
    n=$(python -c "import math;print(math.ceil(120*$lv))"); LOAD=(--request-rate "$lv"); name="$WORKLOAD-r$lv"
  fi
  [ "$n" -lt "$PROMPT_FLOOR" ] && n=$PROMPT_FLOOR
  n="${NUM_PROMPTS:-$n}"
  echo "=== $name prompts=$n start=$(date -Is)"
  timeout --signal=INT --kill-after=30 "$POINT_TIMEOUT" vllm bench serve \
    --backend vllm --base-url "$BASE_URL" \
    --model "$MODEL_PATH" --served-model-name "${SERVED_NAME:-deepseek-v2-lite}" \
    "${DATA[@]}" --num-prompts "$n" "${LOAD[@]}" --num-warmups "$WARMUPS" \
    --ignore-eos --temperature 0 --seed "$SEED" --disable-tqdm \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
    --save-result --save-detailed --result-dir "$OUT" --result-filename "$name.json" \
    --metadata system=colocated config="$CONFIG" workload="$WORKLOAD" mode="$MODE" level="$lv" seed="$SEED" \
               dtype=bfloat16 max_model_len="${MAX_MODEL_LEN:-4096}" gpu_mem_util="${GPU_MEM_UTIL:-0.85}" \
               max_num_seqs="${MAX_NUM_SEQS:-default}" max_batched_tokens="${MAX_BATCHED_TOKENS:-default}" \
               prefix_caching="${PREFIX_CACHING:-0}" slurm_job="${SLURM_JOB_ID:-}" \
    > "$OUT/$name.log" 2>&1
  rc=$?
  echo "=== $name exit=$rc end=$(date -Is)"
  [ "$rc" = 0 ] || { echo "point failed, ending sweep"; tail -5 "$OUT/$name.log"; break; }
  if [ "$MODE" = rate ]; then
    python - "$OUT/$name.json" "$lv" <<'PY' || { echo "=== p50 TTFT over 10 s: past saturation, stopping"; break; }
import json, sys
sys.exit(0 if json.load(open(sys.argv[1]))["p50_ttft_ms"] < 10000 else 1)
PY
  fi
done

python "$REPO/alice - collocated/scripts/summarize.py" "$OUT" > "$OUT/summary.csv"
echo "done=$(date -Is) results=$OUT"
