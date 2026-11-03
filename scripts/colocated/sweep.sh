#!/bin/bash
# ShareGPT request-rate sweep against a running colocated server. Run on the server's node, e.g. from
# a second terminal:  srun --jobid=<JOB> --overlap --nodes=1 --ntasks=1 --pty bash -l
#   NUM_PROMPTS=1000 bash scripts/colocated/sweep.sh
# Overridable: NUM_PROMPTS (200), RATES ("1 2 4 8"), TAG (n$NUM_PROMPTS), PORT (8000), SEED (42)
# Output: $AFD_WORK/results/colocated/$TAG-$SLURM_JOB_ID/{sweep.log,models.json,sharegpt-*.json,*.log,summary.csv}
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "$REPO/env.sh" serve >/dev/null 2>&1

NUM_PROMPTS="${NUM_PROMPTS:-200}"
RATES="${RATES:-1 2 4 8}"
SEED="${SEED:-42}"
PORT="${PORT:-8000}"
TAG="${TAG:-n${NUM_PROMPTS}}"
BASE_URL="http://127.0.0.1:${PORT}"
OUT="$AFD_WORK/results/colocated/${TAG}-${SLURM_JOB_ID:-nojob}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/sweep.log") 2>&1

echo "host=$(hostname) job=${SLURM_JOB_ID:-} prompts=$NUM_PROMPTS rates=[$RATES] seed=$SEED start=$(date -Is)"
echo "repo_commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$BASE_URL/health")
echo "health=$code"; [ "$code" = 200 ] || { echo "server not healthy at $BASE_URL, aborting"; exit 1; }
curl -s "$BASE_URL/v1/models" > "$OUT/models.json"
python -c 'import vllm,torch;print("vllm",vllm.__version__,"torch",torch.__version__)'

for rate in $RATES; do
  name="sharegpt-n${NUM_PROMPTS}-rate${rate}"
  echo "=== rate=$rate start=$(date -Is)"
  vllm bench serve \
    --backend vllm --base-url "$BASE_URL" \
    --model "$MODEL_PATH" --served-model-name deepseek-v2-lite \
    --dataset-name sharegpt --dataset-path "$SHAREGPT_PATH" \
    --num-prompts "$NUM_PROMPTS" --request-rate "$rate" \
    --temperature 0 --seed "$SEED" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
    --save-result --save-detailed --result-dir "$OUT" --result-filename "$name.json" \
    --metadata system=colocated tp=4 dtype=bfloat16 max_model_len=4096 gpu_mem_util=0.85 \
               slurm_job="${SLURM_JOB_ID:-}" \
    2>&1 | tee "$OUT/$name.log"
  echo "=== rate=$rate exit=${PIPESTATUS[0]} end=$(date -Is)"
done

python "$REPO/scripts/colocated/summarize.py" "$OUT" | tee "$OUT/summary.csv"
echo "done=$(date -Is) results=$OUT"
