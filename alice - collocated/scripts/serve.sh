#!/bin/bash
# Colocated vLLM server (DeepSeek-V2-Lite, BF16) on one 4xA100-80GB Perlmutter node.
# Run on the compute node (foreground). run_config.sh calls this for you.
#   CONFIG=c3_dp4ep bash "alice - collocated/scripts/serve.sh"
# Overridable: CONFIG, MAX_NUM_SEQS, MAX_BATCHED_TOKENS, PREFIX_CACHING (0), PORT, BIND_HOST,
#              MAX_MODEL_LEN, GPU_MEM_UTIL, SERVED_NAME, API_SERVERS, EXTRA_ARGS
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set +u
# shellcheck disable=SC1091
source "$REPO/env.sh" serve
set -u

# env.sh unloads cudatoolkit, but FlashInfer JIT needs nvcc.
module load cudatoolkit
export CUDA_HOME="${CUDA_HOME:-$CUDATOOLKIT_HOME}"
export CUDA_PATH="$CUDA_HOME"
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

# Do not read $HOST here: Perlmutter exports it, and srun from a login node carries login0X to the compute node.
# Compile/JIT caches on node-local /tmp: $HOME/$PSCRATCH (Lustre/DVS) cause file-locking errors.
# run_config.sh passes one AFD_LOCAL_CACHE per allocation so server restarts reuse compiled kernels.
export AFD_LOCAL_CACHE="${AFD_LOCAL_CACHE:-$(mktemp -d "/tmp/${USER}-afd-${SLURM_JOB_ID:-nojob}-XXXXXX")}"
export TRITON_CACHE_DIR="$AFD_LOCAL_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$AFD_LOCAL_CACHE/torchinductor"
export VLLM_CACHE_ROOT="$AFD_LOCAL_CACHE/vllm"
export FLASHINFER_WORKSPACE_BASE="$AFD_LOCAL_CACHE/flashinfer"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$FLASHINFER_WORKSPACE_BASE"
echo "node-local caches: $AFD_LOCAL_CACHE"

CONFIG="${CONFIG:-c1_tp4}"
case "$CONFIG" in
  c1_tp4)       LAYOUT=(--tensor-parallel-size 4) ;;
  c2_tp4ep)     LAYOUT=(--tensor-parallel-size 4 --enable-expert-parallel) ;;
  c3_dp4ep)     LAYOUT=(--data-parallel-size 4 --enable-expert-parallel) ;;
  c4_tp2dp2)    LAYOUT=(--tensor-parallel-size 2 --data-parallel-size 2) ;;
  c4e_tp2dp2ep) LAYOUT=(--tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel) ;;
  c5_dp4)       LAYOUT=(--data-parallel-size 4) ;;
  *) echo "serve.sh: unknown CONFIG '$CONFIG'" >&2; exit 2 ;;
esac

KNOBS=()
[ -n "${MAX_NUM_SEQS:-}" ] && KNOBS+=(--max-num-seqs "$MAX_NUM_SEQS")
[ -n "${MAX_BATCHED_TOKENS:-}" ] && KNOBS+=(--max-num-batched-tokens "$MAX_BATCHED_TOKENS")
[ -n "${API_SERVERS:-}" ] && KNOBS+=(--api-server-count "$API_SERVERS")
# Prefix caching is OFF unless asked for: replaying a seed must never skip prefill (see PLAN.md).
if [ "${PREFIX_CACHING:-0}" = 1 ]; then KNOBS+=(--enable-prefix-caching); else KNOBS+=(--no-enable-prefix-caching); fi

# shellcheck disable=SC2086
exec vllm serve "$MODEL_PATH" \
  --served-model-name "${SERVED_NAME:-deepseek-v2-lite}" \
  "${LAYOUT[@]}" "${KNOBS[@]}" \
  --dtype bfloat16 --seed 0 \
  --max-model-len "${MAX_MODEL_LEN:-4096}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.85}" \
  --host "${BIND_HOST:-127.0.0.1}" --port "${PORT:-8000}" ${EXTRA_ARGS:-}
