#!/bin/bash
# Colocated vLLM baseline server (DeepSeek-V2-Lite, TP=4, BF16) on one 4xA100-80GB Perlmutter node.
# Run inside the allocation (e.g. after `salloc -C gpu&hbm80g -N 1 --gpus 4 -q interactive -t 1:00:00`):
#   bash scripts/colocated/serve.sh            # foreground; wait for "Application startup complete."
# Overridable: PORT, HOST, TP, MAX_MODEL_LEN, GPU_MEM_UTIL, SERVED_NAME
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "$REPO/env.sh" serve

# env.sh unloads cudatoolkit, but FlashInfer JIT needs nvcc.
module load cudatoolkit
export CUDA_HOME="${CUDA_HOME:-$CUDATOOLKIT_HOME}"
export CUDA_PATH="$CUDA_HOME"

# Compile/JIT caches on node-local /tmp: $HOME/$PSCRATCH (Lustre/DVS) cause file-locking errors.
export AFD_LOCAL_CACHE="$(mktemp -d "/tmp/${USER}-afd-${SLURM_JOB_ID:-nojob}-XXXXXX")"
export TRITON_CACHE_DIR="$AFD_LOCAL_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$AFD_LOCAL_CACHE/torchinductor"
export VLLM_CACHE_ROOT="$AFD_LOCAL_CACHE/vllm"
export FLASHINFER_WORKSPACE_BASE="$AFD_LOCAL_CACHE/flashinfer"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$FLASHINFER_WORKSPACE_BASE"
echo "node-local caches: $AFD_LOCAL_CACHE"

exec vllm serve "$MODEL_PATH" \
  --served-model-name "${SERVED_NAME:-deepseek-v2-lite}" \
  --tensor-parallel-size "${TP:-4}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN:-4096}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.85}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
