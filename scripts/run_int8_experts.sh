#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 03:00:00
#SBATCH -A m4999
#SBATCH -J afd-int8-experts
#SBATCH -o results/run_int8_experts-%j.out
# Int8 routed experts, bf16 vs int8 for colocated_best and a2_f2_best
# (benchmarks/configs/int8_experts.yaml):
#   1. tune int8 W8A8 fused-MoE tiles for E=32 (AFD FFN) and E=16 (colocated)
#      into kernels/fused_moe_tuning/configs_int8_w8a8 (skipped if present)
#   2. scripts/run_dc_wait_hybrid.sh on every system with GSM8K=1
#
#   sbatch scripts/run_int8_experts.sh
#   sbatch scripts/run_int8_experts.sh a2_f2_int8      # some systems
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run inside a GPU allocation (sbatch or salloc)" >&2; exit 1; }
umask 002

set +u; source env.sh serve; set -u
set +u; module load cudatoolkit/12.9; set -u
CFG=kernels/fused_moe_tuning/configs_int8_w8a8
pids=()
gpu=0
for E in 32 16; do
  if [[ -f "$CFG/E=$E,N=1408,device_name=NVIDIA_A100-SXM4-80GB.json" ]]; then
    echo "===== int8 tiles for E=$E already tuned"
    continue
  fi
  echo "===== tuning int8 W8A8 tiles for E=$E on GPU $gpu ($(date))"
  CUDA_VISIBLE_DEVICES=$gpu TRITON_CACHE_DIR=/tmp/$USER-kernels-$SLURM_JOB_ID-$E/triton \
    python3 kernels/fused_moe_tuning/tune_fused_moe.py --experts $E --quant int8_w8a8 \
    --max-configs "${MAX_CONFIGS:-60}" > "results/tune_int8_E$E-$SLURM_JOB_ID.log" 2>&1 &
  pids+=($!); gpu=$((gpu + 1))
done
for p in "${pids[@]}"; do wait "$p"; done
grep -h "^E=" results/tune_int8_E*-"$SLURM_JOB_ID".log 2>/dev/null || true

CONFIG=benchmarks/configs/int8_experts.yaml GSM8K=1 \
  POINTS="${POINTS:-chat:48 chat:256 decode_heavy:128}" \
  bash scripts/run_dc_wait_hybrid.sh "$@"
