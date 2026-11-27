#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q regular
#SBATCH -t 00:45:00
#SBATCH -A m4999
#SBATCH -J afd-kernel-tuning
#SBATCH -o results/run_kernel_tuning-%j.out
# Kernel microbenchmarks on one A100-80GB node, all four GPUs in parallel:
#   GPU 0-2  fused-MoE tile tuning for E=64, 32, 16 experts per GPU
#   GPU 3    TRITON_MLA decode split-count sweep
# then both figures. No vLLM server; the job ends when the slowest GPU does.
#
#   sbatch scripts/run_kernel_tuning.sh           # from the repo root
#   bash scripts/run_kernel_tuning.sh             # inside an salloc shell
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run inside a GPU allocation (sbatch or salloc)" >&2; exit 1; }
umask 002

set +u; source env.sh serve; set -u
set +u; module load cudatoolkit/12.9; set -u
export TRITON_CACHE_DIR=/tmp/$USER-kernels-$SLURM_JOB_ID/triton
unset VLLM_TUNED_CONFIG_FOLDER  # time vLLM's real default config, not an earlier tuning
mkdir -p results/kernel_tuning-$SLURM_JOB_ID
log=results/kernel_tuning-$SLURM_JOB_ID

pids=()
gpu=0
for E in 64 32 16; do
  CUDA_VISIBLE_DEVICES=$gpu python3 kernels/fused_moe_tuning/tune_fused_moe.py --experts $E \
    > $log/fused_moe_E$E.log 2>&1 &
  pids+=($!); gpu=$((gpu + 1))
done
CUDA_VISIBLE_DEVICES=3 python3 kernels/mla_decode_splits/bench_mla_splits.py > $log/mla_splits.log 2>&1 &
pids+=($!)

status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "benchmarks done, status $status ($(date))"

set +u; source env.sh analysis; set -u
python3 kernels/fused_moe_tuning/plot_fused_moe.py || status=1
python3 kernels/mla_decode_splits/plot_mla_splits.py || status=1
exit $status
