#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus 2
#SBATCH -c 64
#SBATCH -q shared
#SBATCH -t 00:40:00
#SBATCH -A m4999
#SBATCH -J afd-expert-quant
#SBATCH -o results/run_expert_quant_bench-%j.out
# Expert-pass kernel benchmark (kernels/expert_quant_bench/bench.py) on A100-SXM4-80GB:
# bf16 (tuned tiles) vs int8/fp8/int4 weight kernels, E=32 (AFD 2A2F) on GPU 0 and
# E=16 (colocated EP4) on GPU 1. Triton int8 variants get a tile search.
#
#   sbatch scripts/run_expert_quant_bench.sh      # from the repo root
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run inside a GPU allocation (sbatch or salloc)" >&2; exit 1; }
umask 002

set +u; source env.sh serve; set -u
set +u; module load cudatoolkit/12.9; set -u
export TRITON_CACHE_DIR=/tmp/$USER-kernels-$SLURM_JOB_ID/triton
SEARCH=${SEARCH:-40}
log=results/expert_quant_bench-$SLURM_JOB_ID
mkdir -p "$log"

pids=()
gpu=0
for E in 32 16; do
  CUDA_VISIBLE_DEVICES=$gpu python3 kernels/expert_quant_bench/bench.py --experts $E \
    --search "$SEARCH" --out "$log/E$E" > "$log/E$E.log" 2>&1 &
  pids+=($!); gpu=$((gpu + 1))
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
grep -h "^E=" "$log"/E*.log || true
exit $status
