# Source this at the start of every session (login node or compute job):
#   source env.sh            # paths only
#   source env.sh serve      # paths + activate the serving env
#   source env.sh analysis   # paths + activate the analysis env
#
# Must be *sourced*, not executed.

if [ -n "${BASH_SOURCE[0]:-}" ]; then
  export AFD_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
else
  export AFD_REPO="$PWD"
fi
export AFD_WORK="${PSCRATCH:?PSCRATCH is not set - are you on Perlmutter?}/better-afd-work"

export MODEL_PATH="$AFD_WORK/models/DeepSeek-V2-Lite"
export SHAREGPT_PATH="$AFD_WORK/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json"
export TRACELAB_DB="$AFD_WORK/datasets/tracelab/v0.0.1/syfi_coding_trace.duckdb"
export CCL_BENCH_ROOT="$AFD_WORK/deps/ccl-bench"

case "${1:-}" in
  serve|analysis)
    module load conda >/dev/null 2>&1 || true
    # The vLLM wheel ships its own CUDA runtime; keep the site toolkit out of the way.
    [ "$1" = serve ] && module unload cudatoolkit >/dev/null 2>&1 || true
    conda activate "$AFD_WORK/envs/$1"
    ;;
  "") ;;
  *) echo "env.sh: unknown env '$1' (use serve or analysis)" >&2 ;;
esac
