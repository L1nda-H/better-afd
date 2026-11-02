#!/usr/bin/env bash
# One-time environment setup for better-afd on Perlmutter (see SETUP doc).
# Run from the repo root on a LOGIN node (needs network):
#   bash setup.sh            # everything
#   bash setup.sh deps       # just one stage: dirs|serve|deps|install|model|sharegpt|tracelab|analysis
# Safe to re-run: every stage skips or resumes work that is already done.

set -eo pipefail   # no -u: conda's activate scripts reference unset variables

# ---- Pinned revisions --------------------------------------------------------
AFD_PLUGIN_REV=39017a137d7809bd0ab7cda4a86697e2a6b7a522
CCL_BENCH_REV=1d257f07b35b262d0e36d4ee8d5345f8abe2e647
TRACELAB_REV=5c6550b0d08beff983e9159fe2575e7a2334c8c1
MODEL_REV=604d5664dddd88a0433dbae533b7fe9472482de0
SHAREGPT_REV=192ab2185289094fc556ec8ce5ce1e8e587154ca
SHAREGPT_FILE=ShareGPT_V3_unfiltered_cleaned_split.json
TRACELAB_SHA256=97715265367cc72376475f5d444c8e1900b88cab1482aa7b9a742894d9f15619
VLLM_WHEEL='https://github.com/vllm-project/vllm/releases/download/v0.30.0/vllm-0.30.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl'

cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.sh ""                    # explicit "" so our stage args aren't passed through; sets AFD_REPO, AFD_WORK, MODEL_PATH, ...

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

module load conda
eval "$(conda shell.bash hook)"

activate() { conda activate "$AFD_WORK/envs/$1"; }

# Clone (if missing) and pin a repo to an exact commit.
clone_pinned() {  # url dest rev
  local url=$1 dest=$2 rev=$3
  if [ ! -d "$dest/.git" ]; then git clone "$url" "$dest"; fi
  if ! git -C "$dest" cat-file -e "$rev^{commit}" 2>/dev/null; then git -C "$dest" fetch origin; fi
  git -C "$dest" checkout --detach "$rev"
  [ "$(git -C "$dest" rev-parse HEAD)" = "$rev" ] || { echo "pin failed: $dest" >&2; exit 1; }
}

# Create a conda env (if missing) with persistent cache/env vars.
make_env() {  # name
  local prefix="$AFD_WORK/envs/$1"
  if [ ! -x "$prefix/bin/python" ]; then
    conda create -y --prefix "$prefix" python=3.12
  fi
  activate "$1"
  conda env config vars set \
    PYTHONNOUSERSITE=1 \
    HF_HOME="$AFD_WORK/cache/huggingface" \
    PIP_CACHE_DIR="$AFD_WORK/cache/pip" \
    UV_CACHE_DIR="$AFD_WORK/cache/uv" >/dev/null
  conda deactivate
  activate "$1"      # re-activate so the vars above take effect
}

# ---- Stages ------------------------------------------------------------------
stage_dirs() {
  log "Step 1: directories under $AFD_WORK"
  mkdir -p "$AFD_WORK"/{deps,envs,models,datasets,runs,cache}
}

stage_serve() {
  log "Step 2: serving environment"
  make_env serve
  python -m pip install --upgrade pip uv
}

stage_deps() {
  log "Step 3: pinned source checkouts"
  clone_pinned https://github.com/vllm-project/afd-plugin.git     "$AFD_WORK/deps/afd-plugin" "$AFD_PLUGIN_REV"
  clone_pinned https://github.com/cornell-sysphotonics/ccl-bench.git "$AFD_WORK/deps/ccl-bench" "$CCL_BENCH_REV"
}

stage_install() {
  log "Step 4: vLLM 0.30.0 (cu129 wheel) + AFD plugin (editable)"
  activate serve
  module unload cudatoolkit 2>/dev/null || true
  uv pip install --python "$CONDA_PREFIX/bin/python" "$VLLM_WHEEL" --torch-backend=cu129
  # The plugin's vllm pin is an optional extra, so this does not touch the wheel above.
  # AFD_BUILD_ASCEND_OPS=0 makes sure no NPU extension build is attempted.
  AFD_BUILD_ASCEND_OPS=0 python -m pip install -e "$AFD_WORK/deps/afd-plugin"
  python -m pip check || echo "WARNING: pip check reported issues (see above)" >&2
  python - <<'EOF'
import vllm, torch, importlib.metadata as md
print("vllm", vllm.__version__, "| torch", torch.__version__, "| torch CUDA", torch.version.cuda)
eps = [e.name for e in md.entry_points(group="vllm.general_plugins")]
print("vllm.general_plugins:", eps)
assert "afd" in eps, "AFD plugin entry point not registered"
import afd_plugin; print("afd_plugin import OK")
EOF
}

stage_model() {
  log "Step 5: DeepSeek-V2-Lite @ $MODEL_REV"
  activate serve
  HF_HUB_OFFLINE=0 hf download deepseek-ai/DeepSeek-V2-Lite \
    --revision "$MODEL_REV" --local-dir "$MODEL_PATH"
  du -sh "$MODEL_PATH"
}

stage_sharegpt() {
  log "Step 5a: ShareGPT ($SHAREGPT_FILE)"
  activate serve
  mkdir -p "$AFD_WORK/datasets/sharegpt"
  HF_HUB_OFFLINE=0 hf download --repo-type dataset \
    anon8231489123/ShareGPT_Vicuna_unfiltered "$SHAREGPT_FILE" \
    --revision "$SHAREGPT_REV" --local-dir "$AFD_WORK/datasets/sharegpt"
  ls -lh "$SHAREGPT_PATH"
}

stage_tracelab() {
  log "Step 5b: TraceLab source + v0.0.1 trace DB"
  clone_pinned https://github.com/uw-syfi/TraceLab.git "$AFD_WORK/deps/TraceLab" "$TRACELAB_REV"
  mkdir -p "$(dirname "$TRACELAB_DB")"
  if ! printf '%s  %s\n' "$TRACELAB_SHA256" "$TRACELAB_DB" | sha256sum -c --status - 2>/dev/null; then
    curl -L --fail -o "$TRACELAB_DB.part" \
      https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.duckdb
    mv "$TRACELAB_DB.part" "$TRACELAB_DB"
  fi
  printf '%s  %s\n' "$TRACELAB_SHA256" "$TRACELAB_DB" | sha256sum -c -
}

stage_analysis() {
  log "Step 6: CCL-Bench analysis environment"
  make_env analysis
  python -m pip install -r "$AFD_WORK/deps/ccl-bench/requirements.txt"
}

ALL=(dirs serve deps install model sharegpt tracelab analysis)
for s in "${@:-${ALL[@]}}"; do
  declare -F "stage_$s" >/dev/null || { echo "unknown stage: $s (choose from: ${ALL[*]})" >&2; exit 2; }
  "stage_$s"
done

log "Done. In new shells:  source env.sh serve   |   source activate_ccl.sh"
