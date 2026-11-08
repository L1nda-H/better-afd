# Environment Setup

## 1. Overview

We will compare colocated serving with attention–FFN disaggregation (AFD), then
measure how GPU allocation, expert batching, and microbatch overlap affect the
throughput–latency frontier. The initial target is
`deepseek-ai/DeepSeek-V2-Lite`, BF16, on one four-GPU Perlmutter A100 node, as
specified in the [project proposal](https://docs.google.com/document/d/1xHcT-2uyHTnAYhwPpRbLcH9gi_b0S9hZvJ7JXlHGjmQ/edit?tab=t.qjzj6l8d7upg).

This repository will hold our scripts, configurations, patches, and analysis.
External source checkouts, environments, weights, and large artifacts live under
`$PSCRATCH`.

## 2. Environment Setup

Run this section once on a Perlmutter login node. Experiments use one node
with four A100 80 GB GPUs (`gpu&hbm80g`). The prebuilt packages, source checkouts,
and downloads are stored on shared scratch.

### Step 1: Set up directories

Run from this repository on a Perlmutter login node:

```bash
export AFD_REPO="$PWD"
export AFD_WORK="${PSCRATCH}/better-afd-work"
mkdir -p "$AFD_WORK"/{deps,envs,models,datasets,runs,cache}
```

We will use the following layout:

```text
better-afd/                         project code and documentation, tracked in Git
$PSCRATCH/better-afd-work/
├── deps/                           pinned upstream source checkouts
├── envs/                           separate serving and analysis environments
├── models/                         downloaded checkpoint snapshots
├── datasets/                       ShareGPT, TraceLab, and prepared workloads
├── runs/                           logs, benchmark JSON, and profiler traces
└── cache/                          Hugging Face, pip, and uv caches
```

### Step 2: Create and activate the serving environment

```bash
module load conda
conda create -y --prefix "$AFD_WORK/envs/serve" python=3.12
conda activate "$AFD_WORK/envs/serve"
conda env config vars set \
  PYTHONNOUSERSITE=1 \
  HF_HOME="$AFD_WORK/cache/huggingface" \
  PIP_CACHE_DIR="$AFD_WORK/cache/pip" \
  UV_CACHE_DIR="$AFD_WORK/cache/uv"
conda deactivate
conda activate "$AFD_WORK/envs/serve"
python -m pip install --upgrade pip uv
```

### Step 3: Clone and pin the external repositories

| Component | Starting revision |
| --- | --- |
| AFD plugin | `39017a137d7809bd0ab7cda4a86697e2a6b7a522` |
| vLLM runtime | `0.30.0`; upstream tag commit `ced6857afa0ea7b2e3f0846a62e1394e90f15607` |
| CCL-Bench | `1d257f07b35b262d0e36d4ee8d5345f8abe2e647` |
| DeepSeek-V2-Lite weights | `604d5664dddd88a0433dbae533b7fe9472482de0` |

```bash
git clone https://github.com/vllm-project/afd-plugin.git "$AFD_WORK/deps/afd-plugin"
git -C "$AFD_WORK/deps/afd-plugin" checkout --detach \
  39017a137d7809bd0ab7cda4a86697e2a6b7a522

git clone https://github.com/cornell-sysphotonics/ccl-bench.git "$AFD_WORK/deps/ccl-bench"
git -C "$AFD_WORK/deps/ccl-bench" checkout --detach \
  1d257f07b35b262d0e36d4ee8d5345f8abe2e647
```

Start with a vLLM wheel and an editable plugin installation. A separate vLLM
source checkout is useful only when a change reaches beyond the plugin boundary.
The plugin declares its runtime dependency in
[pyproject.toml](https://github.com/vllm-project/afd-plugin/blob/39017a137d7809bd0ab7cda4a86697e2a6b7a522/pyproject.toml).
FastAFD is an optional reference checkout; its installation is outside this setup.

### Step 4: Install vLLM and the AFD plugin

Use the published x86-64 CUDA
12.9 wheel for vLLM 0.30.0 and install the plugin from our pinned checkout. Leave
`cudatoolkit` unloaded for this wheel-based setup.
([vLLM installation guide](https://docs.vllm.ai/en/v0.30.0/getting_started/installation/gpu/),
[release assets](https://github.com/vllm-project/vllm/releases/tag/v0.30.0))

```bash
module unload cudatoolkit
uv pip install --python "$CONDA_PREFIX/bin/python" \
  'https://github.com/vllm-project/vllm/releases/download/v0.30.0/vllm-0.30.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl' \
  --torch-backend=cu129
python -m pip install -e "$AFD_WORK/deps/afd-plugin"
python -m pip check
```

Use this Conda environment directly with `python` and `vllm`. Upstream recipes
use `uv run`, which can select a different project environment; adapt them to use
the active serving environment.

Use `P2pNcclAFDConnector` for AFD on our A100 nodes. The plugin's
DeepEP M2N path requires SM90+; A100 is SM80. Both AFD roles require
`VLLM_USE_V2_MODEL_RUNNER=1`. These constraints are documented in the
[GPU connector guide](https://github.com/vllm-project/afd-plugin/blob/39017a137d7809bd0ab7cda4a86697e2a6b7a522/docs/gpu/NCCL_P2P_CONNECTOR_USER_GUIDE.md)
and [runtime matrix](https://github.com/vllm-project/afd-plugin/blob/39017a137d7809bd0ab7cda4a86697e2a6b7a522/docs/design/module/execution_platforms.md).

### Step 5: Download the model and workloads

Download from a login node or approved data-transfer environment with network
access, using the serving environment and the same `AFD_WORK`. This public
checkpoint does not require a gated-model approval. Authentication with
`hf auth login` is optional when needed for download limits.
([Model repository](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite))

```bash
hf download deepseek-ai/DeepSeek-V2-Lite \
  --revision 604d5664dddd88a0433dbae533b7fe9472482de0 \
  --local-dir "$AFD_WORK/models/DeepSeek-V2-Lite"
```

Set the model path for later use:

```bash
export AFD_WORK="$PSCRATCH/better-afd-work"
export MODEL_PATH="$AFD_WORK/models/DeepSeek-V2-Lite"
```

The checkpoint has about 15.7 billion BF16 parameters, or approximately 31.4 GB
of raw weights before runtime overhead. Measure role-specific weight memory,
temporary buffers, and KV-cache headroom rather than assuming an even split.
([Checkpoint metadata](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V2-Lite))
Prepare the two workload sources below. They feed the benchmark client; neither changes the AFD server
installation. Here, TraceLab means
[UW SyFI TraceLab](https://github.com/uw-syfi/TraceLab).

#### Step 5a: Download ShareGPT for conversational requests

On a login node with the serving environment active, download a pinned JSON file:

```bash
mkdir -p "$AFD_WORK/datasets/sharegpt"
HF_HUB_OFFLINE=0 hf download --repo-type dataset \
  anon8231489123/ShareGPT_Vicuna_unfiltered \
  ShareGPT_V3_unfiltered_cleaned_split.json \
  --revision 192ab2185289094fc556ec8ce5ce1e8e587154ca \
  --local-dir "$AFD_WORK/datasets/sharegpt"
export SHAREGPT_PATH="$AFD_WORK/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json"
```

This is a conversational baseline. The pinned vLLM ShareGPT loader samples the
first prompt/response pair, using the response's token length as the generation
budget. It does not replay an entire agent session or execute tools.
([Dataset](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered),
[vLLM loader](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/benchmarks/datasets/datasets.py))

The matched baseline uses synthetic requests (see [README.md](README.md)); ShareGPT is kept for
later workload studies. Earlier ShareGPT runs are in [archive/alice-collocated](archive/alice-collocated/EXPERIMENTS.md).

> Other compatible ShareGPT variants in the same pinned dataset repository:
>
> - `ShareGPT_V3_unfiltered_cleaned_split_no_imsorry.json` — additional filtering of apology/refusal examples.
> - `HTML_cleaned_raw_dataset/sg_90k_part1_html_cleaned.json` — HTML-cleaned source conversations, part 1.
> - `HTML_cleaned_raw_dataset/sg_90k_part2_html_cleaned.json` — HTML-cleaned source conversations, part 2.
>
> These use the same `conversations[].value` JSON format. To switch, replace the
> file argument in `hf download` and update `SHAREGPT_PATH`, including any
> subdirectory. Keep the revision pinned and use the same variant for every
> system comparison. See the [dataset files](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca).

#### Step 5b: Prepare TraceLab for agent-shaped workloads

On a login node with network access, clone the pinned source and download the
public dataset.

```bash
git clone https://github.com/uw-syfi/TraceLab.git "$AFD_WORK/deps/TraceLab"
git -C "$AFD_WORK/deps/TraceLab" checkout --detach \
  5c6550b0d08beff983e9159fe2575e7a2334c8c1

mkdir -p "$AFD_WORK/datasets/tracelab/v0.0.1"
export TRACELAB_DB="$AFD_WORK/datasets/tracelab/v0.0.1/syfi_coding_trace.duckdb"
curl -L --fail \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.duckdb \
  -o "$TRACELAB_DB"
printf '%s  %s\n' \
  '97715265367cc72376475f5d444c8e1900b88cab1482aa7b9a742894d9f15619' \
  "$TRACELAB_DB" | sha256sum -c -

```

These commands stage the source and data only. Install TraceLab's dependencies
in a separate environment when you need to run its analysis tools.

The release contains invocation lengths, session relationships, and tool timing
metadata. It does not provide complete original prompts and tool outputs for
literal replay. Use it to construct synthetic agent-shaped requests, with a
documented prefix-sharing and timing policy.
([TraceLab release](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.1),
[data schema](https://github.com/uw-syfi/TraceLab/blob/5c6550b0d08beff983e9159fe2575e7a2334c8c1/artifacts/utils/DB_SCHEMA.md))

### Step 6: Set up CCL-Bench analysis

This can run on a login node; GPU profiling itself belongs in a compute allocation.

```bash
module load conda
conda create -y --prefix "$AFD_WORK/envs/analysis" python=3.12
conda activate "$AFD_WORK/envs/analysis"
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="$AFD_WORK/cache/pip"
python -m pip install -r "$AFD_WORK/deps/ccl-bench/requirements.txt"
```

For subsequent analysis sessions, activate the existing environment from this
repository with:

```bash
source activate_ccl.sh
```

Source the script so the activation applies to your current terminal. It switches
from `serve` to `analysis` and sets `CCL_BENCH_ROOT` to the CCL-Bench checkout.
Use the serving environment for the inference server and request-generation client.

When profiling later, load the site-provided Nsight Systems module in the compute
job. CCL-Bench's trace metrics complement client-measured serving latency.
([CCL-Bench guide](https://github.com/cornell-sysphotonics/ccl-bench#readme))

Setup is now complete. The environment, weights, and datasets persist on shared
scratch across GPU allocations.
