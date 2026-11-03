# Reproduce the AFD baseline comparison

This guide reproduces the November 2, 2026 experiment in
[afd_baseline_comparison_results.md](afd_baseline_comparison_results.md), using
[scripts/run_afd_smoke.sh](scripts/run_afd_smoke.sh). AFD and colocated serving
run sequentially on the same four-GPU node. Timings and generated text can vary
between runs; numerical equivalence remains unverified.

The original successful run is preserved at:

~~~text
/pscratch/sd/e/ec769/better-afd-work/runs/20261102T192625Z-afd-smoke-fixed-cache
~~~

Its `runner.sh` matches the repository's smoke runner. Job `60703717` ran on
`nid001008` for approximately 18 minutes, excluding queue time.
[afd_baseline_log.md](afd_baseline_log.md) records the startup attempts and fixes.

## 1. Match the configuration

| Component | Recorded configuration |
| --- | --- |
| Hardware | One Perlmutter node, four NVIDIA A100-SXM4-40GB GPUs, SM80, NVLink between all GPU pairs |
| Driver | `580.178.04` |
| Python | `3.12.16` |
| vLLM | `0.30.0+cu129`, CUDA 12.9 wheel |
| PyTorch / NCCL | `2.13.0+cu129` / `2.29.7` |
| Transformers / Triton | `5.22.1` / `3.7.1` |
| AFD plugin | `0.30.0rc2`, commit `39017a137d7809bd0ab7cda4a86697e2a6b7a522` |
| Model | `deepseek-ai/DeepSeek-V2-Lite`, revision `604d5664dddd88a0433dbae533b7fe9472482de0`, BF16 |
| Dataset | `anon8231489123/ShareGPT_Vicuna_unfiltered`, revision `192ab2185289094fc556ec8ce5ce1e8e587154ca`, file `ShareGPT_V3_unfiltered_cleaned_split.json` |

Both servers use ModelRunnerV2, eager execution, DBO off, native PyTorch
sampling, TP1, expert parallelism, and `allgather_reducescatter`. Shared controls
are `max-model-len=4096`, `max-num-seqs=64`, `max-num-batched-tokens=1024`,
`gpu-memory-utilization=0.85`, chunked prefill on, prefix caching off,
asynchronous scheduling off, server seed 0, `generation-config=vllm`, and one
API process per server launch.

| System | GPU assignment and parallelism |
| --- | --- |
| AFD 2A2F | Attention on GPUs `0,1`, FFN on `2,3`; DP2/TP1 per role, FFN EP2; `P2pNcclAFDConnector`; gating on FFN (`compute_gate_on_attention=false`) |
| Colocated | All four GPUs; DP4/TP1/EP4; no AFD role configuration |

The Attention API uses `127.0.0.1:18000`; FFN uses HTTP port `18001`.
AFD rendezvous uses port `6269` and timeout 600 seconds. DP RPC ports are
`29550` (Attention), `29560` (FFN), and `29570` (colocated). Complete launch
arguments are in the runner and each run's `commands.sh` / `launch-config.sh`.

## 2. Select the runtime and inputs

On a Perlmutter login node, reuse the staged runtime that produced the results:

~~~bash
cd /global/homes/e/ec769/better-afd
export AFD_REPO="$PWD"
export AFD_WORK=/global/cfs/cdirs/m4999/team11
export AFD_SERVE_ENV=/pscratch/sd/e/ec769/better-afd-work/envs/serve-staged-20261102T190515Z

module load conda
module unload cudatoolkit 2>/dev/null || true
eval "$(conda shell.bash hook)"
source "$AFD_REPO/env.sh" ""
conda activate "$AFD_SERVE_ENV"

test -f "$MODEL_PATH/model.safetensors.index.json"
test -f "$SHAREGPT_PATH"
python -m pip check
python - <<'PY'
import importlib.metadata as md
import importlib.util
import os
import sys
from pathlib import Path

assert sys.version_info[:3] == (3, 12, 16), sys.version
expected = {
    "vllm": "0.30.0+cu129",
    "torch": "2.13.0+cu129",
    "vllm-afd-plugin": "0.30.0rc2",
    "transformers": "5.22.1",
    "triton": "3.7.1",
}
for name, version in expected.items():
    actual = md.version(name)
    print(name, actual)
    assert actual == version, (name, actual, version)
origin = Path(importlib.util.find_spec("afd_plugin").origin).resolve()
print("plugin source:", origin)
assert origin.is_relative_to(Path(os.environ["AFD_SERVE_ENV"]).resolve())
assert any(e.name == "afd" for e in md.entry_points(group="vllm.general_plugins"))
PY
git -c safe.directory="$AFD_WORK/deps/afd-plugin" \
  -C "$AFD_WORK/deps/afd-plugin" rev-parse HEAD
~~~

The printed commit must match section 1. By default `env.sh` selects:

~~~text
MODEL_PATH=/global/cfs/cdirs/m4999/team11/models/DeepSeek-V2-Lite
SHAREGPT_PATH=/global/cfs/cdirs/m4999/team11/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json
~~~

The staged environment contains a local `afd_plugin` copy in `site-packages`,
avoiding the shared-filesystem import delays encountered in the first attempt.
The runner fixes `AFD_WORK` to the shared team directory; `AFD_SERVE_ENV` selects
the runtime. Exported `MODEL_PATH` and `SHAREGPT_PATH` can override the inputs.

If the staged environment has expired, create a private scratch copy of the
shared runtime and plugin, then repeat the version and source checks above:

~~~bash
export AFD_SERVE_ENV="$PSCRATCH/better-afd-work/envs/serve-reproduce-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$(dirname "$AFD_SERVE_ENV")"
conda create -y --prefix "$AFD_SERVE_ENV" --clone "$AFD_WORK/envs/serve" --copy
cp -a "$AFD_WORK/deps/afd-plugin/afd_plugin" \
  "$AFD_SERVE_ENV/lib/python3.12/site-packages/"
conda activate "$AFD_SERVE_ENV"
~~~

This fallback depends on the shared installation retaining the recorded
versions and plugin commit. The original `packages.txt` has the full package
inventory. [SETUP.md](SETUP.md) covers provisioning pinned source, weights, and
data if the shared installation is unavailable. Reusing existing assets does
not require rerunning `setup.sh`.

## 3. Allocate four GPUs and run

From the login shell, request one complete A100 40 GB node using an authorized
GPU charging account (`m4999` is the project used by this setup):

~~~bash
export AFD_ACCOUNT=m4999
salloc -A "$AFD_ACCOUNT" -C 'gpu&hbm40g' -q interactive \
  -N 1 --ntasks-per-node=1 --gpus-per-node=4 -c 128 -t 01:00:00
srun --ntasks=1 --gpus-per-task=4 --gpu-bind=none --cpu-bind=none --pty bash -l
~~~

Run the next block inside the compute-node shell. `AFD_SERVE_ENV` is inherited
from section 2; explicitly export it again if starting a separate shell.

~~~bash
set -eo pipefail
cd /global/homes/e/ec769/better-afd
export AFD_REPO="$PWD"
test -n "$SLURM_JOB_ID"
test -x "$AFD_SERVE_ENV/bin/python"

export AFD_WORK=/global/cfs/cdirs/m4999/team11
source "$AFD_REPO/env.sh" ""
export RUN_DIR="$PSCRATCH/better-afd-work/runs/$(date -u +%Y%m%dT%H%M%SZ)-afd-baseline-reproduce"
mkdir -p "$(dirname "$RUN_DIR")"
mkdir "$RUN_DIR"

# Preserve the scripts and input fingerprints before running.
cp scripts/run_afd_smoke.sh "$RUN_DIR/runner.sh"
cp scripts/check_nccl.py env.sh "$RUN_DIR/"
git rev-parse HEAD > "$RUN_DIR/project-commit.txt"
sha256sum "$SHAREGPT_PATH" "$MODEL_PATH/config.json" \
  "$MODEL_PATH/tokenizer.json" "$MODEL_PATH/model.safetensors.index.json" \
  > "$RUN_DIR/input-hashes.txt"

bash scripts/run_afd_smoke.sh "$RUN_DIR" 2>&1 | tee "$RUN_DIR/allocation.log"
~~~

The runner verifies four A100 40 GB GPUs and performs NCCL all-reduce and BF16
P2P checks for pairs `0↔2` and `1↔3`. It starts FFN before Attention, waits for
the Attention API, runs the four AFD tasks below, stops AFD, starts colocated
serving, and runs the two colocated tasks.

| Output JSON under `RUN_DIR` | Concurrency | Generation budget |
| --- | --- | --- |
| `afd/smoke-serial.json` | 1 | Dataset response length; `--ignore-eos` |
| `afd/smoke-concurrent.json` | 8 | Dataset response length; `--ignore-eos` |
| `afd/correctness-serial.json` | 1 | 32 tokens maximum; normal EOS |
| `afd/correctness-concurrent.json` | 8 | 32 tokens maximum; normal EOS |
| `colo/correctness-serial.json` | 1 | 32 tokens maximum; normal EOS |
| `colo/correctness-concurrent.json` | 8 | 32 tokens maximum; normal EOS |

Every benchmark invocation uses 20 measured ShareGPT requests, 10 warmup
requests, client seed 0, temperature 0, `--request-rate inf`, and
`--max-concurrency 1` or `8`. Requests use `/v1/completions` with the local model
tokenizer. Warmups are excluded from the 20 measured requests. Concurrency is
the client's limit on requests in flight, independent of the GPU count.

**The comparison table uses the four `correctness-*.json` files.** The 32-token
setting changes ShareGPT length filtering, so these samples differ from the
full-length smoke samples. Full-length colocated tests were not run.

The runner places Hugging Face, vLLM, Triton, TorchInductor, and FlashInfer
workspace caches under `$PSCRATCH/better-afd-work/cache`, enables offline model
access, and sets `VLLM_USE_FLASHINFER_SAMPLER=0` for both systems. Preserve these
settings: the earlier attempt failed on a home-cache file lock (`Errno 524`).
CUDA graphs, DBO, and profiling remain disabled.

## 4. Validate artifacts and rebuild the table

Run this with `RUN_DIR` exported to the new artifact directory. It uses only
the Python standard library, so it can also run on the login node. To inspect
the original results without allocating GPUs, set:

~~~bash
export RUN_DIR=/pscratch/sd/e/ec769/better-afd-work/runs/20261102T192625Z-afd-smoke-fixed-cache
~~~

For a new run, retain `RUN_DIR` from section 3. The following command reads the
JSON and prints the table without modifying artifacts:

~~~bash
python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["RUN_DIR"])
results = {}
tasks = [
    ("afd", "smoke-serial", 1),
    ("afd", "smoke-concurrent", 8),
    ("afd", "correctness-serial", 1),
    ("afd", "correctness-concurrent", 8),
    ("colo", "correctness-serial", 1),
    ("colo", "correctness-concurrent", 8),
]
for system, name, concurrency in tasks:
    path = root / system / f"{name}.json"
    r = json.loads(path.read_text())
    assert r["num_prompts"] == r["completed"] == 20, path
    assert r["failed"] == 0 and not any(r["errors"]), path
    assert r["max_concurrency"] == concurrency and r["request_rate"] == "inf", path
    assert len(r["generated_texts"]) == len(r["input_lens"]) == len(r["output_lens"]) == 20, path
    assert r["total_output_tokens"] == sum(r["output_lens"]) > 0, path
    if name.startswith("correctness"):
        assert all(0 < n <= 32 for n in r["output_lens"]), path
    results[system, name] = r

prompts = json.loads((root / "correctness-prompts.json").read_text())
assert len(prompts) == 20 and all(p["max_tokens"] == 32 for p in prompts)
for (system, name), r in results.items():
    if name.startswith("correctness"):
        assert r["input_lens"] == [p["prompt_len"] for p in prompts]
        assert sum(r["input_lens"]) == 4668, "Prompt selection differs from original"

print("All six tasks: 20/20 completed, zero errors; matched short-run prompt lengths.\n")
print("| System | Concurrency | Completed | Errors | Output tokens | Output tokens/s | Median TTFT (ms) | Median ITL (ms) | Median response time (s) |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for mode, concurrency in [("serial", 1), ("concurrent", 8)]:
    for system, label in [("afd", "AFD 2A2F"), ("colo", "Colocated")]:
        r = results[system, f"correctness-{mode}"]
        print(f"| {label} | {concurrency} | {r['completed']}/20 | {r['failed']} | "
              f"{r['total_output_tokens']} | {r['output_throughput']:.2f} | "
              f"{r['median_ttft_ms']:.1f} | {r['median_itl_ms']:.1f} | "
              f"{r['median_e2el_ms'] / 1000:.2f} |")

print("\nAFD full-length smoke checks:")
for mode in ("serial", "concurrent"):
    r = results["afd", f"smoke-{mode}"]
    print(f"  {mode}: {r['total_output_tokens']} tokens, {r['output_throughput']:.2f} tokens/s")

print("\nExact-output comparisons (request success does not establish numerical equivalence):")
comparison = json.loads((root / "correctness-comparison.json").read_text())
for pair, stats in comparison.items():
    print(f"  {pair}: {stats['exact_matches']}/{stats['total']}")
print("\nWhitespace-only short-run output indices:")
for system in ("afd", "colo"):
    for mode in ("serial", "concurrent"):
        texts = results[system, f"correctness-{mode}"]["generated_texts"]
        print(f"  {system}-{mode}:", [i for i, text in enumerate(texts) if not text.strip()])
PY
~~~

The metric mapping is `output_throughput` for aggregate output tokens/s,
`median_ttft_ms` for first-token latency, `median_itl_ms` for token intervals,
and `median_e2el_ms / 1000` for response time in seconds. Response time excludes
waiting in the benchmark client's concurrency queue.

The original output is:

| System | Concurrency | Completed | Errors | Output tokens | Output tokens/s | Median TTFT (ms) | Median ITL (ms) | Median response time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AFD 2A2F | 1 | 20/20 | 0 | 636 | 16.81 | 75.6 | 58.8 | 1.89 |
| Colocated | 1 | 20/20 | 0 | 636 | 17.47 | 70.9 | 55.4 | 1.79 |
| AFD 2A2F | 8 | 20/20 | 0 | 640 | 105.96 | 156.9 | 60.6 | 2.03 |
| Colocated | 8 | 20/20 | 0 | 636 | 82.59 | 124.4 | 58.8 | 1.94 |

The original AFD full-length runs each produced 5,502 tokens, at 16.83 tokens/s
serially and 80.72 tokens/s concurrently. Cross-system exact-text agreement was
12/20 serially and 10/20 concurrently; serial/concurrent agreement was 11/20
within each system. Whitespace-only short outputs occurred at zero-based
indices `4,6,12` in all four short runs. These counts describe the original
observations and are not pass criteria for future text generation.

Compare `correctness-prompts.json` with the original artifact to verify the
actual prompt text, in addition to the length checks above. Retain generated
text differences for investigation. Numerical equivalence remains unverified.

## 5. Cleanup and retained evidence

The runner stops its server process groups on success or failure and appends
checkpoints to the repository's `afd_baseline_log.md`. Retain `allocation.log`
as the run-specific record. After completion, check `nvidia-smi` for released
worker memory, then `exit` the compute shell and `exit` the allocation shell
when finished to release the node.

Retain `hardware.json`, `gpu.txt`, `topology.txt`, `nccl-preflight.log`,
`packages.txt`, `plugin-commit.txt`, `serving-env.txt`, `runtime-env.sh`,
`launch-config.sh`, `commands.sh`, all three server logs, six result JSON files
and client logs, `correctness-prompts.json`, and `correctness-comparison.json`.
The original archive also has manually prepared `smoke-summary.json` and
`checkpoint-log-full.md`; the runner does not generate those two files.

If startup fails, inspect both AFD server logs before rerunning. Check the
scratch runtime/plugin path, writable scratch caches, free ports, and matching
AFD role configuration. Intentional SIGTERM shutdown can produce native worker
ERROR lines; assess them alongside client results and shutdown timing.

This reproduces one short trial per configuration. It does not run repeated
load sweeps, CUDA graphs, DBO experiments, or profiling. Use
[EXPERIMENTS.md](EXPERIMENTS.md) for those subsequent measurements.
