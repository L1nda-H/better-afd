# mla_splits: batch-aware MLA decode split count

## What it changes
On A100, vLLM decodes DeepSeek-V2-Lite attention with the `TRITON_MLA` split-KV
kernel. vLLM picks `num_kv_splits = next_pow2(max_seq_len / 512)`
(`triton_mla._compute_num_kv_splits`). It never looks at batch size. CUDA graphs
are captured with `max_seq_len = max_model_len`, so at `max_model_len: 4096`
every graph-replayed decode step uses **8 splits**.

This optimization chooses the split count from the decode batch per GPU
instead, using `SPLITS_BY_BATCH` in `__init__.py`:

| batch | 1 | 8 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|
| splits | 16 | 8 | 4 | 8 | 4 | 4 | 2 | 1 |

A batch between two entries uses the nearest entry in log2.

How it is installed (`integration.py`, `patch.py`):
- `apply()` adds a wrapper to the end of `afd_plugin/__init__.py` in the
  prepared runtime copy, never in the source checkout. The wrapper rebinds
  `register_afd`, so it runs the original and then calls `patch.install()`.
- vLLM loads `register_afd` as a `vllm.general_plugins` entry point, so the
  patch runs in every vLLM process.
- `install()` wraps three things:
  - `TritonMLAImpl.forward_mqa` records the batch size of the call.
  - `_compute_num_kv_splits` returns the table value for that batch.
  - `_reserve_attn_logits_workspace` records how much workspace was reserved.

## Why it helps
Measured in `kernels/mla_decode_splits/results/mla_splits.csv` (A100-80GB,
kernel only, CUDA-graph replay). Table count vs vLLM's 8 splits, in µs:

| batch, context | 8 splits | table | speedup |
|---|---|---|---|
| 1, 2048 | 39.3 | 26.3 | 1.50x |
| 128, 256 | 92.0 | 67.3 | 1.37x |
| 256, 512 | 237.5 | 188.1 | 1.26x |
| 512, 256 | 354.3 | 188.9 | 1.88x |
| 1024, 256 | 696.0 | 315.6 | 2.21x |

The real context is not known when a graph is captured. So each batch size
uses one count: the one with the lowest geometric-mean slowdown against the
best count for each context, over contexts 256–4096. That trade-off loses at
some points, for example batch 1 at context 256 (0.84x) and batch 128 at
context 4096 (0.91x). Batches 8 and 64 keep 8 splits, so nothing changes for them.

## Enable
```yaml
system:
  type: colocated        # or afd, e.g. optimizations: [dispatch_combine, mla_splits]
  optimizations: [mla_splits]
  plugin_source: ${AFD_WORK}/deps/afd-plugin
```
It works for both `colocated` and `afd` systems; `configure()` rejects any other type.

## Limits and assumptions
- The table comes from A100-SXM4-80GB, DeepSeek-V2-Lite (16 heads, latent 512 +
  RoPE 64, page 16, BF16), with every request in a batch at the same context
  length. It only affects the `TRITON_MLA` backend.
- The split count never makes `batch × splits` exceed the workspace vLLM
  reserved (`max_num_seqs` × vLLM's default count at `max_model_len`). When it
  would, the count is halved until it fits.
- It falls back to vLLM's default in these cases:
  - `VLLM_BATCH_INVARIANT` is set.
  - The call is outside `forward_mqa`.
  - The workspace was never reserved through the metadata builder.
- Any split count gives correct output. Only speed changes.
- Uncommitted working-tree change: `patch.py` also logs once at install, and
  once for each batch size (`mla_splits: decode batch B -> S KV splits (vLLM
  default D)`). This shows which count each captured graph uses.

## Validation and results
- Kernel sweep: `kernels/mla_decode_splits/` (README, `bench_mla_splits.py`,
  `results/`). Run it with `scripts/run_kernel_tuning.sh`.
- End-to-end ablation: `benchmarks/configs/kernel_tuning.yaml` (systems
  `*_splits` and `*_both`), run by `scripts/run_kernel_ablation.sh`. The output
  goes to `/global/cfs/cdirs/m4999/team11/runs/kernel-tuning`. Only the
  `*_splits` systems have run (1 repeat). Against the same system without
  `mla_splits`, they gain +6.1% / +7.8% tok/s at chat r160 (colocated / AFD),
  +8.0% / +8.5% at prefill_heavy r48, and +2.0% at decode_heavy r128
  (colocated only). The `*_moe` and `*_both` systems have no results yet.
