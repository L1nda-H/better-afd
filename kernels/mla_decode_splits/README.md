# MLA decode split-count tuning (DeepSeek-V2-Lite, A100-80GB)

## Why
On A100, vLLM decodes DeepSeek-V2-Lite's MLA attention with `TRITON_MLA`, a
split-KV ("flash-decoding") kernel:
1. Each request's KV cache is cut into `num_kv_splits` chunks.
2. The chunks are attended to in parallel.
3. A second kernel merges the partial results.

More splits mean more parallelism, but more partial results to write and merge.

vLLM chooses the count in `triton_mla._compute_num_kv_splits`:
`next_pow2(max_seq_len / 512)`, capped at 2 × SM count. It never looks at batch
size. Under CUDA graphs, which are how all our decode runs, the graphs are
captured with `max_seq_len = max_model_len`
(`vllm/v1/worker/gpu/model_states/default.py`). So with our `max_model_len:
4096`, **every decode step runs 8 splits**, whatever the batch size or real
context. Our workloads' contexts are about 256–2,300 tokens.

## What it does
`bench_mla_splits.py` times `decode_attention_fwd` (both stages, replayed from a
CUDA graph) over:

| Dimension | Values |
|---|---|
| Batch per GPU | 1–1024 |
| Context | 256–4096 |
| Splits | 1–32 |

Shape: DeepSeek-V2-Lite, 16 heads, latent KV 512 + RoPE 64, page size 16, BF16.
Every request has the same context length.

## Outputs
- `results/mla_splits.csv`: time for every (batch, context, splits) point.
- `results/best_splits.json`: the best split count for each batch and context.
- `results/mla_decode_splits.{png,pdf}`:
  - Left: a heatmap of the speedup of the best split count over the served 8,
    labelled with the winning count.
  - Right: kernel time against split count at a chat-like context.

## Run
    sbatch scripts/run_kernel_tuning.sh       # also runs ../fused_moe_tuning
    python3 kernels/mla_decode_splits/plot_mla_splits.py --context 512   # replot

## Using the result in serving (not done yet)
Any split count gives correct results; the count only changes speed. So a
batch-size-keyed table from `best_splits.json` can safely replace the rule,
including inside CUDA graphs, where the batch size is known at capture time.

That needs a small patch to `TritonMLAImpl.forward_mqa`, delivered as a project
optimization in `optimizations/` (the vLLM install is never edited).

This is a kernel-level result. The end-to-end gain depends on attention
decode's share of each step, which an nsys profile would measure.
