# dc_wait_hybrid

FFN-side schedule on top of `dc_mailbox` (and `dc_fused_kernels`). It combines
`expert_batching`'s wait0 policy (serve whichever Attention rank arrived first)
with dc_pingpong's stack (mailbox transport, fused pack/combine, CUDA-graph
decode). Attention, the pool layout, slots and epochs are unchanged.

## What changes

| | per MoE layer on the FFN |
|---|---|
| dc_mailbox | wait(all) → experts(all) → return(all) → ack(all) |
| dc_pingpong | for i in rank order: wait(i) → experts(i) → return(i) → ack(i) |
| dc_wait_hybrid | 2 waves: wave 0 takes every source that has arrived once any has; wave 1 takes the rest |

Each wave runs `gather → mask → experts → begin/return/publish/ack (taken sources)`.
The decisions are made on the GPU (`hybrid.cu`), so launch shapes are static and
the schedule also runs inside CUDA-graph decode.

- **Arrival order, not rank order.** When rank 1 arrives first (rank 0 stuck in
  an eager prefill), it is served right away. dc_pingpong would idle until
  rank 0 published.
- **Merging.** When both sources are already there, wave 0 takes both and wave 1
  is fully masked. Masked rows (`ids = -1`) are skipped by the expert GEMMs, so
  the empty wave reads no expert weights. dc_pingpong always pays a second
  weight read, which is what hurts small, weight-bound decode steps.
- **Masking.** Experts read a private routing buffer, not the shared receive
  region, because an untaken source may still be writing its rows. Each wave
  runs `fused_experts` over the full region, so the elementwise passes cover
  `sum(bounds)` rows twice per layer (dc_pingpong covers each source's rows once).

## Knobs

| Env | Default | Meaning |
|---|---|---|
| `AFD_HYBRID_IN_GRAPHS` | 1 | 0 keeps CUDA-graph decode steps single-pass |
| `AFD_HYBRID_STATS_STEPS` | 0 | Every N steps print the wave-0 merge rate and rows/layer (host sync) |

## Enable

```yaml
system:
  optimizations: [dispatch_combine, mla_splits, dc_mailbox, dc_fused_kernels, dc_wait_hybrid]
```

Needs `type: afd`, at least 2 Attention ranks, and dc_mailbox earlier in the list
(dc_fused_kernels too, when used). It cannot be combined with dc_pingpong.
The three-way comparison is in `benchmarks/configs/dc_wait_hybrid.yaml` and
`scripts/run_dc_wait_hybrid.sh`.

## Results (2A2F, DeepSeek-V2-Lite, Perlmutter A100)

Three-way comparison, job 62198759, 2 repeats, `benchmarks/configs/dc_wait_hybrid.yaml`.
Output tok/s change vs dc_pingpong (wait0 = `expert_batching` threshold, 2 waves, wait 0):

| point | dc_wait_hybrid | wait0 |
|---|---|---|
| prefill_heavy r48 | −4.4% | −12.4% |
| chat r48 | −0.3% | 0.0% |
| chat r160 | −5.5% | −11.6% |
| chat r256 | −9.1% | −15.9% |
| decode_heavy r128 | −8.1% | −13.2% |

dc_pingpong also has the best TPOT p50 at every point. Greedy outputs (16 prompts,
`scripts/greedy_check.py`) match across all three systems.

Why the hybrid loses: wave 0 took both sources in **0.0%** of layers, even at
chat r48. The DP ranks settle half a phase apart, so merging never happens and
the hybrid only pays for two full-buffer masked expert passes per layer.

Headroom check (job 62233840, `benchmarks/configs/dc_headroom.yaml`, with
`AFD_PINGPONG_STATS_STEPS`): dc_pingpong was blocked on source i while a later
source had already arrived in only **0.1%** of 309k waits (244 ms over a ~7 min
run, mostly warmup). Serving in arrival order has essentially no headroom over
fixed rank order. Pingpong's FFN found its source not yet published on ~50% of
waits, so at 2A2F the FFN has slack and Attention is the bottleneck.

Summarize runs with `scripts/summarize_runs.py <runs dir> --ref a2_f2_pingpong`.
