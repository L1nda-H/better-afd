# dc_pingpong

FFN-side schedule change on top of `dc_mailbox` (and `dc_fused_kernels`). The
Attention side, the pool layout, slots and epochs are unchanged.

## What changes

dc_mailbox's FFN, per MoE layer:

```
wait(all sources) -> experts(all rows) -> return(all) -> ack(all)
```

dc_pingpong serves the Attention sources one at a time, in rank order:

```
for source i: wait(i) -> experts(rows of i) -> return(i) -> ack(i)
```

Source 0 gets its layer-L results while the FFN is still on source 1, so it
starts layer L+1's attention early. The two DP Attention ranks settle half a
phase apart: the FFN works on one rank's tokens while the other runs attention.

```
dc_mailbox   A0: [attn]......[attn]......      FFN: ....[ex 0+1]....[ex 0+1]
             A1: [attn]......[attn]......
pingpong     A0: [attn]..[attn]..[attn]        FFN: ..[ex0][ex1][ex0][ex1]
             A1: [attn]....[attn]..[attn]
```

The DP ranks are the micro-batches, so unlike DBO no Attention batch is split.
The cost is one `fused_experts` call per source (weights are read once per
source), so small, weight-bound decode steps can get slower.
`AFD_PINGPONG_MIN_ROWS` (default 0) keeps the single pass when any source's
bound is below that many rows.

Rows of source i already sit at `[offset_i, offset_i + bound_i)` of the
contiguous receive region, so experts run on views. `pingpong.cu` holds
single-peer copies of dc_mailbox's begin/publish/wait/ack kernels.

## Prior work

The ping-pong pipeline between attention and FFN is MegaScale-Infer's
(arXiv 2504.02263), which splits each attention batch into micro-batches. Here
the DP Attention ranks themselves are the micro-batches and only the FFN's
schedule changes.

## Enable

```yaml
system:
  optimizations: [dispatch_combine, mla_splits, dc_mailbox, dc_fused_kernels, dc_pingpong]
```

Requires `type: afd`, at least 2 Attention ranks, and dc_mailbox earlier (and
dc_fused_kernels earlier when used). See the `pingpong` system in
`benchmarks/configs/component_ablation.yaml`.

## Results

On top of `tuned_moe` (2A/2F): +10% decode_heavy r128 and +35% prefill_heavy
r48 output tok/s, and +8.5% / +15% over expert batching at its best stack.
Full tables are in the main README's
[component ablation](../../README.md#component-ablation).
