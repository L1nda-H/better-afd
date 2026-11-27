# dc_fused_kernels

Overlay on `dc_mailbox`: same connector name, pool layout, slots, epochs and
ack protocol, and the same FFN side. Only the Attention-side pack and combine
kernels change (`FusedTransport`, `fused.cu`).

## What changes (Attention kernels per MoE layer, F = FFN ranks)

```
dc_mailbox  dispatch: [ids->int64] begin  pack x F  publish
            combine:  zero_(fp32)  wait  combine x F  ack  copy_(fp32->bf16)
fused       dispatch: begin  route  scatter  publish
            combine:  wait  combine  ack
```

- **route** (1 CTA): builds each token's destination mask from top-k ids and a
  per-layer expert→(FFN, local slot) table. Compacted rows come from a local
  block scan (warp ballots, a scan over warps, a carry across 1024-token
  tiles). The result is `rowmap[slot][f][token]` (row or -1) plus **one plain
  store of `count` per FFN**. dc_mailbox does one remote `atomicAdd_system` per
  routed token and FFN. Rows land in token order, so placement is
  deterministic.
- **scatter** (persistent grid, 2 CTAs/SM): reads each hidden row **once** and
  writes it to every FFN that needs it with 16 B stores. ids/weights/rows use
  coalesced stores. There is one system fence per CTA after a barrier, where
  dc_mailbox has one per thread in F kernels. The publish kernel still releases
  after this kernel completes.
- **combine** (gather): the FFN returns its row r of our range to row
  `f*cap + r` of our return region (dc_mailbox `return_kernel`). So the
  `rowmap` saved at dispatch is the inverse map. Each token sums its partials
  across FFNs in fp32 registers, in the same order as dc_mailbox, and writes
  bf16 straight into `ref`. Tokens routed nowhere (padding) get exact zeros.
  This needs no atomics, no fp32 scratch (64 MiB freed at 8192 tokens) and no
  FFN-side change. The kernel asserts that the FFN echoed the expected token.

Padding tokens arrive with ids = -1 (model.py masks rows at or above the
`real_tokens` device scalar), so they get no rows. Launch shapes depend only on
the token count, so CUDA graphs capture as before. Eager prefill uses the same
kernels up to capacity. int32 router ids are read directly (no cast kernel).

## Enable

```yaml
system:
  optimizations: [dispatch_combine, dc_mailbox, dc_fused_kernels]   # this order
```

`benchmarks/configs/dc_overlays.yaml` defines `a1_f3_dc_fused` and
`a2_f2_dc_fused`, which add mla_splits and tuned MoE tiles. Constraints are the
same as dc_mailbox (≤ 8 ranks per role) plus fewer than 65536 local experts.
`AFD_DC_FUSED_CTAS_PER_SM` (default 2) sizes the scatter grid.

## Measure

Run the dc_overlays sweep `*_dc_mailbox` vs `*_dc_fused` at low load (rates 1–4,
decode_heavy). Compare per-layer `send_attention`→`receive_ffn` CUDA-event time
and TPOT/ITL p50, then throughput at the knee.

## Validation status

- Passed: py_compile; nvcc `sm_80` build; `prepare --check` and
  `serve.py --dry-run` for both systems; a real `prepare` resolves the factory
  to `FusedConnector`; wrong order and double application are rejected.
- Passed on one A100-PCIE (all ranks on one device, A=2, F=3, E=16): dc_mailbox
  and fused rank sets ran side by side on identical inputs. Per FFN and source,
  the receive regions are bit-identical (same count; same rows, hidden, ids and
  weights after sorting by token). The fused combine is bit-exact against
  dc_mailbox's combine on the same return region, and final outputs are
  bit-exact. The run covered 6 eager steps (idle, skewed and prefill-sized
  bounds up to 1400 tokens, padding, masked tokens, int32 and int64 ids), CUDA
  graph capture with 4 replays, and eager steps afterwards. Epochs stayed in
  step. Direct tests also covered the scalar (unaligned) path and the n = 0
  count store.
- Not validated: cross-GPU IPC and NVLink ordering, especially the
  fence-per-CTA argument, and full serving. Run a 4-GPU pilot before trusting
  end-to-end numbers.

## Single-GPU microbenchmark

Setup: H = 2048, k = 6, 64 experts over 3 destinations, ids int32. Each cell is
µs per layer: the median of graph replays, then the median of 3 runs. "Old" is
dc_mailbox's pack (with the int64 cast) and its zero+combine+copy. All
destinations are on the same GPU, so this leaves out NVLink latency and
bandwidth and the cost of remote atomics. System fences on this PCIe card are
expensive and noisy, which inflates the old pack.

| tokens | pack old | pack new | | combine old | combine new | |
|---:|---:|---:|---:|---:|---:|---:|
| 16   | 41.5  | 17.5  | 2.4x | 24.4  | 5.7  | 4.3x |
| 128  | 80.6  | 25.1  | 3.2x | 26.8  | 6.1  | 4.4x |
| 512  | 134.0 | 33.4  | 4.0x | 35.5  | 8.0  | 4.4x |
| 1024 | 229.1 | 31.6  | 7.2x | 39.1  | 7.7  | 5.1x |
| 4096 | 959.9 | 124.8 | 7.7x | 248.6 | 56.1 | 4.4x |
