# dc_mailbox

Overlay on `dispatch_combine`: same connector name, model patch, FFN runner and
validation, but a different mailbox layout and handshake (`MailboxTransport`).

## What changes

dispatch_combine gives every sender one single-slot mailbox per receiver. The
FFN copies each source's mailbox into separate hidden/ids/weights buffers
(`unpack`), runs experts, and only then can a slot be reused. A sender's
`begin` polls the receiver's ack flag over the peer link and resets the remote
row counter.

dc_mailbox:

- **Contiguous FFN receive region.** Source *i* writes its rows straight into
  the FFN region at row offset `sum(bounds[:i])` (bounds = per-step DP counts,
  clamped to >= 1, identical on all ranks). `fused_experts` runs on views of the
  mailbox. Rows `[count_i, bound_i)` are padded (`ids=-1`, `weights=0`) by the
  wait kernel each round, so there is no full-buffer memset and no unpack.
- **Double buffering.** Two slots per (peer, direction), `slot = parity*STAGES
  + stage` with `parity = MoE-layer position % 2` and `STAGES = 1`. A sender
  reuses a slot after the ack from two layers back.
- **Receiver-pushed acks.** The receiver writes the ack into the *sender's*
  pool and resets its own row counter, so `begin` polls local memory.

```
dispatch_combine  A: begin(remote poll+reset) pack publish ...... wait combine ack
                  F: wait unpack ack experts begin(remote poll) return publish
dc_mailbox        A: begin(local poll) pack publish ............. wait combine ack
                  F: wait+pad experts(in place) begin(local) return publish ack
```

## Why it should help

The unpack copy (a full hidden-state copy per layer on the FFN) goes away. The
remote ack poll and counter reset leave the per-layer critical path. The slot
indexing already has a stage axis, so microbatch overlap (DBO) can add slots
without changing the layout again.

## Enable

Only together with `dc_fused_kernels`: the pair is one ablation step (only
the pair has been measured), and `optimizations/registry.py` rejects either
one alone.

```yaml
system:
  optimizations: [dispatch_combine, dc_mailbox, dc_fused_kernels]   # this order
```

See `benchmarks/configs/dc_overlays.yaml` (the `*_dc_fused` systems, with
mla_splits and tuned MoE tiles) and `benchmarks/configs/ablation.yaml` (`dc_fused`).

## Interface for a fused pack (dc_fused_kernels)

`MailboxTransport.destinations(slot)` returns one `DispatchDest(hidden, ids,
weights, rows, count, bound)` per FFN rank (C: `struct DispatchDest` in
`mailbox.cu`). All fields are device addresses valid on the Attention rank and
already offset to this source's first row. Rows `r < bound` go to
`hidden + r*H` (bf16), `ids + r*k` (int32, FFN-local ids, -1 = not local),
`weights + r*k` (fp32), `rows + r` (int32 source token). Before `publish`,
`*count` must hold the rows written (atomic counter as now, or a plain store of
a prefix sum). The receiver resets `count` to 0 on ack. Use
`self.slot()`/`self.begin(slot)`/`self.publish(slot)` around the pack. Return
targets are in `self.routes[slot]` (`ReturnRoute`, FFN side).

## Constraints

Everything dispatch_combine requires (single node, TP1, BF16, eager or
`FULL_DECODE_ONLY`, no DBO), plus at most 8 ranks per role. Row offsets are
baked into captured graphs. The plugin pads graph steps uniformly across DP
ranks, and `plan()` rejects a non-uniform graph step. Pools are bounded by the
same per-source capacity (`max_num_batched_tokens`). Each rank logs its pool
size and the dispatch_combine equivalent at startup. For a1_f3 with 8192
tokens: about 65 MiB per FFN rank and 192 MiB on the Attention rank, against
about 130 MiB per rank plus 32 MiB of FFN unpack buffers for dispatch_combine.
The Attention pool grows with `ffn_size`.

## Measure

- Per-layer `send_attention` to `receive_ffn` CUDA-event time at low load
  (rate 1–4, decode_heavy), dc_base vs dc_mailbox.
- `dc_overlays.yaml` sweep for a1_f3 and a2_f2: TPOT/ITL p50 at low rates,
  throughput at the knee.

## Validation status

- Done (CPU): `py_compile`; nvcc 12.9 `sm_80` build; `prepare --check` and
  `serve.py --dry-run` for all `dc_overlays.yaml` systems; a real `prepare`
  (factory re-registration resolves to `MailboxConnector`); an address-arithmetic
  test (Attention and FFN agree on every pointer, ranges are disjoint, and all
  ranges fit in the pool) for a1_f3, a2_f2, a3_f1 and a4_f4.
- Done (one login-node A100, every "rank" on the same device, one stream): 5
  eager steps with changing and idle bounds, partial padding and an odd layer
  count, then CUDA-graph capture and 4 replays, then eager again. Combined
  outputs match a naive MoE reference to under 1% relative error, and epochs
  stay in step.
- Not yet validated: cross-GPU IPC (`initialize`, peer visibility and ordering
  across devices) and full serving through the plugin. Run a 4-GPU pilot
  before trusting any numbers.
