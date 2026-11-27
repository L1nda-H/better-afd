# Expert batching

FFN-side batching policy on top of `dispatch_combine`. Select it after
`dispatch_combine`; it re-registers the same connector name with a subclass
whose FFN transport runs routed experts in **waves** instead of one lockstep
pass per MoE layer. Attention-side code and the wire format are unchanged.

```yaml
system:
  optimizations: [dispatch_combine, mla_splits, expert_batching]
  connector_options:
    connector_extra_config:
      mode: threshold
      max_waves: 2
      max_wait_us: 50
```

## Why

In `dispatch_combine` the FFN waits until **every** Attention rank has
published a layer before running experts. A slow rank (e.g. one with a large
eager prefill) holds back the fast ones: they cannot continue to the next layer
until the FFN returns their combine. With waves, the FFN runs experts on the
sources that have arrived, returns their partials right away, and then serves
the stragglers. Fast ranks overlap their next layer with the straggler's work.

Trade-off: an extra wave means one more `fused_experts` launch with smaller
batches. Masked rows (ids = -1) are skipped by the expert GEMMs
(`ignore_invalid_experts`), but activation/zero/sum passes still cover the full
receive buffer.

## Knobs

All in `connector_options.connector_extra_config`, validated at YAML load
(`options.py`):

| Option | Default | Meaning |
| --- | --- | --- |
| `mode` | `lockstep` | `lockstep` = exactly `dispatch_combine`; `threshold` = waves |
| `max_waves` | 2 | Expert passes per MoE layer (2..8 in threshold mode) |
| `max_wait_us` | 100 | Wait for stragglers, timed from the wave's first arrival |
| `min_tokens` | 0 | Fire early once this many rows have arrived (0 = off) |
| `min_sources` | 1 | ...and at least this many Attention ranks |
| `max_wave_tokens` | 0 | Queue cap: fire at this many rows; defer sources past it (0 = off) |
| `in_graphs` | false | Also use waves in CUDA-graph decode (untested) |
| `stats_interval_steps` | 0 | Log per-wave sources/rows/timer-fire rates every N steps (host sync) |

A wave fires when all remaining sources have arrived, or a token/queue trigger
is met, or the timer expires. The last wave always takes every remaining
source, so each Attention rank receives exactly one combine per layer.

## How

`batching.cu` adds FFN-only kernels that share `dispatch_combine/ipc.cu`'s
mailbox layout and epoch protocol (`integration.py` checks the layout anchors):
`gather` (one GPU thread polls the mailbox headers and writes a per-source
`take` mask), plus masked `unpack`, `ack`, `begin`, `return` and `publish`.
The host only fixes the wave count per step, so shapes stay static and the
decisions stay on the GPU. `transport.py` runs gather → unpack → ack →
experts → return → publish per wave inside `execute()`; `send_ffn()` then
only advances the round. With one wave the base `dispatch_combine` methods run
unchanged.

Limits: cannot stack with `dc_mailbox` / `dc_fused_kernels` (they replace the
same transport); at most 64 Attention ranks; waves only help with more than one
Attention rank.

Sweep: `benchmarks/configs/expert_batching.yaml`.
