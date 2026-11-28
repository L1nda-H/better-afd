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
| `in_graphs` | false | Also use waves in CUDA-graph decode (works, but no gain; see [Graph decode](#graph-decode)) |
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

## Results

Sweep `benchmarks/configs/expert_batching.yaml` (`scripts/run_expert_batching.sh`,
data in `runs/expert-batching/`): AFD 2A/2F, `dispatch_combine` + `mla_splits`,
2000 requests per point, one repeat, 4× A100-80GB, overlay digest `ab704e8e`
(a later logging-only change moved runs to a new digest). Numbers are % change vs
`lockstep` (+tok/s and −latency are better).

| Point | System | tok/s | TTFT p50 | TPOT p50 |
|---|---|---|---|---|
| prefill_heavy r48 (saturated) | wait0 | +26.6% | −41.7% | −21.8% |
| | wait200 | +22.4% | −36.2% | −18.9% |
| | wait1000 | +5.9% | −9.6% | −6.4% |
| | **tok1024** | **+27.0%** | **−42.4%** | **−21.9%** |
| | tok2048 | +26.6% | −41.7% | −21.7% |
| prefill_heavy r16 | wait0 | +0.1% | −22.5% | −17.7% |
| | **tok1024** | +0.2% | −22.7% | −16.0% |
| chat r160 | wait0 | +6.2% | −22.7% | −8.9% |
| | **tok1024** | +6.0% | −24.2% | −8.4% |
| | wait200 | +4.8% | −12.4% | −6.4% |
| chat r48 | all | ±0.1% | within noise | within noise |
| decode_heavy r128 | **tok1024** | +0.8% | +1.3% | −0.3% |
| | wait0 | +1.3% | **+49.2%** | −0.6% |

**Recommended: `tok1024`** (`max_waves: 2, max_wait_us: 1000, min_tokens: 1024`).
It is best or tied at every point, and it avoids wait0's TTFT hit on
decode_heavy. Under load the 1024-row trigger fires wave 0 early (this is
what separates it from wait1000, which shares its timer). At light load
the timer lets both sources merge into one pass.

Checks:
- `lockstep` vs plain `dispatch_combine` (`a2_f2_dc_base`): tok/s within
  0.6% and p50 latency within about 2.5% at every point, so the overlay adds
  no cost when it runs one wave.
- Exact output match vs lockstep is 70–82% for every system, including
  dc_base. That equals the same-system rerun noise floor, so waves don't
  change outputs beyond the usual run-to-run nondeterminism.
- Lockstep's own p99 TTFT at chat r48 and prefill r16 is an outlier
  (dc_base is −76% / −23% there too). Compare p99 against dc_base.
- dc_base at prefill r16 has 1997/2000 requests in all three attempts. The
  failures are benchmark-client disconnects about 0.5 ms after sending, before
  the server logs the request. The point still serves as a reference.

Stats pilots (`*_stats` systems, light load): the two Attention sources
usually arrive 200 µs–1 ms apart. With wait50, wave 0 times out holding one
source on ~97% of passes, which is why wait50 left the default sweep.

## Limits

- **Helps eager steps only.** CUDA-graph decode runs one lockstep pass by
  default, so decode_heavy is flat. `in_graphs: true` works but does not help
  (see [Graph decode](#graph-decode)), so decode-bound workloads gain nothing.
- Cannot stack with `dc_mailbox` / `dc_fused_kernels` (they replace the same
  transport).
- At most 64 Attention ranks; waves only help with more than one Attention rank.
- Each extra wave runs elementwise passes over the full receive buffer, so
  at light load (25–215 rows/pass, weight-bandwidth bound) a split costs about
  one extra MoE pass.

## Graph decode

`in_graphs: true` runs the same waves inside CUDA-graph decode steps. The
wave decisions are made on the GPU, so this needs no code change. It ran
cleanly at all five sweep points (`a2_f2_eb_tok1024_graphs`,
`a2_f2_eb_wait200_graphs`), but it does not help. The table compares
each `*_graphs` system with the same policy run eager-only (percentage
points of tok/s change vs lockstep):

| Point | tok1024 → tok1024_graphs | wait200 → wait200_graphs |
|---|---|---|
| prefill_heavy r48 | +27.0 → +26.7 | +22.4 → +21.7 |
| chat r160 | +6.0 → +5.3 | +4.8 → +1.2 |
| decode_heavy r128 | +0.8 → +0.4 | −1.3 → −2.6 |

Decode batches stay far below 1024 rows. With tok1024 the timer merges
both sources into one pass, so graph steps behave as in lockstep. A wait
short enough to split decode steps (wait200) makes them slower: each
decode pass is weight-bandwidth bound, so a second pass costs about as much
as the first. Keep `in_graphs: false`.
