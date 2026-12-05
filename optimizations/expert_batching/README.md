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
      max_wait_us: 0   # recommended (see Results)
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

AFD 2A/2F, `dispatch_combine` + `mla_splits`, 2000 requests per point,
4× A100-80GB (`benchmarks/configs/expert_batching.yaml`,
`scripts/run_expert_batching.sh`, data in `runs/expert-batching/`).

### Repeats (3 per point)

lockstep, tok1024 and wait0, each 3 repeats, all on one node per point
(overlay digest `052da8ef`):

    bash scripts/run_expert_batching.sh --repeats 3 --point prefill_heavy:16 \
      --point prefill_heavy:48 --point chat:160 a2_f2_eb_lockstep a2_f2_eb_tok1024 a2_f2_eb_wait0
    bash scripts/run_expert_batching.sh --repeats 3 --point decode_heavy:128 \
      a2_f2_eb_lockstep a2_f2_eb_tok1024 a2_f2_eb_wait0

Mean % change vs lockstep, ± a rough 95% band (2 × the standard error of
the ratio). With n = 3 this is a sanity band, not a formal test.

| Point | Metric | tok1024 | **wait0** |
|---|---|---|---|
| prefill_heavy r48 (saturated) | tok/s | +28.0 ± 1.0 | **+28.2 ± 0.9** |
| | TTFT p50 | −42.7 ± 0.6 | **−42.9 ± 0.3** |
| | TPOT p50 | −22.3 ± 0.2 | **−22.4 ± 0.2** |
| chat r160 | tok/s | +6.4 ± 0.3 | **+7.4 ± 0.3** |
| | TTFT p50 | −24.0 ± 5.2 | **−27.9 ± 2.6** |
| | TPOT p50 | −9.2 ± 0.3 | **−10.3 ± 0.3** |
| prefill_heavy r16 | tok/s | +0.1 ± 0.1 | +0.2 ± 0.0 |
| | TTFT p50 | −22.8 ± 3.8 | **−26.4 ± 3.5** |
| | TPOT p50 | −15.9 ± 1.7 | **−21.1 ± 1.7** |
| decode_heavy r128 | tok/s | +1.1 ± 0.6 | **+1.9 ± 0.7** |
| | TPOT p50 | −1.5 ± 1.2 | −2.2 ± 1.0 |

Same-system spread is small: tok/s varies 0.0–0.6% between repeats.

**Recommended: `wait0`** (`mode: threshold, max_waves: 2, max_wait_us: 0`).
It ties tok1024 at saturation and beats it at chat r160 and prefill r16. The two
sources usually arrive 200 µs–1 ms apart (see the stats pilots below), so any
wait long enough to merge them holds the first source back. At every point
measured, firing wave 0 on the first arrival cost less than that wait. The
one point not repeated is light-load chat r48, where all policies were within
noise in the single-run sweep.

Decode TTFT p50 is not a usable metric at decode_heavy r128: it swings by up
to 6× between runs of the same system. Lockstep's three repeats gave 1503, 896
and 241 ms (tok1024: 471, 275, 222; wait0: 173, 175, 192). In this decode-only
run each server's first repeat was slowest, so part of the spread looks like
warm-up. The single-run sweep's "wait0 decode TTFT +49%" (286 vs 192 ms) is
well inside this spread, and wait0 was the lowest and steadiest of the three in
the repeats.

### Nsight profile (wait0 vs lockstep)

One nsys capture per system, each serving prefill_heavy r48 then chat r160
with 400 requests per case (`benchmarks/configs/expert_batching_nsys.yaml`):

    sbatch scripts/profile_expert_batching.sh   # REPEATS=N for a fresh capture; done repeats are skipped
    python3 scripts/nsys_afd_breakdown.py <profiles>/a2_f2_eb_wait0.sqlite <profiles>/a2_f2_eb_lockstep.sqlite

Reports: `runs/expert-batching-nsys/profiles/`, from repeat 4. The `run1`–`run3`
subfolders hold earlier captures whose FFN trace is incomplete; don't use them.
The breakdown splits each rank's GPU time inside the case's measurement
window into peer wait (spin kernels waiting on the other role), MoE,
other eager kernels and CUDA-graph launches. Values are % of the window,
averaged over the 2 ranks of a role.

**prefill_heavy r48**, where waves act:

| | lockstep | wait0 |
|---|---|---|
| tok/s (4 profiled repeats) | 2547–2584 | 3018–3167 |
| measurement window | 20.0 s | 16.2 s |
| FFN peer wait | 40.3% | 14.0% |
| FFN MoE busy | 32.9% | 51.4% |
| Attention peer wait | 40.0% | 26.6% |
| `fused_moe_kernel` launches / FFN rank | 5456 | 10906 |
| mean `fused_moe_kernel` time | 1009 µs | 565 µs |
| total MoE GPU time / FFN rank | 5.51 s | 6.17 s |

Wait0 runs each eager step's experts as two half-size passes, one per
attention source, each started as soon as its source arrives. That doubles
the MoE launches and costs 12% more MoE GPU time in total, because a pass
of half the rows takes more than half the time. In exchange, FFN idle time
falls from 40% to 14% of the window and attention idle time from 40% to
27%, so the same 400 requests finish in 16.2 s instead of 20.0 s. That is
consistent with the +28% at this point in the timing runs.

**chat r160**: under the profiler wait0 shows no gain. Its tok/s is
12273–12286 in three of four repeats (11332 in the fourth) against lockstep's
11464–12350, and its TTFT p50 is ~480 ms against ~190 ms. In the 2000-request
timing runs, wait0 was +7.4% tok/s and −28% TTFT p50 at this point. The
cause of the difference is not established. Candidates: the 400-request case
is mostly ramp-up, and nsys overhead hits chat's many small launches. Don't
read chat timings from profiled runs.

Two artifacts to ignore when reading the full timeline:
- each FFN rank's first `gather_kernel` can run for tens of seconds during
  startup, while the FFN waits for attention to finish initializing;
- attention and FFN workers both report devices 0 and 1, because each role
  has its own `CUDA_VISIBLE_DEVICES`; tell them apart by kernels (`flash_fwd_kernel`
  vs `fused_moe_kernel`), as `nsys_afd_breakdown.py` does.

### Full sweep (1 repeat per point)

All policies, overlay digest `ab704e8e` (the later logging-only change moved
runs to a new digest). % change vs lockstep:

| Point | System | tok/s | TTFT p50 | TPOT p50 |
|---|---|---|---|---|
| prefill_heavy r48 (saturated) | wait0 | +26.6% | −41.7% | −21.8% |
| | wait200 | +22.4% | −36.2% | −18.9% |
| | wait1000 | +5.9% | −9.6% | −6.4% |
| | tok1024 | +27.0% | −42.4% | −21.9% |
| | tok2048 | +26.6% | −41.7% | −21.7% |
| prefill_heavy r16 | wait0 | +0.1% | −22.5% | −17.7% |
| | tok1024 | +0.2% | −22.7% | −16.0% |
| chat r160 | wait0 | +6.2% | −22.7% | −8.9% |
| | tok1024 | +6.0% | −24.2% | −8.4% |
| | wait200 | +4.8% | −12.4% | −6.4% |
| chat r48 | all | ±0.1% | ±3% | +5 to +6% (dc_base +3.9%: noise) |
| decode_heavy r128 | all | −1.3 to +1.3% | (see note above) | within ±1% |

Longer waits (wait200, wait1000) are strictly worse under load: they hold the
first source back to wait for the second. tok1024 recovers wait0's gain
under load only because its 1024-row trigger fires early (this is what
separates it from wait1000, which shares its timer).

Checks:
- `lockstep` vs plain `dispatch_combine` (`a2_f2_dc_base`): tok/s within
  0.6% and p50 latency within about 2.5% at every point, so the overlay adds
  no cost when it runs one wave.
- Exact output match vs lockstep (single-run sweep) is 70–82% for every
  system, including dc_base. That equals the same-system rerun noise floor, so waves don't
  change outputs beyond the usual run-to-run nondeterminism. (This check
  can't rule out tiny numeric differences; only a logit comparison could.)
- Lockstep's own p99 TTFT at chat r48 and prefill r16 is an outlier
  (dc_base is −76% / −23% there too). Compare p99 against dc_base.
- dc_base at prefill r16 has 1997/2000 requests. The failures came from a
  benchmark-client keep-alive bug, since fixed in `run_benchmark.py`; all 9
  prefill r16 repeats after the fix completed 2000/2000.

Stats pilots (`*_stats` systems, light load): the two Attention sources
usually arrive 200 µs–1 ms apart. With wait50, wave 0 times out holding one
source on ~97% of passes, which is why wait50 left the default sweep.

## Limits

- **Helps eager steps only.** CUDA-graph decode runs one lockstep pass by
  default, so decode-heavy workloads gain little (+1.9% tok/s for wait0 at
  decode_heavy r128, likely from its eager prefill steps). `in_graphs: true`
  works but does not help (see [Graph decode](#graph-decode)).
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
