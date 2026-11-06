# AFD vs colocated baseline, DeepSeek-V2-Lite, 4x A100-80GB (2026-11-06)

Same model, GPUs, requests and arrival process on both systems: open-loop Poisson, synthetic random-token
prompts, greedy, `ignore_eos`. AFD is 2 attention + 2 FFN ranks with `P2pNcclAFDConnector`. Colocated is DP4 + EP.
Raw results are in the git-ignored `results/`. Rebuild tables with `scripts/compare.py`.

## Protocols

| Name | Graphs | Slots per system | Requests per case | Rates (req/s) | Repeats |
|---|---|---|---|---|---|
| Matched (`benchmarks/configs/baseline.yaml`) | eager on both | 128 | 600 | 1-32 | 1 |
| Tuned (`configs/*_tuned.yaml`) | AFD FULL_DECODE_ONLY, colocated default | 1024 AFD, 2048 colocated | 1500 | 2-96 | 3 at r16/48/96, else 1 |
| Sustained (`configs/*_sat.yaml`) | as tuned | as tuned | 4000 | 96 | 1 |

## Results

Peak output tok/s:

| Workload | Matched AFD | Matched colocated | Ratio | Sustained AFD | Sustained colocated | Ratio |
|---|---|---|---|---|---|---|
| chat 256/256 | 1,879 | 2,138 | 0.88 | 12,934 | >=20,675 | <=0.63 |
| decode_heavy 128/512 | 1,967 | 2,222 | 0.89 | 14,705 | >=29,517 | <=0.50 |
| prefill_heavy 2048/128 | 1,466 | 1,554 | 0.94 | 2,330 | 4,435 | 0.53 |

Colocated chat and decode_heavy are lower bounds: the offered load ran out first (chat TTFT p50 266 ms) and client
dispatch lag p99 reached 240-350 ms, so one client is near its limit. Only prefill_heavy saturated both systems.

Tuned best interactive goodput (TTFT <= 500 ms and TPOT <= 50 ms, output tok/s of requests meeting both):

| Workload | AFD | Colocated | Colocated / AFD |
|---|---|---|---|
| chat | 3,832 (r16) | 13,812 (r64) | 3.6x |
| decode_heavy | 3,923 (r8) | 19,821 (r48) | 5.1x |
| prefill_heavy | 930 (r8) | 1,940 (r16) | 2.1x |

decode_heavy colocated uses r48. It measured 26,385 at r96, but that is a 15.6 s burst; sustained r96 misses the
TPOT SLO (54 ms). Rates are a coarse grid, so these ratios are approximate.

Tuned TPOT p50 at 2 req/s: AFD 14-17 ms, colocated 7-8 ms. Throughput is within about 1% up to 8 req/s because
both keep up with offered load, so the low-load difference is latency only.

In the tuned runs, colocated has lower p50 TTFT and TPOT than AFD at matching rates up to r64 on every workload.
At r96 there are two exceptions, both in overload: chat TTFT (AFD 333 ms, colocated 1,270 ms, a burst with high
repeat spread) and prefill_heavy TPOT (203 against 226 ms, including the outlier below). Sustained prefill_heavy
shows the same TPOT tradeoff: AFD 204 ms against 413 ms, but colocated delivers 1.9x the throughput and lower TTFT.

One exception, matched prefill_heavy only: AFD has lower TTFT at r1-r8 (231-260 ms against 369-392 ms), and at r8
slightly lower TPOT (65.8 against 66.5 ms) for 1% less throughput. A likely cause is chunking: a 2048-token prompt
takes 2 steps at AFD's 1024 batched tokens per engine and 4 at colocated's 512. This is untested, and the advantage
is gone in the tuned runs (97 against 85 ms at r2).

## Checks

- Requests: payloads identical across systems in all 42 compared cases.
- Failures: none in the final data. Two AFD requests failed 0.4-0.9 ms after send with `ServerDisconnectedError`
  and no tokens; this fits a stale keep-alive socket but is unproven. Both cases were rerun clean; the originals
  are in `$PSCRATCH/better-afd-work/runs/compare-20261106/failed_cases`.
- Noise: repeat spread is at most 3.9%, except colocated r96 chat (8.8%) and prefill_heavy (54%). Repeats replay
  the same inputs on one server process, so this is run-to-run noise, not seed or restart noise.
- Outlier: colocated prefill_heavy r96 repeat 1 gave 2,481 tok/s against about 4,500 for repeats 2-3 and 4,435
  sustained. No preemption was logged and the cause is unknown. Treat it as an outlier, not as behaviour.
- Output text: AFD and colocated match exactly on about 72-76% of requests. Colocated against itself at another
  rate matches about 74% (chat, matched), and mismatches start early, so this is greedy near-ties on random-token
  prompts. It shows no AFD-specific difference; it does not prove correctness on real text.
- Batch size: on prefill_heavy, AFD at 8192 batched tokens reached 2,449 tok/s (+7%) and colocated at 4096 reached
  4,293 (-6%), so the prefill gap is not an artifact of the batch setting. AFD chat r64 got worse (9,753 vs 10,607).

## Limits

- AFD is lightly tuned, so this answers "baseline AFD", not Q2. Only 2A2F was run; A/F ratio, expert batch, batch
  wait and microbatching are the 11/16 work. DBO was only probed briefly.
- The tuned pair is not symmetric: colocated uses default API servers and async scheduling, AFD uses 1 API server
  without async scheduling, and slot counts differ. Matched is the controlled comparison; it is also launch-bound
  (TPOT flat at 54-62 ms), so it says little about GPU behaviour.
- At r>=48, n=1500 is a short burst near server slot count, so top tuned points are not steady state. AFD chat r64
  (TTFT p50 2.5 s) against r96 (0.2 s) shows this. Use the sustained table for capacity.
- Synthetic prompts, one model, one node, one seed. No profile yet, so causes are hypotheses: AFD prefill has 2
  attention GPUs against 4, which fits the 0.53 ratio; the low-load TPOT gap fits per-layer transfer cost.
