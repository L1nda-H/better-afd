# Colocated Baseline Plan

Owner: Alice Um (colocated baselining, results, and analysis)
Last updated: 2026-11-06

The colocated baseline is the frontier AFD has to beat. If it is weak (one config, unsaturated,
cache-inflated), any AFD win is meaningless. So the goal is not "run stock vLLM once"; it is
**the best throughput–latency Pareto frontier stock vLLM can reach on the same 4 GPUs**, measured
with exactly the same client, workloads, and metrics the AFD runs will use.

---

## 1. Where we are (as of job 60677501, 2026-11-01)

| Run | Location (`$AFD_WORK/results/colocated/`) | Status |
| --- | --- | --- |
| Smoke test (20 prompts, rate 1) | `smoke-test.json` | OK, server works end to end |
| Pilot (200 prompts, rates 1/2/4/8) | `pilot-60677501/` | Done, **contaminated** (see below) |
| n1000 (1000 prompts, rates 1/2/4/8) | `n1000-60677501/` | Done, **contaminated, unsaturated** |

Config: DeepSeek-V2-Lite BF16, TP=4, 4x A100-SXM4-80GB, `max_model_len 4096`, `gpu_mem_util 0.85`,
vLLM 0.30.0 V2 model runner, chunked prefill on, **prefix caching on**.
KV capacity: about 2.04 M tokens, so about 497 concurrent 4k-token requests.

n1000 results:

| Rate (req/s) | Achieved req/s | Output tok/s | Max concurrent | p50 TTFT (ms) | p50 TPOT (ms) | p99 TPOT (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.00 | 202 | 10 | 52 | 4.07 | 6.58 |
| 2 | 2.00 | 403 | 16 | 53 | 4.97 | 7.40 |
| 4 | 3.98 | 810 | 21 | 46 | 6.31 | 9.29 |
| 8 | 7.81 | 1592 | 36 | 42 | 8.26 | 12.25 |

What this tells us:

1. **The server is nowhere near saturation.** Achieved throughput matches the offered rate, TTFT
   stays flat, and peak concurrency is 36 out of about 500 slots. We have only mapped the
   low-load corner of the frontier, so we have no max-throughput point and no knee yet.
2. **TTFT is invalid.** The server log reports `Prefix cache hit rate: 96.3%`. The pilot and n1000
   sweeps ran on the same server with `--seed 42`, so the later runs replayed prompts the cache
   had already seen and skipped most of the prefill. TPOT/ITL are much less affected but should
   still be re-measured.
3. TPOT already doubles from 4.1 to 8.3 ms between 1 and 8 req/s, so decode is getting more
   expensive with batch size (MoE + TP all-reduce). That trend is the motivation for AFD, so it is
   worth confirming with a profile (Phase 4).

Keep these runs only as a pilot and label them as contaminated. Do not report them as baseline numbers.

---

## 2. Fairness rules (apply identically to colocated and AFD)

- **Same hardware**: one node, 4x A100-80GB (`-C "gpu&hbm80g"`). SETUP.md still says 40 GB;
  fix that, and agree with the AFD owner. On 40 GB GPUs, TP=1/DP=4 colocated is impossible
  (31.4 GB of weights), which would hide a strong baseline.
- **Same stack**: vLLM 0.30.0 wheel, V2 model runner (`VLLM_USE_V2_MODEL_RUNNER=1`, which AFD requires),
  same model revision, BF16, `max_model_len 4096`.
- **Same client**: `vllm bench serve` from the serve env, same dataset files, seeds, and prompt counts.
- **No cross-run cache reuse**: start each sweep with a cold prefix cache (see 3.3). Run prefix caching
  on and off as a separate, explicit experiment, never by accident.
- **Normalize per GPU**: report throughput as tok/s/GPU so configs that use all 4 GPUs differently can be compared.
- **Tune both sides**: each side gets its own best scheduler knobs (`max_num_seqs`,
  `max_num_batched_tokens`). Record the search we did, so nobody can say the baseline was left untuned.

---

## 3. Experiment plan

### Phase 0: fix the harness (before using more GPU hours)

| Change | File | Why |
| --- | --- | --- |
| Concurrency sweep mode: `MAX_CONCURRENCY="1 2 4 … 256"` with `--request-rate inf` | `alice - collocated/scripts/sweep.sh` | Closed-loop points give a clean frontier and reach saturation; Poisson rates are for SLO and goodput |
| Extend default rates to `1 2 4 8 12 16 24 32 48 64 inf` | `sweep.sh` | Find the knee and the max-throughput point |
| `DATASET=sharegpt\|random` + `ISL`/`OSL` (`--random-input-len/--random-output-len`) | `sweep.sh` | Separate prefill-heavy from decode-heavy |
| Warmup: about 32 requests discarded before each point | `sweep.sh` | Takes CUDA graph capture and JIT out of the first point |
| Cold-cache guarantee (see 3.3) | `serve.sh` / `sweep.sh` | Fixes the 96% hit-rate problem |
| `--goodput ttft:<ms> tpot:<ms>` | `sweep.sh` | Goodput under SLOs from the same run |
| Use `$SERVED_NAME` and write the **real** server config into metadata (`TP`, `DP`, `EP`, knobs) instead of a hard-coded `tp=4` | `sweep.sh` | Metadata will be wrong once we sweep configs |
| Save the server log next to the results and parse KV capacity and prefix-hit rate | `serve.sh` | Provenance, plus catching contamination automatically |
| Add p90/p95, `request_goodput`, `output_tok_s_per_gpu`, `tok_s_per_user = 1000/mean_tpot` | `alice - collocated/scripts/summarize.py` | Pareto axes and SLO metrics |
| New `scripts/analysis/frontier.py`: merge summaries, compute the Pareto envelope, plot | new | Main figure |

### Phase 1: valid TP=4 reference (about one 2-hour allocation)

- Fresh server, cold cache, ShareGPT, 1000 prompts.
- Concurrency sweep: 1, 2, 4, 8, 16, 32, 64, 128, 256 (stop once throughput stops increasing).
- Poisson rate sweep up to `inf`.
- Repeat 3 times (seeds 42, 43, 44) and report mean ± std. Check that run-to-run CV is under 5%.
- Exit criterion: we can see where the max-throughput plateau starts and where TPOT/TTFT blow up.

### Phase 2: the colocated frontier is an envelope over configs

Stock vLLM has several 4-GPU layouts. The baseline frontier is the **upper envelope** across all of them:

| ID | Layout | vLLM flags |
| --- | --- | --- |
| C1 | TP4 | `--tensor-parallel-size 4` (current) |
| C2 | TP4 + EP | `-tp 4 --enable-expert-parallel` |
| C3 | DP4 + EP (attention DP, MoE EP) | `-dp 4 --enable-expert-parallel` |
| C4 | TP2 × DP2 | `-tp 2 -dp 2` (± `--enable-expert-parallel`) |
| C5 | DP4 without EP | `-dp 4`. Not independent replicas: vLLM shards the experts across DP ranks (9.21 GiB per GPU) and coordinates the engines |
| C6 | 4 × TP1 replicas | 4 servers on ports 8000–8003 behind a simple router. No collectives. **Not run yet**, and the YAML harness cannot express it |

C3 matters most. It is the colocated layout closest to what AFD is doing (per-GPU attention,
distributed experts), so it is the fairest competitor. For each config, run the Phase 1 concurrency sweep
on ShareGPT (1 seed first, 3 seeds for the configs that end up on the envelope).

Scheduler knobs to tune per config: `max_num_seqs ∈ {128, 256, 512}`,
`max_num_batched_tokens ∈ {2048, 8192, 16384}`. Use a coarse grid at 2–3 concurrency
points, then do the full sweep with the best setting.

### Phase 3: workloads

| ID | Workload | Purpose |
| --- | --- | --- |
| W1 | ShareGPT V3 (pinned) | Conversational baseline (main figure) |
| W2 | random ISL 1024 / OSL 128 | Prefill-heavy |
| W3 | random ISL 128 / OSL 1024 | Decode-heavy, where AFD should help most |
| W4 | random ISL 2048 / OSL 512 | Long-context decode, KV pressure |
| W5 | TraceLab-shaped synthetic | Agentic; prefix sharing **on**, by design. Run after the AFD team settles the request generator |

Run W1–W4 for the envelope configs, and for TP4 as a fixed reference.

### Phase 4: profiling and breakdown (for the analysis section)

For C1 and the best envelope config, at low, knee, and saturated load:

- `nsys profile` of the server for about 30 s of steady state, with the cudatoolkit/nsight module loaded in the job.
- CCL-Bench metrics (`source activate_ccl.sh`): fraction of decode-step time in attention, MoE/FFN,
  all-reduce/all-to-all, and idle.
- Per-step decode time as a function of batch size.

This gives the "why" behind the frontier: how much of each decode step is communication and how much the
attention and FFN phases stall each other. That is the gap AFD claims to close.

---

## 4. Metrics and figures

Primary metrics, recorded for every point:

- Output tok/s and tok/s/GPU; request/s
- TTFT, TPOT, ITL, E2EL: mean, p50, p90, p99
- Goodput under SLOs. Proposed values, to agree with the team:
  - Interactive: TTFT ≤ 500 ms, TPOT ≤ 50 ms
  - Relaxed: TTFT ≤ 2 s, TPOT ≤ 100 ms
- Peak concurrency, KV-cache usage, prefix-cache hit rate (must be about 0 for W1–W4)

Figures:

1. **Pareto frontier (main)**: x = per-user decode speed (tok/s/user = 1000 / mean TPOT),
   y = throughput (tok/s/GPU). One curve per config, with the envelope bolded. AFD is overlaid later on the same axes.
2. Latency vs load: p50/p99 TTFT and TPOT vs achieved req/s, per config.
3. Goodput vs offered rate under each SLO.
4. Workload panel: frontier for W1–W4.
5. Decode-step time breakdown (stacked bar) from Phase 4.

Table: max throughput, throughput at each SLO, and the knee point, per config and workload.

---

## 5. Results layout and naming

```text
$AFD_WORK/results/colocated/<config>-<workload>-<mode>-s<seed>-<jobid>/
    server.log   server_args.json   models.json   sweep.log
    <workload>-c<conc>.json | <workload>-r<rate>.json   (per point, --save-detailed)
    summary.csv
$AFD_WORK/results/colocated/_pilot/      # move pilot-60677501, n1000-60677501, smoke-test.json here
better-afd/results/colocated/            # small committed copies: summary.csv + figures only
```

Example: `c3_dp4ep-sharegpt-conc-s42-60712345/`. Raw JSON stays on scratch; it is large and
`$PSCRATCH` is purged, so **copy `summary.csv` files and figures into the repo (or CFS) after every allocation**.

---

## 6. Schedule and GPU budget (estimates)

| Phase | Allocations (4-GPU node) | Hours |
| --- | --- | --- |
| 0 Harness fixes | 1 short interactive run to test | 0.5 |
| 1 TP4 reference, 3 seeds | 1 | 2 |
| 2 Configs C2–C5 + knob grid | 3–4 | 6–8 |
| 3 Workloads W2–W4 on envelope configs | 2 | 4 |
| 4 Profiling | 1 | 2 |
| **Total** | | **about 15 node-hours** |

Use batch jobs (`sbatch`, server and client in one script) for Phases 2–3 instead of interactive
sessions, so sweeps don't die when a terminal disconnects. Each sweep should start the server, wait for
`/health`, run, then kill the server, which also gives every sweep a cold cache for free.

---

## 7. Open questions for the team

1. Confirm 80 GB nodes for both sides (SETUP.md says 40 GB, but the runs used 80 GB).
2. Agree on the SLO thresholds in §4.
3. Does the AFD side use the same `max_model_len` and the same knobs search? We need the same 4 GPUs in total
   (for example 2 attention + 2 FFN). We should not compare 4-GPU colocated against AFD with a different GPU count.
4. Who owns the TraceLab request generator (W5)?

---

## 8. Status and decisions (2026-11-06)

Screen, tune, and `final-a` ran on job 60767447. `final-b`, `final-c`, and Phases 3–4 have not run.

| Decision | Evidence | Limits |
| --- | --- | --- |
| Keep DP-style and TP4 layouts | DP reaches about 1.8x TP4 at saturation; TP4 wins at low concurrency (285 vs 178 tok/s at concurrency 1) | Direction is far above noise |
| Drop TP4+EP and TP2xDP2 | Behind at every measured level | One seed, default knobs |
| Prefer DP4+EP over DP4 | Closest layout to AFD | **Not a data result.** They tie: 22,993 vs 23,604 tok/s at matched concurrency 2048, within noise |
| `max_num_seqs` 512 per engine is enough for DP | Estimated steady state is about 26.6–27.2k tok/s at both 2048 and 4096 concurrency | Estimate from per-request data, good to a few percent |

Known limits of the screen and tune data:

- Single seed. Accidental repeats differ by 0.04–3.7%, so gaps of a few percent cannot be ranked.
- Tune points used about 2.4x prompts per concurrency, not 10x, so top points are understated
  (TP4 at concurrency 1024: 13,310 tok/s with 5,000 prompts, 14,203 with 10,240).
- Knobs were tuned only for peak throughput, at concurrency 512 and above.
- The frontier x-axis ignores queueing, so read it with TTFT or goodput.
- A single-process client may cap the 27k plateau. This is untested.

The AFD comparison now runs through `benchmarks/configs/baseline.yaml` on the `alice` branch, with
128 running requests and 2048 batched tokens in total on both systems. It is an eager control, not a
tuned comparison.

---

### AFD comparison (2026-11-06)

Results and limits are in `results/compare/README.md`. Baseline AFD (2A2F) trails colocated on throughput and
interactive goodput on all three workloads; its few latency wins are listed there. Next: profile both systems, then
tune AFD (11/16).

## 9. Checklist

- [x] Phase 0 harness changes merged
- [ ] Pilot results moved to `_pilot/` and labeled contaminated
- [ ] C1 TP4 valid sweep × 3 seeds (seed 42 done, in `results/final/`)
- [ ] C2–C5 sweeps, knob tuning done (C2–C5 screened, tuning partial, C6 not run)
- [ ] Envelope identified, re-run × 3 seeds
- [ ] W2–W4 on envelope configs
- [ ] nsys + CCL-Bench breakdown
- [ ] Frontier figure + table committed
- [ ] Analysis write-up for the MasterDoc
