# better-afd

Team 11's attention–FFN disaggregation (AFD) project: serving DeepSeek-V2-Lite
on vLLM with the attention and FFN (MoE expert) layers on separate GPUs, and
optimizing that split. Everything is measured against a matched baseline,
described first below; the optimizations and sweeps built on it are in
[Beyond the baseline](#beyond-the-baseline), and what they found so far is in
[Results](#results).

**Where things stand.** Stock AFD trails colocated vLLM by 22–39% at high
load. Six optimizations (a GPU dispatch/combine transport, a mailbox
transport, fused pack/combine kernels, tuned MLA and MoE kernels, and
ping-pong scheduling of the two Attention ranks) raise AFD's throughput by
42% on decode_heavy and 70% on prefill_heavy. Against a colocated server with
the same kernel tuning, on the same node, the best AFD stack is now 2–7%
behind ([head-to-head](#best-afd-vs-colocated)). Across two nodes, the network
costs AFD 7–14%, and DBO with a deadlock fix wins it back.

The baseline runs on one Perlmutter A100 80 GB node (4 GPUs):
**colocated** vLLM vs **attention–FFN disaggregation (AFD)** with dual-batch
overlap (DBO) off and on. All three systems get identical requests and arrival
times, so their throughput/latency curves can be compared point by point.

| System | Name used below | Layout | Per engine | Engines |
|---|---|---|---|---|
| Colocated | `colocated` | DP4 / TP1 + expert parallel | 256 seqs, 2048 tokens | 4 |
| AFD, DBO off | `afd` | 2 Attention + 2 FFN GPUs, each role DP2 / TP1 | 512 seqs, 4096 tokens | 2 Attention |
| AFD, DBO on | `afd_dbo` | same as `afd`, plus `--enable-dbo` | 512 seqs, 4096 tokens | 2 Attention |

Every system therefore runs at most 1024 requests and 8192 batched tokens at
once. Shared settings: DeepSeek-V2-Lite, bf16, seed 42, CUDA graphs
(`FULL_DECODE_ONLY`, eager off), 4 API servers, async scheduling, prefix
caching off. Workloads (input/output tokens): `chat` 256/256,
`prefill_heavy` 2048/128 and `decode_heavy` 128/512, each at 4, 8, 16, 32,
48, 64, 96 and 128 req/s with 2000 requests per point (24 points per system).
All of it is in [`benchmarks/configs/baseline.yaml`](benchmarks/configs/baseline.yaml);
don't edit it, or your results won't line up with everyone else's.

The baseline is complete: all three systems' data is in
`/global/cfs/cdirs/m4999/team11/runs/baseline/`. Steps 1–6 below are how it
was produced, and still work for rerunning a system.

## Who does what

| Step | Who | Runs on |
|---|---|---|
| 1–3. Set up and check | everyone who runs a system | login node, then a 30 min debug job |
| 4. Run your systems | teammate A: `afd` and `afd_dbo`; teammate B: `colocated` | GPU batch jobs |
| 5. Check completeness (optional local records) | teammates A and B | login node |
| 6. Compare the systems | Alice | login node |

**Where results go.** Every run writes its full data to Team 11's shared
project folder, `/global/cfs/cdirs/m4999/team11/runs/baseline/` (set in
`baseline.yaml`). Everyone in project `m4999` can read and write it, and it
isn't purged like `$PSCRATCH`. So nobody copies raw data around: the
comparison reads all three systems from there, whoever ran them. Git holds
code, configs and the small kernel-tuning CSVs; benchmark results stay in the
shared folder.

Run every command from the repo root on a Perlmutter **login node**. The
batch jobs charge project `m4999`; add `-A <account>` to an `sbatch` line to
use another one (the shared folder still needs `m4999` membership).

## 1. Get the code

```bash
git clone git@github.com:L1nda-H/better-afd.git
cd better-afd                      # main has everything below
```

## 2. Install once (needs network)

```bash
bash setup.sh
```

This puts the serving and analysis environments, the AFD plugin, and the
model weights (about 42 GB) under your own `$PSCRATCH/better-afd-work`, all
pinned to the same versions. Re-running it resumes or skips finished steps.
See [SETUP.md](SETUP.md) for what each stage does. Scratch is purged after
about 8 weeks without access, so rerun `setup.sh` if files disappear.

## 3. Check the setup (about 15 min)

Pilot the systems you'll run. Each one starts and serves 5 requests:

```bash
sbatch -q debug -t 00:30:00 scripts/run_baseline.sh --pilot afd afd_dbo   # teammate A
sbatch -q debug -t 00:30:00 scripts/run_baseline.sh --pilot colocated     # teammate B
```

The job log, `results/run_baseline-<jobid>.out`, ends with
`Pilot passed for: …` when everything works. If it doesn't, send that log to
Alice before going further. Pilot points never count as results.

## 4. Run your systems (one job per system)

```bash
# Teammate A
sbatch -t 03:00:00 scripts/run_baseline.sh afd
sbatch -t 03:00:00 scripts/run_baseline.sh afd_dbo

# Teammate B
sbatch -t 03:00:00 scripts/run_baseline.sh colocated
```

Each job takes one 4-GPU node for about 1–1.5 h; the 3 h limit leaves
margin. It starts the system's server, runs all 24 points, and stops the
server. Teammate A's two jobs are independent and can run at the same time.

Check progress with `squeue -u $USER` and
`tail -f results/run_baseline-<jobid>.out`. A finished job ends with
`Done: <system>`. If a job times out or points fail, submit the same command
again: finished points are skipped and the sweep resumes where it stopped.

## 5. Check completeness

When your jobs are done:

```bash
bash scripts/collect_results.sh afd afd_dbo     # teammate A
bash scripts/collect_results.sh colocated       # teammate B
```

This checks that all 24 points of each system are complete. It tells you
which are missing if not, so you can resubmit. It then copies a small record
of each system into `baseline_results/runs/<system>/`, under 1 MB: a
`points.csv` table (throughput and p50/p99 TTFT, TPOT and end-to-end latency
per point), each point's summary and settings, and the exact vLLM launch
commands. These records are no longer kept in git (the shared folder is the
record), so you only need them to inspect a run locally.

## 6. Compare the systems (Alice)

Once every system's sweep is complete in the shared folder:

```bash
bash scripts/compare_baseline.sh
```

It first prints how many of the 24 points each system has in the shared
folder, and stops if any are missing (`--partial` compares whatever exists).
It then writes `baseline_results/comparison/`:

```
baseline_results/comparison/
  plots/                    Pareto frontiers and latency CDFs per workload, all three systems,
                            plus runs.csv and aggregate.csv with every point
  figures/                  all three systems side by side, one column per workload: throughput,
                            latency, Pareto, SLO attainment, ratios to colocated, capacity bars (PNG + PDF)
  afd_vs_colocated/         summary.txt, points.csv, goodput_max.csv, correctness.csv
  afd_dbo_vs_colocated/
  afd_dbo_vs_afd/
```

Each `summary.txt` is a side-by-side table per workload and rate: output
tok/s, TTFT, TPOT, and goodput under two SLOs. The SLOs are interactive
(TTFT ≤ 500 ms, TPOT ≤ 50 ms) and relaxed (2000 ms and 100 ms). The last
column is the throughput ratio. `correctness.csv` confirms both systems got
identical requests and compares their outputs. The output folder is
generated and not committed.

## Running a system interactively

To watch a server or debug it, use two terminals on one allocated node:

```bash
# Terminal 1
salloc -N 1 -C 'gpu&hbm80g' --gpus-per-node 4 -q interactive -t 02:00:00 -A m4999
hostname                                    # note the node name
source env.sh serve
module load cudatoolkit/12.9                # required: afd_dbo fails at startup without it
bash scripts/server.sh benchmarks/configs/baseline.yaml --system afd_dbo

# Terminal 2
ssh <node-name>
cd better-afd && source env.sh serve
bash scripts/client.sh benchmarks/configs/baseline.yaml --system afd_dbo
```

Use `colocated`, `afd` or `afd_dbo` for `--system`. Results go to the same
shared folder as the batch jobs. Stop the server with Ctrl-C, then `exit` the
allocation. `scripts/run_baseline.sh` loads the CUDA module itself. When you
start a server by hand, load it yourself: DBO compiles DeepGEMM kernels at
startup and needs `CUDA_HOME`. Other useful flags:

- `--dry-run` on `scripts/server.sh` prints the exact vLLM launch commands
  without GPUs. On `scripts/client.sh` it prints the list of points.
- `--pilot` on `scripts/client.sh` sends 5 requests as a quick check.
- `--workload chat` on `scripts/client.sh` runs one workload only.
- `python3 benchmarks/baseline_status.py check afd` (after `source env.sh serve`)
  shows which points of a system are done.

## Beyond the baseline

All AFD optimizations live in [`optimizations/`](optimizations/README.md) and
are selected per system with `system.optimizations` in a config; serving
applies them to a fresh copy of the AFD plugin at launch. Each run's folder
name includes a digest of the optimization sources, so results from
different code versions never mix.

| Optimization | What it does | Config |
|---|---|---|
| `dispatch_combine` | GPU dispatch/combine connector replacing the stock P2P NCCL one; also allows Attention < FFN splits | `dispatch_combine.yaml` |
| `mla_splits` | Batch-aware MLA decode split count (from `kernels/mla_decode_splits/`) | `kernel_tuning.yaml` |
| Tuned fused-MoE tiles | `VLLM_TUNED_CONFIG_FOLDER` → `kernels/fused_moe_tuning/configs` (an env setting, not an optimization module) | `kernel_tuning.yaml` |
| `dc_mailbox` + `dc_fused_kernels` | Double-buffered mailbox transport plus fused Attention-side pack/combine kernels, on top of `dispatch_combine`; always used together | `dc_overlays.yaml` |
| `expert_batching` | FFN runs routed experts in waves with tunable wait time and token/queue triggers, on top of `dispatch_combine` (not stackable with `dc_mailbox`) | `expert_batching.yaml` |
| `dc_pingpong` | FFN serves the two Attention ranks one at a time, so one rank's attention overlaps the other's experts; on top of `dc_mailbox` + `dc_fused_kernels` | `component_ablation.yaml` |
| `dbo_recv_stream` | Attention-side receives on a side stream so DBO doesn't deadlock across nodes; for the stock P2P NCCL connector | `multinode_ablation.yaml` |

`dispatch_combine` and everything built on it use CUDA IPC, so they run on
one node only. Across nodes, only the stock connector works (with DBO,
`dbo_recv_stream` and `mla_splits`). Multinode configs load NERSC's
aws-ofi-nccl plugin, without which NCCL silently falls back to TCP sockets
(about 6.5x slower per 2 MiB send). They also set `NCCL_GRAPH_REGISTER=0`,
without which CUDA graph capture of NCCL send/recv fails.

Sweeps run on top of the baseline, each with its own config and batch script.
Data goes to a matching folder under the shared `runs/`:

| Sweep | Config | Script | Shared folder |
|---|---|---|---|
| Attention/FFN GPU split (1/3, 2/2, 3/1) | `ffn_split.yaml` | `scripts/run_ffn_split.sh`, figures: `scripts/plot_ffn_split.py` | `runs/ffn-split/` |
| Kernel microbenchmarks (fused-MoE tiles, MLA split counts; no server) | | `scripts/run_kernel_tuning.sh` | `kernels/*/results/` (in git) |
| End-to-end effect of the kernel tunings | `kernel_tuning.yaml` | `scripts/run_kernel_ablation.sh` | `runs/kernel-tuning/` |
| dispatch_combine transport overlays | `dc_overlays.yaml` | (run with `scripts/server.sh` / `scripts/client.sh`) | `runs/dc-overlays/`, `runs/dc-overlays-rerun/` |
| Two-node AFD baseline | `multinode.yaml` | (run with `scripts/server.sh` / `scripts/client.sh` in a 2-node allocation) | `runs/multinode-baseline/` |
| FFN expert batching (wave policies vs lockstep, 2A/2F) | `expert_batching.yaml` | `scripts/run_expert_batching.sh` | `runs/expert-batching/` |
| Nsight capture of expert batching (wait0 vs lockstep) | `expert_batching_nsys.yaml` | `scripts/profile_expert_batching.sh` | `runs/expert-batching-nsys/` |
| Component ablation: chain, leave-one-out, expert batching vs pingpong (2A/2F, one node per run) | `component_ablation.yaml` | `scripts/run_component_ablation.sh [leave_one_out \| head_to_head]`, matrix: `scripts/ablation_matrix.py` | `runs/component-ablation/` |
| Multinode ablation: one node vs Attention and FFN on separate nodes, with DBO and mla_splits (2A/2F) | `multinode_ablation.yaml` | `scripts/run_multinode_ablation.sh`, matrix: `scripts/ablation_matrix.py` | `runs/multinode-ablation/` |
| Standalone repro of the cross-node DBO deadlock (NCCL only, no server) | | `scripts/run_nccl_dbo_order_repro.sh` (runs `scripts/nccl_dbo_order_repro.py`) | `runs/multinode-ablation/nccl-dbo-repro/` |

To compare two systems point by point, use
`scripts/compare.py <experiment_a> <experiment_b> -o <dir>`. The baseline
figures come from `scripts/plot_comparison.py <colocated_dir> <afd_dir> <afd_dbo_dir> -o <dir>`,
and the FFN-split figures from `scripts/plot_ffn_split.py -o <dir>`.

### Profiling with Nsight

Set `AFD_PROFILE=1` when starting a server:

```bash
AFD_PROFILE=1 AFD_PROFILE_OUTPUT=$PSCRATCH/profiles/<name> \
  bash scripts/server.sh <config> --system <system>
```

- **Where reports go.** Without `AFD_PROFILE_OUTPUT`, reports go to
  `$AFD_WORK/profiles/`. Keep them on `$PSCRATCH`: nsys cannot create
  reports on CFS (errno 524). Copy finished reports to the shared `runs/`
  folder afterwards.
- **Single node.** One nsys process wraps `serve.py` and records the whole
  server session. Stop the server normally (Ctrl-C, or the end of a batch
  script) and let it finish: under `AFD_PROFILE=1`, vLLM gets a 30 s
  graceful shutdown so its workers can flush their CUDA trace buffers. If the
  workers are killed instead, the FFN ranks lose tens of seconds of trace.
- **Two nodes** (`multinode.yaml`): each role process gets its own nsys,
  capturing its first `AFD_PROFILE_DURATION` seconds (default 180).
- **Analysis.** `scripts/nsys_afd_breakdown.py <report>.sqlite` splits each
  benchmark case's GPU time per role into peer wait, MoE, other eager kernels
  and CUDA graphs. It flags ranks whose trace was cut short.
  `scripts/analyze_profile.py` reports the CCL-Bench communication metrics.
- **Example.** `scripts/profile_expert_batching.sh` runs the whole workflow:
  capture, copy to the shared folder, and the breakdown.

## Results

Every figure below is 1 repeat per point unless it says otherwise, and comes
from the shared `runs/` folders listed in
[Beyond the baseline](#beyond-the-baseline). "tok/s" is output tokens per
second. All systems use 4 A100 GPUs, on one node except in the two-node
results at the end.

**Baseline: at high load, AFD has lower throughput than colocated.** Output
tok/s at the highest rate measured (128 req/s; the chat and
decode_heavy curves are still rising there, so these points aren't capacity). For
prefill_heavy, the value is the plateau, averaged over 48–128 req/s.

| Workload | colocated | afd | afd_dbo |
|---|---|---|---|
| chat r128 | 19763 | 13917 (−30%) | 15387 (−22%) |
| decode_heavy r128 | 26033 | 17865 (−31%) | 18601 (−29%) |
| prefill_heavy plateau | 3924 | 2379 (−39%) | 2898 (−26%) |

At 16 req/s or below, all three systems keep up with the offered load, but
AFD's latency is higher. For example, chat r16 TPOT p50 is 27 ms for
colocated, 39 ms for afd and 45 ms for afd_dbo.

**Attention/FFN split, all using `dispatch_combine`: 2A/2F is best on every
workload.**

| Workload | 1A / 3F | 2A / 2F | 3A / 1F |
|---|---|---|---|
| chat r128 | 12771 | 15979 | 13715 |
| decode_heavy r128 | 16021 | 20443 | 17563 |
| prefill_heavy plateau (r24–48) | 1984 | 2564 | 2239 |

2A/2F with `dispatch_combine` beats the baseline `afd` (same split, stock
connector) by +15% on chat r128, +14% on decode_heavy r128 and +8% on the
prefill_heavy plateau. It is still below colocated by 19%, 21% and 35%.

**Kernel tuning: `mla_splits` adds 2–9% tok/s** (`kernel_tuning.yaml`). Only
the `*_splits` systems of this sweep have been run. The tuned fused-MoE tiles
are measured end to end in the [component ablation](#component-ablation)
below (+9% prefill_heavy, about +2% decode_heavy). The
kernel-level speedups are in
[`kernels/fused_moe_tuning/`](kernels/fused_moe_tuning/README.md) and
[`kernels/mla_decode_splits/`](kernels/mla_decode_splits/README.md).

| Point | colocated → colocated_splits | afd → afd_splits |
|---|---|---|
| chat r160 | +6.1% | +7.8% |
| decode_heavy r128 | +2.0% | not run |
| prefill_heavy r48 | +8.0% | +8.5% |

**Transport overlays (`dc_mailbox` + `dc_fused_kernels`): small TPOT gain,
throughput within noise** (`dc_overlays.yaml`, 2A/2F, chat only, from
`runs/dc-overlays-rerun/`). Against `dc_base`, `dc_fused` is +0.5% tok/s and
−8% TPOT p50 at r32, and +1.3% tok/s and −6% TPOT p50 at r64. The other
workloads, the 1A/3F split and `dc_mailbox` alone have not been run.

**Expert batching: the recommended setting is `wait0`** (2A/2F; 3-repeat
means; `mode: threshold, max_waves: 2, max_wait_us: 0`). Against lockstep it
gives:

- prefill_heavy r48 (saturated): +28% tok/s and −43% TTFT p50
- chat r160: +7% tok/s
- prefill_heavy r16: −26% TTFT p50
- decode_heavy r128: +2% tok/s

Lockstep matches plain `dispatch_combine` within 0.6% tok/s, so the overlay
costs nothing when waves don't help. An Nsight capture shows where the
prefill gain comes from. Wait0 runs twice as many MoE passes, costing 12%
more MoE GPU time, but FFN idle time falls from 40% to 14% of the
window. Limits, the full tables and the profile are in
[`optimizations/expert_batching/README.md`](optimizations/expert_batching/README.md#results).
At each one's best stack, `dc_pingpong` beats it (see the head-to-head below).

### Component ablation

2A/2F, decode_heavy at 128 req/s and prefill_heavy at 48 req/s, mean output
tok/s over 2 repeats (`component_ablation.yaml`). Each table is one Slurm job
on one node, so compare percentages, not tok/s, across tables. All 19 systems
completed every request. `python3 scripts/ablation_matrix.py <run dir>`
rebuilds each table, with p95 latencies, as `ablation_matrix.{md,csv}`.

**Chain: every component helps, and `dc_pingpong` helps most.** From
`stock_afd` to the full stack: +42% decode_heavy, +70% prefill_heavy. Job
62372899.

| Component added | Control → treatment | decode_heavy | prefill_heavy |
| --- | --- | ---: | ---: |
| `dispatch_combine` | `stock_afd` → `dispatch` | 18,219 → 20,549 (+12.8%) | 2,404 → 2,591 (+7.8%) |
| `mla_splits` | `dispatch` → `mla` | 20,549 → 21,340 (+3.9%) | 2,591 → 2,600 (+0.4%) |
| `dc_mailbox` | `mla` → `mailbox` | 21,340 → 22,541 (+5.6%) | 2,600 → 2,659 (+2.2%) |
| `dc_fused_kernels` | `mailbox` → `fused` | 22,541 → 23,151 (+2.7%) | 2,659 → 2,794 (+5.1%) |
| tuned MoE tiles | `fused` → `tuned_moe` | 23,151 → 23,583 (+1.9%) | 2,794 → 3,042 (+8.9%) |
| `dc_pingpong` | `tuned_moe` → `pingpong` | 23,583 → 25,955 (+10.1%) | 3,042 → 4,095 (+34.6%) |

**Leave-one-out: with everything else on, each component helps only one
workload.** `mla_splits` helps decode only; fused kernels and tuned tiles help
prefill only. `dispatch_combine` and `dc_mailbox` can't be removed
(`dc_pingpong` needs both). Job 62375980.

| Component removed from `pingpong` | Without → with | decode_heavy | prefill_heavy |
| --- | --- | ---: | ---: |
| `mla_splits` | `pingpong_no_mla` → `pingpong` | 24,401 → 25,511 (+4.5%) | 4,095 → 4,073 (−0.6%) |
| `dc_fused_kernels` | `pingpong_no_fused` → `pingpong` | 25,356 → 25,511 (+0.6%) | 3,778 → 4,073 (+7.8%) |
| tuned MoE tiles | `pingpong_untuned` → `pingpong` | 25,660 → 25,511 (−0.6%) | 3,789 → 4,073 (+7.5%) |
| `dc_pingpong` | `tuned_moe` → `pingpong` | 23,690 → 25,511 (+7.7%) | 3,046 → 4,073 (+33.7%) |

**Head-to-head: `dc_pingpong` beats expert batching by +15% prefill_heavy and
+8.5% decode_heavy.** The two can't stack, so each runs at its best stack
from the shared `mla` base; `eb_wait0_tuned` is `eb_wait0` with the tuned
tiles. Without pingpong, expert batching is the better prefill route: it
beats `tuned_moe` by 17%. Job 62377089.

| Comparison | Control → treatment | decode_heavy | prefill_heavy |
| --- | --- | ---: | ---: |
| expert batching (wait0) | `mla` → `eb_wait0` | 21,724 → 22,520 (+3.7%) | 2,596 → 3,348 (+29.0%) |
| expert batching + tuned tiles | `mla` → `eb_wait0_tuned` | 21,724 → 22,764 (+4.8%) | 2,596 → 3,560 (+37.1%) |
| mailbox + fused kernels + tuned tiles | `mla` → `tuned_moe` | 21,724 → 22,992 (+5.8%) | 2,596 → 3,043 (+17.2%) |
| full dc stack + pingpong | `mla` → `pingpong` | 21,724 → 24,707 (+13.7%) | 2,596 → 4,078 (+57.1%) |
| pingpong instead of expert batching | `eb_wait0_tuned` → `pingpong` | 22,764 → 24,707 (+8.5%) | 3,560 → 4,078 (+14.6%) |

**Noise.** Prefill_heavy results agree across runs and nodes within about 1%
(for example, `dc_pingpong` +34.6% vs +33.7% vs +34.0%). Decode_heavy shifts
by a few percent between nodes, and `pingpong`'s two decode repeats differ by
up to 4.6%, so treat decode differences under about 3% as noise.

An earlier, smaller version of the chain (two Slurm jobs on two nodes, with
the `dc_pingpong` row taken from a separate run) is in
[`ablation_matrix/`](ablation_matrix/README.md) with a heatmap figure. It
agrees on every component except `dc_mailbox` on decode_heavy, whose sign
changed between repeats there (−1.7%). The table above supersedes it.

### Best AFD vs colocated

**The full AFD stack is 2–7% below colocated, down from 22–39% at
baseline.** Both systems ran in one Slurm job on one node (job 62309563,
2 repeats; chat r64 is 1 repeat), both with `mla_splits` and the tuned MoE
tiles, so the comparison is matched. AFD is 2A/2F with `dispatch_combine`,
`dc_mailbox`, `dc_fused_kernels` and `dc_pingpong`. Data in
`runs/afd-vs-colocated/`.

| Point | colocated + tuning | best AFD | AFD vs colocated |
| --- | ---: | ---: | ---: |
| chat r48 | 10,832 | 10,618 | −2.0% |
| chat r64 | 13,821 | 13,539 | −2.0% |
| chat r160 | 22,846 | 21,741 | −4.8% |
| chat r256 | 24,954 | 24,118 | −3.4% |
| decode_heavy r128 | 27,899 | 26,029 | −6.7% |
| prefill_heavy r48 | 4,251 | 4,092 | −3.7% |

### Two nodes

**Crossing the network costs AFD 7% at decode_heavy@128 and 13%
at prefill_heavy@48, and DBO wins all of it back once its cross-node deadlock
is fixed.** `multinode_ablation.yaml` runs 2 Attention + 2 FFN GPUs on one node,
then Attention on node 0 and FFN on node 1, over Slingshot. Stock DBO
deadlocks across nodes (0/2000 at decode 128). The cause is NCCL sends of
8 MiB or more waiting on a receive queued behind them on the shared ubatch
stream. `optimizations/dbo_recv_stream` fixes it and costs at most 2% on one
node. Jobs 62390491 and 62434709; details in
`runs/multinode-ablation/README.md`.

| Comparison | Control → treatment | decode_heavy@16 | decode_heavy@128 | prefill_heavy@48 |
| --- | --- | ---: | ---: | ---: |
| two nodes, stock AFD | `stock_afd` → `stock_afd_2node` | −0.8% | 18,120 → 16,875 (−6.9%) | 2,420 → 2,091 (−13.6%) |
| DBO + `dbo_recv_stream`, two nodes | `stock_afd_2node` → `afd_dbo_recvstream_2node` | −1.6% | 16,875 → 18,681 (+10.7%) | 2,091 → 2,566 (+22.7%) |
| DBO, one node | `stock_afd` → `afd_dbo` | −1.9% | 18,120 → 19,627 (+8.3%) | 2,420 → 2,927 (+20.9%) |
| `mla_splits`, two nodes | `stock_afd_2node` → `mla_only_2node` | +0.2% | 16,875 → 17,936 (+6.3%) | 2,091 → 2,104 (+0.6%) |
| `dbo_recv_stream` cost, one node | `afd_dbo` → `afd_dbo_recvstream` | +0.0% | 19,627 → 19,274 (−1.8%) | 2,927 → 2,898 (−1.0%) |

The deadlock also reproduces without vLLM:
`scripts/nccl_dbo_order_repro.py` sends DBO-ordered messages between two
GPUs. Stock ordering passes up to 4 MiB per message across nodes and hangs
at 8 MiB (on one node it passes up to 16 MiB). With the side-stream receive,
1–16 MiB pass on both layouts (jobs 62396289 and 62396562).

### Tried and not adopted

These were run, but their code isn't in this repo, so they can't be rerun
from `main`.

- **`dc_wait_hybrid`** (expert batching's wait0 policy on the
  `dc_pingpong` stack: the FFN serves whichever Attention rank arrives first,
  and merges both when both are ready): below `dc_pingpong` everywhere in the same job
  (62198759, 2 repeats): −5.5% chat r160, −9.1% chat r256, −8.1%
  decode_heavy r128, −4.4% prefill_heavy r48. Data in `runs/dc-wait-hybrid/`
  and `runs/dc-headroom/`.
- **N-gram speculative decoding** (`spec_ngram`, k=3) on top of the mailbox
  and fused-kernel stack: no gain under load (job 62075328, 1 repeat). It
  costs 18% tok/s on chat at 128 req/s and 3% at 64, and is within
  ±3% at 32 req/s. Data in `runs/spec-ngram/`.
- **One fused "mega" kernel for the whole FFN step**: didn't work well;
  there is no run data for it in the shared folder.

### Output correctness

Every comparison checks that both systems got identical requests and
compares their greedy outputs. Exact-match rates are limited by run-to-run
noise: the same system run twice matches only about 78–80% of outputs,
because the random-token prompts have many near-tied tokens. Systems built on
`dispatch_combine` match the stock systems about 70%, a systematic shift
most likely from computing the MoE gate on the Attention GPUs (not
confirmed). A log-probability probe
found AFD with `dispatch_combine` and stock AFD both within bf16 noise of
colocated (top-1 agreement 98.7% and 99.1%, with disagreements only at near
ties), so the transports don't change the model's results.

## Repository layout

| Path | Purpose |
|---|---|
| `benchmarks/configs/baseline.yaml` | The benchmark spec: shared settings plus the three `systems:` |
| `benchmarks/configs/*.yaml` | Sweeps on top of the baseline (see [Beyond the baseline](#beyond-the-baseline)) |
| `scripts/run_baseline.sh` | Batch job: run one or more systems (step 4) |
| `scripts/collect_results.sh` | Check completeness and copy small records to inspect locally (step 5) |
| `scripts/compare_baseline.sh` | Plots and tables for all three systems (step 6) |
| `scripts/server.sh`, `benchmarks/serve.py` | Launch one system's vLLM server(s) from the YAML |
| `scripts/client.sh`, `benchmarks/run_benchmark.py` | Generate requests and record results |
| `benchmarks/configuration.py` | Config loading, validation and experiment naming |
| `benchmarks/baseline_status.py` | Find a system's results and list which points are done |
| `analyze.py`, `scripts/compare.py`, `scripts/plot_comparison.py` | Plotting and comparison tables used by step 6 |
| `scripts/plot_ffn_split.py` | FFN-split figures (all three splits, colocated as reference) |
| `optimizations/` | AFD optimizations, selected with `system.optimizations`; `prepare.py` and `registry.py` build the patched plugin copy |
| `kernels/` | Kernel tuning: fused-MoE tiles and MLA decode split counts, with results |
| `scripts/run_*.sh` | Batch jobs for the baseline and each sweep |
| `scripts/profile_expert_batching.sh` | Batch job: Nsight capture of expert batching |
| `scripts/nsys_afd_breakdown.py`, `scripts/analyze_profile.py` | Nsight report analysis (see [Profiling with Nsight](#profiling-with-nsight)) |
| `scripts/ablation_matrix.py` | Builds the component and multinode ablation tables from a run folder |
| `scripts/nccl_dbo_order_repro.py`, `scripts/run_nccl_dbo_order_repro.sh` | Standalone repro of the cross-node DBO deadlock |
| `ablation_matrix/` | The earlier component ablation table and heatmap |
| `results/` | Local job logs (`*.out`) and other run outputs; git-ignored |
| `setup.sh`, `SETUP.md`, `env.sh`, `activate_ccl.sh` | Environment setup |

`baseline_results/` (steps 5–6) is created locally by the scripts and isn't in
git. Benchmark data lives only in the shared `runs/` folder.
