# better-afd

Team 11's attention–FFN disaggregation (AFD) project: serving DeepSeek-V2-Lite
on vLLM with the attention and FFN (MoE expert) layers on separate GPUs, and
optimizing that split. Everything is measured against a matched baseline,
described first below; the optimizations and sweeps built on it are in
[Beyond the baseline](#beyond-the-baseline).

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

Sweeps run on top of the baseline, each with its own config and batch script.
Data goes to a matching folder under the shared `runs/`:

| Sweep | Config | Script | Shared folder |
|---|---|---|---|
| Attention/FFN GPU split (1/3, 2/2, 3/1) | `ffn_split.yaml` | `scripts/run_ffn_split.sh`, figures: `scripts/plot_ffn_split.py` | `runs/ffn-split/` |
| Kernel microbenchmarks (fused-MoE tiles, MLA split counts; no server) | | `scripts/run_kernel_tuning.sh` | `kernels/*/results/` (in git) |
| End-to-end effect of the kernel tunings | `kernel_tuning.yaml` | `scripts/run_kernel_ablation.sh` | `runs/kernel-tuning/` |
| dispatch_combine transport overlays | `dc_overlays.yaml` | (run with `benchmarks/serve.py` / `scripts/client.sh`) | `runs/dc-overlays/` |
| Two-node AFD baseline | `multinode.yaml` | | `runs/multinode-baseline/` |
| FFN expert batching (wave policies vs lockstep, 2A/2F) | `expert_batching.yaml` | `scripts/run_expert_batching.sh` | `runs/expert-batching/` |

**Expert batching result** (2A/2F; figures are 3-repeat means): the recommended
setting is `wait0` (`mode: threshold, max_waves: 2, max_wait_us: 0`). It gives
+28% tok/s and −43% TTFT p50 at prefill_heavy r48 (saturated), +7% tok/s at
chat r160, −26% TTFT p50 at prefill_heavy r16, and +2% tok/s at decode_heavy
r128. Lockstep matches plain `dispatch_combine` within 0.6% tok/s, so the
overlay costs nothing when waves don't help. Limits and the full tables are in
[`optimizations/expert_batching/README.md`](optimizations/expert_batching/README.md#results).

To compare two systems point by point, use
`scripts/compare.py <experiment_a> <experiment_b> -o <dir>`. The baseline
figures come from `scripts/plot_comparison.py <colocated_dir> <afd_dir> <afd_dbo_dir> -o <dir>`. For Nsight profiles,
start the server with `AFD_PROFILE=1 bash scripts/server.sh ...` and analyze the
reports with `scripts/analyze_profile.py`. Write reports to `$PSCRATCH`: nsys
cannot create them on CFS (errno 524), so copy finished reports there.
`scripts/nsys_afd_breakdown.py` splits a capture's GPU time per benchmark case
and role (example: `scripts/profile_expert_batching.sh`).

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
| `optimizations/` | AFD optimizations, selected with `system.optimizations` |
| `kernels/` | Kernel tuning: fused-MoE tiles and MLA decode split counts, with results |
| `scripts/run_*.sh` | Batch jobs for the baseline and each sweep |
| `results/` | Local job logs (`*.out`) and other run outputs; git-ignored |
| `setup.sh`, `SETUP.md`, `env.sh`, `activate_ccl.sh` | Environment setup |

`baseline_results/` (steps 5–6) is created locally by the scripts and isn't in
git. Benchmark data lives only in the shared `runs/` folder.
