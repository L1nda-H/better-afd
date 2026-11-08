# better-afd

Matched serving baseline on one Perlmutter A100 80 GB node (4 GPUs):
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

## Who does what

| Step | Who | Runs on |
|---|---|---|
| 1–3. Set up and check | everyone who runs a system | login node, then a 30 min debug job |
| 4. Run your systems | teammate A: `afd` and `afd_dbo`; teammate B: `colocated` | GPU batch jobs |
| 5. Push your results | teammates A and B | login node |
| 6. Compare the systems | Alice | login node |

**Where results go.** Every run writes its full data to Team 11's shared
project folder, `/global/cfs/cdirs/m4999/team11/runs/baseline/` (set in
`baseline.yaml`). Everyone in project `m4999` can read and write it, and it
isn't purged like `$PSCRATCH`. So nobody copies raw data around: the
comparison reads all three systems from there, whoever ran them. Git holds
only the small records from step 5 and the comparison from step 6.

Run every command from the repo root on a Perlmutter **login node**. The
batch jobs charge project `m4999`; add `-A <account>` to an `sbatch` line to
use another one (the shared folder still needs `m4999` membership).

## 1. Get the code

```bash
git clone git@github.com:L1nda-H/better-afd.git
cd better-afd
git checkout alice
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

## 5. Push your results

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
commands. It prints the git commands to push them to `alice`:

```bash
git add baseline_results/runs/<system> …
git commit -m "Add baseline results: <systems>"
git pull --rebase origin alice     # the other teammate may have pushed first
git push origin alice
```

## 6. Compare the systems (Alice)

Once both teammates have pushed:

```bash
git pull origin alice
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
identical requests and compares their outputs. Publish it with the git
commands the script prints.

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

## Repository layout

| Path | Purpose |
|---|---|
| `benchmarks/configs/baseline.yaml` | The benchmark spec: shared settings plus the three `systems:` |
| `scripts/run_baseline.sh` | Batch job: run one or more systems (step 4) |
| `scripts/collect_results.sh` | Check completeness and copy small records for git (step 5) |
| `scripts/compare_baseline.sh` | Plots and tables for all three systems (step 6) |
| `scripts/server.sh`, `benchmarks/serve.py` | Launch one system's vLLM server(s) from the YAML |
| `scripts/client.sh`, `benchmarks/run_benchmark.py` | Generate requests and record results |
| `benchmarks/configuration.py` | Config loading, validation and experiment naming |
| `benchmarks/baseline_status.py` | Find a system's results and list which points are done |
| `analyze.py`, `scripts/compare.py` | Plotting and comparison tables used by step 6 |
| `baseline_results/` | Committed records (`runs/`) and the comparison (`comparison/`) |
| `setup.sh`, `SETUP.md`, `env.sh`, `activate_ccl.sh` | Environment setup |
| `archive/` | Earlier experiments, configs and results (see [archive/README.md](archive/README.md)) |
