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
don't edit it if you want results comparable with everyone else's.

## Reproduce the baseline

Run every command from the repo root on a Perlmutter **login node**. The
batch jobs below charge project `m4999`; add `-A <account>` to any `sbatch`
line to use another one.

### 1. Get the code

```bash
git clone <repo-url> better-afd
cd better-afd
git checkout alice
```

### 2. Install once (needs network)

```bash
bash setup.sh
```

This puts the serving and analysis environments, the AFD plugin, and the
model weights (about 42 GB) under your own `$PSCRATCH/better-afd-work`, all
pinned to the same versions. Re-running it resumes or skips finished steps.
See [SETUP.md](SETUP.md) for what each stage does. Scratch is purged after
about 8 weeks without access, so rerun `setup.sh` if files disappear.

### 3. Check the setup (about 20 min)

```bash
sbatch -q debug -t 00:30:00 scripts/run_baseline.sh --pilot
```

This starts each of the three systems in turn and sends 5 requests to each.
The log `results/run_baseline-<jobid>.out` ends with
`Pilot passed for: colocated afd afd_dbo` when everything works. Pilot
requests are kept apart from the real results and never enter the comparison.

### 4. Run the three systems, one job each

```bash
sbatch -t 03:00:00 scripts/run_baseline.sh colocated
sbatch -t 03:00:00 scripts/run_baseline.sh afd
sbatch -t 03:00:00 scripts/run_baseline.sh afd_dbo
```

Each job takes one 4-GPU node for about 1–1.5 h (the 3 h limit leaves
margin): it starts that system's server, runs its 24 points, and stops the
server. The jobs are independent,
so you can submit all three at once or one at a time, in any order. The
results land in the same `results/` folder.

Or run all three back to back in a single job (about 4 h):

```bash
sbatch scripts/run_baseline.sh
```

If a job times out or a point fails, submit the same command again. Finished
points are skipped and the sweep resumes where it stopped. Check progress
with `squeue -u $USER` and `tail -f results/run_baseline-<jobid>.out`.

### 5. Get the comparison

Whichever job finishes the last of the three systems writes the comparison
to `results/comparison/` automatically. To rebuild it (no GPUs needed):

```bash
bash scripts/run_baseline.sh --compare-only
```

## Outputs

```
results/
  run_baseline-<jobid>.out              job log
  <experiment>/                         one folder per system, named by layout and limits, e.g.
                                        colocated_dp4_tp1_..., afd_a2_f2_dp2_dbo-off_..., afd_a2_f2_dp2_dbo-on_...
    server/                             exact vLLM commands, resolved config, server logs
    <workload>_r<rate>_n2000_.../       requests sent, per-request timings, summary.json
  comparison/
    plots/                              Pareto frontiers and latency CDFs, all three systems on one plot
    afd_vs_colocated/                   points.csv, goodput_max.csv, correctness.csv, summary.txt
    afd_dbo_vs_colocated/
    afd_dbo_vs_afd/
```

- **`plots/`** (from `analyze.py`): throughput vs p99 latency per workload,
  plus `runs.csv` and `aggregate.csv` with every point.
- **`*_vs_*/summary.txt`** (from `scripts/compare.py`): a side-by-side
  table per workload and rate showing output tok/s, TTFT, TPOT and goodput
  under two SLOs. The SLOs are interactive (TTFT ≤ 500 ms, TPOT ≤ 50 ms) and
  relaxed (2000 ms, 100 ms). The last column is the throughput ratio.
  `correctness.csv` confirms both systems got identical requests and compares
  their outputs.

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
folders as the batch jobs. `scripts/run_baseline.sh` loads the CUDA module
itself. When you start a server by hand, load it yourself: DBO compiles
DeepGEMM kernels at startup and needs `CUDA_HOME`. Stop the server with Ctrl-C, then `exit` the
allocation. Other useful flags:

- `--dry-run` on `scripts/server.sh` prints the exact vLLM launch commands without
  GPUs. On `scripts/client.sh` it prints the list of points.
- `--pilot` on `scripts/client.sh` sends 5 requests as a quick check.
- `--workload chat` on `scripts/client.sh` runs one workload only.

## Repository layout

| Path | Purpose |
|---|---|
| `benchmarks/configs/baseline.yaml` | The benchmark spec: shared settings plus the three `systems:` |
| `scripts/run_baseline.sh` | Batch job: run one, some or all systems, then compare |
| `scripts/server.sh`, `benchmarks/serve.py` | Launch one system's vLLM server(s) from the YAML |
| `scripts/client.sh`, `benchmarks/run_benchmark.py` | Generate requests and record results |
| `benchmarks/configuration.py` | Config loading, validation and experiment naming |
| `analyze.py`, `scripts/compare.py` | Plots and comparison tables |
| `setup.sh`, `SETUP.md`, `env.sh`, `activate_ccl.sh` | Environment setup |
| `archive/` | Earlier experiments, configs and results (see [archive/README.md](archive/README.md)) |
