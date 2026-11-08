# better-afd

Matched serving baseline on one Perlmutter A100 node (4 GPUs): **colocated**
vLLM vs **attention–FFN disaggregation (AFD)** with dual-batch overlap (DBO)
off and on. All three systems get identical requests and arrival times, so
their throughput/latency curves can be compared point by point.

| System | `--system` | Layout | Per engine | Engines |
|---|---|---|---|---|
| Colocated | `colocated` | DP4 / TP1 + expert parallel | 256 seqs, 2048 tokens | 4 |
| AFD, DBO off | `afd` | 2 Attention + 2 FFN GPUs, each role DP2 / TP1 | 512 seqs, 4096 tokens | 2 Attention |
| AFD, DBO on | `afd_dbo` | same as `afd` + `--enable-dbo` | 512 seqs, 4096 tokens | 2 Attention |

Every system therefore runs at most 1024 requests and 8192 batched tokens at
once. Shared settings: DeepSeek-V2-Lite, bf16, seed 42, CUDA graphs
(`FULL_DECODE_ONLY`, eager off), 4 API servers, async scheduling, prefix
caching off. Workloads (input/output tokens): `chat` 256/256,
`prefill_heavy` 2048/128, `decode_heavy` 128/512, each at
4–128 req/s with 2000 requests per point. Everything lives in
[`benchmarks/configs/baseline.yaml`](benchmarks/configs/baseline.yaml).

## 1. Set up once

Follow [SETUP.md](SETUP.md) (or run `bash setup.sh` on a login node). It
installs the serving env, the AFD plugin, the model and the analysis env
under `$PSCRATCH/better-afd-work`.

## 2. Run the baseline

From the repo root on a login node:

```bash
sbatch scripts/run_baseline.sh          # all three systems + comparison, about 4 h
```

The script starts each system's server, runs all 24 cases (3 workloads × 8
rates), stops the server, and moves on. When all three are done it writes the
comparison. Useful variants:

```bash
sbatch scripts/run_baseline.sh afd_dbo        # run only some systems
bash scripts/run_baseline.sh --compare-only   # redo the comparison from existing results
```

Completed cases are skipped, so resubmitting after a timeout resumes the
sweep. The job log is `results/run_baseline-<jobid>.out`.

### Running one system by hand

```bash
salloc -N 1 -C 'gpu&hbm80g' --gpus-per-node 4 -q interactive -t 02:00:00 -A m4999
source env.sh serve
bash scripts/server.sh benchmarks/configs/baseline.yaml --system afd    # terminal 1
bash scripts/client.sh benchmarks/configs/baseline.yaml --system afd    # terminal 2, same node (ssh <node>)
```

Add `--dry-run` to either command to print the vLLM launch lines or the case
list without GPUs. `bash scripts/client.sh … --pilot` sends 5 requests as a
quick check.

## 3. Outputs

```
results/
  <experiment>/                     one folder per system, named by layout and limits
    server/                         launch commands, config, attention/ffn or colocated logs
    <workload>_r<rate>_n2000_.../   requests, per-request results, summary.json
  comparison/
    plots/                          Pareto frontiers and latency CDFs, all three systems
    afd_vs_colocated/               points.csv, goodput_max.csv, correctness.csv, summary.txt
    afd_dbo_vs_colocated/
    afd_dbo_vs_afd/
```

`compare.py` adds goodput under two SLOs (interactive: TTFT ≤ 500 ms and
TPOT ≤ 50 ms; relaxed: 2000 ms and 100 ms). It also checks that both systems
received identical requests.

## Repository layout

| Path | Purpose |
|---|---|
| `benchmarks/configs/baseline.yaml` | The benchmark spec (shared settings + `systems:`) |
| `benchmarks/serve.py`, `scripts/server.sh` | Launch a system's vLLM server(s) from the YAML |
| `benchmarks/run_benchmark.py`, `scripts/client.sh` | Generate requests and record results |
| `benchmarks/configuration.py` | Config loading, validation, experiment naming |
| `scripts/run_baseline.sh` | End-to-end batch job for all three systems |
| `analyze.py`, `scripts/compare.py` | Plots and comparison tables |
| `setup.sh`, `SETUP.md`, `env.sh`, `activate_ccl.sh` | Environment setup |
| `archive/` | Earlier experiments, configs and results (see [archive/README.md](archive/README.md)) |
