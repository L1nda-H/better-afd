# Colocation setup

How to get from a fresh Perlmutter login to a running colocated baseline. Shared environment
installation lives in the top-level [SETUP.md](../SETUP.md); this file covers only what the
colocated runs add.

## 1. One-time prerequisites

Follow [../SETUP.md](../SETUP.md) so that these exist under `$PSCRATCH/better-afd-work`:

| Path | Contents |
| --- | --- |
| `envs/serve` | vLLM 0.30.0+cu129, PyTorch 2.13.0+cu129, Python 3.12 |
| `envs/analysis` | pandas and matplotlib, for `frontier.py` |
| `models/DeepSeek-V2-Lite` | Model checkpoint |
| `datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json` | ShareGPT V3 |

Check them from the repo root:

```bash
source env.sh
ls "$MODEL_PATH/config.json" "$SHAREGPT_PATH" "$AFD_WORK/envs/serve/bin/vllm"
```

## 2. Get a node

The baseline uses one node with 4x A100-SXM4-80GB. The constraint matters: `gpu` alone can land on
40 GB GPUs, which have less memory bandwidth, so the numbers would not be comparable.

`regular` can wait days for this constraint, so use `interactive` (4-hour limit). `--no-shell` keeps
the allocation alive if your terminal disconnects:

```bash
salloc --no-shell -A m4999_g -C 'gpu&hbm80g' -q interactive \
  -N 1 --ntasks-per-node=1 --gpus-per-node=4 -c 128 -t 04:00:00 -J coloc-baseline
squeue -u $USER                      # note the JOBID
```

The allocation is charged until it ends, so release it when you finish: `scancel <JOBID>`.

## 3. Run something

Launch from the repo root on a login node:

```bash
nohup srun --jobid=<JOBID> --overlap --ntasks=1 --gpus-per-task=4 --gpu-bind=none --cpu-bind=none \
  bash "alice - collocated/scripts/campaign.sh" screen > screen.out 2>&1 &
```

See [SCRIPTS.md](SCRIPTS.md) for the stages and for running a single config.

## Perlmutter pitfalls

These all happened on this project.

| Symptom | Cause | Fix |
| --- | --- | --- |
| `OSError: [Errno 99] Cannot assign requested address` at server start | Perlmutter exports `HOST=login09`, and `srun` carries it to the compute node | `serve.sh` reads `BIND_HOST` instead of `HOST` |
| File-locking errors from Triton or FlashInfer | Compile caches on `$HOME` or `$PSCRATCH` | `serve.sh` puts caches in node-local `/tmp` |
| FlashInfer cannot find `nvcc` | `env.sh serve` unloads `cudatoolkit` | `serve.sh` reloads it and sets `CUDA_HOME` |
| Script not found on the compute node | `/tmp` is local to each node | Keep launch scripts on `$PSCRATCH` or in the repo |
| `python: command not found` on a login node | No default `python` outside a conda env | `source env.sh analysis` first, or use `/usr/bin/python3` |
| `sbatch -q interactive` is refused | That QOS only accepts `salloc` | Use `salloc --no-shell` as above |
