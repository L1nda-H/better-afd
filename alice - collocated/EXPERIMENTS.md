# Experiments

## Colocated baseline (standard vLLM serving)

Reference point for the AFD comparison: DeepSeek-V2-Lite served by stock vLLM on one
Perlmutter GPU node (4x A100-80GB), BF16, tensor parallelism 4, `--max-model-len 4096`,
`--gpu-memory-utilization 0.85`, served name `deepseek-v2-lite` on `127.0.0.1:8000`.

Pinned stack (`source env.sh serve`): Python 3.12.16, vLLM 0.30.0+cu129, PyTorch 2.13.0+cu129.

### 1. Allocate a node and start the server (terminal 1)

```bash
salloc -A <account> -C "gpu&hbm80g" -q interactive -N 1 --gpus 4 -t 01:00:00
cd ~/better-afd
bash "alice - collocated/scripts/serve.sh"        # wait for "Application startup complete."
```

`serve.sh` handles two Perlmutter-specific issues:

- **File-locking errors**: Triton, TorchInductor, vLLM, and FlashInfer caches are redirected to a
  fresh node-local directory under `/tmp` instead of `$HOME`/`$PSCRATCH`.
- **FlashInfer needs `nvcc`**: `env.sh serve` unloads `cudatoolkit`, so `serve.sh` reloads it and
  sets `CUDA_HOME`/`CUDA_PATH`.

### 2. Run the ShareGPT sweep (terminal 2)

```bash
ssh perlmutter
srun --jobid=<JOBID> --overlap --nodes=1 --ntasks=1 --pty bash -l
cd ~/better-afd
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health    # expect 200
NUM_PROMPTS=1000 bash "alice - collocated/scripts/sweep.sh"
```

Defaults: rates `1 2 4 8` req/s (Poisson arrivals), temperature 0, seed 42 (same prompt sample at
every rate). Override with `NUM_PROMPTS`, `RATES`, `SEED`, `TAG`, `PORT`.
Runtime: roughly `NUM_PROMPTS * (1 + 1/2 + 1/4 + 1/8)` seconds, so about 33 min for 1000
prompts. Make sure the allocation has that much time left.

Outputs go to `$AFD_WORK/results/colocated/<TAG>-<JOBID>/`:

| File | Contents |
| --- | --- |
| `sharegpt-n<N>-rate<R>.json` | `vllm bench serve` result with per-request detail (`--save-detailed`) |
| `sharegpt-n<N>-rate<R>.log` | client log for that rate |
| `sweep.log` | whole-sweep log (versions, health check, timings) |
| `models.json` | `/v1/models` response from the server under test |
| `summary.csv` | one row per rate: throughput, TTFT/TPOT/ITL/E2EL mean and percentiles |

Regenerate a summary at any time with
`python "alice - collocated/scripts/summarize.py" $AFD_WORK/results/colocated/<dir>`.

Each rate saves its own JSON, so if the allocation expires partway through, the rates that already
finished are kept.
