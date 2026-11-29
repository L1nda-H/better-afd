# Per-layer dispatch microbatching

`dc_microbatch` extends plain `dispatch_combine` in eager BF16. Attention runs
once per model step and routes each MoE layer's full batch once. If every
Attention rank has at least 256 rows, the transport splits each producer's rows
into two contiguous chunks and dispatches them through separate CUDA IPC slots.
FFN receives on a transfer stream and runs experts on the compute stream, so
chunk 1 can arrive while chunk 0 runs. Attention combines both results into the
original row slices. Smaller steps use the existing dispatch path.

Both chunks reuse the baseline pack, unpack, and combine kernels. The second
chunk reserves its own IPC pool and FFN scratch. The split threshold is
`MIN_CHUNK_TOKENS` in `connector.py`. This overlay is independent of the mailbox,
fused kernels, and full-model microbatching.

The [benchmark configuration](../../benchmarks/configs/dc_microbatch.yaml)
compares `dc_baseline` and `dc_microbatch` on one node with two Attention and two
FFN GPUs. From the repository root, run both systems sequentially in one
interactive allocation.

```bash
salloc -N 1 -C 'gpu&hbm80g' --gpus-per-node 4 -q interactive -t 00:20:00 -A m4999 \
  srun -N 1 -n 1 bash scripts/run_dc_microbatch.sh --request-rate 128
```

For an individual system, start the server and client in separate terminals in
the same four-GPU allocation.

```bash
source env.sh serve
module load cudatoolkit/12.9
system=dc_microbatch  # Run again with dc_baseline.
bash scripts/server.sh benchmarks/configs/dc_microbatch.yaml --system "$system"
```

```bash
source env.sh serve
system=dc_microbatch  # Match the running server.
bash scripts/client.sh benchmarks/configs/dc_microbatch.yaml --system "$system" --request-rate 128
```

The server logs `dc_microbatch: using two IPC chunks per MoE layer` when a step
first uses the split. The client writes results under `results/dc_microbatch/`.

## Initial validation

A separate four-A100 test matched all 36 BF16 layer outputs exactly against
plain dispatch/combine. It alternated split and single-chunk steps and covered
odd batch sizes and an idle Attention rank.

On the first matched 600-request serving repeat at 128 offered requests/s,
`dc_microbatch` delivered 9,241 output tokens/s and 54.66 ms p95 time per output
token. Plain dispatch/combine delivered 12,657 output tokens/s and 38.68 ms.
Both completed every request. The allocation reached its time limit during the
second baseline repeat, so the performance comparison uses one matched pair.
