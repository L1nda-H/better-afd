# better-afd

Team 11's completed study of attention–FFN disaggregation (AFD) for
DeepSeek-V2-Lite on Perlmutter. AFD serves attention and feed-forward network
(FFN) experts on separate GPUs. Stock AFD trailed colocated vLLM at high load.
Our optimized AFD raised output throughput by **61–93% over stock AFD** at the
three measured high-load points and reached comparable throughput to tuned
colocated serving on four GPUs.

## Workloads and benchmark setup

We used vLLM 0.30.0, DeepSeek-V2-Lite in BF16 with INT8 expert variants, and
NVIDIA A100 80 GB GPUs. The [baseline sweep](benchmarks/configs/baseline.yaml)
compared colocated vLLM (DP4), stock AFD (2 attention + 2 FFN GPUs), and the
same AFD split with dual-batch overlap (DBO). Each system had a budget of
1,024 running requests and 8,192 batched tokens, with prefix caching disabled
and decode CUDA graphs enabled.

| Workload | Input tokens | Output tokens |
| --- | ---: | ---: |
| `chat` | 256 | 256 |
| `prefill_heavy` | 2,048 | 128 |
| `decode_heavy` | 128 | 512 |

The baseline used Poisson arrivals at 4, 8, 16, 32, 48, 64, 96, and 128 req/s.
Each of the 72 points measured 2,000 requests after five warm-ups, for
144,000 measured requests. The component and node-placement ablations used
two repeats at selected rates. We measured output tokens/s, median time to first
token (TTFT), median and p95 time per output token (TPOT), and p95 end-to-end
latency.

## Final results

### Optimization stack

The throughput gains combine workload-specific runs with the
[BF16 component ablation](benchmarks/configs/component_ablation.yaml),
[INT8 expert sweep](benchmarks/configs/int8_experts.yaml), and
[FFN fusion sweep](benchmarks/configs/ffn_fused.yaml). The last row gives
stock and optimized output tokens/s.

| Optimization | What it does | Example config | Chat at 128 req/s | Prefill-heavy at 48 req/s | Decode-heavy at 128 req/s |
| --- | --- | --- | ---: | ---: | ---: |
| Direct routing via CUDA IPC | `dispatch_combine` replaces stock point-to-point NCCL and supports fewer attention GPUs than FFN GPUs. | [dispatch_combine.yaml](benchmarks/configs/dispatch_combine.yaml), [unequal splits](benchmarks/configs/ffn_split.yaml) | +11.9% | +7.8% | +12.8% |
| Batch-aware multi-head latent attention (MLA) splits | `mla_splits` selects the decode KV split count by batch size using [kernel sweep results](kernels/mla_decode_splits/README.md). | [kernel_tuning.yaml](benchmarks/configs/kernel_tuning.yaml) | +4.5% | +0.3% | +3.8% |
| Fused attention-side scatter and combine | `dc_fused_kernels` scatters outgoing tokens and combines returned partials using the two-slot mailbox. | [dc_overlays.yaml](benchmarks/configs/dc_overlays.yaml) | +3.7% | +5.1% | +2.7% |
| Two-slot mailbox | `dc_mailbox` adds double-buffered transport to `dispatch_combine`. | [dc_overlays.yaml](benchmarks/configs/dc_overlays.yaml) | −0.7% | +2.3% | +5.6% |
| Ping-pong scheduling across attention ranks | `dc_pingpong` uses `dc_mailbox` to serve ranks in turn and overlap attention with expert work. The full stack also enables `dc_fused_kernels`. | [component_ablation.yaml](benchmarks/configs/component_ablation.yaml) | +8.4% | +34.6% | +10.1% |
| INT8 expert weights and activations | `dc_int8_experts` quantizes weights per output channel and activations per token. | [int8_experts.yaml](benchmarks/configs/int8_experts.yaml) | +6.4% | +3.5% | +9.5% |
| Tuned mixture-of-experts (MoE) tiles | Set `VLLM_TUNED_CONFIG_FOLDER` to [kernels/fused_moe_tuning/configs](kernels/fused_moe_tuning/configs). | [kernel_tuning.yaml](benchmarks/configs/kernel_tuning.yaml) | +7.2% | +8.9% | +1.9% |
| Fused FFN kernels | `dc_ffn_fused` fuses activation and quantization, and sums expert outputs as it returns them. | [ffn_fused.yaml](benchmarks/configs/ffn_fused.yaml) | +8.5% | +9.3% | +11.1% |
| **Stock → optimized (output tokens/s)** | | | **14,130 → 22,809 (1.61×)** | **2,404 → 4,633 (1.93×)** | **18,219 → 31,574 (1.73×)** |

- **[Direct routing via CUDA IPC](optimizations/dispatch_combine/ipc.py)**
  replaces stock NCCL point-to-point transfers with GPU-driven mailboxes that
  send tokens to the GPUs hosting their selected experts and combine weighted
  partial results on return.
- **[Batch-aware MLA splits](optimizations/mla_splits/patch.py)** patches
  vLLM's decode kernel to select the KV split count from a benchmark-derived
  lookup table keyed by per-GPU batch size.
- **[Fused attention-side scatter and combine](optimizations/dc_fused_kernels/fused.cu)**
  uses CUDA kernels to read each token once during scatter and sum returned
  partials directly into the output, reducing launches and memory traffic.
- **[Two-slot mailbox](optimizations/dc_mailbox/README.md)** double-buffers
  transfers, writes tokens directly into contiguous FFN input buffers, and
  lets senders poll acknowledgments in local GPU memory.
- **[Ping-pong scheduling](optimizations/dc_pingpong/README.md)** processes and
  returns each attention rank's tokens in turn, so that rank can start its next
  attention layer while the FFN serves the other rank.
- **[INT8 expert weights and activations](optimizations/dc_int8_experts/patch.py)**
  quantizes expert weights per output channel at startup and activations per
  token at runtime.
- **[Tuned MoE tiles](kernels/fused_moe_tuning/README.md)** load
  benchmark-selected Triton tile sizes, warp counts, and pipeline stages by
  token count on A100 via `VLLM_TUNED_CONFIG_FOLDER`.
- **[Fused FFN kernels](optimizations/dc_ffn_fused/fused_ffn.cu)** fuse the gated
  activation with INT8 quantization and sum local expert outputs as they write
  to the attention rank's return buffer.

### Kernel tuning

The archived [kernel-tuning sweep](benchmarks/configs/kernel_tuning.yaml)
enabled both batch-aware MLA splits and tuned Triton MoE tiles in
`colocated_both` and `afd_both`. It recorded one completed run per cell
against the corresponding untuned system. The AFD pair used 2 attention and
2 FFN GPUs with `dispatch_combine`.

| Workload and arrival rate | Colocated output tok/s | AFD output tok/s |
| --- | ---: | ---: |
| Chat at 160 req/s | 21,927 → 23,259 (+6.1%) | 16,174 → 17,430 (+7.8%) |
| Decode-heavy at 128 req/s | 25,999 → 26,521 (+2.0%) | No completed tuned run |
| Prefill-heavy at 48 req/s | 3,941 → 4,255 (+8.0%) | 2,593 → 2,814 (+8.5%) |

The table measures the combined effect of both tunings. The optimization stack
above reports their incremental gains on the AFD stack. See the microbenchmarks
for [MLA decode splits](kernels/mla_decode_splits/README.md) and
[fused MoE tiles](kernels/fused_moe_tuning/README.md).

### Expert batching

On 2A/2F, `wait0` starts an eager expert pass as soon as the first attention
rank arrives and uses a second pass for remaining work
(`mode: threshold`, `max_waves: 2`, `max_wait_us: 0`). The
[expert-batching sweep](benchmarks/configs/expert_batching.yaml) measured these
changes against lockstep over three repeats per point.

| Workload and arrival rate | Output tok/s | Median TTFT | Median TPOT |
| --- | ---: | ---: | ---: |
| Prefill-heavy at 48 req/s | +28.2% | −42.9% | −22.4% |
| Chat at 160 req/s | +7.4% | −27.9% | −10.3% |
| Prefill-heavy at 16 req/s | +0.2% | −26.4% | −21.1% |
| Decode-heavy at 128 req/s | +1.9% | Varied across repeats | −2.2% |

In the prefill-heavy Nsight capture at 48 req/s, FFN peer wait fell from
40.3% to 14.0% of the measurement window while MoE GPU time per FFN rank
rose from 5.51 s to 6.17 s. `wait0` was the preferred expert-batching policy
for those runs. In a separate [three-way schedule comparison](optimizations/dc_wait_hybrid/README.md#results-2a2f-deepseek-v2-lite-perlmutter-a100),
`wait0` produced 12.4% fewer output tokens/s than the final ping-pong schedule
at prefill-heavy 48 req/s and 13.2% fewer at decode-heavy 128 req/s.
See the [expert-batching results](optimizations/expert_batching/README.md#results)
for the full sweep and profile.

### Leave-one-out ablation

Each value averages two repeats from
[`component_ablation.yaml`](benchmarks/configs/component_ablation.yaml).
Percentages are relative to the full BF16 ping-pong stack.

| Configuration | Decode-heavy at 128 req/s (output tok/s) | Decode-heavy p95 end-to-end (s) | Prefill-heavy at 48 req/s (output tok/s) | Prefill-heavy p95 end-to-end (s) |
| --- | ---: | ---: | ---: | ---: |
| Full stack | 24,122 | 31.01 | 4,051 | 27.98 |
| Without MLA splits | 24,433 (+1.3%) | 29.99 (−3.3%) | 4,097 (+1.1%) | 27.45 (−1.9%) |
| Without fused attention-side kernels | 25,622 (+6.2%) | 27.99 (−9.7%) | 3,813 (−5.9%) | 32.06 (+14.6%) |
| Without MoE tile tuning | 26,090 (+8.2%) | 28.18 (−9.1%) | 3,764 (−7.1%) | 32.89 (+17.6%) |
| Without ping-pong | 23,309 (−3.4%) | 31.54 (+1.7%) | 3,045 (−24.8%) | 48.87 (+74.7%) |

Removing ping-pong had the largest prefill-heavy cost, adding 20.89 s to p95
end-to-end latency. The full stack's two decode-heavy repeats produced 22,964
and 25,280 output tokens/s, a spread larger than the 1.3% gain from removing
MLA splits.

### Optimized AFD vs. matched colocated

Both systems used four GPUs with INT8 experts, MLA splits, and tuned MoE tiles.
[`fused_vs_colocated.yaml`](benchmarks/configs/fused_vs_colocated.yaml) defines
the two system variants. Each cell shows colocated → optimized AFD from one
run per system at that rate.

| Workload and arrival rate | Total output tok/s | Median TTFT (ms) | Median TPOT (ms/token) |
| --- | ---: | ---: | ---: |
| Chat at 256 req/s | 26,114 → 25,059 | 329 → 463 | 33.79 → 33.13 |
| Decode-heavy at 128 req/s | 29,072 → 29,992 | 271 → 210 | 32.65 → 30.27 |
| Prefill-heavy at 32 req/s | 3,963 → 3,974 | 526 → 355 | 99.75 → 86.32 |

### One node vs. two nodes

[`multinode_ablation.yaml`](benchmarks/configs/multinode_ablation.yaml) kept
two GPUs per role and moved attention and FFN onto separate Perlmutter nodes.
Cells show one node → two nodes, averaged over two repeats.

**Throughput (output tok/s)**

| Configuration | Decode-heavy at 16 req/s | Decode-heavy at 128 req/s | Prefill-heavy at 48 req/s |
| --- | ---: | ---: | ---: |
| Stock AFD | 7,505 → 7,443 (−0.8%) | 18,280 → 16,920 (−7.4%) | 2,404 → 2,109 (−12.3%) |
| AFD + MLA splits | 7,520 → 7,455 (−0.9%) | 19,542 → 18,058 (−7.6%) | 2,423 → 2,119 (−12.6%) |
| AFD + DBO + receive-stream fix | 7,356 → 7,325 (−0.4%) | 19,652 → 18,680 (−4.9%) | 2,921 → 2,559 (−12.4%) |

**p95 TPOT (ms/token)**

| Configuration | Decode-heavy at 16 req/s | Decode-heavy at 128 req/s | Prefill-heavy at 48 req/s |
| --- | ---: | ---: | ---: |
| Stock AFD | 41.80 → 44.71 (+7.0%) | 51.64 → 56.18 (+8.8%) | 195.18 → 223.58 (+14.6%) |
| AFD + MLA splits | 41.49 → 44.04 (+6.2%) | 48.24 → 52.64 (+9.1%) | 195.16 → 223.40 (+14.5%) |
| AFD + DBO + receive-stream fix | 48.46 → 49.33 (+1.8%) | 48.69 → 50.68 (+4.1%) | 159.56 → 182.98 (+14.7%) |

On two nodes, DBO with the receive-stream fix improved throughput over
two-node stock AFD by 10.4% for decode-heavy at 128 req/s and 21.3% for
prefill-heavy at 48 req/s. The placement penalty persisted against the
matched one-node DBO runs. Cross-node profiling attributed 76% of attention
GPU time to NCCL send and receive kernels. The receive-stream fix addresses
the cross-node DBO deadlock. The single-node direct-routing stack uses CUDA IPC.

### Tried and not adopted

- **[First-arrival scheduling on the mailbox stack](optimizations/dc_wait_hybrid/README.md).**
  `dc_wait_hybrid` serves the first ready attention rank and can merge both
  ranks when both are ready. In Slurm job 62198759 (two repeats), output
  throughput was lower than fixed-order ping-pong by 0.3%, 5.5%, and 9.1%
  at chat 48, 160, and 256 req/s, by 8.1% at decode-heavy 128 req/s, and by
  4.4% at prefill-heavy 48 req/s. The current
  [config](benchmarks/configs/dc_wait_hybrid.yaml) includes all three schedules.
- **N-gram speculative decoding.** In the archived ShareGPT comparison, GPU
  n-gram decoding with three draft tokens changed chat throughput by +0.6%,
  −2.9%, and −17.7% at 32, 64, and 128 req/s, respectively, on the tuned
  mailbox and fused attention-side kernel stack. Median TPOT fell at light
  load, while the throughput loss at 128 req/s kept it out of the final stack.
  The results are in the shared `runs/spec-ngram/` directory. The archived
  `spec_ngram` overlay is absent from the current optimization registry.
- **Whole-FFN fusion.** The exploratory single-kernel prototype has no
  archived benchmark results. The [shipped FFN fusion](optimizations/dc_ffn_fused/fused_ffn.cu)
  fuses the activation, quantization, and return operations around the expert
  matrix multiplications.

## Repository layout

| Path | Purpose |
| --- | --- |
| [benchmarks/configs/](benchmarks/configs/) | Baseline and sweep YAMLs for systems, workloads, and request rates. |
| [scripts/server.sh](scripts/server.sh), [benchmarks/serve.py](benchmarks/serve.py) | Launch the vLLM server for the selected system and write its runtime manifest. |
| [scripts/client.sh](scripts/client.sh), [benchmarks/run_benchmark.py](benchmarks/run_benchmark.py) | Send benchmark requests and write per-request records and summaries. |
| [benchmarks/configuration.py](benchmarks/configuration.py), [benchmarks/baseline_status.py](benchmarks/baseline_status.py) | Validate configs, name experiments, and check baseline completion. |
| [scripts/](scripts/) | Slurm wrappers for benchmark sweeps, kernel tuning, and profiling. |
| [scripts/collect_results.sh](scripts/collect_results.sh), [scripts/compare_baseline.sh](scripts/compare_baseline.sh) | Copy baseline summaries and generate comparison tables and plots under `baseline_results/`. |
| [analyze.py](analyze.py), [scripts/compare.py](scripts/compare.py), [scripts/plot_comparison.py](scripts/plot_comparison.py) | Summarize and compare baseline benchmark runs. |
| [scripts/ablation_matrix.py](scripts/ablation_matrix.py), [ablation_matrix/](ablation_matrix/) | Generate component and placement comparison tables and browse the earlier ablation figures. |
| [scripts/plot_ffn_split.py](scripts/plot_ffn_split.py), [scripts/analyze_profile.py](scripts/analyze_profile.py), [scripts/nsys_afd_breakdown.py](scripts/nsys_afd_breakdown.py) | Plot GPU-split results and analyze Nsight profiles. |
| [scripts/nccl_dbo_order_repro.py](scripts/nccl_dbo_order_repro.py), [scripts/run_nccl_dbo_order_repro.sh](scripts/run_nccl_dbo_order_repro.sh) | Reproduce and diagnose the cross-node NCCL ordering issue. |
| [optimizations/](optimizations/) | Optimizations selected through `system.optimizations` and applied to a runtime copy of the plugin. |
| [kernels/](kernels/) | MLA and MoE tuning code, tuned configs, and microbenchmark results. |
| [setup.sh](setup.sh), [SETUP.md](SETUP.md), [env.sh](env.sh), [activate_ccl.sh](activate_ccl.sh) | Install and activate the serving, analysis, and collective-benchmark environments. |

Benchmark output goes to each YAML's `client.output_dir`. The baseline uses
`/global/cfs/cdirs/m4999/team11/runs/baseline`. Local job logs and run outputs
under `results/` are Git-ignored.

## Run on Perlmutter

From the repo root on a login node, install the pinned environments and model
under `$PSCRATCH/better-afd-work`. See [SETUP.md](SETUP.md) for details.

```bash
bash setup.sh
sbatch scripts/run_baseline.sh
sbatch scripts/run_component_ablation.sh leave_one_out
sbatch scripts/run_multinode_ablation.sh stock_afd stock_afd_2node mla_only mla_only_2node afd_dbo_recvstream afd_dbo_recvstream_2node
```

Run `bash scripts/compare_baseline.sh` after the baseline job finishes.
See the [optimization docs](optimizations/README.md) for implementation details.

### Run a custom YAML config

Copy [the baseline config](benchmarks/configs/baseline.yaml) to
`benchmarks/configs/my_experiment.yaml` and edit the system, workloads, and
request rates. Set `client.output_dir` to a writable directory for your run.
The example below uses the `afd` entry from the baseline's `systems` mapping.

From the repo root on a compute node with a GPU allocation that matches the
config, activate the serving environment and start the server.

```bash
source env.sh serve
bash scripts/server.sh benchmarks/configs/my_experiment.yaml --system afd
```

When the server prints the client command, open a second shell on the same
node. From the repo root, activate the environment and run the client with
the same YAML and system.

```bash
source env.sh serve
bash scripts/client.sh benchmarks/configs/my_experiment.yaml --system afd
```

If the YAML has a single top-level `system` section, omit `--system` from both
commands. Add `--pilot` to the client command for a short first run. The client
writes a `summary.json` for each case under `client.output_dir`. Press Ctrl+C in
the server shell when you finish.
