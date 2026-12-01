# Matched AFD ablation matrix

Each row adds one component to its control. Both columns report mean output
tokens/s over two 2,000-request repeats at the indicated offered load. Each
percentage is relative to the control in that row.

| Component added | Control → treatment | Decode-heavy, 128 req/s | Prefill-heavy, 48 req/s |
| --- | --- | ---: | ---: |
| `dispatch_combine` | `stock_afd` → `dispatch` | 18,254 → 20,579 (+12.7%) | 2,410 → 2,603 (+8.0%) |
| `mla_splits` | `dispatch` → `mla` | 20,579 → 21,982 (+6.8%) | 2,603 → 2,599 (-0.2%) |
| `dc_mailbox` | `mla` → `mailbox` | 21,937 → 21,573 (-1.7%) | 2,605 → 2,655 (+1.9%) |
| `dc_fused_kernels` | `mailbox` → `fused` | 21,573 → 23,217 (+7.6%) | 2,655 → 2,803 (+5.6%) |
| `tuned_moe_tiles` | `fused` → `tuned_moe` | 23,217 → 23,533 (+1.4%) | 2,803 → 3,050 (+8.8%) |
| `dc_pingpong` | `tuned_moe` → `tuned_moe + dc_pingpong` | 22,742 → 25,114 (+10.4%) | 2,965 → 3,916 (+32.1%) |

[CSV results](ablation_matrix.csv) includes both repeat measurements and mean
p95 time to first token (TTFT) and time per output token (TPOT). Each latency
column averages the two per-repeat p95 values.

## Settings

DeepSeek-V2-Lite BF16 used two Attention and two FFN ranks on four A100-SXM4-80GB
GPUs. `enforce_eager` was false, `FULL_DECODE_ONLY` CUDA graphs were enabled,
and DBO, prefix caching, and Nsight profiling were off. The fresh runs used
compilation mode 0 for both arms. Decode-heavy used
128 input and 512 output tokens. Prefill-heavy used 2,048 input and 128 output
tokens. Each newly measured pair used the same node, software build, prompts,
and arrival schedule. Adjacent pairs reuse their shared arm within an
allocation. MLA was measured on both nodes so each comparison used local
measurements. The repeats use the same trace and server lifetime. All requests
completed with zero failures.

`stock_afd` uses the original NCCL connector. `dispatch` adds
`dispatch_combine`, `mla` adds `mla_splits`, `mailbox` adds `dc_mailbox`, and
`fused` adds `dc_fused_kernels`. These five systems use default MoE tiles.
`tuned_moe` is the fused stack with the tuned A100 `E=32,N=1408` MoE config.
The FFN logs confirm the default fallback and tuned config file for that pair.
The mailbox-only arm provides the control for adding fused kernels.

The paired throughput differences changed sign between repeats for `dc_mailbox` on decode-heavy.

## Provenance

New comparisons use project `af8a376` and pinned AFD plugin `39017a1`.

- Slurm `62342476` on `nid200376` measured `dispatch_combine`, `mla_splits`. Raw runs are under `results/component_ablation/62342476/`.
- Slurm `62342603` on `nid200485` measured `dc_mailbox`, `dc_fused_kernels`, `tuned_moe_tiles`. Raw runs are under `results/component_ablation/62342603/`.
- The `dc_pingpong` row uses the supplied matched ablation reported in `b0d8382:docs/abby_pingpong_ablation.md`. Its own control used tuned MoE and belongs to that experiment. Raw access is restricted, and the report provides throughput only.
