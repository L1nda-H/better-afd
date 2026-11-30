# dc_pingpong ablation (2A2F, one 4×A100 node)

Control: dispatch_combine + mla_splits + dc_mailbox + dc_fused_kernels
Test: identical stack + dc_pingpong

DeepSeek-V2-Lite BF16; eager off; FULL_DECODE_ONLY CUDA graphs;
DBO off; Nsight off. Each point used 2,000 requests and two repeats.
All measured requests completed with zero failures.

| Workload | Offered load | Control throughput (tok/s), repeats 1/2 | Pingpong throughput (tok/s), repeats 1/2 |
| --- | ---: | ---: | ---: |
| Prefill-heavy (2048 in / 128 out) | 48 req/s | 2964.75 / 2964.74 | 3871.11 / 3960.06 |
| Decode-heavy (128 in / 512 out) | 128 req/s | 22736.31 / 22747.98 | 24799.75 / 25428.37 |

Mean throughput gain: +32.1% prefill-heavy and +10.4% decode-heavy.
These are high-load points; lower-load and matched colocated comparisons
are separate experiments. Results on Perlmutter:
~/better-afd-pingpong-2000-results/
