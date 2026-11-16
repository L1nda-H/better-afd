# AFD baseline comparison results

**Date:** November 2, 2026. **Hardware:** one node, four A100 40 GB GPUs.
**Model:** DeepSeek-V2-Lite BF16. Both systems use vLLM 0.30.0+cu129,
ModelRunnerV2, eager execution, DBO off, and native PyTorch sampling.
AFD uses two Attention + two FFN GPUs (DP2/TP1 per role, FFN EP2);
colocated uses DP4/TP1/EP4.

**Matched workload:** same 20 ShareGPT prompts, seed 0, temperature 0,
32-token output budgets, normal EOS. Output lengths can therefore differ.

| System | Concurrency | Completed | Errors | Output tokens | Output tokens/s | Median TTFT (ms) | Median ITL (ms) | Median response time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AFD 2A2F | 1 | 20/20 | 0 | 636 | 16.81 | 75.6 | 58.8 | 1.89 |
| Colocated | 1 | 20/20 | 0 | 636 | 17.47 | 70.9 | 55.4 | 1.79 |
| AFD 2A2F | 8 | 20/20 | 0 | 640 | 105.96 | 156.9 | 60.6 | 2.03 |
| Colocated | 8 | 20/20 | 0 | 636 | 82.59 | 124.4 | 58.8 | 1.94 |

TTFT = wait until the first token; ITL = interval between generated tokens.
Response time excludes waiting in the benchmark client's concurrency queue.

**AFD full-length smoke checks:** serial and concurrency 8 each completed
20/20 requests with zero errors and 5,502 output tokens. Observed throughput:
16.83 and 80.72 tokens/s, respectively. Matching full-length colocated
smoke results were not collected.

**Output agreement:** AFD versus colocated matched exactly on **12/20 serial**
and **10/20 concurrent** prompts. Serial/concurrent agreement was 11/20
within each system. Three fixed-budget prompts produced newline-only text in
both systems. **Request execution passed; numerical equivalence is unverified.**

**Limits:** one 20-request trial per configuration, without repeats or load sweeps.
These are preliminary smoke-run timings; they do not establish a speedup or a
throughput–latency Pareto frontier. All workers stopped and GPUs released.

Process, filesystem/cache fixes, and reproduction: [afd_baseline_log.md](afd_baseline_log.md).
Raw JSON, prompts, comparisons, and commands: `/pscratch/sd/e/ec769/better-afd-work/runs/20261102T192625Z-afd-smoke-fixed-cache`.
