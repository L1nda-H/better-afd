# AFD baseline log

2026-11-02, times in EST. Scope: AFD startup and 20-request tasks only.

Configuration: DeepSeek-V2-Lite BF16; 2A2F (DP2/TP1 per role), NCCL P2P,
ModelRunnerV2, eager/no-DBO; one API process per role; native PyTorch sampler.
Runtime: vLLM 0.30.0+cu129, torch 2.13.0+cu129, AFD commit `39017a1`.

| Time | Checkpoint | Result |
| --- | --- | --- |
| 13:46 | Shared setup | Packages/paths/pin verified; `pip check` passed. |
| 13:47–48 | Initial GPU/NCCL | Four A100 40 GB GPUs; all-reduce and BF16 P2P passed. |
| 14:08 | Attempt 1 stopped | Shared-filesystem imports exceeded startup deadline; no requests sent. |
| 14:17 | Runtime fix | Staged unchanged runtime/plugin on scratch; versions and dependencies rechecked. Shared installation untouched. |
| 14:25 | Attempt 2 stopped | Weights loaded; FlashInfer warmup failed on home-cache file locking (`Errno 524`). |
| 14:26 | Cache fix | Scratch locking verified; moved JIT caches to scratch; disabled FlashInfer sampler on both systems. |
| 14:27 | Final GPU/NCCL | Job `60703717`, node `nid001008`; four A100s and NCCL preflight passed. |
| 14:29 | AFD ready | Attention API ready; both FFN connector loops active. |
| 14:36 | Serial smoke | **20/20 requests, 0 errors**, 5,502 output tokens. |
| 14:38 | Concurrent smoke | **20/20 requests, 0 errors**, concurrency 8, 5,502 output tokens. |
| 14:39 | Fixed-output checks | Serial and concurrent: **20/20 requests each, 0 errors**; 32-token budgets, normal EOS. |
| 14:43 | Native reference | Colocated DP4/TP1/EP4: both 20-request checks completed with 0 errors. |
| 14:44 | Text comparison | AFD/native exact matches: **12/20 serial, 10/20 concurrent**. Serial/concurrent agreement was 11/20 within each system. Numerical equivalence is **not established**. |
| 14:44 | Cleanup | Workers stopped; job COMPLETED with exit `0:0`; GPU allocation released. |

All **80 AFD measured requests** completed successfully, plus 40 native-reference
requests. Three fixed-output prompts produced newline-only text in both systems.
Request checks passed; exact-output/accuracy validation remains a separate open
item. No load sweeps, graphs, DBO experiments, or profiling were run.

Final artifacts: `/pscratch/sd/e/ec769/better-afd-work/runs/20261102T192625Z-afd-smoke-fixed-cache`

Runtime copy: `/pscratch/sd/e/ec769/better-afd-work/envs/serve-staged-20261102T190515Z`

Reproduction script: `scripts/run_afd_smoke.sh` (inside a four-GPU allocation,
set `AFD_SERVE_ENV` to the runtime copy and supply a fresh output directory).
Details: `smoke-summary.json`, `correctness-comparison.json`, saved prompts,
client/server logs, `commands.sh`, `runtime-env.sh`, and full checkpoint history
are in the artifact directory. Native shutdown ERROR lines followed intentional
SIGTERM after requests completed.
