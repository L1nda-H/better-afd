# Fused-MoE kernel tuning (DeepSeek-V2-Lite, A100-80GB)

## Why
Every serving run so far, both AFD and colocated, logged:

    Using default MoE config. Performance might be sub-optimal!
    Config file not found at .../fused_moe/configs/E=32,N=1408,device_name=NVIDIA_A100-SXM4-80GB.json

vLLM's Triton fused-MoE kernel picks its tile sizes (BLOCK_SIZE_M/N/K,
GROUP_SIZE_M, num_warps, num_stages) from a JSON file keyed by experts per GPU
(E), expert width (N) and GPU model. vLLM ships no such file for
DeepSeek-V2-Lite's experts (N=1408) on A100. So every FFN measurement so far
used a generic fallback, `get_default_config`.

## What it does
`tune_fused_moe.py` takes each token count M from 1 to 8192 and does three things:
1. Times the default config.
2. Searches up to 200 tile configs per M, sampled from a space pruned by shared
   memory and by how many tokens each expert receives.
3. Keeps the fastest config.

Settings:
- **Timing:** the whole `fused_experts` call (gate-up GEMM, SiLU-and-multiply,
  down GEMM, reduce), replayed from a CUDA graph as in serving.
- **Model shape:** hidden 2048, expert width 1408, top-6 of 64 experts, BF16,
  uniform routing.
- **Expert parallelism:** with E < 64, tokens are routed over all 64 experts and
  only this GPU's experts are computed, through vLLM's expert map.

| E | Experts on one GPU | System |
|---|---|---|
| 64 | all | AFD 3A/1F (one FFN GPU) |
| 32 | half | AFD 2A/2F |
| 16 | a quarter | colocated DP4 + EP4 (poster baseline) |

## Outputs
- `configs/E=<E>,N=1408,device_name=NVIDIA_A100-SXM4-80GB.json`: the tuned
  configs. Serving picks them up with
  `server.env.VLLM_TUNED_CONFIG_FOLDER: <repo>/kernels/fused_moe_tuning/configs`,
  without editing the vLLM install.
- `results/fused_moe_E<E>.csv`: default and tuned time per M, with both configs.
- `results/fused_moe_tuning.{png,pdf}`: kernel time, tuned vs default, and the
  speedup per M for each E.

## Run
    sbatch scripts/run_kernel_tuning.sh      # also runs ../mla_decode_splits; ~30-40 min, 1 node
    python3 kernels/fused_moe_tuning/plot_fused_moe.py   # replot (env.sh analysis)

## Caveats
- These are kernel-level speedups. The end-to-end gain depends on the FFN's
  share of each step. A fair serving comparison must use the tuned configs for
  colocated (E=16) as well as AFD.
- Routing is uniform. Real routing is skewed, so some experts get more tokens.
- The search is a random sample, so the speedup is a lower bound on what
  exhaustive tuning would find.
