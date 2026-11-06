# AFD 2A2F smoke test

## Validated configuration
- Hardware: one node, 4 x NVIDIA A100-SXM4-40GB
- Model: deepseek-ai/DeepSeek-V2-Lite
- Model revision: 604d5664dddd88a0433dbae533b7fe9472482de0
- Precision: BF16
- vLLM: 0.30.0
- PyTorch: 2.13.0+cu129
- CUDA toolkit: 12.9, nvcc V12.9.41
- Attention: GPUs 0,1; DP=1, TP=2
- FFN: GPUs 2,3; DP=1, TP=2
- Expert parallelism: enabled
- Connector: P2pNcclAFDConnector
- Connector rendezvous: 127.0.0.1:6269
- Attention HTTP port: 18305
- FFN service port: 18306
- VLLM_USE_V2_MODEL_RUNNER=1
- Eager execution; DBO disabled
- max_model_len=4096
- max_num_seqs=64
- max_num_batched_tokens=64
- Other settings: defaults of the recorded package versions

## Required environment setup on an allocated GPU node
Run in this order. env.sh serve unloads the CUDA toolkit.

    cd ~/better-afd
    source env.sh serve
    module load cudatoolkit/12.9
    export FLASHINFER_WORKSPACE_BASE="/tmp/${USER}-flashinfer-${SLURM_JOB_ID}"
    mkdir -p "$FLASHINFER_WORKSPACE_BASE"

Create a fresh persistent run directory, then launch:

    export RUN_DIR="$AFD_WORK/runs/afd_baseline_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN_DIR"
    cd "$RUN_DIR"
    bash "$AFD_REPO/experiments/afd_2a2f_smoke/launch_snapshot.sh" > launch.log 2>&1 &

Wait for attention's "Application startup complete" before sending requests.

## Validated benchmark command

    vllm bench serve \
      --backend vllm \
      --host 127.0.0.1 \
      --port 18305 \
      --endpoint /v1/completions \
      --model "$MODEL_PATH" \
      --dataset-name sharegpt \
      --dataset-path "$SHAREGPT_PATH" \
      --num-prompts 20 \
      --request-rate 1 \
      --max-concurrency 4 \
      --save-result \
      --result-dir "$RUN_DIR" \
      --result-filename sharegpt20_baseline.json \
      2>&1 | tee "$RUN_DIR/sharegpt20_baseline.log"

Dataset revision: 192ab2185289094fc556ec8ce5ce1e8e587154ca
Dataset file: ShareGPT_V3_unfiltered_cleaned_split.json
Client seed: 0
Temperature: not explicitly set; server/model default.
Warmups: client reported num_warmups=0; initial probe request ran.

## Result
- Successful requests: 20
- Failed requests: 0
- Duration: 83.45 s
- Input tokens: 4697
- Generated tokens: 4425
- Output throughput: 53.03 tokens/s
- Median TTFT: 425.47 ms
- P99 TTFT: 4319.73 ms
- Mean TPOT: 51.05 ms

Smoke test only; not a controlled performance comparison.

## Issues resolved
1. FlashInfer JIT file locking failed with Errno 524.
   Retried using node-local /tmp workspace; this error did not recur.
2. FlashInfer JIT could not find nvcc.
   Loaded cudatoolkit/12.9 before launching new workers.

## Original logs
/pscratch/sd/a/ahkim89/better-afd-work/runs/afd_baseline_cuda129_20261103_012321

## Cleanup
End the GPU allocation after experiments:
    scancel "$SLURM_JOB_ID"
