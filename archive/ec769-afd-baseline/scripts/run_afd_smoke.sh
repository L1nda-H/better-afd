#!/usr/bin/env bash
# Run inside one four-GPU Slurm step. No load sweeps or profiling.
set -eo pipefail
AFD_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RUN_DIR=${1:?Usage: run_afd_smoke.sh RUN_DIR}
module load conda
module unload cudatoolkit 2>/dev/null || true
eval "$(conda shell.bash hook)"
export AFD_WORK=/global/cfs/cdirs/m4999/team11
source "$AFD_REPO/env.sh" ""
conda activate "${AFD_SERVE_ENV:-$AFD_WORK/envs/serve}"
export HF_HOME="$PSCRATCH/better-afd-work/cache/huggingface"
export AFD_CACHE_ROOT="$PSCRATCH/better-afd-work/cache"
export XDG_CACHE_HOME="$AFD_CACHE_ROOT/xdg"
export VLLM_CACHE_ROOT="$AFD_CACHE_ROOT/vllm"
export TRITON_CACHE_DIR="$AFD_CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$AFD_CACHE_ROOT/torchinductor"
export FLASHINFER_WORKSPACE_BASE="$AFD_CACHE_ROOT/flashinfer-workspace"
# Supported native sampler avoids FlashInfer JIT in the wheel-only environment.
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_PLUGINS=afd PYTHONUNBUFFERED=1
export AFD_GPU_ATTENTION_PROFILER_ENABLE=0 AFD_GPU_FFN_PROFILER_ENABLE=0
mkdir -p "$RUN_DIR" "$HF_HOME"
set +m
PIDS=()
checkpoint() {
  printf '| %s | %s | %s |\n' "$(TZ=America/New_York date '+%H:%M %Z')" "$1" "$2" >> "$AFD_REPO/afd_baseline_log.md"
  printf '%s: %s\n' "$1" "$2"
}
stop_servers() {
  local pid remaining i
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  for i in {1..45}; do
    remaining=0
    for pid in "${PIDS[@]}"; do
      if kill -0 -- "-$pid" 2>/dev/null; then remaining=1; fi
    done
    [[ "$remaining" == 0 ]] && break
    sleep 1
  done
  for pid in "${PIDS[@]}"; do
    if kill -0 -- "-$pid" 2>/dev/null; then kill -KILL -- "-$pid" 2>/dev/null || true; fi
    wait "$pid" 2>/dev/null || true
  done
  PIDS=()
}
finish() {
  local status=$?
  trap - EXIT
  stop_servers
  if [[ "$status" != 0 ]]; then
    checkpoint "Stopped" "Exit $status; inspect raw logs in the artifact directory."
  else
    checkpoint "Cleanup" "Serving workers stopped; allocation releases on exit."
  fi
  exit "$status"
}
trap finish EXIT
start_server() {
  local devices=$1 name=$2
  shift 2
  printf '%q ' env CUDA_VISIBLE_DEVICES="$devices" "$@" >> "$RUN_DIR/commands.sh"
  printf '\n' >> "$RUN_DIR/commands.sh"
  CUDA_VISIBLE_DEVICES="$devices" setsid "$@" > "$RUN_DIR/$name" 2>&1 &
  PIDS+=("$!")
}
wait_ready() {
  local deadline=$((SECONDS + 1800)) pid
  while (( SECONDS < deadline )); do
    for pid in "${PIDS[@]}"; do
      if ! kill -0 "$pid" 2>/dev/null; then
        tail -50 "$RUN_DIR"/*.server.log
        return 1
      fi
    done
    if curl --fail --silent --max-time 2 http://127.0.0.1:18000/v1/models > "$RUN_DIR/models.json"; then return 0; fi
    sleep 2
  done
  echo "Serving readiness timeout" >&2
  return 1
}
bench() {
  local system=$1 name=$2 concurrency=$3
  shift 3
  timeout --signal=TERM --kill-after=30 900 python -m vllm.entrypoints.cli.main bench serve \
    --backend vllm --base-url http://127.0.0.1:18000 --endpoint /v1/completions \
    --model deepseek-v2-lite --tokenizer "$MODEL_PATH" --trust-remote-code \
    --dataset-name sharegpt --dataset-path "$SHAREGPT_PATH" --seed 0 \
    --num-prompts 20 --num-warmups 10 --request-rate inf --max-concurrency "$concurrency" \
    --temperature 0 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --save-detailed --result-dir "$RUN_DIR/$system" \
    --result-filename "$name.json" "$@" > "$RUN_DIR/$system/$name.client.log" 2>&1
  python - "$RUN_DIR/$system/$name.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r["completed"]==20
assert r["failed"]==0
assert r["total_output_tokens"]>0
assert not any(r["errors"]), r["errors"]
assert len(r["generated_texts"])==20
print(sys.argv[1], "PASS:", r["completed"], "requests;", r["total_output_tokens"], "output tokens")
PY
  checkpoint "$system / $name" "PASS: 20/20, zero errors; concurrency=$concurrency."
}
printf "%s\n" "$CONDA_PREFIX" > "$RUN_DIR/serving-env.txt"
declare -p VLLM_CACHE_ROOT TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR FLASHINFER_WORKSPACE_BASE VLLM_USE_FLASHINFER_SAMPLER > "$RUN_DIR/runtime-env.sh"
checkpoint "Allocation" "Job $SLURM_JOB_ID on $(hostname); four-GPU step."
nvidia-smi -q > "$RUN_DIR/gpu.txt"
nvidia-smi topo -m > "$RUN_DIR/topology.txt"
python -m pip freeze > "$RUN_DIR/packages.txt"
git -c safe.directory="$AFD_WORK/deps/afd-plugin" -C "$AFD_WORK/deps/afd-plugin" rev-parse HEAD > "$RUN_DIR/plugin-commit.txt"
python - <<'PY' > "$RUN_DIR/hardware.json"
import json,torch
assert torch.cuda.device_count()==4
gpus=[]
for i in range(4):
    p=torch.cuda.get_device_properties(i)
    assert "A100" in p.name
    assert torch.cuda.get_device_capability(i)==(8,0)
    assert 35*1024**3 < p.total_memory < 45*1024**3
    gpus.append({"index":i,"name":p.name,"bytes":p.total_memory})
print(json.dumps({"gpus":gpus,"torch":torch.__version__,"cuda":torch.version.cuda,
                 "nccl":torch.cuda.nccl.version()},indent=2))
PY
checkpoint "Hardware" "PASS: four A100 40 GB (SM80); topology saved."
timeout --signal=TERM --kill-after=20 180 python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 "$AFD_REPO/scripts/check_nccl.py" > "$RUN_DIR/nccl-preflight.log" 2>&1
checkpoint "NCCL preflight" "PASS: all-reduce and BF16 P2P pairs 0↔2, 1↔3."

COMMON=(
  "$MODEL_PATH" --served-model-name deepseek-v2-lite
  --dtype bfloat16 --kv-cache-dtype auto --generation-config vllm
  --max-model-len 4096 --max-num-seqs 64 --max-num-batched-tokens 1024
  --gpu-memory-utilization 0.85 --enable-expert-parallel
  --all2all-backend allgather_reducescatter --enable-chunked-prefill
  --no-enable-prefix-caching --no-async-scheduling --no-enable-dbo --enforce-eager
  --seed 0 --trust-remote-code --api-server-count 1 --host 127.0.0.1 --shutdown-timeout 30
)
ATTN_CONFIG='{"afd":{"role":"attention","connector":"P2pNcclAFDConnector","host":"127.0.0.1","port":6269,"num_attention_ranks":2,"num_ffn_ranks":2,"compute_gate_on_attention":false,"afd_process_group_timeout_s":600}}'
FFN_CONFIG='{"afd":{"role":"ffn","connector":"P2pNcclAFDConnector","host":"127.0.0.1","port":6269,"num_attention_ranks":2,"num_ffn_ranks":2,"compute_gate_on_attention":false,"afd_process_group_timeout_s":600}}'
declare -p COMMON ATTN_CONFIG FFN_CONFIG > "$RUN_DIR/launch-config.sh"
mkdir -p "$RUN_DIR/afd" "$RUN_DIR/colo"
checkpoint "AFD startup" "Starting 2A2F DP2/TP1 per role, NCCL P2P, BF16, eager/no-DBO."
start_server 2,3 ffn.server.log python -m vllm.entrypoints.cli.main serve "${COMMON[@]}" --data-parallel-size 2 --tensor-parallel-size 1 --data-parallel-rpc-port 29560 --port 18001 --additional-config "$FFN_CONFIG"
start_server 0,1 attention.server.log python -m vllm.entrypoints.cli.main serve "${COMMON[@]}" --data-parallel-size 2 --tensor-parallel-size 1 --data-parallel-rpc-port 29550 --port 18000 --additional-config "$ATTN_CONFIG"
wait_ready
checkpoint "AFD readiness" "PASS: Attention API ready; both role supervisors alive."
bench afd smoke-serial 1 --ignore-eos
bench afd smoke-concurrent 8 --ignore-eos
bench afd correctness-serial 1 --sharegpt-output-len 32
bench afd correctness-concurrent 8 --sharegpt-output-len 32
stop_servers
checkpoint "Reference startup" "Native colocated DP4/TP1/EP4 for short correctness comparison."
start_server 0,1,2,3 colocated.server.log python -m vllm.entrypoints.cli.main serve "${COMMON[@]}" --data-parallel-size 4 --tensor-parallel-size 1 --data-parallel-rpc-port 29570 --port 18000
wait_ready
bench colo correctness-serial 1 --sharegpt-output-len 32
bench colo correctness-concurrent 8 --sharegpt-output-len 32
stop_servers
python - <<'PY'
import json,os
from pathlib import Path
from vllm.benchmarks.datasets import ShareGPTDataset
from vllm.tokenizers import get_tokenizer
root=Path(os.environ["RUN_DIR"])
tok=get_tokenizer(os.environ["MODEL_PATH"], trust_remote_code=True)
samples=ShareGPTDataset(dataset_path=os.environ["SHAREGPT_PATH"],random_seed=0).sample(tokenizer=tok,num_requests=20,output_len=32)
(root/"correctness-prompts.json").write_text(json.dumps(
    [{"prompt":s.prompt,"prompt_len":s.prompt_len,"max_tokens":s.expected_output_len} for s in samples],indent=2))
results={}
for system in ["afd","colo"]:
    for mode in ["serial","concurrent"]:
        results[system+"-"+mode]=json.loads((root/system/("correctness-"+mode+".json")).read_text())
pairs=[("afd-serial","afd-concurrent"),("colo-serial","colo-concurrent"),
       ("colo-serial","afd-serial"),("colo-concurrent","afd-concurrent")]
summary={}
for a,b in pairs:
    x,y=results[a],results[b]
    assert x["input_lens"]==y["input_lens"]
    matches=[i for i,(u,v) in enumerate(zip(x["generated_texts"],y["generated_texts"])) if u==v]
    summary[a+" vs "+b]={"exact_matches":len(matches),"total":20,
        "differing_indices":[i for i in range(20) if i not in matches]}
(root/"correctness-comparison.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
PY
checkpoint "Correctness comparison" "Prompts and exact-output comparisons saved; review differences before sign-off."
checkpoint "20-request stage" "All six measured 20-request tasks completed; no sweeps or profiling."
