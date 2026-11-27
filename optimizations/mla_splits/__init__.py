"""Batch-size-aware KV split count for vLLM's TRITON_MLA decode kernel."""

BASE_COMMIT = "39017a137d7809bd0ab7cda4a86697e2a6b7a522"

# Decode batch per GPU -> num_kv_splits, from kernels/mla_decode_splits
# (A100-SXM4-80GB, DeepSeek-V2-Lite, CUDA-graph replay). Under CUDA graphs the
# real context length is unknown at capture, so each batch size takes the split
# count with the lowest geometric-mean slowdown vs the per-context best over
# contexts 256-4096. Batches between entries use the nearest entry in log2.
SPLITS_BY_BATCH = {1: 16, 8: 8, 32: 4, 64: 8, 128: 4, 256: 4, 512: 2, 1024: 1}
