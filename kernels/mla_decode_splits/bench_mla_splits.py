#!/usr/bin/env python3
"""Sweep the KV split count of vLLM's TRITON_MLA decode kernel (DeepSeek-V2-Lite).

TRITON_MLA (the only MLA decode backend on A100) splits each request's KV cache
into num_kv_splits chunks, attends to each chunk in parallel, then merges them.
vLLM picks the count as next_pow2(max_seq_len / 512), capped by SM count. Under
CUDA graphs every decode graph is captured with max_seq_len = max_model_len
(vllm/v1/worker/gpu/model_states/default.py), so with our max_model_len 4096
every decode step runs 8 splits, whatever the batch size or real context length.

This times the kernel (decode_attention_fwd, CUDA-graph replay) over batch size
B x context length L x split count, and writes results/mla_splits.csv.

  python3 kernels/mla_decode_splits/bench_mla_splits.py
"""
import argparse
import csv
import math
import time
from pathlib import Path

import torch

from vllm.triton_utils import triton
from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd

HERE = Path(__file__).resolve().parent
# DeepSeek-V2-Lite MLA: 16 query heads, latent KV 512 + RoPE 64 = 576 per token.
HEADS, LORA, ROPE = 16, 512, 64
SERVED_MAX_MODEL_LEN = 4096  # benchmarks/configs/*.yaml


def vllm_splits(seq_len, sm_count):
    """vLLM's rule (triton_mla._compute_num_kv_splits)."""
    return min(triton.next_power_of_2(max(1, seq_len // 512)), sm_count * 2)


def time_us(B, L, splits, page, gen, iters=10, reps=20):
    dev, dt = "cuda", torch.bfloat16
    blocks_per_seq = math.ceil(L / page)
    q = torch.randn(B, HEADS, LORA + ROPE, device=dev, dtype=dt, generator=gen)
    kv = torch.randn(B * blocks_per_seq, page, 1, LORA + ROPE, device=dev, dtype=dt, generator=gen)
    # Shuffled page table, as after a while of serving.
    table = torch.randperm(B * blocks_per_seq, device=dev, generator=gen).view(B, blocks_per_seq).to(torch.int32)
    seq_lens = torch.full((B,), L, dtype=torch.int32, device=dev)
    o = torch.empty(B, HEADS, LORA, device=dev, dtype=dt)
    lse = torch.empty(B, HEADS, device=dev, dtype=dt)
    logits = torch.empty(B, HEADS, splits, LORA + 1, device=dev, dtype=torch.float32)
    one = torch.tensor(1.0, dtype=torch.float32, device=dev)
    run = lambda: decode_attention_fwd(q, kv, kv[..., :LORA], o, lse, table, seq_lens, logits,
                                       splits, 1 / math.sqrt(192), page, k_scale=one, v_scale=one,
                                       is_mla=True)
    run()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            run()
    g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        times.append(a.elapsed_time(b) * 1000 / iters)
    del g
    return sorted(times)[len(times) // 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32, 64, 128, 256, 512, 1024])
    ap.add_argument("--context", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--page-size", type=int, default=16, help="KV cache block size (vLLM CUDA default 16)")
    a = ap.parse_args()
    torch.cuda.set_device(0)
    gen = torch.Generator(device="cuda").manual_seed(0)
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    served = vllm_splits(SERVED_MAX_MODEL_LEN, sm)
    gpu = torch.cuda.get_device_name()
    (HERE / "results").mkdir(exist_ok=True)
    rows, t0 = [], time.time()
    for L in a.context:
        for B in a.batch:
            for s in a.splits:
                us = time_us(B, L, s, a.page_size, gen)
                rows.append({"gpu": gpu, "batch": B, "context": L, "splits": s, "us": round(us, 2),
                             "served_splits": served, "eager_splits": vllm_splits(L, sm)})
                torch.cuda.empty_cache()
            best = min((r for r in rows if r["batch"] == B and r["context"] == L), key=lambda r: r["us"])
            cur = next(r for r in rows if r["batch"] == B and r["context"] == L and r["splits"] == served)
            print(f"L={L:5d} B={B:5d}: served({served}) {cur['us']:8.1f} us  best({best['splits']:2d}) "
                  f"{best['us']:8.1f} us  x{cur['us'] / best['us']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    with open(HERE / "results" / "mla_splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
