#!/usr/bin/env python3
"""Tune vLLM's Triton fused-MoE kernel for DeepSeek-V2-Lite on this GPU.

Every serving run so far logged "Using default MoE config. Performance might be
sub-optimal!": vLLM ships no tuned tile config for DeepSeek-V2-Lite's expert
shape (N=1408) on A100. This script searches tile configs per token count M,
times each with CUDA graphs (as served: FULL_DECODE_ONLY), and writes

  configs/E=<E>,N=1408,device_name=<GPU>.json   loadable by vLLM via
                                                VLLM_TUNED_CONFIG_FOLDER
  results/fused_moe_E<E>.csv                    default vs tuned time per M

E is the number of experts resident on one GPU (64 global experts):
  E=64  one FFN GPU holds every expert (AFD 3A/1F)
  E=32  two FFN GPUs, expert parallel (AFD 2A/2F)
  E=16  colocated DP4 + EP4 (the poster baseline)
With E < 64 the kernel runs under an expert map, as in serving: tokens are
routed over all 64 experts and only those owned by this GPU are computed.

  python3 kernels/fused_moe_tuning/tune_fused_moe.py --experts 32   # one GPU

--quant int8_w8a8 tunes the int8-weight, per-token-int8-activation path
(vLLM --quantization experts_int8, and optimizations/dc_int8_experts). vLLM
looks those tiles up under the bf16 file name (it has no dtype suffix for
int8_w8a8), so they go to configs_int8_w8a8/ and systems that run int8 experts
point VLLM_TUNED_CONFIG_FOLDER there.
"""
import argparse
import csv
import itertools
import json
import random
import sys
import time
from pathlib import Path

import torch

from vllm.model_executor.layers.fused_moe import override_config
from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.fused_moe import (
    fused_experts, get_config_file_name, get_default_config)

HERE = Path(__file__).resolve().parent
# DeepSeek-V2-Lite: hidden 2048, routed-expert intermediate 1408, top-6 of 64.
HIDDEN, INTER, TOPK, GLOBAL_E = 2048, 1408, 6, 64
M_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
SMEM_BYTES = 163 * 1024  # A100 max dynamic shared memory per block


def search_space(M, E):
    """Tile configs worth timing at M tokens; pruned by shared memory and by
    tokens per expert (an M tile far larger than an expert's rows only wastes work)."""
    rows = max(1, -(-M * TOPK // GLOBAL_E))  # ~tokens routed to each expert
    max_bm = max(16, 4 * (1 << (rows - 1).bit_length()))
    out = []
    for bm, bn, bk, gm, w, s in itertools.product(
            (16, 32, 64, 128, 256), (32, 64, 128, 256), (64, 128, 256),
            (1, 16, 32, 64), (4, 8), (2, 3, 4, 5)):
        if bm > max_bm or s * (bm * bk + bk * bn) * 2 > SMEM_BYTES:
            continue
        if gm > 1 and rows < 2 * bm:  # grouping needs several M tiles per expert
            continue
        out.append({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk,
                    "GROUP_SIZE_M": gm, "SPLIT_K": 1, "num_warps": w, "num_stages": s})
    return out


def int8_channel(w):
    """Symmetric per-output-row int8, as vLLM's online experts_int8 does."""
    s = w.float().abs().amax(dim=-1) / 127
    return (w.float() / s.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8), s


def make_inputs(M, E, gen, quant=None):
    dev, dt = "cuda", torch.bfloat16
    x = torch.randn(M, HIDDEN, device=dev, dtype=dt, generator=gen) / 10
    w1 = torch.randn(E, 2 * INTER, HIDDEN, device=dev, dtype=dt, generator=gen) / 10
    w2 = torch.randn(E, HIDDEN, INTER, device=dev, dtype=dt, generator=gen) / 10
    # Uniform routing over all 64 experts, top-6 distinct per token.
    ids = torch.rand(M, GLOBAL_E, device=dev, generator=gen).topk(TOPK, dim=1).indices
    weights = torch.softmax(torch.randn(M, TOPK, device=dev, generator=gen), -1)
    expert_map = None
    if E < GLOBAL_E:  # this GPU owns experts 0..E-1; the rest map to -1
        expert_map = torch.full((GLOBAL_E,), -1, dtype=torch.int32, device=dev)
        expert_map[:E] = torch.arange(E, dtype=torch.int32, device=dev)
    qc = None
    if quant == "int8_w8a8":
        (w1, s1), (w2, s2) = int8_channel(w1), int8_channel(w2)
        qc = int8_w8a8_moe_quant_config(w1_scale=s1, w2_scale=s2, a1_scale=None, a2_scale=None,
                                        per_act_token_quant=True)
    return x, w1, w2, weights.float(), ids.to(torch.int32), expert_map, qc


def time_us(inputs, config, iters=10, reps=20):
    """Median time of one fused_experts call, replayed from a CUDA graph."""
    x, w1, w2, w, ids, emap, qc = inputs
    run = lambda: fused_experts(x, w1, w2, w, ids, global_num_experts=GLOBAL_E, expert_map=emap,
                                quant_config=qc)
    with override_config(config):
        run()  # compile outside the capture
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
    ap.add_argument("--experts", type=int, required=True, choices=(16, 32, 64))
    ap.add_argument("--max-configs", type=int, default=200,
                    help="random sample of the pruned space per M (default 200; the default config is always timed)")
    ap.add_argument("--m-grid", type=int, nargs="+", default=M_GRID)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quant", choices=("int8_w8a8",), help="tune a quantized path instead of bf16")
    a = ap.parse_args()
    E = a.experts
    torch.cuda.set_device(0)
    gen = torch.Generator(device="cuda").manual_seed(a.seed)
    rng = random.Random(a.seed)
    cfg_dir = HERE / ("configs" if not a.quant else f"configs_{a.quant}")
    tag = "" if not a.quant else f"_{a.quant}"
    cfg_dir.mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    gpu = torch.cuda.get_device_name()
    tuned, rows = {}, []
    t0 = time.time()
    for M in a.m_grid:
        inputs = make_inputs(M, E, gen, a.quant)
        default = get_default_config(M, E, INTER, HIDDEN, TOPK, None)
        default_us = time_us(inputs, default)
        space = search_space(M, E)
        cands = rng.sample(space, min(a.max_configs, len(space)))
        best, best_us, failed = default, default_us, 0
        for cfg in cands:
            try:
                us = time_us(inputs, cfg)
            except Exception:  # Triton OutOfResources and similar: skip the config
                failed += 1
                torch.cuda.synchronize()
                continue
            if us < best_us:
                best, best_us = cfg, us
        tuned[str(M)] = best
        rows.append({"gpu": gpu, "quant": a.quant or "bf16", "E": E, "M": M, "default_us": round(default_us, 2),
                     "tuned_us": round(best_us, 2), "speedup": round(default_us / best_us, 3),
                     "default_config": json.dumps(default), "tuned_config": json.dumps(best),
                     "configs_timed": len(cands) - failed, "space_size": len(space)})
        print(f"E={E} M={M:5d}: default {default_us:9.1f} us  tuned {best_us:9.1f} us  "
              f"x{default_us / best_us:.2f}  ({len(cands) - failed}/{len(space)} configs, "
              f"{time.time() - t0:.0f}s)", flush=True)
        del inputs
        torch.cuda.empty_cache()
    name = get_config_file_name(E, INTER, None)
    (cfg_dir / name).write_text(json.dumps(tuned, indent=2) + "\n")
    with open(HERE / "results" / f"fused_moe_E{E}{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {cfg_dir.name}/{name} and results/fused_moe_E{E}{tag}.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
