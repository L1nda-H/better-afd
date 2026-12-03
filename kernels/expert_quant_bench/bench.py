#!/usr/bin/env python3
"""Expert-pass kernel benchmark: bf16 vs 8-bit (and 4-bit) expert weights on A100.

The 2A2F nsys breakdown shows the FFN GPU ~89% busy, with the expert pass
(32 experts, 512 tokens from one attention rank) at 453 us out of a ~508 us
pass. The pass reads ~0.55 GB of expert weights, so halving the weight bytes is
the main lever left. This times every expert kernel vLLM 0.30 can run on sm80
at the AFD and colocated shapes, on DeepSeek-V2-Lite's real layer-1 expert
weights, and reports the error against the bf16 output.

  bf16          Triton fused_experts, our tuned tiles (VLLM_TUNED_CONFIG_FOLDER)
  tri_w8a16     Triton, int8 per-channel weights, bf16 activations
  tri_w8a8      Triton, int8 weights + per-token int8 activations
                (what --quantization experts_int8 serves)
  marlin_u8     Marlin, 8-bit GPTQ-style weights (uint8b128, per channel)
  marlin_fp8    Marlin, fp8 e4m3 weights (per channel), bf16 activations
  marlin_u4g128 Marlin, 4-bit weights, group 128 (reference point; accuracy risk)

Shapes: E experts on this GPU out of 64, M tokens in the call, top-6, routing
uniform over all 64 experts through an expert map, as served.
  AFD 2A2F decode pass     E=32, M=512   (one attention rank's batch)
  colocated DP4+EP4 decode E=16, M=1024  (4 ranks x 256, all-gathered)

  python3 kernels/expert_quant_bench/bench.py                      # default grid
  python3 kernels/expert_quant_bench/bench.py --search 40           # also tile-search Triton int8
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
os.environ.setdefault("VLLM_TUNED_CONFIG_FOLDER", str(REPO / "kernels/fused_moe_tuning/configs"))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from vllm.model_executor.layers.fused_moe import override_config  # noqa: E402
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    int8_w8a8_moe_quant_config, int8_w8a16_moe_quant_config)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe  # noqa: E402
from vllm.model_executor.layers.fused_moe.fused_moe import (  # noqa: E402
    fused_experts, get_default_config)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (  # noqa: E402
    marlin_quant_fp8_torch)
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (  # noqa: E402
    marlin_quantize)
from vllm.scalar_type import scalar_types  # noqa: E402

sys.path.insert(0, str(REPO / "kernels/fused_moe_tuning"))
from tune_fused_moe import search_space  # noqa: E402

HIDDEN, INTER, TOPK, GLOBAL_E = 2048, 1408, 6, 64
DEFAULT_GRID = {32: [128, 256, 512, 1024, 2048, 4096], 16: [256, 512, 1024, 2048, 4096, 8192]}
VARIANTS = ["bf16", "tri_w8a16", "tri_w8a8", "marlin_u8", "marlin_fp8", "marlin_u4g128"]
BITS = {"bf16": 16, "tri_w8a16": 8, "tri_w8a8": 8, "marlin_u8": 8, "marlin_fp8": 8, "marlin_u4g128": 4}
PEAK_BW = {"A100-SXM4-80GB": 2039e9, "A100-SXM4-40GB": 1555e9, "A100-PCIE-40GB": 1555e9,
           "A100 80GB PCIe": 1935e9}


def load_experts(model_path, layer, E):
    """w1 (E, 2I, H) = [gate; up], w2 (E, H, I) for experts 0..E-1 of one layer."""
    idx = json.load(open(Path(model_path) / "model.safetensors.index.json"))["weight_map"]
    w1, w2 = [], []
    handles = {}

    def get(name):
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(str(Path(model_path) / f), framework="pt", device="cpu")
        return handles[f].get_tensor(name)

    for e in range(E):
        p = f"model.layers.{layer}.mlp.experts.{e}."
        w1.append(torch.cat([get(p + "gate_proj.weight"), get(p + "up_proj.weight")], 0))
        w2.append(get(p + "down_proj.weight"))
    return (torch.stack(w1).to("cuda", torch.bfloat16).contiguous(),
            torch.stack(w2).to("cuda", torch.bfloat16).contiguous())


def int8_channel(w):
    """Symmetric per-output-row int8, as vLLM's online experts_int8 does."""
    s = w.float().abs().amax(dim=-1) / 127
    q = (w.float() / s.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q.contiguous(), s.contiguous()


def marlin_pack(w, kind):
    """Per expert: Marlin weights and scales. w is (E, N, K); Marlin wants (K, N)."""
    qs, ss = [], []
    for e in range(w.shape[0]):
        if kind == "fp8":
            _, q, s = marlin_quant_fp8_torch(w[e], -1)
        elif kind == "u8":
            _, q, s = marlin_quantize(w[e].T.contiguous(), scalar_types.uint8b128, -1)
        else:
            _, q, s = marlin_quantize(w[e].T.contiguous(), scalar_types.uint4b8, 128)
        qs.append(q)
        ss.append(s)
    return torch.stack(qs).contiguous(), torch.stack(ss).contiguous()


def build(variant, w1, w2):
    """Returns f(x, topk_w, topk_ids, emap) -> y for one variant (weights prepared once)."""
    if variant == "bf16":
        return lambda x, tw, ti, em: fused_experts(x, w1, w2, tw, ti, global_num_experts=GLOBAL_E,
                                                   expert_map=em)
    if variant in ("tri_w8a16", "tri_w8a8"):
        q1, s1 = int8_channel(w1)
        q2, s2 = int8_channel(w2)
        if variant == "tri_w8a16":
            qc = int8_w8a16_moe_quant_config(w1_scale=s1, w2_scale=s2)
        else:
            qc = int8_w8a8_moe_quant_config(w1_scale=s1, w2_scale=s2, a1_scale=None, a2_scale=None,
                                            per_act_token_quant=True)
        return lambda x, tw, ti, em: fused_experts(x, q1, q2, tw, ti, global_num_experts=GLOBAL_E,
                                                   expert_map=em, quant_config=qc)
    kind = {"marlin_u8": "u8", "marlin_fp8": "fp8", "marlin_u4g128": "u4"}[variant]
    qtype = {"u8": scalar_types.uint8b128, "fp8": scalar_types.float8_e4m3fn,
             "u4": scalar_types.uint4b8}[kind]
    q1, s1 = marlin_pack(w1, kind)
    q2, s2 = marlin_pack(w2, kind)
    return lambda x, tw, ti, em: fused_marlin_moe(
        x, q1, q2, None, None, s1, s2, tw, ti, quant_type_id=qtype.id,
        global_num_experts=GLOBAL_E, expert_map=em)


def make_inputs(M, E, gen):
    x = torch.randn(M, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=gen)
    ids = torch.rand(M, GLOBAL_E, device="cuda", generator=gen).topk(TOPK, dim=1).indices
    tw = torch.softmax(torch.randn(M, TOPK, device="cuda", generator=gen), -1).float()
    emap = torch.full((GLOBAL_E,), -1, dtype=torch.int32, device="cuda")
    emap[:E] = torch.arange(E, dtype=torch.int32, device="cuda")
    return x, tw, ids.to(torch.int32), emap


def time_us(fn, inputs, config=None, iters=10, reps=20):
    """Median time of one call, replayed from a CUDA graph (as in FULL_DECODE_ONLY serving)."""
    ctx = override_config(config) if config is not None else _null()
    with ctx:
        fn(*inputs)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(iters):
                fn(*inputs)
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / iters)
    del g
    return sorted(ts)[len(ts) // 2]


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experts", type=int, nargs="+", default=[32, 16])
    ap.add_argument("--m", type=int, nargs="+", help="token counts (default: per-E grid)")
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--search", type=int, default=0,
                    help="tile configs to sample per M for the Triton int8 variants (0: default tiles)")
    ap.add_argument("--layer", type=int, default=1, help="checkpoint layer to take expert weights from")
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_name()
    short = gpu.replace("NVIDIA ", "")
    bw = PEAK_BW.get(short)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    rows = []
    t0 = time.time()
    print(f"GPU {gpu}, peak HBM {bw/1e9 if bw else float('nan'):.0f} GB/s", flush=True)
    for E in a.experts:
        w1, w2 = load_experts(a.model_path, a.layer, E)
        fns = {v: build(v, w1, w2) for v in a.variants}
        for M in (a.m or DEFAULT_GRID[E]):
            gen = torch.Generator(device="cuda").manual_seed(a.seed + M)
            inputs = make_inputs(M, E, gen)
            ref = fns["bf16"](*inputs).float() if "bf16" in fns else None
            touched = int(torch.unique(inputs[2][(inputs[2] < E)]).numel())
            base = None
            for v, fn in fns.items():
                us = time_us(fn, inputs)
                cfg = "default"
                if a.search and v.startswith("tri_w8"):
                    space = search_space(M, E)
                    for c in rng.sample(space, min(a.search, len(space))):
                        try:
                            t = time_us(fn, inputs, c)
                        except Exception:
                            torch.cuda.synchronize()
                            continue
                        if t < us:
                            us, cfg = t, json.dumps(c)
                y = fn(*inputs).float()
                err = ((y - ref).norm() / ref.norm()).item() if ref is not None else float("nan")
                wbytes = touched * 3 * HIDDEN * INTER * BITS[v] / 8
                floor_us = wbytes / bw * 1e6 if bw else float("nan")
                if v == "bf16":
                    base = us
                rows.append({"gpu": short, "E": E, "M": M, "variant": v, "us": round(us, 1),
                             "speedup_vs_bf16": round(base / us, 3) if base else "",
                             "weight_floor_us": round(floor_us, 1),
                             "pct_of_floor": round(100 * floor_us / us, 1) if bw else "",
                             "rel_err": f"{err:.2e}", "tile_config": cfg})
                print(f"E={E:2d} M={M:5d} {v:<14}{us:8.1f} us  x{(base or us)/us:5.2f}  "
                      f"floor {floor_us:6.1f} us ({100*floor_us/us:4.0f}%)  err {err:.1e}  "
                      f"({time.time()-t0:.0f}s)", flush=True)
            del inputs, ref
            torch.cuda.empty_cache()
        del fns, w1, w2
        torch.cuda.empty_cache()
    path = out / f"expert_quant_{short.replace(' ', '_')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
