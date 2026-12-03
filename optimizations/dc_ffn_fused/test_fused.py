#!/usr/bin/env python3
"""Check dc_ffn_fused against vLLM's int8 fused_experts + moe_sum on one GPU.

Shape as one ping-pong FFN pass on 2A2F: M rows, 32 local experts of 64,
top-6, local ids -1 for experts on the other FFN GPU (as the dispatch writes
them). Reports max error vs the reference and GPU time of both tails
(CUDA-graph replay) and eager wall time per pass, each including the
return to the destination (dc_mailbox return_kernel for the reference).

    python3 optimizations/dc_ffn_fused/test_fused.py [--rows 512] [--experts 32] [--bf16]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
H, I, K, GLOBAL_E = 2048, 1408, 6, 64


def int8_channel(w):
    s = w.float().abs().amax(dim=-1) / 127
    return (w.float() / s.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8), s


def graph_us(fn, iters=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(10):
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1000 / iters)
    return sorted(times)[len(times) // 2]


def eager_us(fn, iters=50):
    import time
    fn(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--bf16", action="store_true", help="bf16 experts instead of int8 W8A8")
    a = ap.parse_args()
    from vllm.model_executor.layers.fused_moe import fused_moe as fm
    from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config
    from vllm import _custom_ops as ops
    from optimizations.int8_experts.patch import install_fast_quant
    from optimizations.dc_ffn_fused import patch as ff
    install_fast_quant()
    torch.manual_seed(0)
    dev, E, M = "cuda", a.experts, a.rows
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16) / 4
    w13 = torch.randn(E, 2 * I, H, device=dev, dtype=torch.bfloat16) / 20
    w2 = torch.randn(E, H, I, device=dev, dtype=torch.bfloat16) / 20
    if a.bf16:
        q13, q2, qc = w13, w2, None
    else:
        (q13, s13), (q2, s2) = int8_channel(w13), int8_channel(w2)
        qc = int8_w8a8_moe_quant_config(w1_scale=s13, w2_scale=s2, a1_scale=None,
                                        a2_scale=None, per_act_token_quant=True)
    del w13, w2
    # Global top-6 of 64, then local ids as the FFN sees them (-1 = other GPU).
    g = torch.rand(M, GLOBAL_E, device=dev).topk(K, dim=-1).indices
    ids = torch.where(g < E, g, torch.full_like(g, -1)).to(torch.int32).contiguous()
    w = torch.rand(M, K, device=dev).softmax(-1)
    w = torch.where(ids >= 0, w, torch.zeros_like(w)).contiguous()
    emap = torch.arange(E, dtype=torch.int32, device=dev)

    # Destination as on the Attention side: hidden rows, row index, count.
    rows = torch.arange(M, dtype=torch.int32, device=dev)
    count = torch.tensor([M], dtype=torch.int64, device=dev)
    d_hidden = torch.zeros(M, H, device=dev, dtype=torch.bfloat16)
    d_rows = torch.zeros(M, dtype=torch.int32, device=dev)
    d_count = torch.zeros(1, dtype=torch.int64, device=dev)

    def reference():
        return fm.fused_experts(x, q13, q2, w, ids, global_num_experts=E, expert_map=emap,
                                quant_config=qc)

    from optimizations.dc_mailbox import transport as mailbox
    mb = mailbox.load_library()

    def reference_and_copy():  # + dc_mailbox's return_kernel, as production runs it
        out = reference()
        mailbox.check(mb, mb.mb_return(out.data_ptr(), rows.data_ptr(), count.data_ptr(),
                                       d_hidden.data_ptr(), d_rows.data_ptr(), d_count.data_ptr(),
                                       M, H, torch.cuda.current_stream().cuda_stream))

    def fused():
        c3 = ff.expert_pass(x, q13, q2, qc, w, ids, E, emap)
        ff._call("return_sum", c3, ids, K, rows, count, d_hidden, d_rows, d_count, M, H)

    ref = reference().float()
    fused(); torch.cuda.synchronize()
    got = d_hidden.float()
    err = (got - ref).abs().max().item() / ref.abs().max().item()
    rel = ((got - ref).norm() / ref.norm()).item()
    assert d_count.item() == M and torch.equal(d_rows, rows), "rows/count protocol"
    print(f"{'bf16' if a.bf16 else 'int8'} M={M} E={E}: max err {err:.2e} of max, rel L2 {rel:.2e} "
          f"(local slots {int((ids >= 0).sum())}/{M * K})")
    print(f"  GPU time  vLLM fused_experts + return {graph_us(reference_and_copy):7.1f} us   "
          f"dc_ffn_fused (incl. return) {graph_us(fused):7.1f} us")
    print(f"  eager     vLLM fused_experts + return {eager_us(reference_and_copy):7.1f} us   "
          f"dc_ffn_fused (incl. return) {eager_us(fused):7.1f} us")
    ok = rel < 2e-2
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
