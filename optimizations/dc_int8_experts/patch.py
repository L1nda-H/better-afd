"""Runtime patch for optimizations/dc_int8_experts (see integration.py).

1. GpuM2NAFDConnector.init_afd_connector (after the base handshake, which still
   checks the loaded weights are bf16): on the FFN, quantize each MoE layer's
   w13/w2 to symmetric per-output-row int8, as vLLM's online experts_int8 does,
   and remember them by the bf16 tensors' data pointers.
2. fused_experts (the module attribute the dispatch_combine / dc_pingpong FFN
   call sites import at call time): when called with bf16 weights that have an
   int8 copy, run the int8 W8A8 path instead.

The bf16 weights stay resident (the FFN GPU has no KV cache and room to spare);
only the int8 copy is read. Quantization happens once, eagerly, before any
CUDA graph capture.
"""
import sys

_installed = False
_int8 = {}  # (w13.data_ptr(), w2.data_ptr()) -> (q13, q2, quant_config)


def _channel(w):
    """Per expert, so the fp32 temporaries stay ~20 MB instead of a whole layer's."""
    import torch
    q = torch.empty_like(w, dtype=torch.int8)
    s = torch.empty(w.shape[:-1], dtype=torch.float32, device=w.device)
    for e in range(w.shape[0]):
        we = w[e].float()
        s[e] = we.abs().amax(dim=-1) / 127
        q[e] = (we / s[e].unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q, s


def install():
    global _installed
    if _installed:
        return
    _installed = True
    import torch
    from optimizations.int8_experts.patch import install_fast_quant
    install_fast_quant()
    from vllm.model_executor.layers.fused_moe import fused_moe as fm
    from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config
    from optimizations.dispatch_combine.connector import GpuM2NAFDConnector

    init = GpuM2NAFDConnector.init_afd_connector

    def init_afd_connector(self, *, moe_layer_indices=None, local_experts=None):
        init(self, moe_layer_indices=moe_layer_indices, local_experts=local_experts)
        if not self.is_ffn or not local_experts:
            return
        before = torch.cuda.memory_allocated()
        for layer, experts in local_experts.items():
            w = experts.weights
            key = (w.w13.data_ptr(), w.w2.data_ptr())
            if key in _int8:
                continue
            q13, s13 = _channel(w.w13)
            q2, s2 = _channel(w.w2)
            _int8[key] = (q13, q2, int8_w8a8_moe_quant_config(
                w1_scale=s13, w2_scale=s2, a1_scale=None, a2_scale=None,
                per_act_token_quant=True))
        torch.cuda.synchronize()
        print(f"dc_int8_experts: quantized {len(_int8)} MoE layers to int8 "
              f"(+{(torch.cuda.memory_allocated() - before) / 2**30:.2f} GiB)",
              file=sys.stderr, flush=True)

    base = fm.fused_experts
    seen = {"hit": False, "miss": False}

    def fused_experts(hidden_states, w1, w2, topk_weights, topk_ids, *args,
                      quant_config=None, **kwargs):
        entry = None if quant_config is not None else _int8.get((w1.data_ptr(), w2.data_ptr()))
        if entry is None:
            if _int8 and not seen["miss"]:
                seen["miss"] = True
                print("dc_int8_experts: WARNING bf16 fused_experts call without an int8 copy",
                      file=sys.stderr, flush=True)
            return base(hidden_states, w1, w2, topk_weights, topk_ids, *args,
                        quant_config=quant_config, **kwargs)
        if not seen["hit"]:
            seen["hit"] = True
            print("dc_int8_experts: first int8 expert pass", file=sys.stderr, flush=True)
        q13, q2, qc = entry
        return base(hidden_states, q13, q2, topk_weights, topk_ids, *args,
                    quant_config=qc, **kwargs)

    GpuM2NAFDConnector.init_afd_connector = init_afd_connector
    fm.fused_experts = fused_experts
