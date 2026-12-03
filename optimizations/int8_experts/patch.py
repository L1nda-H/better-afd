"""Runtime patches for optimizations/int8_experts (see integration.py).

install_fast_quant() is shared with dc_int8_experts.
"""
import sys

_installed = False
_fast_quant = False


def install_fast_quant():
    """Per-token int8 activation quant through torch.ops._C.dynamic_scaled_int8_quant
    instead of the Triton per_token_quant_int8 (same math; ~100 us less host
    time per fused_experts call, which matters on the eager AFD FFN)."""
    global _fast_quant
    if _fast_quant:
        return
    _fast_quant = True
    import torch
    import vllm._custom_ops  # noqa: F401  registers torch.ops._C
    from vllm.model_executor.layers.fused_moe import utils
    op = torch.ops._C.dynamic_scaled_int8_quant

    def per_token_quant_int8(x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        q = torch.empty(x2.shape, dtype=torch.int8, device=x.device)
        s = torch.empty((x2.shape[0], 1), dtype=torch.float32, device=x.device)
        op(q, x2, s, None)
        return q.view(*shape), s.view(*shape[:-1], 1)

    utils.per_token_quant_int8 = per_token_quant_int8


def install():
    global _installed
    if _installed:
        return
    _installed = True
    install_fast_quant()
    from vllm.model_executor.layers.quantization.online import int8 as online
    base = online.make_int8_moe_quant_config

    def get_fused_moe_quant_config(self, layer):
        qc = base(int8_backend=self.int8_backend,
                  w1_scale=getattr(layer, "w13_scale", None),
                  w2_scale=getattr(layer, "w2_scale", None),
                  w1_bias=getattr(layer, "w13_bias", None),
                  w2_bias=getattr(layer, "w2_bias", None),
                  per_act_token_quant=True, layer=layer)
        if not getattr(online, "_int8_experts_logged", False):
            online._int8_experts_logged = True
            print(f"int8_experts: W8A8 per-token config (w8a16={qc.use_int8_w8a16}, "
                  f"w8a8={qc.use_int8_w8a8})", file=sys.stderr, flush=True)
        return qc

    online.Int8OnlineMoEMethod.get_fused_moe_quant_config = get_fused_moe_quant_config
