# SPDX-License-Identifier: Apache-2.0
"""DeepSeek routing/shared MLP adaptation for pinned vLLM 0.30.

Based on afd-plugin PR #518 (6c0685f54fe06d1dd145f087e354258901d390b2).
The project connector supports TP1 eager and FULL_DECODE_ONLY execution.
"""
import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.router.router_factory import create_fused_moe_router
from vllm.model_executor.models import deepseek_v2 as native

from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferMetadata
from afd_plugin.model_executor.models import get_afd_metadata_from_forward_context


class RoutedDeepseekMoE(nn.Module):
    """Own the native gate/shared weights; FFN owns all routed experts."""

    def __init__(self, *, config, parallel_config, layer_idx, prefix,
                 compute_gate_on_attention):
        super().__init__()
        if parallel_config.tensor_parallel_size != 1 or not compute_gate_on_attention:
            raise ValueError("dispatch_combine requires TP1 and Attention-side routing")
        self.layer_idx = layer_idx
        self.n_routed_experts = config.n_routed_experts
        self.n_shared_experts = config.n_shared_experts
        self.is_fused_shared_expert_enabled = False
        self.gate = native.GateLinear(
            config.hidden_size, config.n_routed_experts,
            out_dtype=native._get_moe_router_dtype(config), prefix=f"{prefix}.gate")
        self.gate.e_score_correction_bias = None
        if getattr(config, "topk_method", None) == "noaux_tc":
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32))
        self.router = create_fused_moe_router(
            top_k=config.num_experts_per_tok, global_num_experts=config.n_routed_experts,
            renormalize=config.norm_topk_prob, use_grouped_topk=True,
            num_expert_group=getattr(config, "n_group", 1),
            topk_group=getattr(config, "topk_group", 1),
            scoring_func=getattr(config, "scoring_func", "softmax"),
            # Apply the routed scale once below, independently of router type.
            routed_scaling_factor=1.0,
            e_score_correction_bias=self.gate.e_score_correction_bias)
        self.routed_scaling_factor = config.routed_scaling_factor
        self.shared_experts = None
        if config.n_shared_experts:
            self.shared_experts = native.DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
                hidden_act=config.hidden_act, quant_config=None,
                prefix=f"{prefix}.shared_experts")

    def forward(self, hidden_states, already_sequence_parallel=False):
        metadata = get_afd_metadata_from_forward_context()
        if metadata is None:
            raise RuntimeError("dispatch_combine requires AFD forward metadata")
        stage = int(getattr(get_forward_context(), "ubatch_idx", metadata.stage_idx) or 0)
        logits, _ = self.gate(hidden_states)
        weights, ids = self.router.select_experts(hidden_states, logits)
        weights = weights * self.routed_scaling_factor
        # A Python extent would freeze at capture time. The metadata provider
        # updates this CUDA scalar before every capture/replay, including DP
        # padding and idle producers.
        real = metadata.connector.decode.real_tokens
        ids = ids.masked_fill(
            (torch.arange(ids.shape[0], device=ids.device) >= real)[:, None], -1)
        context = AFDTransferContext(AFDTransferMetadata.create_attention_metadata(
            layer_idx=self.layer_idx, stage_idx=stage, seq_len=hidden_states.shape[0]))
        metadata.connector.send_attn_output(hidden_states, context,
                                            topk_ids=ids, topk_weights=weights)
        # Combine writes into hidden_states. Shared MLP must read it first.
        shared = self.shared_experts(hidden_states) if self.shared_experts is not None else None
        output = metadata.connector.recv_ffn_output(hidden_states, ubatch_idx=stage)
        return output if shared is None else output + shared
