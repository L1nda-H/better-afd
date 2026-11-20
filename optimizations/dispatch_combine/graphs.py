# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape decode transport; all count planning happens before capture.

Reuse the pinned plugin's graph-safe PyNccl custom ops. Each destination
receives one row per padded source token, with -1 marking nonlocal choices.
Capture never compacts rows, exchanges counts, or reads GPU values on CPU.
"""
from dataclasses import dataclass

import torch
from torch.distributed.distributed_c10d import PrefixStore
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.utils import StatelessProcessGroup
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

from afd_plugin.connectors.gpu import p2p
from afd_plugin.connectors.metadata import (
    AFDA2FTransferPayload, AFDTransferContext, AFDTransferMetadata, AFDTransferState,
)


@dataclass
class FixedRows(AFDTransferState):
    local_ids: torch.Tensor
    weights: torch.Tensor
    peer_counts: tuple[int, ...]


class DecodeTransport:
    def __init__(self, connector):
        self.connector = connector
        self.active = False
        self.cursor = 0
        self.counts = ()
        self.buffers = {}
        self.current_buffers = None
        self.communicator = None
        self.comm_id = None
        # Captured kernels read this same address on every replay. Attention's
        # metadata provider updates it before warmup, capture, or live execution.
        self.real_tokens = torch.zeros((), dtype=torch.int64, device=connector.device)

    def initialize(self):
        p2p._register_p2p_custom_ops()
        c = self.connector
        # dist.get_rank(control_group) translates the role-local default rank,
        # not the independent union group's native rank. In 1A:3F it reports
        # Attention as rank 0, colliding with FFN 0 and hanging ncclCommInitRank.
        # Bootstrap through an explicitly ranked store group, as plugin P2P does.
        bootstrap = StatelessProcessGroup(
            rank=c.world_rank, world_size=c.world_size,
            store=PrefixStore("project_m2n_decode_bootstrap", c.control_group.get_group_store()))
        self.communicator = PyNcclCommunicator(
            group=bootstrap, device=c.device)
        if not self.communicator.available or self.communicator.disabled:
            raise RuntimeError("FULL_DECODE_ONLY requires an available PyNccl communicator")
        self.comm_id = p2p._register_comm(self.communicator)

    def plan(self, payload):
        c = self.connector
        self.active = bool(payload.is_graph_capturing or payload.is_graph_replaying or payload.is_warmup)
        self.cursor = 0
        if not self.active:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Decode transfer planning must happen before CUDA graph capture")
        raw = payload.dp_metadata_list[0].num_tokens_across_dp_cpu.tolist()
        if len(raw) != c.attn_size:
            raise ValueError("Decode DP metadata must contain one count per Attention rank (TP1)")
        counts = tuple(max(1, int(n)) for n in raw)
        if any(n > capacity for n, capacity in zip(counts, c.source_capacities, strict=True)):
            raise ValueError("Decode bucket exceeds Attention transfer capacity")
        self.counts = counts
        if counts not in self.buffers:
            if c.is_ffn:
                self.buffers[counts] = [(
                    torch.empty((n, c.hidden_size), dtype=torch.bfloat16, device=c.device),
                    torch.empty((n, c.top_k), dtype=torch.int64, device=c.device),
                    torch.empty((n, c.top_k), dtype=torch.float32, device=c.device),
                ) for n in counts]
            else:
                n = counts[c.role_rank]
                self.buffers[counts] = [torch.empty(
                    (n, c.hidden_size), dtype=torch.bfloat16, device=c.device)
                    for _ in range(c.ffn_size)]
        self.current_buffers = self.buffers[counts]

    def send_attention(self, hidden, ids, weights, context):
        c = self.connector
        layer = c.layers[self.cursor]
        if context.metadata.layer_idx != layer or context.metadata.stage_idx != 0:
            raise ValueError("Decode dispatch does not match the captured layer/stage schedule")
        if hidden.shape[0] != self.counts[c.role_rank]:
            raise ValueError("Decode input does not match the announced padded bucket")
        tensors, destinations = [], []
        for peer, slots in enumerate(c.slot_maps[layer]):
            local_ids = slots[ids.clamp(0, c.num_experts - 1).long()]
            local_ids = torch.where((ids >= 0) & (ids < c.num_experts), local_ids, -1)
            local_weights = torch.where(local_ids >= 0, weights, 0).float().contiguous()
            tensors.extend((hidden, local_ids.contiguous(), local_weights))
            destinations.extend((peer, peer, peer))
        torch.ops.vllm.afd_p2p_send_group(tensors, destinations, self.comm_id)

    def receive_attention(self):
        c = self.connector
        tensors, sources = [], []
        for peer, buffers in enumerate(self.current_buffers):
            tensors.extend(buffers)
            sources.extend((c.ffn_size + peer,) * 3)
        torch.ops.vllm.afd_p2p_recv_group(tensors, sources, self.comm_id)
        hidden = torch.cat([b[0] for b in self.current_buffers])
        ids = torch.cat([b[1] for b in self.current_buffers])
        weights = torch.cat([b[2] for b in self.current_buffers])
        # Fixed N*K assignment rows, including masked slots. The Triton
        # executor handles masks on GPU; no nonzero()/dynamic allocations.
        expanded = hidden.repeat_interleave(c.top_k, dim=0)
        state = FixedRows(ids.reshape(-1, 1).to(torch.int32),
                          weights.reshape(-1, 1), self.counts)
        return AFDA2FTransferPayload(expanded, AFDTransferContext(
            AFDTransferMetadata.create_ffn_metadata(
                layer_idx=c.layers[self.cursor], stage_idx=0, seq_lens=[expanded.shape[0]]),
            state))

    def execute(self, payload, weights):
        state = payload.context.states
        if weights.num_experts == 0:
            return torch.zeros_like(payload.hidden_states)
        # Passing an expert_map forces fused_experts to zero its accumulation
        # buffer. Masked assignments cannot contribute uninitialized rows.
        identity = torch.arange(weights.num_experts, dtype=torch.int32,
                                device=payload.hidden_states.device)
        return fused_experts(
            payload.hidden_states, weights.w13, weights.w2,
            topk_weights=state.weights, topk_ids=state.local_ids,
            global_num_experts=weights.num_experts, expert_map=identity)

    def send_ffn(self, output, context):
        c = self.connector
        state = context.states
        partials = output.view(sum(state.peer_counts), c.top_k, c.hidden_size).float().sum(1)
        pieces = list(partials.to(torch.bfloat16).split(state.peer_counts))
        torch.ops.vllm.afd_p2p_send_group(
            pieces, list(range(c.ffn_size, c.world_size)), self.comm_id)
        self.cursor = (self.cursor + 1) % len(c.layers)

    def receive_ffn(self, ref_tensor):
        torch.ops.vllm.afd_p2p_recv_group(
            self.current_buffers, list(range(self.connector.ffn_size)), self.comm_id)
        combined = torch.zeros(ref_tensor.shape, dtype=torch.float32, device=ref_tensor.device)
        for partial in self.current_buffers:
            combined.add_(partial)
        ref_tensor.copy_(combined)
        self.cursor = (self.cursor + 1) % len(self.connector.layers)
        return ref_tensor

    def close(self):
        if self.comm_id is not None:
            p2p._AFD_COMMUNICATORS.pop(self.comm_id, None)
            self.comm_id = None
        if self.communicator is not None:
            self.communicator.destroy()
            self.communicator = None
        self.buffers.clear()
        self.current_buffers = None
