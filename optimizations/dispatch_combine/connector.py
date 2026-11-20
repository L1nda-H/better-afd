# SPDX-License-Identifier: Apache-2.0
"""BF16 M:N transport with compact eager and fixed-shape decode paths.

All ranks enter one count/header collective per MoE layer. Payloads travel
only between roles, with activation deduplication per destination. The Gloo
bootstrap/control group is independent of vLLM's role-local EP groups.
"""
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.logger import init_logger

from afd_plugin.connectors.base import AFDControlPlane, AFDRoutedExpertsConnector, ConnectorExtraInfo
from afd_plugin.connectors.metadata import (
    AFDA2FTransferPayload, AFDTransferContext, AFDTransferMetadata,
    AFDTransferState, recv_control_payload, send_control_payload,
)
from afd_plugin.distributed import init_afd_process_group
from optimizations.dispatch_combine.routing import (
    expand_assignments, pack_destination, reduce_rows, restore_partials,
)
from optimizations.dispatch_combine.graphs import DecodeTransport, FixedRows


@dataclass(frozen=True)
class NcclM2NConfig(ConnectorExtraInfo):
    @classmethod
    def from_mapping(cls, raw):
        if raw:
            raise ValueError("NcclM2NAFDConnector currently accepts no extra options")
        return cls()


@dataclass
class ReceivedRows(AFDTransferState):
    """Own every receive buffer until execution and reverse transfer finish."""
    wire_rows: torch.Tensor
    local_ids: torch.Tensor
    weights: torch.Tensor
    peer_counts: list[int]
    num_wire_rows: int
    sequence: int


class NcclM2NControlPlane(AFDControlPlane):
    def __init__(self, connector):
        self.connector = connector

    def update_state_from_dp_metadata(self, payload):
        if set(payload.dp_metadata_list) != {0}:
            raise ValueError("dispatch_combine supports one stage; disable DBO/ubatching")
        c = self.connector
        if (payload.is_graph_capturing or payload.is_graph_replaying) and not c.graph_enabled:
            raise ValueError("Graph control received by an eager-only dispatch_combine rank")
        if c.graph_enabled:
            c.decode.plan(payload)

    def send_dp_metadata_list(self, payload):
        c = self.connector
        if not c.is_ffn and c.role_rank == 0:
            send_control_payload(payload, dst=list(range(c.ffn_size)),
                                 group=c.control_group, device=torch.device("cpu"))

    def recv_dp_metadata_list(self):
        c = self.connector
        return recv_control_payload(src=c.ffn_size, group=c.control_group,
                                    device=torch.device("cpu"))


class NcclM2NAFDConnector(AFDRoutedExpertsConnector):
    @classmethod
    def parse_extra_config(cls, raw):
        return NcclM2NConfig.from_mapping(raw)

    def __init__(self, rank, local_rank, vllm_config, afd_config, role_rank):
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        self.attn_size = afd_config.num_attention_ranks
        self.ffn_size = afd_config.num_ffn_ranks
        self.world_size = self.attn_size + self.ffn_size
        self.is_ffn = afd_config.role == "ffn"
        self.world_rank = role_rank if self.is_ffn else self.ffn_size + role_rank
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.control_plane = NcclM2NControlPlane(self)
        self.control_group = self.data_group = None
        self._initialized = False
        self.sequence = 0
        self.pending = None
        self.layers = ()
        text = vllm_config.model_config.hf_text_config
        self.hidden_size = text.hidden_size
        self.num_experts = text.n_routed_experts
        self.top_k = text.num_experts_per_tok
        self.capacity = vllm_config.scheduler_config.max_num_batched_tokens
        self.slot_maps = {}
        self.source_capacities = []
        self.graph_enabled = not vllm_config.model_config.enforce_eager
        self.decode = DecodeTransport(self)
        self.logger = init_logger(__name__)

    def set_real_tokens(self, count):
        self.decode.real_tokens.fill_(count)

    @property
    def is_initialized(self):
        return self._initialized

    def init_afd_connector(self, *, moe_layer_indices=None, local_experts=None):
        if self._initialized:
            return
        config = self.vllm_config
        parallel = config.parallel_config
        # Report errors in the collective handshake so peers fail together.
        errors = []
        if config.model_config.dtype != torch.bfloat16 or config.quant_config is not None:
            errors.append("requires unquantized BF16")
        if parallel.enable_dbo or parallel.use_ubatching:
            errors.append("requires DBO/ubatching disabled")
        if self.graph_enabled and config.compilation_config.cudagraph_mode.name != "FULL_DECODE_ONLY":
            errors.append("requires FULL_DECODE_ONLY when enforce_eager=false")
        if parallel.tensor_parallel_size != 1 or not self.afd_config.compute_gate_on_attention:
            errors.append("requires TP1 and compute_gate_on_attention=true")
        if parallel.enable_eplb or not parallel.enable_expert_parallel:
            errors.append("requires static expert parallelism")
        self.layers = tuple(moe_layer_indices or ())
        if not self.layers:
            errors.append("requires a nonempty MoE layer schedule")
        ownership = {}
        if self.is_ffn:
            for layer, experts in (local_experts or {}).items():
                ownership[layer] = list(experts.expert_ids)
                w = experts.weights
                if w.is_fp8 or w.w13.dtype != torch.bfloat16 or w.num_experts != len(experts.expert_ids):
                    errors.append(f"invalid BF16 weights for layer {layer}")
            if set(ownership) != set(self.layers):
                errors.append("loaded experts do not match layer schedule")
        timeout = timedelta(seconds=self.afd_config.afd_process_group_timeout_s)
        rendezvous = f"tcp://{self.afd_config.host}:{self.afd_config.port}"
        try:
            self.logger.info("M2N rank %d/%d (%s): control handshake",
                             self.world_rank, self.world_size, self.afd_config.role)
            self.control_group = init_afd_process_group(
                backend="gloo", init_method=rendezvous, world_size=self.world_size,
                rank=self.world_rank, group_name="project_nccl_m2n_control", timeout=timeout)
            infos = [None] * self.world_size
            info = dict(protocol=1, rank=self.world_rank, is_ffn=self.is_ffn,
                        layers=self.layers, hidden=self.hidden_size, experts=self.num_experts,
                        top_k=self.top_k, capacity=self.capacity, ownership=ownership,
                        graph_enabled=self.graph_enabled, errors=errors)
            dist.all_gather_object(infos, info, group=self.control_group)
            for rank, item in enumerate(infos):
                if item["errors"]:
                    raise ValueError(f"M2N rank {rank}: {item['errors']}")
                if item["rank"] != rank or item["is_ffn"] != (rank < self.ffn_size):
                    raise ValueError("M2N rank/role mismatch")
                for key in ("protocol", "layers", "hidden", "experts", "top_k", "graph_enabled"):
                    if item[key] != info[key]:
                        raise ValueError(f"M2N ranks disagree on {key}")
            for layer in self.layers:
                maps = []
                seen = []
                for item in infos[:self.ffn_size]:
                    slots = torch.full((self.num_experts,), -1, dtype=torch.int64, device=self.device)
                    ids = item["ownership"][layer]
                    if any(type(e) is not int or not 0 <= e < self.num_experts for e in ids):
                        raise ValueError("M2N expert ID outside model range")
                    slots[ids] = torch.arange(len(ids), device=self.device)
                    maps.append(slots)
                    seen.extend(ids)
                if sorted(seen) != list(range(self.num_experts)):
                    raise ValueError(f"M2N layer {layer}: experts must be owned exactly once")
                self.slot_maps[layer] = maps
            self.source_capacities = [item["capacity"] for item in infos[self.ffn_size:]]
            self.data_group = init_afd_process_group(
                backend="nccl", init_method=rendezvous, world_size=self.world_size,
                rank=self.world_rank, group_name="project_nccl_m2n_data", timeout=timeout)
            # Initialize all NCCL peers before the first sparse P2P operation.
            ready = torch.zeros(1, device=self.device)
            dist.all_reduce(ready, group=self.data_group)
            if self.graph_enabled:
                self.logger.info("M2N rank %d: initializing decode NCCL communicator", self.world_rank)
                self.decode.initialize()
            self._initialized = True
            self.logger.info("M2N rank %d: connector ready", self.world_rank)
        except BaseException:
            self.close()
            raise

    def _round(self, counts, layer, stage):
        if not self._initialized or self.pending is not None:
            raise RuntimeError("M2N is uninitialized or previous round has not completed")
        expected = self.layers[self.sequence % len(self.layers)]
        if layer != expected or stage != 0:
            raise ValueError(f"M2N expected layer {expected}, stage 0; got {layer}, {stage}")
        headers = torch.tensor([[self.sequence, layer, stage, n] for n in counts],
                               dtype=torch.int64, device=self.device)
        received = torch.empty_like(headers)
        dist.all_to_all_single(received, headers, group=self.data_group)
        values = received.cpu().tolist()
        if any(row[:3] != [self.sequence, layer, stage] for row in values):
            raise RuntimeError("M2N round headers disagree")
        return [row[3] for row in values]

    def _exchange(self, sends, receives):
        ops = [dist.P2POp(dist.irecv, tensor, group=self.data_group, group_peer=peer)
               for peer, tensors in receives for tensor in tensors]
        ops += [dist.P2POp(dist.isend, tensor, group=self.data_group, group_peer=peer)
                for peer, tensors in sends for tensor in tensors]
        if ops:
            # Work.wait orders the caller's CUDA stream after communication.
            for work in dist.batch_isend_irecv(ops):
                work.wait()

    def send_attn_output(self, hidden_states, context, *, topk_ids=None,
                         topk_weights=None, **kwargs):
        if self.is_ffn or topk_ids is None or topk_weights is None:
            raise ValueError("M2N dispatch requires Attention top-k IDs and weights")
        if hidden_states.dtype != torch.bfloat16 or hidden_states.shape != (context.metadata.total_tokens, self.hidden_size):
            raise ValueError("M2N hidden-state shape/dtype mismatch")
        if topk_ids.shape != (hidden_states.shape[0], self.top_k) or topk_weights.shape != topk_ids.shape:
            raise ValueError("M2N top-k shape mismatch")
        if self.decode.active:
            self.decode.send_attention(hidden_states, topk_ids, topk_weights, context)
            return
        if bool(((topk_ids < -1) | (topk_ids >= self.num_experts)).any()):
            raise ValueError("M2N routing contains invalid expert IDs")
        layer = context.metadata.layer_idx
        packs = [pack_destination(hidden_states, topk_ids, topk_weights, slots)
                 for slots in self.slot_maps[layer]]
        counts = [p.hidden.shape[0] for p in packs] + [0] * self.attn_size
        self._round(counts, layer, context.metadata.stage_idx)
        sends = [(peer, [p.hidden, p.expert_ids, p.weights])
                 for peer, p in enumerate(packs) if p.hidden.shape[0]]
        self._exchange(sends, [])
        self.pending = packs

    def recv_attn_output(self, ubatch_idx=0, **kwargs):
        if not self.is_ffn:
            raise ValueError("M2N receive requires FFN role")
        if self.decode.active:
            if ubatch_idx != 0:
                raise ValueError("Decode transport supports stage 0 only")
            return self.decode.receive_attention()
        layer = self.layers[self.sequence % len(self.layers)]
        counts = self._round([0] * self.world_size, layer, ubatch_idx)[self.ffn_size:]
        buffers = []
        for n, capacity in zip(counts, self.source_capacities):
            if not 0 <= n <= capacity:
                raise ValueError("M2N count exceeds source capacity")
            buffers.append([
                torch.empty((n, self.hidden_size), dtype=torch.bfloat16, device=self.device),
                torch.empty((n, self.top_k), dtype=torch.int64, device=self.device),
                torch.empty((n, self.top_k), dtype=torch.float32, device=self.device)])
        self._exchange([], [(self.ffn_size + peer, tensors)
                            for peer, tensors in enumerate(buffers) if counts[peer]])
        hidden = torch.cat([b[0] for b in buffers])
        ids = torch.cat([b[1] for b in buffers])
        weights = torch.cat([b[2] for b in buffers])
        rows, local_ids, row_weights = expand_assignments(ids, weights)
        state = ReceivedRows(rows, local_ids, row_weights, counts, hidden.shape[0], self.sequence)
        self.pending = state
        return AFDA2FTransferPayload(hidden[rows].contiguous(), AFDTransferContext(
            AFDTransferMetadata.create_ffn_metadata(layer_idx=layer, stage_idx=ubatch_idx,
                                                   seq_lens=[rows.numel()]), state))

    def run_experts(self, payload, weights):
        state = payload.context.states
        if isinstance(state, FixedRows):
            return self.decode.execute(payload, weights)
        if not self.is_ffn or state is not self.pending:
            raise RuntimeError("M2N expert payload does not belong to current round")
        if payload.hidden_states.shape[0] == 0:
            return torch.empty_like(payload.hidden_states)
        return fused_experts(
            payload.hidden_states, weights.w13, weights.w2,
            topk_weights=state.weights[:, None].contiguous(),
            topk_ids=state.local_ids[:, None].to(torch.int32).contiguous(),
            global_num_experts=weights.num_experts)

    def send_ffn_output(self, ffn_output, context, **kwargs):
        state = context.states
        if isinstance(state, FixedRows):
            self.decode.send_ffn(ffn_output, context)
            return
        if not self.is_ffn or state is not self.pending or state.sequence != self.sequence:
            raise RuntimeError("M2N return does not belong to current round")
        partials = reduce_rows(ffn_output, state.wire_rows, state.num_wire_rows)
        pieces = partials.split(state.peer_counts)
        self._exchange([(self.ffn_size + peer, [piece])
                        for peer, piece in enumerate(pieces) if state.peer_counts[peer]], [])
        self.pending = None
        self.sequence += 1

    def recv_ffn_output(self, ref_tensor, ubatch_idx=0, **kwargs):
        if self.decode.active:
            if self.is_ffn or ubatch_idx != 0:
                raise ValueError("Decode combine requires Attention stage 0")
            return self.decode.receive_ffn(ref_tensor)
        if self.is_ffn or self.pending is None or ubatch_idx != 0:
            raise RuntimeError("M2N combine requires a pending Attention round")
        packs = self.pending
        outputs = [torch.empty_like(p.hidden) for p in packs]
        self._exchange([], [(peer, [out]) for peer, out in enumerate(outputs) if out.shape[0]])
        result = restore_partials(outputs, [p.source_rows for p in packs], ref_tensor)
        self.pending = None
        self.sequence += 1
        return result

    def synchronize_lanes(self):
        # No forked lane streams in the eager, single-stage implementation.
        pass

    def close(self):
        self._initialized = False
        self.decode.close()
        for name in ("data_group", "control_group"):
            group = getattr(self, name)
            if group is not None:
                dist.destroy_process_group(group)
                setattr(self, name, None)
        self.pending = None
        self.slot_maps.clear()
