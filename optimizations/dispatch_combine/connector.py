# SPDX-License-Identifier: Apache-2.0
"""BF16 M:N connector using GPU-initiated CUDA IPC payload transfers."""
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from afd_plugin.connectors.base import AFDControlPlane, AFDRoutedExpertsConnector, ConnectorExtraInfo
from afd_plugin.connectors.metadata import recv_control_payload, send_control_payload
from afd_plugin.distributed import init_afd_process_group
from optimizations.dispatch_combine.ipc import IpcTransport


@dataclass(frozen=True)
class GpuM2NConfig(ConnectorExtraInfo):
    @classmethod
    def from_mapping(cls, raw):
        if raw:
            raise ValueError("dispatch_combine accepts no connector-specific options")
        return cls()


class GpuM2NControlPlane(AFDControlPlane):
    def __init__(self, connector):
        self.connector = connector

    def update_state_from_dp_metadata(self, payload):
        if set(payload.dp_metadata_list) != {0}:
            raise ValueError("dispatch_combine supports one stage; disable DBO/ubatching")
        c = self.connector
        if (payload.is_graph_capturing or payload.is_graph_replaying) and not c.graph_enabled:
            raise ValueError("Graph control received by an eager-only dispatch_combine rank")
        c.ipc.plan(payload)

    def send_dp_metadata_list(self, payload):
        c = self.connector
        if not c.is_ffn and c.role_rank == 0:
            send_control_payload(payload, dst=list(range(c.ffn_size)),
                                 group=c.control_group, device=torch.device("cpu"))

    def recv_dp_metadata_list(self):
        c = self.connector
        return recv_control_payload(src=c.ffn_size, group=c.control_group,
                                    device=torch.device("cpu"))


class GpuM2NAFDConnector(AFDRoutedExpertsConnector):
    @classmethod
    def parse_extra_config(cls, raw):
        return GpuM2NConfig.from_mapping(raw)

    def __init__(self, rank, local_rank, vllm_config, afd_config, role_rank):
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        self.attn_size = afd_config.num_attention_ranks
        self.ffn_size = afd_config.num_ffn_ranks
        self.world_size = self.attn_size + self.ffn_size
        self.is_ffn = afd_config.role == "ffn"
        self.world_rank = role_rank if self.is_ffn else self.ffn_size + role_rank
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.control_plane = GpuM2NControlPlane(self)
        self.control_group = None
        self._initialized = False
        self.layers = ()
        text = vllm_config.model_config.hf_text_config
        self.hidden_size = text.hidden_size
        self.num_experts = text.n_routed_experts
        self.top_k = text.num_experts_per_tok
        self.capacity = vllm_config.scheduler_config.max_num_batched_tokens
        self.slot_maps = {}
        self.source_capacities = []
        self.graph_enabled = not vllm_config.model_config.enforce_eager
        self.real_tokens = torch.zeros((), dtype=torch.int64, device=self.device)
        self.ipc = IpcTransport(self)
        self.logger = init_logger(__name__)

    def set_real_tokens(self, count):
        self.real_tokens.fill_(count)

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
                rank=self.world_rank, group_name="project_ipc_m2n_control", timeout=timeout)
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
            self.ipc.initialize()
            self._initialized = True
            self.logger.info("M2N rank %d: CUDA IPC connector ready", self.world_rank)
        except BaseException:
            self.close()
            raise

    def send_attn_output(self, hidden_states, context, *, topk_ids=None,
                         topk_weights=None, **kwargs):
        if self.is_ffn or topk_ids is None or topk_weights is None:
            raise ValueError("M2N dispatch requires Attention top-k IDs and weights")
        if hidden_states.dtype != torch.bfloat16 or hidden_states.shape != (context.metadata.total_tokens, self.hidden_size):
            raise ValueError("M2N hidden-state shape/dtype mismatch")
        if topk_ids.shape != (hidden_states.shape[0], self.top_k) or topk_weights.shape != topk_ids.shape:
            raise ValueError("M2N top-k shape mismatch")
        self.ipc.send_attention(hidden_states, topk_ids, topk_weights, context)

    def recv_attn_output(self, ubatch_idx=0, **kwargs):
        if not self.is_ffn or ubatch_idx != 0:
            raise ValueError("M2N receive requires FFN stage 0")
        return self.ipc.receive_attention()

    def run_experts(self, payload, weights):
        if not self.is_ffn:
            raise ValueError("M2N expert execution requires FFN role")
        return self.ipc.execute(payload, weights)

    def send_ffn_output(self, ffn_output, context, **kwargs):
        if not self.is_ffn:
            raise ValueError("M2N return requires FFN role")
        self.ipc.send_ffn(ffn_output, context)

    def recv_ffn_output(self, ref_tensor, ubatch_idx=0, **kwargs):
        if self.is_ffn or ubatch_idx != 0:
            raise ValueError("M2N combine requires Attention stage 0")
        return self.ipc.receive_ffn(ref_tensor)

    def synchronize_lanes(self):
        # All kernels use the caller's stream, including capture/replay.
        pass

    def close(self):
        self._initialized = False
        self.ipc.close()
        if self.control_group is not None:
            dist.destroy_process_group(self.control_group)
            self.control_group = None
        self.slot_maps.clear()
