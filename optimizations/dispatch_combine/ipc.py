"""CUDA IPC mailboxes with GPU allocation/counts and system-scope signals.

Only startup exchanges handles on the CPU. Per-step CPU DP metadata supplies
execution *bounds*, never compacted row counts. All payload transfer and slot
reuse handshakes run in CUDA kernels, including during CUDA graph replay.
"""
import ctypes
from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile

import torch
import torch.distributed as dist
from afd_plugin.connectors.metadata import AFDTransferState


@dataclass
class IpcRows(AFDTransferState):
    local_ids: torch.Tensor
    weights: torch.Tensor


def load_library():
    source = Path(__file__).with_suffix(".cu")
    nvcc = os.environ.get("AFD_IPC_NVCC") or shutil.which("nvcc")
    if not nvcc:
        candidates = [Path(os.environ[key]) / "bin/nvcc"
                      for key in ("CUDA_HOME", "CUDA_PATH", "NVHPC_CUDA_HOME")
                      if os.environ.get(key)]
        candidates.append(Path("/usr/local/cuda/bin/nvcc"))
        candidates.extend(sorted(Path("/opt/nvidia/hpc_sdk/Linux_x86_64").glob(
            "*/cuda/*/bin/nvcc"), reverse=True))
        nvcc = next((str(p) for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
    if not nvcc:
        raise RuntimeError("cuda_ipc requires nvcc (or AFD_IPC_NVCC) at startup")
    version = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(source.read_bytes() + version).hexdigest()[:20]
    directory = Path(tempfile.gettempdir()) / f"afd-ipc-{os.getuid()}" / digest
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / "transport.so"
    with (directory / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            temporary = directory / f"transport-{os.getpid()}.so"
            subprocess.run([nvcc, str(source), "-o", str(temporary), "--shared",
                            "--cudart=static", "-Xcompiler=-fPIC", "-std=c++17",
                            "-O3", "-gencode=arch=compute_80,code=sm_80",
                            "-gencode=arch=compute_80,code=compute_80"], check=True)
            temporary.replace(library)
    lib = ctypes.CDLL(str(library))
    for name, count in {"begin": 8, "publish": 7, "wait": 7, "ack": 6,
                        "pack": 12, "unpack": 14, "return": 12,
                        "combine": 8}.items():
        fn = getattr(lib, f"ipc_{name}")
        fn.argtypes = [ctypes.c_uint64] * count
        fn.restype = ctypes.c_int
    lib.ipc_stride.argtypes = [ctypes.c_uint64] * 3
    lib.ipc_stride.restype = ctypes.c_uint64
    lib.ipc_alloc.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    lib.ipc_handle.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
    lib.ipc_open.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.ipc_bus.argtypes = [ctypes.c_void_p]
    lib.ipc_set_device.argtypes = [ctypes.c_int]
    lib.ipc_free.argtypes = lib.ipc_close.argtypes = [ctypes.c_uint64]
    lib.ipc_error.argtypes = [ctypes.c_int]
    lib.ipc_error.restype = ctypes.c_char_p
    return lib


def check(lib, code):
    if code:
        raise RuntimeError(f"CUDA IPC: {lib.ipc_error(code).decode()}")


def check_topology(local, peers):
    # NVML sees physical devices even with disjoint role CUDA_VISIBLE_DEVICES.
    import pynvml as nv
    nv.nvmlInit()
    try:
        device = nv.nvmlDeviceGetHandleByPciBusId(local["bus"])
        for peer in peers:
            if peer["host"] != local["host"] or peer["bus"] == local["bus"]:
                raise ValueError("cuda_ipc requires one distinct GPU per rank on one host")
            other = nv.nvmlDeviceGetHandleByPciBusId(peer["bus"])
            for capability in (nv.NVML_P2P_CAPS_INDEX_READ, nv.NVML_P2P_CAPS_INDEX_WRITE,
                               nv.NVML_P2P_CAPS_INDEX_ATOMICS):
                if isinstance(capability, tuple):  # older pynvml defines READ=(0,)
                    capability = capability[0]
                if nv.nvmlDeviceGetP2PStatus(device, other, capability) != nv.NVML_P2P_STATUS_OK:
                    raise ValueError(f"cuda_ipc requires peer writes and native atomics: "
                                     f"{local['bus']} -> {peer['bus']}")
    finally:
        nv.nvmlShutdown()


class IpcTransport:
    def __init__(self, connector):
        self.c = connector
        self.lib = None
        self.pool = None
        self.mappings = {}
        self.ready = False
        self.cursor = 0
        self.pending = None
        self.bounds = ()

    def _collect_errors(self, error):
        errors = [None] * self.c.world_size
        dist.all_gather_object(errors, error, group=self.c.control_group)
        if any(errors):
            raise RuntimeError(f"CUDA IPC initialization failed: {errors}")

    def initialize(self):
        c = self.c
        error = None
        try:
            if not 1 <= c.top_k <= 32:
                raise ValueError("cuda_ipc supports top-k 1..32")
            self.lib = load_library()
            check(self.lib, self.lib.ipc_set_device(c.device.index))
            self.capacity = max(c.source_capacities)
            self.stride = self.lib.ipc_stride(self.capacity, c.hidden_size, c.top_k)
            pointer = ctypes.c_void_p()
            check(self.lib, self.lib.ipc_alloc(c.world_size * self.stride, ctypes.byref(pointer)))
            self.pool = pointer.value
            handle, bus = ctypes.create_string_buffer(64), ctypes.create_string_buffer(32)
            check(self.lib, self.lib.ipc_handle(self.pool, handle))
            check(self.lib, self.lib.ipc_bus(bus))
            info = dict(handle=handle.raw, bus=bus.value.decode(), host=socket.gethostname())
        except Exception as exc:
            error = str(exc)
        self._collect_errors(error)
        infos = [None] * c.world_size
        dist.all_gather_object(infos, info, group=c.control_group)
        # Reject duplicate GPUs even among ranks in the same role: their waiting
        # kernels could otherwise prevent the producer from being scheduled.
        error = None
        try:
            if len({(i["host"], i["bus"]) for i in infos}) != c.world_size:
                raise ValueError("cuda_ipc requires distinct physical GPUs")
            peer_ids = list(range(c.ffn_size, c.world_size) if c.is_ffn else range(c.ffn_size))
            check_topology(info, [infos[p] for p in peer_ids])
            pointers = [0] * c.world_size
            for p in peer_ids:
                pointer = ctypes.c_void_p()
                handle = ctypes.create_string_buffer(infos[p]["handle"], 64)
                check(self.lib, self.lib.ipc_open(handle, ctypes.byref(pointer)))
                self.mappings[p] = pointers[p] = pointer.value
            self.pointers = torch.tensor(pointers, dtype=torch.int64, device=c.device)
            self.peers = torch.tensor(peer_ids, dtype=torch.int64, device=c.device)
            self.tx = torch.zeros(c.world_size, dtype=torch.int64, device=c.device)
            self.rx = torch.zeros_like(self.tx)
            # Timeout is approximate under clock changes; it is a failure bound,
            # never a mechanism for declaring communication complete.
            self.timeout = 120_000_000_000
            self.combined = torch.empty((c.capacity, c.hidden_size), dtype=torch.float32, device=c.device)
            if c.is_ffn:
                n = sum(c.source_capacities)
                self.hidden = torch.empty((n*c.top_k, c.hidden_size), dtype=torch.bfloat16, device=c.device)
                self.ids = torch.empty((n*c.top_k, 1), dtype=torch.int32, device=c.device)
                self.weights = torch.empty((n*c.top_k, 1), dtype=torch.float32, device=c.device)
                self.rows = torch.empty(n, dtype=torch.int64, device=c.device)
                self.counts = torch.zeros(c.attn_size, dtype=torch.int64, device=c.device)
                self.identity = {}  # allocated once per distinct local expert count
            torch.cuda.synchronize(c.device)
        except Exception as exc:
            error = str(exc)
        self._collect_errors(error)
        self.ready = True

    def call(self, operation, *args):
        args = [x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args]
        check(self.lib, getattr(self.lib, f"ipc_{operation}")(
            *args, torch.cuda.current_stream(self.c.device).cuda_stream))

    def plan(self, payload):
        if self.pending is not None:
            raise RuntimeError("CUDA IPC step started with an unfinished layer")
        raw = payload.dp_metadata_list[0].num_tokens_across_dp_cpu.tolist()
        if len(raw) != self.c.attn_size:
            raise ValueError("CUDA IPC metadata must describe every Attention rank")
        self.bounds = tuple(max(1, int(n)) for n in raw)
        if any(n > cap for n, cap in zip(self.bounds, self.c.source_capacities, strict=True)):
            raise ValueError("CUDA IPC execution bound exceeds reserved pool")
        self.cursor = 0

    def begin(self):
        c = self.c
        self.call("begin", self.pointers, self.tx, self.peers, self.peers.numel(),
                  c.world_rank, self.stride, self.timeout)

    def publish(self):
        self.call("publish", self.pointers, self.tx, self.peers, self.peers.numel(),
                  self.c.world_rank, self.stride)

    def wait(self):
        self.call("wait", self.pool, self.rx, self.peers, self.peers.numel(), self.stride, self.timeout)

    def ack(self):
        self.call("ack", self.pool, self.rx, self.peers, self.peers.numel(), self.stride)

    def send_attention(self, hidden, ids, weights, context):
        c = self.c
        if self.pending is not None or context.metadata.layer_idx != c.layers[self.cursor] or context.metadata.stage_idx != 0:
            raise RuntimeError("CUDA IPC dispatch out of layer/stage order")
        if not hidden.is_contiguous():
            raise ValueError("CUDA IPC requires contiguous hidden states")
        ids = ids.to(torch.int64).contiguous()
        weights = weights.float().contiguous()
        if hidden.shape[0] > c.capacity:
            raise ValueError("CUDA IPC dispatch exceeds pool capacity")
        self.begin()
        for peer, mapping in enumerate(c.slot_maps[context.metadata.layer_idx]):
            self.call("pack", hidden, ids, weights, mapping, c.num_experts,
                      self.mappings[peer], c.world_rank, hidden.shape[0],
                      self.capacity, c.hidden_size, c.top_k)
        self.publish()
        self.pending = hidden.shape[0]

    def receive_attention(self):
        from afd_plugin.connectors.metadata import AFDA2FTransferPayload, AFDTransferContext, AFDTransferMetadata
        c = self.c
        if self.pending is not None or not self.bounds:
            raise RuntimeError("CUDA IPC receive without fresh step metadata")
        self.wait()
        offset = 0
        for i, bound in enumerate(self.bounds):
            self.call("unpack", self.pool, c.ffn_size+i, offset, bound, i,
                      self.hidden, self.ids, self.weights, self.rows, self.counts,
                      self.capacity, c.hidden_size, c.top_k)
            offset += bound
        self.ack()
        n = offset*c.top_k
        state = IpcRows(self.ids[:n], self.weights[:n])
        self.pending = state
        return AFDA2FTransferPayload(self.hidden[:n], AFDTransferContext(
            AFDTransferMetadata.create_ffn_metadata(layer_idx=c.layers[self.cursor],
                                                   stage_idx=0, seq_lens=[n]), state))

    def execute(self, payload, weights):
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        if payload.context.states is not self.pending:
            raise RuntimeError("CUDA IPC expert payload belongs to another round")
        if weights.num_experts not in self.identity:
            self.identity[weights.num_experts] = torch.arange(weights.num_experts, dtype=torch.int32, device=self.c.device)
        return fused_experts(payload.hidden_states, weights.w13, weights.w2,
                             topk_weights=self.pending.weights, topk_ids=self.pending.local_ids,
                             global_num_experts=weights.num_experts,
                             expert_map=self.identity[weights.num_experts])

    def send_ffn(self, output, context):
        c = self.c
        if context.states is not self.pending:
            raise RuntimeError("CUDA IPC return belongs to another round")
        partials = output.view(sum(self.bounds), c.top_k, c.hidden_size).float().sum(1).to(torch.bfloat16)
        self.begin()
        offset = 0
        for i, bound in enumerate(self.bounds):
            self.call("return", partials, self.rows, self.counts, i, offset,
                      self.mappings[c.ffn_size+i], c.world_rank, bound,
                      self.capacity, c.hidden_size, c.top_k)
            offset += bound
        self.publish()
        self.pending = None
        self.cursor = (self.cursor+1) % len(c.layers)

    def receive_ffn(self, ref):
        c = self.c
        if self.pending is None or ref.shape[0] != self.pending:
            raise RuntimeError("CUDA IPC combine without matching dispatch")
        n = ref.shape[0]
        self.wait()
        self.combined[:n].zero_()
        for peer in range(c.ffn_size):
            self.call("combine", self.pool, peer, n, self.combined,
                      self.capacity, c.hidden_size, c.top_k)
        ref.copy_(self.combined[:n])
        self.ack()
        self.pending = None
        self.cursor = (self.cursor+1) % len(c.layers)
        return ref

    def close(self):
        if self.ready:
            # Every rank completes its queued kernels before anybody unmaps or
            # frees an exported pool. Do not free on a failed rendezvous.
            torch.cuda.synchronize(self.c.device)
            dist.barrier(group=self.c.control_group)
        if self.lib:
            for pointer in self.mappings.values():
                check(self.lib, self.lib.ipc_close(pointer))
            self.mappings.clear()
            if self.ready:
                dist.barrier(group=self.c.control_group)
            if self.pool is not None:
                check(self.lib, self.lib.ipc_free(self.pool))
                self.pool = None
        self.ready = False
