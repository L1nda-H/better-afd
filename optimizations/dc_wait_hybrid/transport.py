"""First-arrival expert waves (expert_batching wait0) on the dc_mailbox transport.

dc_mailbox's FFN, per MoE layer: wait(all) -> experts(all) -> return(all) -> ack(all).
dc_pingpong serves the sources one at a time in fixed rank order, so it idles
when rank 1 arrives first and always pays two expert passes.

dc_wait_hybrid runs two waves per layer, decided on the GPU (hybrid.cu):

    wave 0: wait for ANY source; take every source that has arrived
    wave 1: wait for and take the rest (empty if wave 0 took everything)
    each wave: mask -> experts(full region, private routing) -> return/publish/ack(taken)

so arrival order decides who is served first (good with eager prefill
stragglers), and when both sources are already there it is one real pass plus
one fully masked pass that reads no expert weights (the light-load case where
ping-pong pays a second weight read). Shapes are static, so it also runs in
CUDA-graph decode (AFD_HYBRID_IN_GRAPHS=0 keeps graph steps single-pass).

Only the FFN side changes; Attention, pool layout, slots and epochs are
dc_mailbox's, so it stacks with dc_fused_kernels.

AFD_HYBRID_STATS_STEPS=N (default 0): every N steps print the fraction of
layers where wave 0 already took every source, and wave-0 rows per layer.
Reading them syncs the host, so keep N large for timing runs.
"""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

from optimizations.dc_mailbox import transport as mailbox

WAVES = 2

_REQUIRED = ("initialize", "plan", "receive_attention", "execute", "send_ffn", "slot", "close")
_missing = [m for m in _REQUIRED if not callable(getattr(mailbox.MailboxTransport, m, None))]
if mailbox.LINE != 128 or mailbox.MAXP != 8:
    _missing.append("LINE/MAXP")
if mailbox.ReturnRoute._fields != ("offset", "rows", "count", "hidden", "dst_rows",
                                   "dst_count", "bound"):
    _missing.append("ReturnRoute fields")
if _missing:
    raise ImportError(f"dc_wait_hybrid: dc_mailbox contract changed: {_missing}")


def _nvcc():
    nvcc = os.environ.get("AFD_IPC_NVCC") or shutil.which("nvcc")
    if nvcc:
        return nvcc
    candidates = [Path(os.environ[key]) / "bin/nvcc"
                  for key in ("CUDA_HOME", "CUDA_PATH", "NVHPC_CUDA_HOME") if os.environ.get(key)]
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    candidates.extend(sorted(Path("/opt/nvidia/hpc_sdk/Linux_x86_64").glob("*/cuda/*/bin/nvcc"),
                             reverse=True))
    found = next((str(p) for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
    if not found:
        raise RuntimeError("dc_wait_hybrid requires nvcc (or AFD_IPC_NVCC) at startup")
    return found


def load_library():
    source = Path(__file__).with_name("hybrid.cu")
    nvcc = _nvcc()
    version = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(source.read_bytes() + version).hexdigest()[:20]
    directory = Path(tempfile.gettempdir()) / f"afd-dc-hybrid-{os.getuid()}" / digest
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / "hybrid.so"
    with (directory / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            temporary = directory / f"hybrid-{os.getpid()}.so"
            subprocess.run([nvcc, str(source), "-o", str(temporary), "--shared",
                            "--cudart=static", "-Xcompiler=-fPIC", "-std=c++17", "-O3",
                            "-gencode=arch=compute_80,code=sm_80",
                            "-gencode=arch=compute_80,code=compute_80"], check=True)
            temporary.replace(library)
    lib = ctypes.CDLL(str(library))
    U = ctypes.c_uint64
    for name, count in {"gather": 12, "begin": 7, "publish": 10, "ack": 11, "return": 11}.items():
        fn = getattr(lib, f"hy_{name}")
        fn.argtypes = [U] * count
        fn.restype = ctypes.c_int
    lib.hy_mask.argtypes = [U] * 9 + [ctypes.POINTER(mailbox.Ranges), U]
    lib.hy_mask.restype = ctypes.c_int
    lib.hy_error.argtypes = [ctypes.c_int]
    lib.hy_error.restype = ctypes.c_char_p
    if lib.hy_line() != mailbox.LINE or lib.hy_maxp() != mailbox.MAXP:
        raise RuntimeError("dc_wait_hybrid: hybrid.cu constants disagree with dc_mailbox")
    return lib


class HybridMixin:
    """FFN-side waves; put in front of MailboxTransport or FusedTransport."""

    def initialize(self):
        super().initialize()
        c, error = self.c, None
        # _collect_errors is a collective over every rank: Attention must join it too.
        try:
            if c.is_ffn:
                self._init_ffn_waves()
        except Exception as exc:
            error = str(exc)
        self._collect_errors(error)

    def _init_ffn_waves(self):
        c = self.c
        self.hy = load_library()
        self.hy_take = torch.zeros(self.n, dtype=torch.int32, device=c.device)
        self.hy_done = torch.zeros_like(self.hy_take)
        self.hy_counts = torch.zeros(self.n, dtype=torch.int64, device=c.device)
        self.hy_stats = torch.zeros(self.hy.hy_stat_fields(), dtype=torch.int64,
                                    device=c.device)
        rows = self.layout.rows
        self.hy_ids = torch.empty((rows, c.top_k), dtype=torch.int32, device=c.device)
        self.hy_weights = torch.empty((rows, c.top_k), dtype=torch.float32, device=c.device)
        self.hy_in_graphs = os.environ.get("AFD_HYBRID_IN_GRAPHS", "1") != "0"
        self.hy_stats_steps = int(os.environ.get("AFD_HYBRID_STATS_STEPS", "0"))
        self.hy_steps = 0
        torch.cuda.synchronize(c.device)

    def hcall(self, operation, *args):
        args = [x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args]
        code = getattr(self.hy, f"hy_{operation}")(
            *args, torch.cuda.current_stream(self.c.device).cuda_stream)
        if code:
            raise RuntimeError(f"dc_wait_hybrid CUDA: {self.hy.hy_error(code).decode()}")

    def plan(self, payload):
        super().plan(payload)
        c = self.c
        if not c.is_ffn:
            return
        graph = bool(payload.is_graph_capturing or payload.is_graph_replaying)
        split = c.attn_size > 1 and (self.hy_in_graphs or not graph)
        if split != getattr(self, "hy_split", None):
            # print, not only the logger: plugin INFO logs do not reach the worker log.
            print(f"dc_wait_hybrid rank {c.world_rank}: {'graph' if graph else 'eager'} step "
                  f"bounds {self.bounds} -> {'waves' if split else 'single pass'}",
                  file=sys.stderr, flush=True)
        self.hy_split = split
        self.hy_steps += 1
        if (self.hy_stats_steps and self.hy_steps % self.hy_stats_steps == 0
                and not payload.is_graph_capturing):
            layers, merged, rows, ooo = self.hy_stats.tolist()
            if layers:
                print(f"dc_wait_hybrid rank {c.world_rank} after {self.hy_steps} steps: "
                      f"wave 0 took every source in {merged / layers:.1%} of {layers} layers, "
                      f"served a later source before source 0 in {ooo / layers:.1%}, "
                      f"{rows / layers:.1f} wave-0 rows/layer", file=sys.stderr, flush=True)

    def receive_attention(self):
        if not getattr(self, "hy_split", False):
            return super().receive_attention()
        from afd_plugin.connectors.metadata import (AFDA2FTransferPayload, AFDTransferContext,
                                                    AFDTransferMetadata)
        from optimizations.dispatch_combine.ipc import IpcRows
        c = self.c
        if self.pending is not None or not self.bounds:
            raise RuntimeError("dc_wait_hybrid receive without fresh step metadata")
        n = self.total
        view = self.views[self.slot()]
        # No wait here: each wave's gather waits inside execute(). Experts read
        # the private routing buffers, which mask rows not taken in that wave.
        state = IpcRows(self.hy_ids[:n], self.hy_weights[:n])
        self.pending = state
        return AFDA2FTransferPayload(view["hidden"][:n], AFDTransferContext(
            AFDTransferMetadata.create_ffn_metadata(layer_idx=c.layers[self.cursor],
                                                   stage_idx=0, seq_lens=[n]), state))

    def execute(self, payload, weights):
        if not getattr(self, "hy_split", False):
            return super().execute(payload, weights)
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        c, L = self.c, self.layout
        if payload.context.states is not self.pending:
            raise RuntimeError("dc_wait_hybrid expert payload belongs to another round")
        if weights.num_experts not in self.identity:
            self.identity[weights.num_experts] = torch.arange(
                weights.num_experts, dtype=torch.int32, device=c.device)
        expert_map = self.identity[weights.num_experts]
        slot, n = self.slot(), self.total
        view = self.views[slot]
        row_bytes = c.hidden_size * 2
        rxh = self.pool + L.rxh
        output = None
        for wave in range(WAVES):
            self.hcall("gather", rxh, self.rx, slot, self.n, self.hy_done, self.hy_take,
                       self.hy_counts, self.hy_stats, wave, int(wave == WAVES - 1),
                       self.timeout)
            self.hcall("mask", view["ids"], view["weights"], self.hy_ids, self.hy_weights,
                       self.hy_take, self.hy_counts, self.n, c.top_k, n,
                       ctypes.byref(self.ranges))
            output = fused_experts(payload.hidden_states, weights.w13, weights.w2,
                                   topk_weights=self.hy_weights[:n], topk_ids=self.hy_ids[:n],
                                   global_num_experts=weights.num_experts, expert_map=expert_map)
            self.hcall("begin", self.pool + L.acks, self.tx, self.hy_take, slot, self.n,
                       self.timeout)
            for i, r in enumerate(self.routes[slot]):
                self.hcall("return", output.data_ptr() + r.offset * row_bytes, r.rows,
                           self.hy_counts, self.hy_take, i, r.hidden, r.dst_rows, r.dst_count,
                           r.bound, c.hidden_size)
            self.hcall("publish", self.pointers, self.first, self.remote_rxh, self.me, self.m,
                       self.tx, self.hy_take, slot, self.n)
            # Experts and return have read the taken sources' rows: release them.
            self.hcall("ack", rxh, self.rx, self.pointers, self.first, self.remote_acks,
                       self.me, self.m, self.hy_take, slot, self.n)
        self.hy_finished = self.pending
        return output

    def send_ffn(self, output, context):
        if not getattr(self, "hy_split", False):
            return super().send_ffn(output, context)
        if (context.states is not self.pending
                or getattr(self, "hy_finished", None) is not self.pending):
            raise RuntimeError("dc_wait_hybrid return belongs to another round")
        # Every source was answered inside execute(); only advance the round.
        self.pending = self.hy_finished = None
        self.cursor = (self.cursor + 1) % len(self.c.layers)
