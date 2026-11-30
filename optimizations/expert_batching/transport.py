"""dispatch_combine's IPC transport with FFN-side expert batching in waves.

Attention is unchanged: it packs, publishes, and waits for one combine from
every FFN rank per MoE layer. Only the FFN's receive/execute/return differ:

  lockstep  (1 wave)  identical to dispatch_combine; the base methods run.
  threshold (W waves) for w in 0..W-1:
      gather  GPU kernel picks the sources that have arrived (see options.py)
      unpack  taken sources' rows; other rows get ids=-1 (skipped by the GEMMs)
      ack     taken sources only, so they may begin their next layer
      experts fused_experts over the full buffer shape
      return  partials to taken sources only, then publish to them
  The last wave takes every remaining source.

Fast Attention ranks thus get their combine and continue into the next layer
while the FFN still waits for stragglers. The host fixes W per step (eager vs
graph), so shapes stay static and the per-wave decisions stay on the GPU.
Cost per extra wave: one more fused_experts launch whose GEMMs skip masked rows,
plus elementwise passes over the full buffer.
"""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
from vllm.logger import init_logger

from optimizations.dispatch_combine.ipc import IpcRows, IpcTransport
from optimizations.expert_batching.options import MAX_WAVES

STAT_FIELDS = 4  # batching.cu: passes, sources, rows, timer fires
logger = init_logger("vllm.expert_batching")  # vLLM only wires handlers under vllm.*

# dispatch_combine methods this class relies on or overrides; a contract change
# there must fail loudly instead of mixing protocols.
_required = ("initialize", "plan", "receive_attention", "execute", "send_ffn", "call", "close")
_missing = [m for m in _required if not callable(getattr(IpcTransport, m, None))]
if _missing:
    raise ImportError(f"expert_batching: dispatch_combine IpcTransport lacks {_missing}")


def _nvcc():
    # Same lookup as dispatch_combine.ipc.load_library.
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
        raise RuntimeError("expert_batching requires nvcc (or AFD_IPC_NVCC) at startup")
    return found


def load_library():
    source = Path(__file__).with_name("batching.cu")
    nvcc = _nvcc()
    version = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(source.read_bytes() + version).hexdigest()[:20]
    directory = Path(tempfile.gettempdir()) / f"afd-eb-{os.getuid()}" / digest
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / "batching.so"
    with (directory / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            temporary = directory / f"batching-{os.getpid()}.so"
            subprocess.run([nvcc, str(source), "-o", str(temporary), "--shared",
                            "--cudart=static", "-Xcompiler=-fPIC", "-std=c++17", "-O3",
                            "-gencode=arch=compute_80,code=sm_80",
                            "-gencode=arch=compute_80,code=compute_80"], check=True)
            temporary.replace(library)
    lib = ctypes.CDLL(str(library))
    for name, count in {"gather": 16, "begin": 9, "publish": 8, "ack": 7,
                        "unpack": 15, "return": 13}.items():
        fn = getattr(lib, f"eb_{name}")
        fn.argtypes = [ctypes.c_uint64] * count
        fn.restype = ctypes.c_int
    lib.eb_stride.argtypes = [ctypes.c_uint64] * 3
    lib.eb_stride.restype = ctypes.c_uint64
    lib.eb_error.argtypes = [ctypes.c_int]
    lib.eb_error.restype = ctypes.c_char_p
    return lib


class BatchingTransport(IpcTransport):
    def __init__(self, connector, options):
        super().__init__(connector)
        self.options = options
        self.eb = None
        self.waves = 1
        self.steps = 0

    def initialize(self):
        super().initialize()
        c = self.c
        if not c.is_ffn or self.options.mode == "lockstep":
            return
        self.eb = load_library()
        stride = self.eb.eb_stride(self.capacity, c.hidden_size, c.top_k)
        if stride != self.stride:
            raise RuntimeError("expert_batching: batching.cu Layout differs from dispatch_combine ipc.cu")
        self.done = torch.zeros(c.attn_size, dtype=torch.int32, device=c.device)
        self.take = torch.zeros_like(self.done)
        self.stats = torch.zeros(MAX_WAVES * STAT_FIELDS, dtype=torch.int64, device=c.device)
        self.max_wait_ns = int(self.options.max_wait_us * 1000)
        torch.cuda.synchronize(c.device)

    def plan(self, payload):
        super().plan(payload)
        if not self.c.is_ffn:
            return
        graph = bool(payload.is_graph_capturing or payload.is_graph_replaying)
        self.waves = self.options.waves(graph) if self.eb is not None else 1
        self.steps += 1
        interval = self.options.stats_interval_steps
        if self.eb is not None and interval and self.steps % interval == 0:
            self._log_stats()

    def eb_call(self, operation, *args):
        args = [x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args]
        code = getattr(self.eb, f"eb_{operation}")(
            *args, torch.cuda.current_stream(self.c.device).cuda_stream)
        if code:
            raise RuntimeError(f"expert_batching: {self.eb.eb_error(code).decode()}")

    # FFN receive: in wave mode the waits happen inside execute(), so this only
    # hands the runner a payload over the full (static) receive buffer.
    def receive_attention(self):
        if self.waves == 1:
            return super().receive_attention()
        from afd_plugin.connectors.metadata import AFDA2FTransferPayload, AFDTransferContext, AFDTransferMetadata
        c = self.c
        if self.pending is not None or not self.bounds:
            raise RuntimeError("expert_batching receive without fresh step metadata")
        n = sum(self.bounds)
        state = IpcRows(self.ids[:n], self.weights[:n])
        self.pending = state
        return AFDA2FTransferPayload(self.hidden[:n], AFDTransferContext(
            AFDTransferMetadata.create_ffn_metadata(layer_idx=c.layers[self.cursor],
                                                   stage_idx=0, seq_lens=[n]), state))

    def execute(self, payload, weights):
        if self.waves == 1:
            return super().execute(payload, weights)
        if payload.context.states is not self.pending:
            raise RuntimeError("expert_batching expert payload belongs to another round")
        c, o = self.c, self.options
        n_src = self.peers.numel()
        output = None
        for wave in range(self.waves):
            last = int(wave == self.waves - 1)
            self.eb_call("gather", self.pool, self.rx, self.peers, n_src, self.stride,
                         self.done, self.take, self.stats, wave, last, o.min_sources,
                         o.min_tokens, o.max_wave_tokens, self.max_wait_ns, self.timeout)
            offset = 0
            for i, bound in enumerate(self.bounds):
                self.eb_call("unpack", self.pool, c.ffn_size + i, offset, bound, i, self.take,
                             self.hidden, self.ids, self.weights, self.rows, self.counts,
                             self.capacity, c.hidden_size, c.top_k)
                offset += bound
            self.eb_call("ack", self.pool, self.rx, self.peers, self.take, n_src, self.stride)
            output = super().execute(payload, weights)
            self.eb_call("begin", self.pointers, self.tx, self.peers, self.take, n_src,
                         c.world_rank, self.stride, self.timeout)
            offset = 0
            for i, bound in enumerate(self.bounds):
                self.eb_call("return", output, self.rows, self.counts, self.take, i, offset,
                             self.mappings[c.ffn_size + i], c.world_rank, bound,
                             self.capacity, c.hidden_size, c.top_k)
                offset += bound
            self.eb_call("publish", self.pointers, self.tx, self.peers, self.take, n_src,
                         c.world_rank, self.stride)
        return output

    def send_ffn(self, output, context):
        if self.waves == 1:
            return super().send_ffn(output, context)
        # Every source was answered inside execute(); only advance the round.
        if context.states is not self.pending:
            raise RuntimeError("expert_batching return belongs to another round")
        self.pending = None
        self.cursor = (self.cursor + 1) % len(self.c.layers)

    def _log_stats(self):
        s = self.stats.view(MAX_WAVES, STAT_FIELDS).tolist()  # host sync; opt-in only
        parts = []
        for wave, (passes, sources, rows, timer) in enumerate(s[:self.options.max_waves]):
            if passes:
                parts.append(f"w{wave}: {sources / passes:.2f} src/pass, "
                             f"{rows / passes:.1f} rows/pass, timer {timer / passes:.0%}")
        logger.info("expert_batching FFN rank %d after %d steps: %s",
                    self.c.world_rank, self.steps, "; ".join(parts) or "no wave passes yet")
