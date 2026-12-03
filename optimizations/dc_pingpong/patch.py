"""Ping-pong FFN schedule for dc_mailbox (FFN side only).

dc_mailbox's FFN, per MoE layer: wait(all sources) -> experts(all rows) ->
return(all) -> ack(all). Every Attention rank therefore idles while the FFN
runs, and the FFN idles while Attention runs.

Ping-pong serves the Attention sources one at a time, in rank order:

    for source i: wait(i) -> experts(rows of i) -> return(i) -> ack(i)

Source 0 gets its results back while the FFN is still on source 1, starts the
next layer's attention early, and the two DP ranks settle half a phase apart:
the FFN works on one rank's tokens while the other rank runs attention. The two
DP ranks are the two micro-batches, so no Attention batch is split (unlike
DBO). The cost is one fused_experts call per source instead of one per layer.

Nothing changes on the Attention side, the pool layout, slots, or epochs, so
it composes with dc_fused_kernels. Rows of source i already sit contiguously at
[offset_i, offset_i + bound_i) of the receive region, so experts run on views.

AFD_PINGPONG_MIN_ROWS (default 0): split only when every source's bound is at
least this many rows (small decode steps are weight-read bound, and two expert
calls read the weights twice). The choice depends only on the step's bounds,
which are fixed per captured graph size, so capture and replay agree.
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

_installed = False


def _nvcc():
    nvcc = os.environ.get("AFD_IPC_NVCC") or shutil.which("nvcc")
    if nvcc:
        return nvcc
    candidates = [Path(os.environ[key]) / "bin/nvcc"
                  for key in ("CUDA_HOME", "CUDA_PATH", "NVHPC_CUDA_HOME") if os.environ.get(key)]
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    candidates.extend(sorted(Path("/opt/nvidia/hpc_sdk/Linux_x86_64").glob("*/cuda/*/bin/nvcc"),
                             reverse=True))
    return next((str(p) for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)


def load_library():
    source = Path(__file__).with_name("pingpong.cu")
    nvcc = _nvcc()
    if not nvcc:
        raise RuntimeError("dc_pingpong requires nvcc (or AFD_IPC_NVCC) at startup")
    version = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(source.read_bytes() + version).hexdigest()[:20]
    directory = Path(tempfile.gettempdir()) / f"afd-dc-pingpong-{os.getuid()}" / digest
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / "pingpong.so"
    with (directory / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            temporary = directory / f"pingpong-{os.getpid()}.so"
            subprocess.run([nvcc, str(source), "-o", str(temporary), "--shared",
                            "--cudart=static", "-Xcompiler=-fPIC", "-std=c++17", "-O3",
                            "-gencode=arch=compute_80,code=sm_80",
                            "-gencode=arch=compute_80,code=compute_80"], check=True)
            temporary.replace(library)
    lib = ctypes.CDLL(str(library))
    U = ctypes.c_uint64
    for name, count in {"begin": 7, "publish": 10, "wait": 13, "ack": 11}.items():
        fn = getattr(lib, f"pp_{name}")
        fn.argtypes = [U] * count
        fn.restype = ctypes.c_int
    lib.pp_error.argtypes = [ctypes.c_int]
    lib.pp_error.restype = ctypes.c_char_p
    return lib


def install(T, line):
    """Patch MailboxTransport `T` in place (called when connector.py is imported)."""
    global _installed
    if _installed:
        return
    import torch

    if line != 128:
        raise ImportError("dc_pingpong: mailbox.cu LINE changed; update pingpong.cu")
    for name in ("plan", "receive_attention", "execute", "send_ffn", "slot", "call"):
        if not callable(getattr(T, name, None)):
            raise ImportError(f"dc_pingpong: MailboxTransport.{name} missing")
    min_rows = int(os.environ.get("AFD_PINGPONG_MIN_ROWS", "0"))
    # AFD_PINGPONG_STATS_STEPS=N: every N steps print how often the FFN waited on
    # source i while a later source had already arrived (first-arrival headroom).
    stats_steps = int(os.environ.get("AFD_PINGPONG_STATS_STEPS", "0"))
    original_plan = T.plan
    original_receive = T.receive_attention
    original_execute = T.execute
    original_send = T.send_ffn

    def pcall(self, operation, *args):
        if getattr(self, "pplib", None) is None:
            self.pplib = load_library()
        args = [x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args]
        code = getattr(self.pplib, f"pp_{operation}")(
            *args, torch.cuda.current_stream(self.c.device).cuda_stream)
        if code:
            raise RuntimeError(f"dc_pingpong CUDA: {self.pplib.pp_error(code).decode()}")

    def plan(self, payload):
        original_plan(self, payload)
        c = self.c
        split = c.is_ffn and c.attn_size > 1 and min(self.bounds) >= min_rows
        if split != getattr(self, "pp_split", None):
            # print, not only the logger: plugin INFO logs do not reach the worker log.
            print(f"dc_pingpong rank {c.world_rank}: bounds {self.bounds} -> "
                  f"{'ping-pong' if split else 'single pass'}", file=sys.stderr, flush=True)
        if split and getattr(self, "pplib", None) is None:
            self.pplib = load_library()   # host-only; never during graph capture
        self.pp_split = split
        if stats_steps and c.is_ffn:
            if getattr(self, "pp_stats", None) is None:
                self.pp_stats = torch.zeros(7, dtype=torch.int64, device=c.device)
                self.pp_steps = 0
            self.pp_steps += 1
            if self.pp_steps % stats_steps == 0 and not payload.is_graph_capturing:
                waits, blocked, ooo, ns, wait_ns, busy_ns, _ = self.pp_stats.tolist()
                if waits:
                    print(f"dc_pingpong rank {c.world_rank} after {self.pp_steps} steps: "
                          f"FFN idle {wait_ns / max(wait_ns + busy_ns, 1):.1%} of in-step time "
                          f"(waiting {wait_ns / 1e9:.2f} s, busy {busy_ns / 1e9:.2f} s)",
                          file=sys.stderr, flush=True)
                    print(f"dc_pingpong rank {c.world_rank} after {self.pp_steps} steps: "
                          f"{waits} waits, blocked {blocked / waits:.1%}, out-of-order "
                          f"{ooo / waits:.1%} (mean {ns / max(ooo, 1) / 1000:.1f} us each, "
                          f"{ns / 1e6:.1f} ms total)", file=sys.stderr, flush=True)

    def receive_attention(self):
        if not getattr(self, "pp_split", False):
            return original_receive(self)
        from afd_plugin.connectors.metadata import (AFDA2FTransferPayload, AFDTransferContext,
                                                    AFDTransferMetadata)
        from optimizations.dispatch_combine.ipc import IpcRows
        c = self.c
        if self.pending is not None or not self.bounds:
            raise RuntimeError("dc_pingpong receive without fresh step metadata")
        n = self.total
        view = self.views[self.slot()]
        # No wait here: execute() waits for each source just before its experts.
        state = IpcRows(view["ids"][:n], view["weights"][:n])
        self.pending = state
        return AFDA2FTransferPayload(view["hidden"][:n], AFDTransferContext(
            AFDTransferMetadata.create_ffn_metadata(layer_idx=c.layers[self.cursor],
                                                   stage_idx=0, seq_lens=[n]), state))

    def execute(self, payload, weights):
        if not getattr(self, "pp_split", False):
            return original_execute(self, payload, weights)
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        c, L = self.c, self.layout
        if payload.context.states is not self.pending:
            raise RuntimeError("dc_pingpong expert payload belongs to another round")
        if weights.num_experts not in self.identity:
            self.identity[weights.num_experts] = torch.arange(
                weights.num_experts, dtype=torch.int32, device=c.device)
        expert_map = self.identity[weights.num_experts]
        slot = self.slot()
        view = self.views[slot]
        hidden, ids, wts = payload.hidden_states, self.pending.local_ids, self.pending.weights
        output = None
        stats = getattr(self, "pp_stats", None)
        for i, (offset, bound) in enumerate(zip(self.offsets, self.bounds)):
            rows = slice(offset, offset + bound)
            self.pcall("wait", self.pool + L.rxh, self.rx, slot, self.n, i, self.timeout,
                       view["ids"], view["weights"], c.top_k, offset, bound,
                       stats if stats is not None else 0)
            output = fused_experts(hidden[rows], weights.w13, weights.w2,
                                   topk_weights=wts[rows], topk_ids=ids[rows],
                                   global_num_experts=weights.num_experts, expert_map=expert_map)
            r = self.routes[slot][i]
            self.pcall("begin", self.pool + L.acks, self.tx, slot, self.n, i, self.timeout)
            # Route offsets index the full output; this output holds source i only.
            self.call("return", output.data_ptr(), r.rows, r.count, r.hidden, r.dst_rows,
                      r.dst_count, r.bound, c.hidden_size)
            self.pcall("publish", self.pointers, self.first, self.remote_rxh, self.me, self.m,
                       self.tx, slot, self.n, i)
            # Experts and return have read source i's rows: release them.
            self.pcall("ack", self.pool + L.rxh, self.rx, self.pointers, self.first,
                       self.remote_acks, self.me, self.m, slot, self.n, i)
        self.pp_done = self.pending
        return output

    def send_ffn(self, output, context):
        if not getattr(self, "pp_split", False):
            return original_send(self, output, context)
        if context.states is not self.pending or getattr(self, "pp_done", None) is not self.pending:
            raise RuntimeError("dc_pingpong return belongs to another round")
        # Returns and acks were issued per source inside execute().
        self.pending = self.pp_done = None
        self.cursor = (self.cursor + 1) % len(self.c.layers)

    T.pcall = pcall
    T.plan = plan
    T.receive_attention = receive_attention
    T.execute = execute
    T.send_ffn = send_ffn
    _installed = True
