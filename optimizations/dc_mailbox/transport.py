"""Double-buffered CUDA IPC mailboxes with a contiguous FFN receive region.

Replaces dispatch_combine's IpcTransport protocol (see README.md):

* A->F: Attention source i writes its compacted rows straight into the FFN's
  receive region at row offset sum(bounds[:i]); fused_experts reads those views
  directly (no unpack copy). Only the padding rows [count_i, bound_i) are
  rewritten each round (ids=-1, weights=0), inside the wait kernel.
* Two slots per (peer, direction), selected by MoE-layer parity. A sender's
  begin waits for the ack of the use two layers back, and the ack flag lives in
  the *sender's* pool (pushed by the receiver), so begin polls local memory.
* Slots are indexed slot = parity * STAGES + stage with STAGES = 1 for now.

All per-step state comes from plan() (host DP metadata, identical on every
rank). Kernel arguments derived from it are baked into CUDA graphs at capture;
the plugin pads graph steps uniformly across DP ranks, which plan() checks.
"""
import ctypes
from collections import namedtuple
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

from optimizations.dispatch_combine.ipc import IpcRows, IpcTransport, check_topology

STAGES = 1                 # microbatch stages; DBO would make this 2
PARITIES = 2               # double buffering by MoE-layer parity
SLOTS = PARITIES * STAGES
LINE = 128                 # must match mailbox.cu
MAXP = 8                   # must match mailbox.cu (peers per launch)
TIMEOUT = 120_000_000_000  # clock64 cycles; failure bound only

# Methods of the dispatch_combine transport this class replaces or relies on.
# A pinned-contract change there must fail loudly rather than mix protocols.
OVERRIDDEN = ("initialize", "plan", "begin", "publish", "wait", "ack", "send_attention",
              "receive_attention", "send_ffn", "receive_ffn", "close")
REUSED = ("execute", "_collect_errors")
_missing = [m for m in OVERRIDDEN + REUSED if not callable(getattr(IpcTransport, m, None))]
if _missing:
    raise ImportError(f"dc_mailbox: dispatch_combine IpcTransport lacks {_missing}")


def slot_of(parity, stage=0):
    return parity * STAGES + stage


# One Attention source's destination on one FFN rank for one (slot, step).
# Field order matches `struct DispatchDest` in mailbox.cu and mb_pack's args.
# All addresses are device pointers valid on the Attention rank (IPC mappings).
DispatchDest = namedtuple("DispatchDest", "hidden ids weights rows count bound")
# FFN -> one Attention source for one (slot, step); mirrors `struct ReturnDest`.
ReturnRoute = namedtuple("ReturnRoute", "offset rows count hidden dst_rows dst_count bound")


class Ranges(ctypes.Structure):
    _fields_ = [("offset", ctypes.c_uint64 * MAXP), ("bound", ctypes.c_uint64 * MAXP)]


def _align(value, alignment=256):
    return (value + alignment - 1) // alignment * alignment


class PoolLayout:
    """Byte offsets inside one rank's exported pool (see mailbox.cu header).

    n_other: peers in the other role (ack/header lines per slot).
    rows: receive rows per slot. routing: FFN pools also carry ids/weights.
    """

    def __init__(self, *, n_other, rows, hidden, top_k, routing):
        self.n_other, self.rows, self.h, self.k = n_other, rows, hidden, top_k
        self.acks = 0
        self.rxh = SLOTS * n_other * LINE
        data = _align(self.rxh + SLOTS * n_other * LINE)
        self._hidden = 0
        self._ids = _align(rows * hidden * 2)
        self._weights = self._ids + (_align(rows * top_k * 4) if routing else 0)
        self._rows = self._weights + (_align(rows * top_k * 4) if routing else 0)
        self.slot_bytes = _align(self._rows + rows * 4)
        self.data = data
        self.size = data + SLOTS * self.slot_bytes

    def header(self, slot, peer):
        return self.rxh + (slot * self.n_other + peer) * LINE

    def count(self, slot, peer):
        return self.header(slot, peer) + 8

    def ack(self, slot, peer):
        return self.acks + (slot * self.n_other + peer) * LINE

    def hidden(self, slot, row=0):
        return self.data + slot * self.slot_bytes + self._hidden + row * self.h * 2

    def ids(self, slot, row=0):
        return self.data + slot * self.slot_bytes + self._ids + row * self.k * 4

    def weights(self, slot, row=0):
        return self.data + slot * self.slot_bytes + self._weights + row * self.k * 4

    def row_index(self, slot, row=0):
        return self.data + slot * self.slot_bytes + self._rows + row * 4


def ffn_layout(c):
    # Contiguous region: worst case every source runs at its capacity.
    return PoolLayout(n_other=c.attn_size, rows=sum(c.source_capacities),
                      hidden=c.hidden_size, top_k=c.top_k, routing=True)


def attention_layout(c, index):
    # One fixed range of this source's capacity per FFN peer (return partials).
    return PoolLayout(n_other=c.ffn_size, rows=c.ffn_size * c.source_capacities[index],
                      hidden=c.hidden_size, top_k=c.top_k, routing=False)


def load_library():
    """Build mailbox.cu into its own cache directory keyed by source+nvcc."""
    source = Path(__file__).with_name("mailbox.cu")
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
        raise RuntimeError("dc_mailbox requires nvcc (or AFD_IPC_NVCC) at startup")
    version = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(source.read_bytes() + version).hexdigest()[:20]
    directory = Path(tempfile.gettempdir()) / f"afd-dc-mailbox-{os.getuid()}" / digest
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / "mailbox.so"
    with (directory / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            temporary = directory / f"mailbox-{os.getpid()}.so"
            subprocess.run([nvcc, str(source), "-o", str(temporary), "--shared",
                            "--cudart=static", "-Xcompiler=-fPIC", "-std=c++17",
                            "-O3", "-gencode=arch=compute_80,code=sm_80",
                            "-gencode=arch=compute_80,code=compute_80"], check=True)
            temporary.replace(library)
    lib = ctypes.CDLL(str(library))
    U = ctypes.c_uint64
    for name, count in {"begin": 6, "publish": 9, "ack": 10, "pack": 15,
                        "return": 9, "combine": 7}.items():
        fn = getattr(lib, f"mb_{name}")
        fn.argtypes = [U] * count
        fn.restype = ctypes.c_int
    lib.mb_wait.argtypes = [U] * 8 + [ctypes.POINTER(Ranges), U]
    lib.mb_wait.restype = ctypes.c_int
    lib.mb_alloc.argtypes = [U, ctypes.POINTER(ctypes.c_void_p)]
    lib.mb_handle.argtypes = [U, ctypes.c_void_p]
    lib.mb_open.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.mb_bus.argtypes = [ctypes.c_void_p]
    lib.mb_set_device.argtypes = [ctypes.c_int]
    lib.mb_free.argtypes = lib.mb_close.argtypes = [U]
    lib.mb_error.argtypes = [ctypes.c_int]
    lib.mb_error.restype = ctypes.c_char_p
    if lib.mb_maxp() != MAXP or lib.mb_line() != LINE:
        raise RuntimeError("dc_mailbox: mailbox.cu constants disagree with transport.py")
    return lib


def check(lib, code):
    if code:
        raise RuntimeError(f"dc_mailbox CUDA: {lib.mb_error(code).decode()}")


class _Raw:
    """Zero-copy byte view of a raw device allocation for torch.as_tensor."""

    def __init__(self, pointer, size):
        self.__cuda_array_interface__ = dict(shape=(size,), typestr="|u1",
                                             data=(pointer, False), version=2)


class MailboxTransport(IpcTransport):
    def __init__(self, connector):
        super().__init__(connector)
        self.dests = self.routes = ()
        self.offsets = ()
        self.ranges = Ranges()
        self.views = None

    # ---- setup -------------------------------------------------------------

    def initialize(self):
        c = self.c
        self.me = c.world_rank if c.is_ffn else c.world_rank - c.ffn_size
        self.m = c.ffn_size if c.is_ffn else c.attn_size     # my role size
        self.n = c.attn_size if c.is_ffn else c.ffn_size     # peers (other role)
        self.first = c.ffn_size if c.is_ffn else 0           # world rank of peer 0
        self.layout = ffn_layout(c) if c.is_ffn else attention_layout(c, self.me)
        # Every rank publishes into the other role's rxh and acks into its acks;
        # both offsets depend only on n_other there, which is my role size.
        self.remote_rxh = SLOTS * self.m * LINE
        self.remote_acks = 0
        error = info = None
        try:
            if not 1 <= c.top_k <= 32:
                raise ValueError("dc_mailbox supports top-k 1..32")
            if self.n > MAXP or self.m > MAXP:
                raise ValueError(f"dc_mailbox supports at most {MAXP} ranks per role")
            self.lib = load_library()
            check(self.lib, self.lib.mb_set_device(c.device.index))
            pointer = ctypes.c_void_p()
            check(self.lib, self.lib.mb_alloc(self.layout.size, ctypes.byref(pointer)))
            self.pool = pointer.value
            handle, bus = ctypes.create_string_buffer(64), ctypes.create_string_buffer(32)
            check(self.lib, self.lib.mb_handle(self.pool, handle))
            check(self.lib, self.lib.mb_bus(bus))
            info = dict(handle=handle.raw, bus=bus.value.decode(), host=socket.gethostname(),
                        pool=self.layout.size)
        except Exception as exc:
            error = str(exc)
        self._collect_errors(error)
        infos = [None] * c.world_size
        dist.all_gather_object(infos, info, group=c.control_group)
        error = None
        try:
            if len({(i["host"], i["bus"]) for i in infos}) != c.world_size:
                raise ValueError("dc_mailbox requires distinct physical GPUs")
            peer_ids = list(range(self.first, self.first + self.n))
            # Every rank derives every peer's layout; a mismatch means the
            # ranks disagree on capacities/shape and must not exchange data.
            for p in peer_ids:
                expected = (attention_layout(c, p - c.ffn_size) if c.is_ffn else ffn_layout(c)).size
                if infos[p]["pool"] != expected:
                    raise ValueError(f"dc_mailbox pool layout mismatch with rank {p}")
            check_topology(info, [infos[p] for p in peer_ids])
            pointers = [0] * c.world_size
            for p in peer_ids:
                pointer = ctypes.c_void_p()
                handle = ctypes.create_string_buffer(infos[p]["handle"], 64)
                check(self.lib, self.lib.mb_open(handle, ctypes.byref(pointer)))
                self.mappings[p] = pointers[p] = pointer.value
            self.pointers = torch.tensor(pointers, dtype=torch.int64, device=c.device)
            self.tx = torch.zeros(SLOTS * self.n, dtype=torch.int64, device=c.device)
            self.rx = torch.zeros_like(self.tx)
            self.timeout = TIMEOUT
            if c.is_ffn:
                self.views = self._ffn_views()
                self.identity = {}
            else:
                self.combined = torch.empty((c.capacity, c.hidden_size), dtype=torch.float32,
                                            device=c.device)
            torch.cuda.synchronize(c.device)
            self._log_memory(infos)
        except Exception as exc:
            error = str(exc)
        self._collect_errors(error)
        self.ready = True

    def _ffn_views(self):
        c, L = self.c, self.layout
        raw = torch.as_tensor(_Raw(self.pool, L.size), device=c.device)

        def view(start, rows, cols, dtype):
            size = rows * cols * torch.empty((), dtype=dtype).element_size()
            return raw[start:start + size].view(dtype).view(rows, cols)

        return [dict(hidden=view(L.hidden(s), L.rows, c.hidden_size, torch.bfloat16),
                     ids=view(L.ids(s), L.rows, c.top_k, torch.int32),
                     weights=view(L.weights(s), L.rows, c.top_k, torch.float32))
                for s in range(SLOTS)]

    def _log_memory(self, infos):
        c = self.c
        # dispatch_combine: world_size slots of max(source capacity) rows on
        # every rank, plus FFN unpack buffers of sum(source capacity) rows.
        cap = max(c.source_capacities)
        row = c.hidden_size * 2 + c.top_k * 8 + 4
        before = c.world_size * cap * row + (sum(c.source_capacities) * (row + 4) if c.is_ffn else 0)
        c.logger.info("dc_mailbox rank %d (%s): pool %.1f MiB (%d slots x %d rows); "
                      "dispatch_combine equivalent %.1f MiB",
                      c.world_rank, c.afd_config.role, self.layout.size / 2**20, SLOTS,
                      self.layout.rows, before / 2**20)

    # ---- per-step planning (host only; runs before graph replay) -----------

    def plan(self, payload):
        if self.pending is not None:
            raise RuntimeError("dc_mailbox step started with an unfinished layer")
        c = self.c
        raw = payload.dp_metadata_list[0].num_tokens_across_dp_cpu.tolist()
        if len(raw) != c.attn_size:
            raise ValueError("dc_mailbox metadata must describe every Attention rank")
        bounds = tuple(max(1, int(n)) for n in raw)
        if any(n > cap for n, cap in zip(bounds, c.source_capacities, strict=True)):
            raise ValueError("dc_mailbox execution bound exceeds reserved pool")
        # Row offsets are baked into captured kernels. The plugin captures and
        # replays with uniform padded DP counts, so offsets are a function of
        # the graph size; anything else would silently misplace rows.
        if (payload.is_graph_capturing or payload.is_graph_replaying) and len(set(bounds)) != 1:
            raise RuntimeError(f"dc_mailbox graph step with non-uniform DP bounds {bounds}")
        if bounds == self.bounds:
            self.cursor = 0
            return
        self.bounds = bounds
        self.offsets = tuple(sum(bounds[:i]) for i in range(c.attn_size))
        self.total = sum(bounds)
        if c.is_ffn:
            self._plan_ffn()
        else:
            self.dests = [self.destinations(s) for s in range(SLOTS)]
        self.cursor = 0

    def destinations(self, slot):
        """Per-FFN DispatchDest for this Attention rank (index = FFN rank).

        Interface for fused pack kernels: rows go to dest.hidden + r*H etc. for
        r < dest.bound, and dest.count must equal the rows written before the
        publish kernel runs (atomic counter, or a plain store of a prefix sum).
        """
        c, off, bound = self.c, self.offsets[self.me], self.bounds[self.me]
        L = ffn_layout(c)
        return [DispatchDest(self.mappings[f] + L.hidden(slot, off),
                             self.mappings[f] + L.ids(slot, off),
                             self.mappings[f] + L.weights(slot, off),
                             self.mappings[f] + L.row_index(slot, off),
                             self.mappings[f] + L.count(slot, self.me), bound)
                for f in range(c.ffn_size)]

    def _plan_ffn(self):
        c, L = self.c, self.layout
        for i, (offset, bound) in enumerate(zip(self.offsets, self.bounds)):
            self.ranges.offset[i], self.ranges.bound[i] = offset, bound
        self.routes = []
        for s in range(SLOTS):
            routes = []
            for i, (offset, bound) in enumerate(zip(self.offsets, self.bounds)):
                remote, R = self.mappings[c.ffn_size + i], attention_layout(c, i)
                first = self.me * c.source_capacities[i]
                routes.append(ReturnRoute(offset, self.pool + L.row_index(s, offset),
                                          self.pool + L.count(s, i),
                                          remote + R.hidden(s, first), remote + R.row_index(s, first),
                                          remote + R.count(s, self.me), bound))
            self.routes.append(routes)

    # ---- protocol ----------------------------------------------------------

    def slot(self):
        return slot_of(self.cursor % PARITIES)

    def call(self, operation, *args):
        args = [x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args]
        check(self.lib, getattr(self.lib, f"mb_{operation}")(
            *args, torch.cuda.current_stream(self.c.device).cuda_stream))

    def begin(self, slot):
        self.call("begin", self.pool + self.layout.acks, self.tx, slot, self.n, self.timeout)

    def publish(self, slot):
        self.call("publish", self.pointers, self.first, self.remote_rxh, self.me, self.m,
                  self.tx, slot, self.n)

    def wait(self, slot, ids=0, weights=0):
        self.call("wait", self.pool + self.layout.rxh, self.rx, slot, self.n, self.timeout,
                  ids, weights, self.c.top_k, ctypes.byref(self.ranges))

    def ack(self, slot):
        self.call("ack", self.pool + self.layout.rxh, self.rx, self.pointers, self.first,
                  self.remote_acks, self.me, self.m, slot, self.n)

    def send_attention(self, hidden, ids, weights, context):
        c = self.c
        if (self.pending is not None or not self.bounds
                or context.metadata.layer_idx != c.layers[self.cursor]
                or context.metadata.stage_idx != 0):
            raise RuntimeError("dc_mailbox dispatch out of layer/stage order")
        if not hidden.is_contiguous():
            raise ValueError("dc_mailbox requires contiguous hidden states")
        if hidden.shape[0] > c.capacity:
            raise ValueError("dc_mailbox dispatch exceeds pool capacity")
        ids = ids.to(torch.int64).contiguous()
        weights = weights.float().contiguous()
        slot = self.slot()
        self.begin(slot)
        maps = c.slot_maps[context.metadata.layer_idx]
        for f, d in enumerate(self.dests[slot]):
            self.call("pack", hidden, ids, weights, maps[f], c.num_experts, hidden.shape[0],
                      *d, c.hidden_size, c.top_k)
        self.publish(slot)
        self.pending = hidden.shape[0]

    def receive_attention(self):
        from afd_plugin.connectors.metadata import (AFDA2FTransferPayload, AFDTransferContext,
                                                    AFDTransferMetadata)
        c = self.c
        if self.pending is not None or not self.bounds:
            raise RuntimeError("dc_mailbox receive without fresh step metadata")
        slot, n = self.slot(), self.total
        view = self.views[slot]
        # The slot stays owned by this rank until ack() in send_ffn: experts
        # and the return kernels read it in place.
        self.wait(slot, view["ids"], view["weights"])
        state = IpcRows(view["ids"][:n], view["weights"][:n])
        self.pending = state
        return AFDA2FTransferPayload(view["hidden"][:n], AFDTransferContext(
            AFDTransferMetadata.create_ffn_metadata(layer_idx=c.layers[self.cursor],
                                                   stage_idx=0, seq_lens=[n]), state))

    def send_ffn(self, output, context):
        c = self.c
        if context.states is not self.pending:
            raise RuntimeError("dc_mailbox return belongs to another round")
        if (output.dtype != torch.bfloat16 or not output.is_contiguous()
                or output.shape != (self.total, c.hidden_size)):
            raise ValueError("dc_mailbox FFN output shape/dtype mismatch")
        slot = self.slot()
        self.begin(slot)
        row_bytes = c.hidden_size * output.element_size()
        for r in self.routes[slot]:
            self.call("return", output.data_ptr() + r.offset * row_bytes, r.rows, r.count,
                      r.hidden, r.dst_rows, r.dst_count, r.bound, c.hidden_size)
        self.publish(slot)
        # Release the receive slot only now: experts and return read it in place.
        self.ack(slot)
        self.pending = None
        self.cursor = (self.cursor + 1) % len(c.layers)

    def receive_ffn(self, ref):
        c, L = self.c, self.layout
        if self.pending is None or ref.shape[0] != self.pending:
            raise RuntimeError("dc_mailbox combine without matching dispatch")
        n, slot = ref.shape[0], self.slot()
        self.combined[:n].zero_()
        self.wait(slot)
        first = c.source_capacities[self.me]
        for f in range(c.ffn_size):
            self.call("combine", self.pool + L.hidden(slot, f * first),
                      self.pool + L.row_index(slot, f * first), self.pool + L.count(slot, f),
                      n, self.combined, c.hidden_size)
        self.ack(slot)
        ref.copy_(self.combined[:n])
        self.pending = None
        self.cursor = (self.cursor + 1) % len(c.layers)
        return ref

    def close(self):
        # Views alias the pool; drop them before it is freed.
        self.views = None
        if self.ready:
            torch.cuda.synchronize(self.c.device)
            dist.barrier(group=self.c.control_group)
        if self.lib:
            for pointer in self.mappings.values():
                check(self.lib, self.lib.mb_close(pointer))
            self.mappings.clear()
            if self.ready:
                dist.barrier(group=self.c.control_group)
            if self.pool is not None:
                check(self.lib, self.lib.mb_free(self.pool))
                self.pool = None
        self.ready = False
