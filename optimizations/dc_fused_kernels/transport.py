"""dc_mailbox transport with fused Attention-side pack and combine kernels.

Only the Attention side changes (see README.md). Protocol kernels, pool layout,
slots/epochs and the whole FFN side are dc_mailbox's. Per layer on Attention:

  pack:    route (1 CTA: masks, local block scan -> rowmap, one count store
           per FFN) + scatter (grid n x chunks: one read of hidden, 16 B stores
           to every FFN the token needs, ids/weights/rows)
  combine: one gather kernel that sums each token's returned partials (found
           through the same rowmap) in fp32 registers and writes bf16 into ref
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

from optimizations.dc_mailbox import transport as mailbox
from optimizations.dc_mailbox.transport import MailboxTransport

MAXP = 8
SLOTS = mailbox.SLOTS

# dc_mailbox internals this class relies on; fail at import if they move.
_REQUIRED = ("initialize", "plan", "slot", "begin", "publish", "wait", "ack",
             "destinations", "send_attention", "receive_ffn", "close")
_missing = [m for m in _REQUIRED if not callable(getattr(MailboxTransport, m, None))]
if mailbox.DispatchDest._fields != ("hidden", "ids", "weights", "rows", "count", "bound"):
    _missing.append("DispatchDest fields")
if mailbox.MAXP != MAXP:
    _missing.append("MAXP")
for _name in ("hidden", "row_index", "count"):
    if not callable(getattr(mailbox.PoolLayout, _name, None)):
        _missing.append(f"PoolLayout.{_name}")
if not callable(getattr(mailbox, "attention_layout", None)):
    _missing.append("attention_layout")
if _missing:
    raise ImportError(f"dc_fused_kernels: dc_mailbox contract changed: {_missing}")


class Dest(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in mailbox.DispatchDest._fields]


class Dests(ctypes.Structure):
    _fields_ = [("d", Dest * MAXP)]


def load_library():
    """Build fused.cu into its own cache directory keyed by source+nvcc."""
    source = Path(__file__).with_name("fused.cu")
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
        raise RuntimeError("dc_fused_kernels requires nvcc (or AFD_IPC_NVCC) at startup")
    version = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(source.read_bytes() + version).hexdigest()[:20]
    directory = Path(tempfile.gettempdir()) / f"afd-dc-fused-{os.getuid()}" / digest
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / "fused.so"
    with (directory / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            temporary = directory / f"fused-{os.getpid()}.so"
            subprocess.run([nvcc, str(source), "-o", str(temporary), "--shared",
                            "--cudart=static", "-Xcompiler=-fPIC", "-std=c++17",
                            "-O3", "-gencode=arch=compute_80,code=sm_80",
                            "-gencode=arch=compute_80,code=compute_80"], check=True)
            temporary.replace(library)
    lib = ctypes.CDLL(str(library))
    U = ctypes.c_uint64
    lib.fk_pack.argtypes = [U] * 12 + [ctypes.POINTER(Dests), U]
    lib.fk_combine.argtypes = [U] * 9
    lib.fk_pack.restype = lib.fk_combine.restype = ctypes.c_int
    lib.fk_error.argtypes = [ctypes.c_int]
    lib.fk_error.restype = ctypes.c_char_p
    if lib.fk_maxp() != MAXP:
        raise RuntimeError("dc_fused_kernels: fused.cu constants disagree with transport.py")
    return lib


class FusedTransport(MailboxTransport):
    def __init__(self, connector):
        super().__init__(connector)
        self.flib = None
        self.tables = {}
        self.rowmap = None
        self.packed = None       # ctypes Dests per slot for the current bounds
        self._packed_for = None

    def initialize(self):
        super().initialize()
        c, error = self.c, None
        try:
            if not c.is_ffn:
                self.flib = load_library()
                self.cap = c.source_capacities[self.me]
                if self.cap < c.capacity:
                    raise ValueError("dc_fused_kernels: dispatch capacity exceeds return region")
                # Combine writes bf16 straight into ref; the fp32 scratch is unused.
                self.combined = None
                for layer in c.layers:
                    table = torch.full((c.num_experts,), -1, dtype=torch.int32, device=c.device)
                    for f, slots in enumerate(c.slot_maps[layer]):
                        owned = slots >= 0
                        if int(slots.max()) >= 1 << 16:
                            raise ValueError("dc_fused_kernels supports < 65536 local experts")
                        table[owned] = (f << 16 | slots[owned]).to(torch.int32)
                    if bool((table < 0).any()):
                        raise ValueError(f"dc_fused_kernels: layer {layer} has unowned experts")
                    self.tables[layer] = table
                self.rowmap = torch.empty((SLOTS, c.ffn_size, self.cap), dtype=torch.int32,
                                          device=c.device)
                torch.cuda.synchronize(c.device)
        except Exception as exc:
            error = str(exc)
        self._collect_errors(error)

    def plan(self, payload):
        super().plan(payload)
        # dc_mailbox rebuilds dests only when bounds change; mirror that.
        if not self.c.is_ffn and self.dests is not self._packed_for:
            self.packed = []
            for dests in self.dests:
                packed = Dests()
                for f, d in enumerate(dests):
                    packed.d[f] = Dest(*d)
                self.packed.append(packed)
            self._packed_for = self.dests

    def fcall(self, operation, *args):
        args = [x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args]
        code = getattr(self.flib, f"fk_{operation}")(
            *args, torch.cuda.current_stream(self.c.device).cuda_stream)
        if code:
            raise RuntimeError(f"dc_fused_kernels CUDA: {self.flib.fk_error(code).decode()}")

    def send_attention(self, hidden, ids, weights, context):
        c = self.c
        if (self.pending is not None or not self.bounds
                or context.metadata.layer_idx != c.layers[self.cursor]
                or context.metadata.stage_idx != 0):
            raise RuntimeError("dc_fused_kernels dispatch out of layer/stage order")
        if not hidden.is_contiguous():
            raise ValueError("dc_fused_kernels requires contiguous hidden states")
        n = hidden.shape[0]
        if n > c.capacity:
            raise ValueError("dc_fused_kernels dispatch exceeds pool capacity")
        # Router ids are int32 or int64; both are read natively (no cast kernel).
        if ids.dtype not in (torch.int32, torch.int64):
            ids = ids.to(torch.int64)
        ids = ids.contiguous()
        weights = weights.float().contiguous()
        slot = self.slot()
        self.begin(slot)
        # Padding tokens arrive with ids == -1 (model.py masks rows >= the
        # real_tokens device scalar), so they get no rows; launch shapes depend
        # only on n, which is fixed per captured graph.
        self.fcall("pack", hidden, ids, int(ids.dtype == torch.int64), weights,
                   self.tables[context.metadata.layer_idx], c.num_experts, n,
                   c.hidden_size, c.top_k, c.ffn_size, self.rowmap[slot], self.cap,
                   ctypes.byref(self.packed[slot]))
        self.publish(slot)
        self.pending = n

    def receive_ffn(self, ref):
        c, L = self.c, self.layout
        if self.pending is None or ref.shape[0] != self.pending:
            raise RuntimeError("dc_fused_kernels combine without matching dispatch")
        if (ref.dtype != torch.bfloat16 or not ref.is_contiguous()
                or ref.shape[1:] != (c.hidden_size,)):
            raise ValueError("dc_fused_kernels combine target shape/dtype mismatch")
        n, slot = ref.shape[0], self.slot()
        self.wait(slot)
        self.fcall("combine", self.pool + L.hidden(slot), self.pool + L.row_index(slot),
                   self.rowmap[slot], self.cap, c.ffn_size, n, c.hidden_size, ref)
        self.ack(slot)
        self.pending = None
        self.cursor = (self.cursor + 1) % len(c.layers)
        return ref
