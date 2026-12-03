"""Runtime patch for optimizations/dc_ffn_fused (see integration.py).

dc_pingpong's FFN runs, per Attention source:
    fused_experts        = [quant(x)] -> align -> GEMM1 -> silu_and_mul -> [quant]
                           -> zero(cache3) -> GEMM2 -> moe_sum
    return_kernel        = copy the summed rows to the source
This replaces the tail with:
    [quant(x)] -> align -> GEMM1 -> silu_mul[_quant] (local rows only) -> GEMM2
    -> return_sum (sum local slots straight into the source's return region)
dropping the zero, moe_sum (and with int8 one quant) launches, the zeroing and
re-read of cache3, and activation work on non-local rows. The GEMMs, tiles
and alignment are vLLM's, called the way fused_experts_impl calls them.

Precision follows the weights: if dc_int8_experts holds an int8 copy of this
layer, the int8 W8A8 path runs; otherwise the bf16 path. Output is
bit-identical to fused_experts in both cases (test_fused.py).

Install order: register_afd (this) runs before the connector module imports
dc_pingpong.patch.install, so wrapping that function makes our execute land
after ping-pong's. If ping-pong is already installed, patch immediately.
"""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

_installed = False
_lib = None


def load_library():
    global _lib
    if _lib is not None:
        return _lib
    from optimizations.dc_pingpong.patch import _nvcc
    source = Path(__file__).with_name("fused_ffn.cu")
    nvcc = _nvcc()
    if not nvcc:
        raise RuntimeError("dc_ffn_fused requires nvcc (or AFD_IPC_NVCC) at startup")
    version = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(source.read_bytes() + version).hexdigest()[:20]
    directory = Path(tempfile.gettempdir()) / f"afd-dc-ffn-fused-{os.getuid()}" / digest
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / "fused_ffn.so"
    with (directory / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            temporary = directory / f"fused_ffn-{os.getpid()}.so"
            subprocess.run([nvcc, str(source), "-o", str(temporary), "--shared",
                            "--cudart=static", "-Xcompiler=-fPIC", "-std=c++17", "-O3",
                            "-gencode=arch=compute_80,code=sm_80",
                            "-gencode=arch=compute_80,code=compute_80"], check=True)
            temporary.replace(library)
    lib = ctypes.CDLL(str(library))
    U = ctypes.c_uint64
    lib.ff_silu_mul_quant.argtypes = [U] * 7
    lib.ff_silu_mul_quant.restype = ctypes.c_int
    lib.ff_silu_mul.argtypes = [U] * 6
    lib.ff_silu_mul.restype = ctypes.c_int
    lib.ff_return_sum.argtypes = [U] * 11
    lib.ff_return_sum.restype = ctypes.c_int
    lib.ff_error.argtypes = [ctypes.c_int]
    lib.ff_error.restype = ctypes.c_char_p
    _lib = lib
    return lib


def _call(name, *args):
    import torch
    lib = load_library()
    args = [x.data_ptr() if isinstance(x, torch.Tensor) else int(x) for x in args]
    code = getattr(lib, f"ff_{name}")(*args, torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"dc_ffn_fused CUDA: {lib.ff_error(code).decode()}")


def expert_pass(x, w13, w2, qc, topk_weights, topk_ids, num_experts, expert_map):
    """GEMM1 + fused activation (+ int8 quant when qc is given) + GEMM2; returns
    cache3 [M, k, H] bf16 (router weights applied, only local slots valid).
    Mirrors fused_experts_impl. qc: int8 W8A8 quant config, or None for bf16."""
    import torch
    import triton.language as tl
    from vllm.model_executor.layers.fused_moe import fused_moe as fm
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
    M, H = x.shape
    k = topk_ids.shape[1]
    N = w13.shape[1]
    I = N // 2
    int8 = qc is not None
    config = fm.try_get_optimal_moe_config(
        w13.size(), w2.size(), k,
        fm._get_config_dtype_str(use_fp8_w8a8=False, use_int8_w8a16=False,
                                 use_int4_w4a16=False, dtype=x.dtype), M)
    cache1 = torch.empty((M, k, N), device=x.device, dtype=x.dtype)
    cache3 = torch.empty((M, k, H), device=x.device, dtype=x.dtype)
    sorted_ids, expert_ids, padded = fm._prepare_expert_assignment(
        topk_ids, config, M, k, num_experts, expert_map, ignore_invalid_experts=True)
    common = dict(config=config, compute_type=tl.bfloat16, use_fp8_w8a8=False,
                  use_int8_w8a8=int8, use_int8_w8a16=False, use_int4_w4a16=False,
                  per_channel_quant=int8, block_shape=None)
    if int8:
        a1, s1 = moe_kernel_quantize_input(A=x, A_scale=None, quant_dtype=torch.int8,
                                           per_act_token_quant=True, block_shape=None)
        a2 = torch.empty((M * k, I), device=x.device, dtype=torch.int8)
        s2 = torch.empty((M * k, 1), device=x.device, dtype=torch.float32)
        b1, b2 = qc.w1_scale, qc.w2_scale
    else:
        a1, s1 = x, None
        a2, s2 = torch.empty((M * k, I), device=x.device, dtype=x.dtype), None
        b1 = b2 = None
    fm.dispatch_fused_moe_kernel(a1, w13, cache1, s1, b1, None, topk_weights,
                                 sorted_ids, expert_ids, padded, False, k, **common)
    if int8:
        _call("silu_mul_quant", cache1, topk_ids, a2, s2, M * k, I)
    else:
        _call("silu_mul", cache1, topk_ids, a2, M * k, I)
    fm.dispatch_fused_moe_kernel(a2, w2, cache3, s2, b2, None, topk_weights,
                                 sorted_ids, expert_ids, padded, True, 1, **common)
    return cache3


def patch_execute(T):
    import torch
    try:
        from optimizations.dc_int8_experts import patch as int8
    except ImportError:
        int8 = None
    previous = T.execute
    seen = {}

    def execute(self, payload, weights):
        if not getattr(self, "pp_split", False):
            return previous(self, payload, weights)
        entry = int8._int8.get((weights.w13.data_ptr(), weights.w2.data_ptr())) if int8 else None
        q13, q2, qc = entry if entry is not None else (weights.w13, weights.w2, None)
        c, L = self.c, self.layout
        if payload.context.states is not self.pending:
            raise RuntimeError("dc_ffn_fused expert payload belongs to another round")
        if weights.num_experts not in self.identity:
            self.identity[weights.num_experts] = torch.arange(
                weights.num_experts, dtype=torch.int32, device=c.device)
        expert_map = self.identity[weights.num_experts]
        slot = self.slot()
        view = self.views[slot]
        hidden, ids, wts = payload.hidden_states, self.pending.local_ids, self.pending.weights
        if ids.dtype != torch.int32 or not ids.is_contiguous():
            raise RuntimeError("dc_ffn_fused expects contiguous int32 local expert ids")
        stats = getattr(self, "pp_stats", None)
        output = None
        for i, (offset, bound) in enumerate(zip(self.offsets, self.bounds)):
            rows = slice(offset, offset + bound)
            self.pcall("wait", self.pool + L.rxh, self.rx, slot, self.n, i, self.timeout,
                       view["ids"], view["weights"], c.top_k, offset, bound,
                       stats if stats is not None else 0)
            cache3 = expert_pass(hidden[rows], q13, q2, qc, wts[rows], ids[rows],
                                 weights.num_experts, expert_map)
            r = self.routes[slot][i]
            self.pcall("begin", self.pool + L.acks, self.tx, slot, self.n, i, self.timeout)
            _call("return_sum", cache3, ids[rows], c.top_k, r.rows, r.count, r.hidden,
                  r.dst_rows, r.dst_count, r.bound, c.hidden_size)
            self.pcall("publish", self.pointers, self.first, self.remote_rxh, self.me, self.m,
                       self.tx, slot, self.n, i)
            self.pcall("ack", self.pool + L.rxh, self.rx, self.pointers, self.first,
                       self.remote_acks, self.me, self.m, slot, self.n, i)
            output = cache3[:, 0]
        mode = "int8" if qc is not None else "bf16"
        if mode not in seen:
            seen[mode] = True
            print(f"dc_ffn_fused: first fused {mode} expert pass", file=sys.stderr, flush=True)
        self.pp_done = self.pending
        return output

    T.execute = execute


def install():
    global _installed
    if _installed:
        return
    _installed = True
    from optimizations.dc_pingpong import patch as pp
    if pp._installed:
        from optimizations.dc_mailbox import transport
        patch_execute(transport.MailboxTransport)
        return
    base = pp.install

    def install_then_fuse(T, line):
        already = pp._installed
        base(T, line)
        if not already:
            patch_execute(T)

    pp.install = install_then_fuse
    load_library()
