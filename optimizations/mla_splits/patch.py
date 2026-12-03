"""Runtime patch: choose TRITON_MLA's num_kv_splits by decode batch size.

vLLM picks num_kv_splits = next_pow2(max_seq_len / 512) in
vllm/v1/attention/backends/mla/triton_mla.py. CUDA graphs are captured with
max_seq_len = max_model_len, so every graph-replayed decode step uses the same
count (8 at max_model_len 4096) whatever the batch. The batch size is known at
capture, so this picks the count from SPLITS_BY_BATCH instead.

Installed from the AFD plugin's register_afd() (a vllm.general_plugins entry
point), so it runs in every vLLM process, colocated and AFD alike.
"""
import functools
import math
import threading

from optimizations.mla_splits import SPLITS_BY_BATCH

_state = threading.local()  # batch of the forward_mqa call in flight
_reserved = None  # (batch x splits) budget of the reserved attn-logits workspace
_installed = False


def splits_for(batch, reserved_batch):
    keys = sorted(SPLITS_BY_BATCH)
    key = min(keys, key=lambda k: abs(math.log2(k) - math.log2(max(1, batch))))
    splits = SPLITS_BY_BATCH[key]
    # Never exceed the attn-logits workspace vLLM reserved before capture
    # (reserved_batch rows x the default split count at max_model_len).
    while splits > 1 and batch * splits > reserved_batch:
        splits //= 2
    return splits


def install():
    global _installed
    if _installed:
        return
    from vllm import envs
    from vllm.logger import init_logger
    from vllm.v1.attention.backends.mla import triton_mla as tm

    logger = init_logger("vllm.mla_splits")
    _logged = set()

    original_compute = tm._compute_num_kv_splits
    original_forward = tm.TritonMLAImpl.forward_mqa
    original_reserve = tm.TritonMLAMetadataBuilder._reserve_attn_logits_workspace

    def compute(max_seq_len, sm_count):
        batch = getattr(_state, "batch", None)
        default = original_compute(max_seq_len, sm_count)
        if batch is None or envs.VLLM_BATCH_INVARIANT:
            return default
        if _reserved is None:  # workspace not sized through the builder (e.g. tests)
            return default
        splits = splits_for(batch, _reserved)
        if batch not in _logged:  # once per batch size, i.e. per captured graph
            _logged.add(batch)
            logger.info("mla_splits: decode batch %d -> %d KV splits (vLLM default %d)",
                        batch, splits, default)
        return splits

    @functools.wraps(original_forward)
    def forward_mqa(self, q, *args, **kwargs):
        _state.batch = (q[0] if isinstance(q, tuple) else q).shape[0]
        try:
            return original_forward(self, q, *args, **kwargs)
        finally:
            _state.batch = None

    @functools.wraps(original_reserve)
    def reserve(self):
        global _reserved
        original_reserve(self)
        rows = self.vllm_config.scheduler_config.max_num_seqs
        if (getattr(self, "non_causal_multi_token_decode", False)
                or getattr(self, "spec_multi_token_decode", False)):  # spec_ngram/mla_graphs.py
            rows *= self.reorder_batch_threshold
        default = original_compute(self.model_config.max_model_len,
                                   tm.current_platform.num_compute_units())
        # Budget in (batch x splits) units that fits the reserved workspace.
        _reserved = rows * default

    tm._compute_num_kv_splits = compute
    tm.TritonMLAImpl.forward_mqa = forward_mqa
    tm.TritonMLAMetadataBuilder._reserve_attn_logits_workspace = reserve
    _installed = True
    logger.info("mla_splits: installed batch-aware TRITON_MLA split count")
