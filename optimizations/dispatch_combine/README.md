# Dispatch/combine

Experimental direct M:N NCCL connector for DeepSeek-V2-Lite on A100. Implementation
targets afd-plugin `39017a137d7809bd0ab7cda4a86697e2a6b7a522` and vLLM 0.30.0.

- BF16, unquantized, single node, TP1 and static EP.
- Eager or `FULL_DECODE_ONLY` CUDA graphs. Torch compilation, DBO, and
  microbatching remain disabled.
- Independent Attention/FFN DP sizes select TP1 for unequal role counts.
- Dense/shared experts execute on Attention; FFN executes routed experts only.
- In eager prefill, activations are compacted per destination. FFN expands assignments, runs
  Triton experts with top-k one, and returns locally reduced weighted partials.
- Eager ranks enter ordered count/header exchanges, including zero-token peers.
  Source counts and round identities are checked before payload reception.
- Gloo carries startup/control metadata; NCCL carries headers and tensors.
  Payload operations are grouped and ordered on the caller's CUDA stream.

For graph-enabled decode, counts come from the padded DP metadata before capture
or replay. The connector sends one padded row per source token to each FFN
destination, masks nonlocal assignments on GPU, and returns locally reduced
partials. This avoids dynamic compaction and CPU synchronization inside capture;
it increases wire traffic when many tokens have no assignments on a destination.
Eager prefill retains the compact path.

```yaml
enforce_eager: false
compilation_config:
  mode: 0
  cudagraph_mode: FULL_DECODE_ONLY
enable_dbo: false
```

The Attention metadata provider updates a CUDA real-token counter before every
execution. Captured padding masks read that counter on replay instead of freezing
the capture-time token count. The local FFN runner updates decode buffer selection
before graph replay bypasses Python forward. Both roles must use the same graph
setting. `mode: 0` disables torch.compile while retaining CUDA graph capture.

Files:

| File | Responsibility |
| --- | --- |
| `integration.py` | YAML/runtime validation and checked plugin-copy transforms |
| `model.py` | Native DeepSeek routing, scale, shared experts and combination |
| `routing.py` | Destination deduplication, expansion, reduction and restoration |
| `connector.py` | Ownership handshake, round protocol, grouped P2P and lifecycle |
| `graphs.py` | Fixed-shape decode buffers, graph-safe transfers and masked local execution |
| `runner.py` | FFN transport planning before graph replay |

Model integration adapts upstream [PR #518](https://github.com/vllm-project/afd-plugin/pull/518)
to the pinned 0.30 contracts. The implementation stays in this project; see
[the local optimization workflow](../README.md).

Run the experimental serving config and compare layer/full-model results before
trusting serving performance. GPU validation is performed manually. CPU tests
alone do not validate NCCL ordering or A100 execution.
