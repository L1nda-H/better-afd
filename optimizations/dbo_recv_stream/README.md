# dbo_recv_stream: Attention receives on a side stream (DBO across nodes)

## What it changes
Attention side of `P2pNcclAFDConnector` only. The FFN is not changed.
- `send_attn_output` records an event after each ubatch's sends.
- `recv_ffn_output` posts the receive on a side stream. The side stream waits
  only for that event, meaning only that ubatch's own send. The compute stream
  then waits for the receive.

`apply()` appends an install call to `afd_plugin/connectors/gpu/p2p.py` in the
runtime copy. `patch.install()` wraps the two methods and registers the
`afd_dbo_mark_sent` / `afd_dbo_recv` custom ops. Events and the fork/join to the
side stream are capturable, so `FULL_DECODE_ONLY` CUDA graphs keep working.

## Why
With DBO, both ubatch threads issue onto one compute stream:
`send(L,u0) send(L,u1) recv(L,u0) send(L+1,u0) recv(L,u1) ...`.
The FFN answers in this order: `recv(L,u0) send(L,u0) recv(L,u1) send(L,u1)`.

A NCCL send that is too big to go eagerly completes only once the peer posts
its matching receive. Across two Slingshot nodes that happens at 8 MiB per
message. On one node it never happened in the repro.
- `send(L,u1)` blocks the Attention stream until the FFN posts `recv(L,u1)`.
- That receive comes after the FFN's `send(L,u0)`.
- That send needs Attention's `recv(L,u0)`, which is queued behind `send(L,u1)`.

The result is a deadlock. Stock `afd_dbo_2node` completed 0/2000 requests at
decode_heavy@128 (job 62390491). `scripts/nccl_dbo_order_repro.py`
(`--attn twostream`) reproduces it and the fix in isolation:
`results/nccl_dbo_order_repro*.out`. Raising `NCCL_BUFFSIZE` to 16 MiB did not help.

## Enable
```yaml
system:
  type: afd
  connector: P2pNcclAFDConnector
  optimizations: [dbo_recv_stream]
```
Systems `afd_dbo_recvstream` and `afd_dbo_recvstream_2node` in
`benchmarks/configs/multinode_ablation.yaml`.

## Limits
- When the receive cannot reuse `ref_tensor` and must allocate a new buffer,
  the side stream waits for the whole compute stream, as stock does, because
  that memory may still be in use.
- Without DBO there is one stage, so the order is the same as stock, plus one
  stream fork and join per layer.
