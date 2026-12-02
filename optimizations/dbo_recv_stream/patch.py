"""Runtime patch: Attention receives each ubatch's FFN output on a side stream.

With DBO, both ubatch threads issue onto one compute stream, in the order
    send(L,u0) send(L,u1) recv(L,u0) send(L+1,u0) recv(L,u1) ...
while the FFN answers in order recv(L,u0) send(L,u0) recv(L,u1) ... A NCCL send
completes only once the peer posts its matching receive. Above NCCL's eager
size (8 MiB per message across nodes on Slingshot, never on one node),
send(L,u1) blocks the Attention stream until the FFN posts recv(L,u1), which
comes after the FFN's send(L,u0), which waits for Attention's recv(L,u0) --
queued behind send(L,u1). Deadlock: afd_dbo_2node at decode_heavy@128 got
0/2000 requests through (job 62390491); scripts/nccl_dbo_order_repro.py
reproduces it in isolation and shows the fix ("twostream").

The fix: recv(L,u) runs on a side stream that waits only for send(L,u), not for
everything on the compute stream, then the compute stream waits for the recv.
NCCL ops, events and the fork/join are all capturable, so FULL_DECODE_ONLY
graphs keep working. The FFN side is unchanged.

When the receive would allocate a fresh buffer (ref_tensor shape mismatch),
the side stream waits on the whole compute stream instead, because a freshly
allocated block may still be in use by work issued after the send.
"""
import torch
from vllm.utils.torch_utils import direct_register_custom_op

_sent = {}  # stage -> event recorded after that stage's sends
_side = {}  # device index -> side stream
_installed = False


def _side_stream(device):
    stream = _side.get(device.index)
    if stream is None:
        stream = _side[device.index] = torch.cuda.Stream(device)
    return stream


def _register_ops(communicators):
    def mark_sent(tensor: torch.Tensor, stage: int) -> None:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(tensor.device))
        _sent[stage] = event

    def mark_sent_fake(tensor: torch.Tensor, stage: int) -> None:
        pass

    def recv(out: torch.Tensor, src: int, comm_id: int, stage: int, reused: bool) -> None:
        communicator = communicators.get(comm_id)
        if communicator is None:
            raise RuntimeError(f"AFD communicator id {comm_id} is not registered")
        current = torch.cuda.current_stream(out.device)
        side = _side_stream(out.device)
        sent = _sent.pop(stage, None)
        if sent is None or not reused:
            side.wait_stream(current)
        else:
            side.wait_event(sent)
        communicator.recv(out, src, stream=side)
        done = torch.cuda.Event()
        done.record(side)
        current.wait_event(done)

    def recv_fake(out: torch.Tensor, src: int, comm_id: int, stage: int, reused: bool) -> None:
        pass

    if not hasattr(torch.ops.vllm, "afd_dbo_mark_sent"):
        direct_register_custom_op(op_name="afd_dbo_mark_sent", op_func=mark_sent,
                                  mutates_args=["tensor"], fake_impl=mark_sent_fake)
    if not hasattr(torch.ops.vllm, "afd_dbo_recv"):
        direct_register_custom_op(op_name="afd_dbo_recv", op_func=recv,
                                  mutates_args=["out"], fake_impl=recv_fake)


def install(module):
    """Wrap ``module.P2pNcclAFDConnector`` (the runtime copy's p2p module)."""
    global _installed
    if _installed:
        return
    cls = module.P2pNcclAFDConnector
    _register_ops(module._AFD_COMMUNICATORS)
    original_send = cls.send_attn_output
    original_recv = cls.recv_ffn_output

    def active(self):
        group = self.e2a_group
        return group is not None and group.world_size > 1 and self.e2a_comm_id is not None

    def send_attn_output(self, hidden_states, context, **kwargs):
        original_send(self, hidden_states, context, **kwargs)
        if active(self):
            torch.ops.vllm.afd_dbo_mark_sent(hidden_states, int(context.metadata.stage_idx))

    def recv_ffn_output(self, ref_tensor, ubatch_idx=0, **kwargs):
        if not active(self):
            return original_recv(self, ref_tensor, ubatch_idx, **kwargs)
        out = module._recv_buffer(self.tensor_metadata_list[ubatch_idx], ref_tensor)
        torch.ops.vllm.afd_dbo_recv(out, 0, self.e2a_comm_id, int(ubatch_idx),
                                    out is ref_tensor)
        return out

    send_attn_output.__doc__ = original_send.__doc__
    recv_ffn_output.__doc__ = original_recv.__doc__
    cls.send_attn_output = send_attn_output
    cls.recv_ffn_output = recv_ffn_output
    _installed = True
