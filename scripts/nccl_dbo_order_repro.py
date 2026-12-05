"""Reproduce the AFD DBO + P2pNcclAFDConnector cross-node hang in isolation.

Two ranks, two PyNcclCommunicators on one group (as the connector builds
a2e/e2a), one CUDA stream each. Rank 1 ("attention") issues sends/recvs in the
order vLLM's two DBO ubatch threads put them on their shared compute stream:

    send(0,u0) send(0,u1) recv(0,u0) send(1,u0) recv(0,u1) send(1,u1) recv(1,u0) ...

Rank 0 ("FFN") follows ffn_model_runner._ffn_forward:

    stock:  recv(L,u0) send(L,u0) recv(L,u1) send(L,u1) ...
    paired: recv(0,u0), then each send grouped with the next recv in one NCCL
            group, so the FFN never blocks on a send before posting the recv
            Attention is waiting behind.

Usage (one process per rank, e.g. srun -n2):
    python nccl_dbo_order_repro.py --mode stock --mib 1 --layers 26
Prints OK or HANG; exits 3 on a hang (watchdog), so run each size separately.
"""

import argparse
import os
import time

import torch
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.utils import StatelessProcessGroup


def attention_ops(layers):
    ops = [("send", 0, 0)]
    for layer in range(layers):
        if layer > 0:
            ops.append(("recv", layer - 1, 1))
        ops += [("send", layer, 1), ("recv", layer, 0)]
        if layer + 1 < layers:
            ops.append(("send", layer + 1, 0))
    ops.append(("recv", layers - 1, 1))
    return [[op] for op in ops]


def ffn_ops(layers, mode):
    stages = [(layer, ub) for layer in range(layers) for ub in (0, 1)]
    if mode == "stock":
        return [[(kind, *stage)] for stage in stages for kind in ("recv", "send")]
    groups = [[("recv", *stages[0])]]
    for i, stage in enumerate(stages):
        group = [("send", *stage)]
        if i + 1 < len(stages):
            group.append(("recv", *stages[i + 1]))
        groups.append(group)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stock", "paired"], default="stock")
    parser.add_argument("--attn", choices=["stock", "twostream"], default="stock",
                        help="twostream: Attention recvs on their own stream, each waiting only "
                             "on its ubatch's send (candidate fix)")
    parser.add_argument("--mib", type=float, required=True, help="bytes per ubatch message, MiB")
    parser.add_argument("--layers", type=int, default=26)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    rank = int(os.environ["SLURM_PROCID"])
    host = os.environ["REPRO_MASTER"]
    torch.cuda.set_device(int(os.environ.get("SLURM_LOCALID", "0")))
    device = torch.device("cuda", torch.cuda.current_device())
    group = StatelessProcessGroup.create(host=host, port=int(os.environ.get("REPRO_PORT", "29611")),
                                         rank=rank, world_size=2)
    a2e = PyNcclCommunicator(group, device=device)
    e2a = PyNcclCommunicator(group, device=device)
    peer = 1 - rank
    numel = int(args.mib * 2**20) // 2
    buf = {(kind, ub): torch.ones(numel, dtype=torch.bfloat16, device=device)
           for kind in ("send", "recv") for ub in (0, 1)}
    # Attention sends on a2e and receives on e2a; FFN the reverse.
    comm = {("send", 1): a2e, ("recv", 1): e2a, ("send", 0): e2a, ("recv", 0): a2e}
    plan = attention_ops(args.layers) if rank == 1 else ffn_ops(args.layers, args.mode)
    stream = torch.cuda.Stream()
    recv_stream = torch.cuda.Stream() if (rank == 1 and args.attn == "twostream") else stream
    recv_done, sent = {}, {}
    torch.cuda.synchronize()

    start = time.time()
    with torch.cuda.stream(stream):
        for _ in range(args.steps):
            for group_ops in plan:
                if len(group_ops) > 1:
                    a2e.group_start()
                for kind, _layer, ub in group_ops:
                    c = comm[(kind, rank)]
                    if kind == "send":
                        if ub in recv_done:  # this ubatch's next layer needs its last recv
                            stream.wait_event(recv_done.pop(ub))
                        c.send(buf[("send", ub)], peer, stream=stream)
                        sent[ub] = torch.cuda.Event()
                        sent[ub].record(stream)
                    else:
                        if recv_stream is not stream:
                            recv_stream.wait_event(sent[ub])
                        c.recv(buf[("recv", ub)], peer, stream=recv_stream)
                        if recv_stream is not stream:
                            recv_done[ub] = torch.cuda.Event()
                            recv_done[ub].record(recv_stream)
                if len(group_ops) > 1:
                    a2e.group_end()
        for event in recv_done.values():
            stream.wait_event(event)
        done = torch.cuda.Event()
        done.record(stream)
    while not done.query():
        if time.time() - start > args.timeout:
            print(f"HANG rank={rank} attn={args.attn} mode={args.mode} mib={args.mib}", flush=True)
            os._exit(3)
        time.sleep(0.01)
    print(f"OK rank={rank} attn={args.attn} mode={args.mode} mib={args.mib} {time.time() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
