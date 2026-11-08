#!/usr/bin/env python3
"""Four-GPU NCCL all-reduce plus the baseline's 0<->2 and 1<->3 P2P pairs."""
import os
from datetime import timedelta

import torch
import torch.distributed as dist


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 4 or torch.cuda.device_count() != 4:
        raise RuntimeError("Run with torchrun --nproc-per-node=4 on a four-GPU allocation")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        reduced = torch.tensor([float(rank)], device=device, dtype=torch.bfloat16)
        dist.all_reduce(reduced)
        if reduced.item() != 6:
            raise RuntimeError(f"rank {rank}: incorrect all-reduce result")
        buf = torch.full((4096,), float(rank), device=device, dtype=torch.bfloat16)
        if rank < 2:
            dist.send(buf, dst=rank + 2)
            dist.recv(buf, src=rank + 2)
            expected = rank + 1
        else:
            dist.recv(buf, src=rank - 2)
            if not torch.all(buf == rank - 2).item():
                raise RuntimeError(f"rank {rank}: incorrect P2P input")
            buf.add_(1)
            dist.send(buf, dst=rank - 2)
            expected = rank - 1
        if not torch.all(buf == expected).item():
            raise RuntimeError(f"rank {rank}: incorrect P2P result")
        dist.barrier()
        if rank == 0:
            print("NCCL all-reduce and both Attention/FFN GPU-pair transfers passed.")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
