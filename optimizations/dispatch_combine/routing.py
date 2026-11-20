"""Destination packing and local expansion; no distributed runtime imports."""
from dataclasses import dataclass

import torch


@dataclass
class PackedTokens:
    source_rows: torch.Tensor
    hidden: torch.Tensor
    expert_ids: torch.Tensor
    weights: torch.Tensor


def pack_destination(hidden, topk_ids, topk_weights, local_slots):
    """One wire row per token, even if several choices belong to this FFN.

    local_slots maps global expert IDs to destination-local slots, or -1.
    Padding choices use global ID -1 and never reach a destination.
    """
    valid = topk_ids >= 0
    slots = local_slots[topk_ids.clamp_min(0).long()]
    slots = torch.where(valid, slots, -1)
    rows = (slots >= 0).any(dim=1).nonzero(as_tuple=True)[0]
    ids = slots[rows].to(torch.int64).contiguous()
    return PackedTokens(rows, hidden[rows].contiguous(), ids,
                        topk_weights[rows].float().contiguous())


def expand_assignments(expert_ids, weights):
    """Group valid local assignments by expert, retaining wire-row identity."""
    rows, choices = (expert_ids >= 0).nonzero(as_tuple=True)
    ids = expert_ids[rows, choices]
    order = torch.argsort(ids, stable=True)
    return rows[order], ids[order], weights[rows[order], choices[order]]


def reduce_rows(outputs, source_rows, num_tokens):
    """Sum weighted expert rows locally in FP32; return BF16 wire partials."""
    result = torch.zeros((num_tokens, outputs.shape[1]), dtype=torch.float32,
                         device=outputs.device)
    result.index_add_(0, source_rows, outputs.float())
    return result.to(torch.bfloat16)


def restore_partials(partials, source_rows, ref_tensor):
    result = torch.zeros(ref_tensor.shape, dtype=torch.float32, device=ref_tensor.device)
    for partial, rows in zip(partials, source_rows):
        result.index_add_(0, rows, partial.float())
    ref_tensor.copy_(result)
    return ref_tensor
