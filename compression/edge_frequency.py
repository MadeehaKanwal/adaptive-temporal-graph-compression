"""Binary majority-vote supersnapshots (spec section 4.3)."""
from typing import Sequence, Tuple

import torch


def majority_vote_edges(edge_indices: Sequence[torch.Tensor], num_nodes: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """edge_indices: one E_i x 2 tensor of (source, target) per snapshot, unique within a snapshot.
    Returns (idx, vals), keeping an edge iff f(e) > 0.5, with vals all 1. Direction is preserved
    because (u, v) and (v, u) are distinct keys."""
    K = len(edge_indices)
    if K < 2:
        raise ValueError("majority vote needs at least two snapshots; a singleton stays unchanged")
    keys = torch.cat([e[:, 0].long() * num_nodes + e[:, 1].long() for e in edge_indices])
    unique, counts = keys.unique(return_counts=True)
    kept = unique[counts.double() / K > 0.5]
    idx = torch.stack([kept // num_nodes, kept % num_nodes], dim=1)
    return idx, torch.ones(idx.size(0), dtype=torch.long)
