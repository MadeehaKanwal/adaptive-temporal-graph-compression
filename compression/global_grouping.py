"""Q75 similarity-based global grouping and weighted majority-vote supersnapshots.

Global grouping (computed once per dataset/method, before any rolling window):
  1. Every original snapshot starts as its own group.
  2. Candidate pairs (t, t+1): eligible (within one split, |P_t| > 0, finite score) and
     score >= theta (full precision). Sorted by score descending; ties by pair index t ascending.
  3. Pair t joins the group holding t and the group holding t+1 if they are distinct, in the same
     split, and the joined group has at most K_MAX original snapshots. Scores are the original
     consecutive-pair scores; nothing is recomputed after a merge.

Weighted majority vote (strict, binary existence):
  1 snapshot  -> the original coalesced graph and weights, unchanged
  2 snapshots -> edges present in both
  3 snapshots -> edges present in at least two
  weight of a kept edge = mean of its original coalesced weights over the snapshots where it exists.
Edges are directed (u, v) keys, so directions and self-loops are kept exactly as in the originals.
"""
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from compression.merging import Group

K_MAX = 3


@dataclass(frozen=True)
class MergeDecision:
    order: int        # position in the descending-score order
    t: int            # pair (t, t+1)
    score: float
    merged: bool
    reason: str       # merged | cap_exceeded
    group_after: Tuple[int, int]


def global_groups(scores: Sequence[float], eligible: Sequence[bool], theta: float,
                  snapshot_split: Sequence[str], k_max: int = K_MAX, accept=None):
    """Returns (chronological list of Group, list of MergeDecision).

    accept: optional callable(start, end) -> bool, asked for every candidate join that already passed
    the threshold, eligibility, adjacency, split and size checks. False rejects the join (reason
    'accept_rejected'); the groups stay as they were and the next candidate in the SAME ranking is
    processed. Method B passes majority_nonempty here. None (default) = unchanged behaviour."""
    T = len(snapshot_split)
    scores = np.asarray(scores, dtype=np.float64)
    eligible = np.asarray(eligible, dtype=bool)
    if len(scores) != T - 1 or len(eligible) != T - 1:
        raise ValueError("expected one score and one eligibility flag per consecutive pair")
    start = list(range(T))   # start[t] / end[t]: bounds of the group holding t (valid at group ends)
    end = list(range(T))
    owner = list(range(T))   # owner[t] = start index of t's group

    cand = [t for t in range(T - 1) if eligible[t] and np.isfinite(scores[t]) and scores[t] >= theta]
    cand.sort(key=lambda t: (-scores[t], t))
    log: List[MergeDecision] = []
    for i, t in enumerate(cand):
        if snapshot_split[t] != snapshot_split[t + 1]:
            raise AssertionError(f"eligible pair {t} crosses a split boundary")
        a, b = owner[t], owner[t + 1]
        if a == b:
            raise AssertionError("contiguous groups can only be joined by their own pair")
        a_end, b_start, b_end = end[a], b, end[b]
        if a_end != t or b_start != t + 1:
            raise AssertionError("groups are not adjacent at the pair")
        size = b_end - a + 1
        if size <= k_max and accept is not None and not accept(a, b_end):
            log.append(MergeDecision(i, t, float(scores[t]), False, "accept_rejected", (a, b_end)))
        elif size <= k_max:
            for v in range(a, b_end + 1):
                owner[v] = a
            end[a] = b_end
            log.append(MergeDecision(i, t, float(scores[t]), True, "merged", (a, b_end)))
        else:
            log.append(MergeDecision(i, t, float(scores[t]), False, "cap_exceeded", (a, b_end)))
    groups = sorted({(owner[t], end[owner[t]]) for t in range(T)})
    return [Group(s, e) for s, e in groups], log


def validate_groups(groups: Sequence[Group], snapshot_split: Sequence[str], k_max: int = K_MAX) -> None:
    covered = [t for g in groups for t in range(g.start, g.end + 1)]
    if covered != list(range(len(snapshot_split))):
        raise AssertionError("groups must partition the timeline in order")
    for g in groups:
        if not 1 <= g.size <= k_max:
            raise AssertionError(f"group {g} has size {g.size}")
        if len({snapshot_split[t] for t in range(g.start, g.end + 1)}) != 1:
            raise AssertionError(f"group {g} crosses a split boundary")


def edge_keys(idx: torch.Tensor, num_nodes: int) -> torch.Tensor:
    return idx[:, 0].long() * num_nodes + idx[:, 1].long()


def weighted_majority_vote(adjs: Sequence[Dict], num_nodes: int) -> Dict:
    """adjs: original coalesced adjacencies {'idx': E x 2, 'vals': E} (keys unique within each).
    Returns {'idx', 'vals'} of the supersnapshot, sorted by (source, target)."""
    K = len(adjs)
    if K == 1:
        return {"idx": adjs[0]["idx"], "vals": adjs[0]["vals"]}
    if not 2 <= K <= K_MAX:
        raise ValueError(f"supersnapshot of {K} snapshots")
    for a in adjs:
        k = edge_keys(a["idx"], num_nodes)
        if k.unique().numel() != k.numel():
            raise ValueError("adjacency is not coalesced")
    keys = torch.cat([edge_keys(a["idx"], num_nodes) for a in adjs])
    vals = torch.cat([a["vals"].double() for a in adjs])
    uniq, inv = keys.unique(return_inverse=True)
    counts = torch.bincount(inv, minlength=uniq.numel())
    sums = torch.zeros(uniq.numel(), dtype=torch.float64).index_add_(0, inv, vals)
    keep = 2 * counts > K   # strict majority: f(e) > 0.5
    kept = uniq[keep]
    idx = torch.stack([kept // num_nodes, kept % num_nodes], dim=1)
    w = (sums[keep] / counts[keep]).to(adjs[0]["vals"].dtype)
    return {"idx": idx, "vals": w}


# --------------------------------------------------------------------------------------------
# Reconstruction methods B / C / D (all from ORIGINAL coalesced, unnormalized weighted graphs).
#   B  filtered strict majority: weighted_majority_vote (the filter lives in the grouping / window
#      fallback, not here)
#   C  union, weight = mean over the snapshots where the edge is present
#   D  union (same edge identities as C), weight = sum over snapshots / |B| (absent = 0)
# --------------------------------------------------------------------------------------------
METHODS = ("B", "C", "D")


def _union(adjs: Sequence[Dict], num_nodes: int):
    for a in adjs:
        k = edge_keys(a["idx"], num_nodes)
        if k.unique().numel() != k.numel():
            raise ValueError("adjacency is not coalesced")
    keys = torch.cat([edge_keys(a["idx"], num_nodes) for a in adjs])
    vals = torch.cat([a["vals"].double() for a in adjs])
    uniq, inv = keys.unique(return_inverse=True)
    counts = torch.bincount(inv, minlength=uniq.numel())
    sums = torch.zeros(uniq.numel(), dtype=torch.float64).index_add_(0, inv, vals)
    idx = torch.stack([uniq // num_nodes, uniq % num_nodes], dim=1)
    return idx, sums, counts


def union_mean_present(adjs: Sequence[Dict], num_nodes: int) -> Dict:
    if len(adjs) == 1:
        return {"idx": adjs[0]["idx"], "vals": adjs[0]["vals"]}
    idx, sums, counts = _union(adjs, num_nodes)
    return {"idx": idx, "vals": (sums / counts).to(adjs[0]["vals"].dtype)}


def union_time_average(adjs: Sequence[Dict], num_nodes: int) -> Dict:
    if len(adjs) == 1:
        return {"idx": adjs[0]["idx"], "vals": adjs[0]["vals"]}
    idx, sums, _ = _union(adjs, num_nodes)
    return {"idx": idx, "vals": (sums / len(adjs)).to(adjs[0]["vals"].dtype)}


def reconstruct(adjs: Sequence[Dict], num_nodes: int, method: str) -> Dict:
    if not 1 <= len(adjs) <= K_MAX:
        raise ValueError(f"reconstruction of {len(adjs)} snapshots")
    if method == "B":
        return weighted_majority_vote(adjs, num_nodes)
    if method == "C":
        return union_mean_present(adjs, num_nodes)
    if method == "D":
        return union_time_average(adjs, num_nodes)
    raise ValueError(f"unknown reconstruction method {method!r}")


def majority_nonempty(adjs: Sequence[Dict], num_nodes: int) -> bool:
    """True if the strict-majority edge set has at least one OBSERVED edge (data self-loops count;
    the identity added later by normalize_adj is not part of the adjacency here)."""
    return weighted_majority_vote(adjs, num_nodes)["idx"].size(0) > 0
