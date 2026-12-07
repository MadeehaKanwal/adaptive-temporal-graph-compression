"""Causal left-to-right temporal segmentation (spec section 4.2)."""
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

K_MAX = 3


@dataclass(frozen=True)
class Group:
    start: int   # first original snapshot index, inclusive
    end: int     # last original snapshot index, inclusive

    @property
    def size(self) -> int:
        return self.end - self.start + 1


def eligible_pairs(divergence: Sequence[float], theta: float) -> np.ndarray:
    """eligible[t] says (S_t, S_t+1) may merge. NaN (undefined divergence) is never eligible."""
    d = np.asarray(divergence, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(d, nan=np.inf) <= theta


def segment(eligible: Sequence[bool], num_snapshots: int, k_max: int = K_MAX) -> List[Group]:
    """Greedy chronological segmentation. Only consecutive snapshots merge, a group never spans a
    non-eligible pair, and each decision reads only the pair that would extend the current group."""
    if len(eligible) != num_snapshots - 1:
        raise ValueError("expected one eligibility flag per consecutive pair")
    if not 1 <= k_max <= K_MAX:
        raise ValueError(f"k_max must be in [1, {K_MAX}]")
    groups, t = [], 0
    while t < num_snapshots:
        end = t
        while end - t + 1 < k_max and end + 1 < num_snapshots and eligible[end]:
            end += 1
        groups.append(Group(t, end))
        t = end + 1
    return groups


def segmentation_stats(groups: Sequence[Group]) -> dict:
    n_orig = sum(g.size for g in groups)
    return {
        "original_snapshots": n_orig,
        "compressed_groups": len(groups),
        "global_compression_pct": 100.0 * (1 - len(groups) / n_orig),
        "groups_size_1": sum(g.size == 1 for g in groups),
        "groups_size_2": sum(g.size == 2 for g in groups),
        "groups_size_3": sum(g.size == 3 for g in groups),
    }
