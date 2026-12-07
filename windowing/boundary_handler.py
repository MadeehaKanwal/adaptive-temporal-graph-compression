"""Boundary-safe history construction (spec section 5).

CAUSAL CLOSURE RULE (deviation from the section 5.3 pseudocode, required by section 5.4).
Segmentation is greedy, so a group of size < K_MAX that ends exactly at window_end exists in that
form only because the pair (window_end, window_end + 1) was NOT eligible. That pair involves the
target. If it had been eligible the same group would extend past the window and fall back to
originals (Example A). Using the supersnapshot would therefore make the input depend on the target.
Such a group is treated as unresolved and falls back to originals, the same result as Example A.
A group of size K_MAX is closed by the cap, needs nothing beyond its own pairs, and is kept.
"""
from dataclasses import dataclass
from typing import List, Sequence

from compression.merging import Group, K_MAX

SUPER, ORIGINAL = "super", "original"


@dataclass(frozen=True)
class HistoryItem:
    kind: str    # SUPER or ORIGINAL
    start: int
    end: int
    reason: str  # contained | singleton | right_boundary | left_boundary | unresolved_closure


def build_compressed_history(groups: Sequence[Group], window_start: int, window_end: int,
                             k_max: int = K_MAX, strict_causal: bool = True) -> List[HistoryItem]:
    """History covering [window_start, window_end] inclusive. `groups` must be chronological.
    strict_causal=False reproduces the literal pseudocode and exists only so that a test can
    demonstrate its leak; no experiment uses it."""
    if window_start > window_end or window_start < 0:
        raise ValueError("invalid window")
    history: List[HistoryItem] = []
    for g in groups:
        if g.end < window_start or g.start > window_end:
            continue
        contained = g.start >= window_start and g.end <= window_end
        if contained and g.size == 1:
            history.append(HistoryItem(ORIGINAL, g.start, g.end, "singleton"))
        elif contained and not (strict_causal and g.end == window_end and g.size < k_max):
            history.append(HistoryItem(SUPER, g.start, g.end, "contained"))
        else:
            if contained:
                reason = "unresolved_closure"
            else:
                reason = "right_boundary" if g.end > window_end else "left_boundary"
            for t in range(max(g.start, window_start), min(g.end, window_end) + 1):
                history.append(HistoryItem(ORIGINAL, t, t, reason))
    validate_history(history, window_start, window_end)
    return history


def validate_history(history: Sequence[HistoryItem], window_start: int, window_end: int) -> None:
    """Each original index in the window is covered exactly once, in order, with nothing else."""
    covered = [t for item in history for t in range(item.start, item.end + 1)]
    if covered != list(range(window_start, window_end + 1)):
        raise AssertionError(f"history {covered} does not cover [{window_start}, {window_end}]")
