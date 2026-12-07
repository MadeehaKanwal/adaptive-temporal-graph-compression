"""Rolling-window histories from precomputed global groups (Q75 compression).

For sample idx (link_pred_tasker.get_sample indexing) the window is the original snapshots
[idx - num_hist_steps, idx]; the target is the original snapshot idx + 1 (never compressed).
Each global group that intersects the window is trimmed to its in-window members:
  1 member  -> that original snapshot unchanged
  2 members -> supersnapshot rebuilt from those two original graphs
  3 members -> supersnapshot rebuilt from those three original graphs
No snapshot outside the window is used, shortened histories are not refilled, and no greedy
merging happens inside windows. The same rule applies to training, validation and test samples.
"""
from typing import Dict, List, Sequence

from compression.global_grouping import weighted_majority_vote
from compression.merging import Group
from models.trainer import HistoryBank
from windowing.boundary_handler import ORIGINAL, SUPER, HistoryItem, validate_history
from windowing.rolling_windows import window_for


def trimmed_history(groups: Sequence[Group], window_start: int, window_end: int) -> List[HistoryItem]:
    if window_start < 0 or window_start > window_end:
        raise ValueError("invalid window")
    history = []
    for g in groups:
        if g.end < window_start or g.start > window_end:
            continue
        s, e = max(g.start, window_start), min(g.end, window_end)
        trimmed = (s, e) != (g.start, g.end)
        if s == e:
            reason = "trimmed_to_1" if trimmed else "singleton"
            history.append(HistoryItem(ORIGINAL, s, e, reason))
        else:
            reason = f"trimmed_to_{e - s + 1}" if trimmed else "contained"
            history.append(HistoryItem(SUPER, s, e, reason))
    validate_history(history, window_start, window_end)
    return history


def all_histories(groups: Sequence[Group], splits, num_hist_steps: int) -> Dict[int, List[HistoryItem]]:
    """{idx: history} for every training, validation and test sample."""
    out = {}
    for sp in (splits.train, splits.dev, splits.test):
        for idx in sp:
            out[idx] = trimmed_history(groups, *window_for(idx, num_hist_steps))
    return out


def supersnapshot_adj(store, start: int, end: int) -> Dict:
    """Weighted majority vote over the ORIGINAL coalesced graphs start..end (unnormalized)."""
    return weighted_majority_vote([store.weighted[t] for t in range(start, end + 1)], store.num_nodes)


def prepared_input(store, item: HistoryItem):
    """Normalized adjacency, 1-hot degree features and node mask, exactly as SnapshotStore prepares
    an original snapshot (tu.normalize_adj on the unnormalized weighted adjacency)."""
    if item.kind == ORIGINAL:
        return store.original_input(item.start)
    return store._prepare(supersnapshot_adj(store, item.start, item.end))


class WeightedHistoryBank(HistoryBank):
    """Drop-in for models.trainer.HistoryBank: SUPER items become weighted supersnapshots."""

    def get(self, item):
        key = (item.kind, item.start, item.end)
        if key not in self.cache:
            self.cache[key] = prepared_input(self.store, item).to(self.device)
        return self.cache[key]
