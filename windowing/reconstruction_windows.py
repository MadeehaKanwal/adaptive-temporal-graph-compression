"""Rolling-window histories for reconstruction methods B / C / D.

Order: global grouping -> preconstruct complete supersnapshots -> rolling windows -> rebuild only
boundary-clipped groups. For sample idx the window is [idx - num_hist_steps, idx] (get_sample
indexing); the target idx + 1 is always the original snapshot.

Per global group g intersecting the window:
  g inside the window, size 1        -> original snapshot            reason 'singleton'
  g inside the window, size 2 or 3   -> the PRECONSTRUCTED complete supersnapshot   'complete'
  g clipped, 1 member in the window  -> that original snapshot       'clipped_to_1'
  g clipped, 2 members in the window -> rebuilt from those 2 ORIGINAL snapshots      'clipped_to_2'
  Method B only: a clipped 2-member part whose strict majority is empty is replaced by its two
  original snapshots, separately                                    'B_fallback_empty'
No new similarity merging happens inside windows.
"""
from typing import Dict, List, Sequence

import torch

from compression.global_grouping import majority_nonempty, reconstruct
from compression.merging import Group
from data.snapshots import GraphInput
from original import taskers_utils as tu
from original import utils as u
from models.trainer import HistoryBank
from windowing.boundary_handler import ORIGINAL, SUPER, HistoryItem, validate_history
from windowing.rolling_windows import window_for


class SupersnapshotStore:
    """Unnormalized reconstructed adjacencies of one (groups, method): complete groups are built once
    up front; clipped parts are built on demand from the original in-window snapshots."""

    def __init__(self, store, groups: Sequence[Group], method: str):
        self.store, self.method = store, method
        self.groups = list(groups)
        self.n_complete_builds = self.n_clipped_builds = 0
        self.complete: Dict[tuple, Dict] = {}
        for g in self.groups:
            if g.size > 1:
                self.complete[(g.start, g.end)] = self._build(g.start, g.end)
                self.n_complete_builds += 1
        self.clipped: Dict[tuple, Dict] = {}

    def _originals(self, s, e):
        return [self.store.weighted[t] for t in range(s, e + 1)]

    def _build(self, s, e):
        return reconstruct(self._originals(s, e), self.store.num_nodes, self.method)

    def clipped_adj(self, s, e):
        if (s, e) in self.complete:
            raise AssertionError("a clipped part can never equal a complete group")
        if (s, e) not in self.clipped:
            self.clipped[(s, e)] = self._build(s, e)
            self.n_clipped_builds += 1
        return self.clipped[(s, e)]

    def clipped_majority_nonempty(self, s, e) -> bool:
        return majority_nonempty(self._originals(s, e), self.store.num_nodes)

    def adj(self, item: HistoryItem) -> Dict:
        if item.kind == ORIGINAL:
            return self.store.weighted[item.start]
        if item.reason == "complete":
            return self.complete[(item.start, item.end)]
        return self.clipped_adj(item.start, item.end)


def method_history(groups: Sequence[Group], window_start: int, window_end: int, method: str,
                   supers: SupersnapshotStore = None) -> List[HistoryItem]:
    if window_start < 0 or window_start > window_end:
        raise ValueError("invalid window")
    history = []
    for g in groups:
        if g.end < window_start or g.start > window_end:
            continue
        s, e = max(g.start, window_start), min(g.end, window_end)
        clipped = (s, e) != (g.start, g.end)
        if s == e:
            history.append(HistoryItem(ORIGINAL, s, e, "clipped_to_1" if clipped else "singleton"))
        elif not clipped:
            history.append(HistoryItem(SUPER, s, e, "complete"))
        elif method == "B" and not supers.clipped_majority_nonempty(s, e):
            history += [HistoryItem(ORIGINAL, t, t, "B_fallback_empty") for t in range(s, e + 1)]
        else:
            history.append(HistoryItem(SUPER, s, e, f"clipped_to_{e - s + 1}"))
    validate_history(history, window_start, window_end)
    return history


def all_method_histories(groups, splits, num_hist_steps: int, method: str, supers: SupersnapshotStore):
    out = {}
    for sp in (splits.train, splits.dev, splits.test):
        for idx in sp:
            out[idx] = method_history(groups, *window_for(idx, num_hist_steps), method, supers)
    return out


def strict_one_hot_out_degree(adj: Dict, width: int, num_nodes: int) -> Dict:
    """tu.get_1_hot_deg_feats (binary out-degree: edge weights ignored) with an explicit width and NO
    clamping: a degree that does not fit the width raises instead of being remapped."""
    deg = torch.bincount(adj["idx"][:, 0], minlength=num_nodes)
    if int(deg.max()) >= width:
        raise ValueError(f"out-degree {int(deg.max())} does not fit feature width {width}")
    return {"idx": torch.stack([torch.arange(num_nodes), deg], dim=1), "vals": torch.ones(num_nodes)}


def prepare_strict(store, adj: Dict, width: int) -> GraphInput:
    """Same conventions as store._prepare (tu.get_node_mask, 1-hot binary out-degree, tu.normalize_adj
    on the weighted adjacency), but with feature width `width` and no clamping."""
    if not store.use_1_hot:
        raise ValueError("compressed inputs are defined for 1-hot degree features only")
    n = store.num_nodes
    mask = tu.get_node_mask(adj, n).view(-1, 1)
    feats = u.make_sparse_tensor(strict_one_hot_out_degree(adj, width, n), "float", [n, width]).coalesce()
    norm = tu.normalize_adj(adj=adj, num_nodes=n)
    sp = u.make_sparse_tensor(norm, "float", [n]).coalesce()
    return GraphInput(sp, feats, mask, adj["idx"].size(0), 0)


def prepared(store, supers: SupersnapshotStore, item: HistoryItem, width: int = None) -> GraphInput:
    """Every item of a compressed history (originals included) is encoded at the same width, so one
    model input dimension serves the whole history. width=None means the original width store.max_deg."""
    width = store.max_deg if width is None else width
    adj = store.weighted[item.start] if item.kind == ORIGINAL else supers.adj(item)
    return prepare_strict(store, adj, width)


class MethodHistoryBank(HistoryBank):
    """Drop-in for models.trainer.HistoryBank for methods B / C / D, at feature width `width`."""

    def __init__(self, store, supers: SupersnapshotStore, device, width: int = None):
        super().__init__(store, device)
        self.supers = supers
        self.width = store.max_deg if width is None else width

    def get(self, item):
        key = (item.kind, item.start, item.end)
        if key not in self.cache:
            self.cache[key] = prepared(self.store, self.supers, item, self.width).to(self.device)
        return self.cache[key]
