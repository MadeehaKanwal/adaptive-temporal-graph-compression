"""Original snapshots, prepared model inputs, and supersnapshots.

Snapshots always come from the original tu.get_sp_adj with the dataset's adj_mat_time_window, and
features always come from the original mechanism applied to the graph actually passed in.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from compression.edge_frequency import majority_vote_edges
from compression.merging import Group
from data.dataset_registry import RawDataset
from original import taskers_utils as tu
from original import utils as u


def one_hot_out_degree(adj: Dict, max_deg: int, num_nodes: int) -> Tuple[Dict, int]:
    """tu.get_1_hot_deg_feats, plus clamping. Majority voting can give a node a degree above any
    original snapshot's (edges a,b / b,c / a,c give a,b,c), which would be out of bounds for the
    original fixed feature width. Returns (features, number of clamped nodes)."""
    src = adj["idx"][:, 0]
    deg = torch.bincount(src, minlength=num_nodes)
    clamped = int((deg >= max_deg).sum())
    deg = deg.clamp(max=max_deg - 1)
    idx = torch.stack([torch.arange(num_nodes), deg], dim=1)
    return {"idx": idx, "vals": torch.ones(num_nodes)}, clamped


@dataclass
class GraphInput:
    adj: torch.Tensor    # normalized sparse adjacency
    feats: torch.Tensor  # sparse 1-hot degree or dense node features
    mask: torch.Tensor   # N x 1, as the trainer's transposed mask
    num_edges: int
    clamped_nodes: int = 0

    def to(self, device):
        return GraphInput(self.adj.to(device), self.feats.to(device), self.mask.to(device),
                          self.num_edges, self.clamped_nodes)


class SnapshotStore:
    def __init__(self, raw: RawDataset, adj_mat_time_window: int, use_1_hot: bool = True):
        self.raw = raw
        self.window = adj_mat_time_window
        self.use_1_hot = use_1_hot
        self.num_nodes = raw.num_nodes
        self.T = raw.max_time + 1
        edges = {"idx": raw.edges_idx, "vals": raw.edges_vals.float()}
        self.weighted: List[Dict] = [tu.get_sp_adj(edges, t, True, adj_mat_time_window) for t in range(self.T)]
        self.max_deg = None
        if use_1_hot:
            # tu.get_max_degs over the whole timeline, as the original tasker does
            self.max_deg = max(int(torch.bincount(a["idx"][:, 0], minlength=self.num_nodes).max())
                               for a in self.weighted) + 1
            self.feats_per_node = self.max_deg
        else:
            self.feats_per_node = raw.nodes_feats.size(1)

    def edges(self, t: int) -> torch.Tensor:
        return self.weighted[t]["idx"]

    def active_nodes(self, t: int) -> torch.Tensor:
        return self.weighted[t]["idx"].unique()

    def _prepare(self, adj: Dict) -> GraphInput:
        n = self.num_nodes
        mask = tu.get_node_mask(adj, n).view(-1, 1)
        clamped = 0
        if self.use_1_hot:
            feats, clamped = one_hot_out_degree(adj, self.max_deg, n)
            feats = u.make_sparse_tensor(feats, "float", [n, self.max_deg]).coalesce()
        else:
            feats = self.raw.nodes_feats
        norm = tu.normalize_adj(adj=adj, num_nodes=n)
        sp = u.make_sparse_tensor(norm, "float", [n]).coalesce()
        return GraphInput(sp, feats, mask, adj["idx"].size(0), clamped)

    def original_input(self, t: int) -> GraphInput:
        return self._prepare(self.weighted[t])

    def supersnapshot_adj(self, group: Group) -> Dict:
        idx, vals = majority_vote_edges([self.edges(t) for t in range(group.start, group.end + 1)], self.num_nodes)
        return {"idx": idx, "vals": vals}

    def supersnapshot_input(self, group: Group) -> GraphInput:
        return self._prepare(self.supersnapshot_adj(group))

    def label_edges(self, t: int) -> torch.Tensor:
        """Target edges: the exact uncompressed S_t. Never voted, never weighted."""
        return self.weighted[t]["idx"]

    def existing_nodes(self, window_start: int, window_end: int) -> torch.Tensor:
        """Smart-negative node pool. Taken from the ORIGINAL window in all experiments, because the
        compressed history has fewer edges and would otherwise change the candidates per method."""
        return torch.cat([self.active_nodes(t) for t in range(window_start, window_end + 1)])
