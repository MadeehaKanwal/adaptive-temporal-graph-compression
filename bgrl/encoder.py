"""Bootstrapped Graph Latents (Thakoor et al.): online encoder + predictor, EMA target encoder.

v2 input: pure one-hot node identity, as in the old Version 2 `EncoderIdentity`
(Version 2 EvolveGCN BGRL/evolvegcn_bgrl/src/models/bgrl.py:63):
    H1 = ReLU(Â · W1)          W1 in R^{N x hidden}: one learned row per node (= onehot(ids) @ W1)
    Z  = Â · (H1 · W2)         linear output, no bias, no batch norm
No degree columns and no feature masking: the only augmentation is edge dropping.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import BatchNorm, GCNConv


def normalized_adjacency(edge_index: torch.Tensor, n: int) -> torch.Tensor:
    """D^-1/2 (A + I) D^-1/2 with binary A, degree = row sum. Same rule as EvolveGCN's
    `normalize_adj` (taskers_utils.py), which the old Version 2 encoder used."""
    dev = edge_index.device
    loops = torch.arange(n, device=dev)
    idx = torch.cat([edge_index, torch.stack([loops, loops])], dim=1)
    a = torch.sparse_coo_tensor(idx, torch.ones(idx.size(1), device=dev), (n, n)).coalesce()
    idx, val = a.indices(), torch.ones_like(a.values())          # binary: duplicates count once
    deg = torch.zeros(n, device=dev).index_add_(0, idx[0], val)
    dinv = deg.pow(-0.5)
    return torch.sparse_coo_tensor(idx, dinv[idx[0]] * val * dinv[idx[1]], (n, n)).coalesce()


class IdentityGCNEncoder(nn.Module):
    def __init__(self, num_nodes, hidden_dim, out_dim):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(num_nodes, hidden_dim))
        self.W2 = nn.Parameter(torch.empty(hidden_dim, out_dim))
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)

    def forward(self, node_ids, edge_index):
        """node_ids: global ids of the snapshot's active nodes (sorted); edge_index: local indices."""
        adj = normalized_adjacency(edge_index, node_ids.numel())
        h1 = torch.relu(torch.sparse.mm(adj, self.W1[node_ids]))
        return torch.sparse.mm(adj, h1 @ self.W2)


class GCNEncoder(nn.Module):
    """v1 encoder (random-ID + log-degree input). Unused in v2; kept so v1 checkpoints still load."""
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.conv1, self.bn1 = GCNConv(in_dim, hidden_dim), BatchNorm(hidden_dim)
        self.conv2, self.bn2 = GCNConv(hidden_dim, out_dim), BatchNorm(out_dim)
        self.act1, self.act2 = nn.PReLU(), nn.PReLU()

    def forward(self, x, edge_index):
        x = self.act1(self.bn1(self.conv1(x, edge_index)))
        return self.act2(self.bn2(self.conv2(x, edge_index)))


class BGRL(nn.Module):
    def __init__(self, num_nodes, hidden_dim=256, out_dim=128, predictor_dim=512):
        super().__init__()
        self.online = IdentityGCNEncoder(num_nodes, hidden_dim, out_dim)
        self.predictor = nn.Sequential(nn.Linear(out_dim, predictor_dim), nn.BatchNorm1d(predictor_dim),
                                       nn.PReLU(), nn.Linear(predictor_dim, out_dim))
        self.target = copy.deepcopy(self.online)
        for p in self.target.parameters():
            p.requires_grad = False

    def trainable_parameters(self):
        return list(self.online.parameters()) + list(self.predictor.parameters())

    @torch.no_grad()
    def update_target(self, tau: float):
        for pt, po in zip(self.target.parameters(), self.online.parameters()):
            pt.data.mul_(tau).add_(po.data, alpha=1 - tau)
        for bt, bo in zip(self.target.buffers(), self.online.buffers()):
            bt.data.copy_(bo.data)

    def loss(self, node_ids, e1, e2):
        """Symmetrised bootstrap loss over two edge-dropped views of the same nodes. The node identity
        input is identical in both views. Gradients never reach the target encoder."""
        p1, p2 = self.predictor(self.online(node_ids, e1)), self.predictor(self.online(node_ids, e2))
        with torch.no_grad():
            t1, t2 = self.target(node_ids, e1), self.target(node_ids, e2)
        sim = F.cosine_similarity(p1, t2, dim=-1).mean() + F.cosine_similarity(p2, t1, dim=-1).mean()
        return 2 - sim


def drop_edges(edge_index, p_edge, generator=None):
    """The only augmentation: drop each edge independently with probability p_edge."""
    keep = torch.rand(edge_index.size(1), device=edge_index.device, generator=generator) >= p_edge
    return edge_index[:, keep]
