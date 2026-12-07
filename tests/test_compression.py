import numpy as np
import pytest
import torch

from compression.edge_frequency import majority_vote_edges
from compression.merging import Group, eligible_pairs, segment, segmentation_stats


def test_segment_caps_at_three_and_never_crosses_dissimilar_pair():
    assert segment([True] * 6, 7) == [Group(0, 2), Group(3, 5), Group(6, 6)]
    assert segment([True, False, True, True], 5) == [Group(0, 1), Group(2, 4)]


def test_segment_partitions_every_snapshot_once():
    rng = np.random.default_rng(0)
    for _ in range(200):
        T = int(rng.integers(2, 50))
        groups = segment(list(rng.random(T - 1) < 0.5), T)
        assert [t for g in groups for t in range(g.start, g.end + 1)] == list(range(T))
        assert all(1 <= g.size <= 3 for g in groups)


def test_eligibility_uses_leq_and_rejects_nan():
    assert eligible_pairs([0.1, 0.2, float("nan"), 0.3], 0.2).tolist() == [True, True, False, False]


def edges(*pairs):
    return torch.tensor(pairs, dtype=torch.long)


def test_k2_needs_both():
    idx, vals = majority_vote_edges([edges((0, 1), (1, 2)), edges((0, 1), (2, 3))], 5)
    assert idx.tolist() == [[0, 1]] and vals.tolist() == [1]


def test_k3_needs_two_of_three():
    idx, _ = majority_vote_edges([edges((0, 1), (1, 2)), edges((0, 1), (2, 3)), edges((2, 3), (3, 4))], 5)
    assert idx.tolist() == [[0, 1], [2, 3]]


def test_direction_preserved_and_binary():
    idx, vals = majority_vote_edges([edges((0, 1)), edges((1, 0))], 3)
    assert idx.numel() == 0 and vals.numel() == 0
    idx, vals = majority_vote_edges([edges((0, 1), (1, 0)), edges((1, 0), (0, 1))], 3)
    assert sorted(map(tuple, idx.tolist())) == [(0, 1), (1, 0)] and set(vals.tolist()) == {1}


def test_stats():
    s = segmentation_stats([Group(0, 2), Group(3, 4), Group(5, 5)])
    assert s["global_compression_pct"] == pytest.approx(50) and s["groups_size_3"] == 1
