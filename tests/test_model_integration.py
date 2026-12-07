"""Original-parity and variable-length tests on a small synthetic temporal graph."""
import random

import numpy as np
import pytest
import torch

from compression.merging import Group, segment
from data.dataset_registry import RawDataset, compute_splits, load_config
from data.snapshots import SnapshotStore, one_hot_out_degree
from compression.global_grouping import global_groups, majority_nonempty
from models.trainer import Experiment, build_model, run
from original import link_pred_tasker as lpt
from original import taskers_utils as tu
from original import utils as u
from windowing.boundary_handler import SUPER
from windowing.reconstruction_windows import (MethodHistoryBank, SupersnapshotStore, all_method_histories,
                                              method_history)

N, T = 40, 16


def raw_dataset():
    rng = np.random.default_rng(0)
    rows = []
    for t in range(T):
        pairs = rng.integers(0, N, (60, 2))
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        for a, b in pairs:
            rows += [[a, b, t], [b, a, t]]
    idx = torch.tensor(rows, dtype=torch.long)
    return RawDataset("toy", idx, torch.ones(idx.size(0)), N, 0, T - 1)


def config(model, hist=3):
    return u.Namespace(dict(
        model=model, task="link_pred", class_weights=[0.1, 0.9], train_proportion=0.6, dev_proportion=0.2,
        num_hist_steps=hist, adj_mat_time_window=1, smart_neg_sampling=True, negative_mult_training=5,
        negative_mult_test=5, eval_after_epochs=0, early_stop_patience=2, num_epochs=3,
        learning_rate=0.01, eval_all_edges=True, use_1_hot_node_feats=True, use_2_hot_node_feats=False,
        gcn_parameters=dict(layer_1_feats=8, layer_2_feats=8, cls_feats=16)))


@pytest.fixture(scope="module")
def store():
    return SnapshotStore(raw_dataset(), 1)


def dense(sp):
    return sp.to_dense() if sp.is_sparse else sp


def test_inputs_equal_original_tasker(store):
    """With no merged group, inputs equal link_pred_tasker.get_sample element by element."""
    raw = store.raw
    data = u.Namespace(dict(edges={"idx": raw.edges_idx, "vals": raw.edges_vals}, num_nodes=N,
                            max_time=torch.tensor(T - 1), min_time=torch.tensor(0)))
    args = u.Namespace(dict(use_2_hot_node_feats=False, use_1_hot_node_feats=True, num_hist_steps=3,
                            adj_mat_time_window=1, smart_neg_sampling=True, negative_mult_test=5,
                            negative_mult_training=5))
    tasker = lpt.Link_Pred_Tasker(args, data)
    assert tasker.feats_per_node == store.feats_per_node
    sample = tasker.get_sample(7, test=False)
    for i, t in enumerate(range(4, 8)):
        g = store.original_input(t)
        a = torch.sparse_coo_tensor(sample["hist_adj_list"][i]["idx"].t(), sample["hist_adj_list"][i]["vals"], (N, N))
        assert torch.allclose(a.to_dense(), dense(g.adj))
        f = sample["hist_ndFeats_list"][i]
        fs = torch.sparse_coo_tensor(f["idx"].t(), f["vals"].float(), (N, store.feats_per_node))
        assert torch.equal(fs.to_dense(), dense(g.feats))
        assert torch.equal(sample["node_mask_list"][i].view(-1, 1), g.mask)
    true = store.label_edges(8)
    assert (sample["label_sp"]["vals"] == 1).sum() == true.size(0)
    assert torch.equal(sample["label_sp"]["idx"][:true.size(0)], true)


def test_one_hot_matches_original_and_clamps(store):
    adj = store.weighted[3]
    ours, n = one_hot_out_degree(adj, store.max_deg, N)
    orig = tu.get_1_hot_deg_feats(adj, store.max_deg, N)
    to_d = lambda d: torch.sparse_coo_tensor(d["idx"].t(), d["vals"].float(), (N, store.max_deg)).to_dense()
    assert n == 0 and torch.equal(to_d(ours), to_d(orig))
    big = {"idx": torch.stack([torch.zeros(5, dtype=torch.long), torch.arange(5)], 1), "vals": torch.ones(5)}
    assert one_hot_out_degree(big, 3, 6)[1] == 1


def test_splits_match_original_splitter():
    s = compute_splits(0, 137, 0.7, 0.1, 10)
    assert (s.train, s.dev, s.test) == (range(10, 95), range(95, 109), range(109, 137))


def test_supersnapshot_is_binary_with_recomputed_features(store):
    g = Group(2, 4)
    adj = store.supersnapshot_adj(g)
    assert set(adj["vals"].tolist()) <= {1}
    inp = store.supersnapshot_input(g)
    deg = torch.bincount(adj["idx"][:, 0], minlength=N).clamp(max=store.max_deg - 1)
    assert torch.equal(dense(inp.feats).argmax(1), deg)
    assert inp.feats.size(1) == store.feats_per_node


def split_bounded(groups, cfg, T_):
    """Cut groups at split boundaries (the Q75 pipeline never builds a group across splits)."""
    sp = compute_splits(0, T_ - 1, cfg.train_proportion, cfg.dev_proportion, cfg.num_hist_steps)
    reg = ["train"] * sp.dev.start + ["val"] * len(sp.dev) + ["test"] * (T_ - sp.test.start)
    out = []
    for g in groups:
        s = g.start
        for t in range(g.start + 1, g.end + 1):
            if reg[t] != reg[t - 1]:
                out.append(Group(s, t - 1)); s = t
        out.append(Group(s, g.end))
    return out, sp, reg


def compressed_inputs(st, cfg, groups, recon="C"):
    """Global-then-trim histories for ALL splits and a bank at an unclamped width (Q75 runner path)."""
    groups, sp, _ = split_bounded(groups, cfg, st.T)
    sup = SupersnapshotStore(st, groups, recon)
    hist = all_method_histories(groups, sp, cfg.num_hist_steps, recon, sup)
    degs = [int(torch.bincount(sup.adj(it)["idx"][:, 0], minlength=st.num_nodes).max())
            for h in hist.values() for it in h if it.kind == SUPER]
    width = max([st.max_deg] + [d + 1 for d in degs])
    return groups, hist, MethodHistoryBank(st, sup, "cpu", width), width


@pytest.mark.parametrize("model", ["egcn_o", "egcn_h"])
def test_9_variable_length_histories_train_and_evaluate(store, model):
    rng = random.Random(0)
    cfg = config(model)
    groups, hist, bank, width = compressed_inputs(store, cfg, segment([rng.random() < 0.7 for _ in range(T - 1)], T))
    exp = Experiment(cfg, store, groups, 1, "cpu", histories=hist, bank=bank)
    lengths = {len(h) for h in exp.histories.values()}
    assert len(lengths) > 1, "test needs windows of different lengths"
    for split in (exp.splits.train, exp.splits.dev, exp.splits.test):
        assert any(it.kind == SUPER for idx in split for it in hist[idx])
    result = run(cfg, store, groups, 1, "cpu", histories=hist, bank=bank, feats_per_node=width)
    assert 0 <= result["test_map"] <= 1 and 0 <= result["test_mrr"] <= 1
    assert result["feats_per_node"] == width


@pytest.mark.parametrize("model", ["egcn_o", "egcn_h"])
def test_method_b_never_builds_an_empty_supersnapshot(model):
    # disjoint snapshots: every K=2 majority vote is empty, so method B rejects every merge and a
    # boundary-clipped empty part falls back to its originals
    rows = [[t, t + 1, t] for t in range(0, 12)] + [[t + 1, t, t] for t in range(0, 12)]
    idx = torch.tensor(rows)
    st = SnapshotStore(RawDataset("disjoint", idx, torch.ones(idx.size(0)), 14, 0, 11), 1)
    cfg = config(model, hist=2)
    _, sp, reg = split_bounded([Group(t, t) for t in range(st.T)], cfg, st.T)
    accept = lambda s, e: majority_nonempty([st.weighted[t] for t in range(s, e + 1)], st.num_nodes)  # noqa: E731
    groups, log = global_groups(np.ones(st.T - 1), [reg[t] == reg[t + 1] for t in range(st.T - 1)], 0.0, reg,
                                accept=accept)
    assert all(g.size == 1 for g in groups) and any(l.reason == "accept_rejected" for l in log)
    sup = SupersnapshotStore(st, [Group(0, 1)] + [Group(t, t) for t in range(2, st.T)], "B")
    assert [it.reason for it in method_history(sup.groups, 1, 3, "B", sup)][:1] == ["clipped_to_1"]
    pair = SupersnapshotStore(st, [Group(0, 2)] + [Group(t, t) for t in range(3, st.T)], "B")
    assert [it.reason for it in method_history(pair.groups, 1, 3, "B", pair)][:2] == ["B_fallback_empty"] * 2
    hist = all_method_histories(groups, sp, cfg.num_hist_steps, "B", SupersnapshotStore(st, groups, "B"))
    exp = Experiment(cfg, st, groups, 1, "cpu", histories=hist, bank=MethodHistoryBank(st, SupersnapshotStore(st, groups, "B"), "cpu"))
    gcn, _ = build_model(cfg, st.feats_per_node, "cpu")
    with torch.no_grad():
        assert torch.isfinite(exp.forward(gcn, list(sp.train)[0])).all()


def test_runs_share_targets_and_candidates_across_segmentations(store):
    cfg = config("egcn_o")
    cfg.eval_all_edges = False
    groups, hist, bank, _ = compressed_inputs(store, cfg, segment([True] * (T - 1), T))
    a = Experiment(cfg, store, [Group(t, t) for t in range(T)], 1, "cpu")
    b = Experiment(cfg, store, groups, 2, "cpu", histories=hist, bank=bank)
    assert a.splits == b.splits
    for idx in list(a.splits.train) + list(a.splits.dev) + list(a.splits.test):
        assert torch.equal(a.label(idx), b.label(idx))
        assert torch.equal(a.negatives(idx, 5, (9, idx)), b.negatives(idx, 5, (9, idx)))


def test_reproducible():
    st = SnapshotStore(raw_dataset(), 1)
    cfg = config("egcn_o")
    groups, hist, bank, width = compressed_inputs(st, cfg, segment([True, False] * 7 + [True], T))
    r1 = run(cfg, st, groups, 3, "cpu", histories=hist, bank=bank, feats_per_node=width)
    groups, hist, bank, width = compressed_inputs(st, cfg, segment([True, False] * 7 + [True], T))
    r2 = run(config("egcn_o"), st, groups, 3, "cpu", histories=hist, bank=bank, feats_per_node=width)
    assert r1["test_map"] == r2["test_map"] and r1["val_map"] == r2["val_map"]
