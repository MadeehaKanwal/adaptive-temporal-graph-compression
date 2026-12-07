"""Reconstruction methods B / C / D: grouping, reconstruction, windows, EvolveGCN input conventions."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from compression.global_grouping import (edge_keys, global_groups, majority_nonempty, reconstruct, union_mean_present,
                                         union_time_average, validate_groups, weighted_majority_vote)
from compression.merging import Group
from data.dataset_registry import RawDataset, compute_splits
from data.snapshots import SnapshotStore
from models.trainer import Experiment, build_model
from original import taskers_utils as tu
from original import utils as u
from tests.test_model_integration import config, raw_dataset
from windowing.boundary_handler import ORIGINAL, SUPER
from windowing.reconstruction_windows import (MethodHistoryBank, SupersnapshotStore, all_method_histories,
                                              method_history, prepared)

ROOT = Path(__file__).resolve().parent.parent
from paths import OUT  # noqa: E402
Q75 = OUT / "q75_compression"
N = 10


def adj(pairs, weights=None):
    idx = torch.tensor(pairs, dtype=torch.long).view(-1, 2)
    w = torch.tensor(weights if weights is not None else [1.0] * len(pairs), dtype=torch.float32)
    out = torch.sparse_coo_tensor(idx.t(), w, (N, N)).coalesce()
    return {"idx": out.indices().t(), "vals": out.values()}


def as_dict(a):
    return {tuple(p): w for p, w in zip(a["idx"].tolist(), a["vals"].tolist())}


class ToyStore:
    """Minimal store: weighted original snapshots only (what grouping / reconstruction read)."""

    def __init__(self, snaps):
        self.weighted, self.num_nodes = snaps, N


# ---------------------------------------------------------------- toy timeline for Method B
# E0 = {a}, E1 = {a}, E2 = {b}, E3 = {b};   a = (0,1), b = (2,3)
# ranking: pair 1 (0.9) > pair 0 (0.8) > pair 2 (0.7)
SNAPS = [adj([(0, 1)]), adj([(0, 1)]), adj([(2, 3)]), adj([(2, 3)])]
SCORES, ELIG, SPLIT = [0.8, 0.9, 0.7], [True, True, True], ["train"] * 4


def b_accept(snaps, calls=None):
    def f(s, e):
        if calls is not None:
            calls.append((s, e))
        return majority_nonempty(snaps[s:e + 1], N)
    return f


def test_1_groups_contiguous_split_bounded_max3():
    rng = np.random.default_rng(1)
    split = ["train"] * 12 + ["val"] * 5 + ["test"] * 7
    sc = rng.random(23)
    elig = np.array([split[t] == split[t + 1] for t in range(23)])
    snaps = [adj([(int(a), int(b))]) for a, b in rng.integers(0, 3, (24, 2))]
    for accept in (None, b_accept(snaps)):
        groups, _ = global_groups(sc, elig, 0.0, split, accept=accept)
        validate_groups(groups, split)                       # partition, contiguous, size <= 3, one split
        assert all(1 <= g.size <= 3 for g in groups)
    with pytest.raises(AssertionError):
        validate_groups([Group(0, 12)] + [Group(t, t) for t in range(13, 24)], split)


def test_3_method_b_checks_majority_before_accepting():
    calls = []
    groups, log = global_groups(SCORES, ELIG, 0.5, SPLIT, accept=b_accept(SNAPS, calls))
    # first candidate is pair 1 -> proposed {1,2}: majority(E1, E2) is empty -> asked, then rejected
    assert calls[0] == (1, 2)
    assert log[0].t == 1 and not log[0].merged and log[0].reason == "accept_rejected"
    assert [(g.start, g.end) for g in groups] == [(0, 1), (2, 3)]


def test_4_rejection_keeps_groups_and_ranking():
    _, log_plain = global_groups(SCORES, ELIG, 0.5, SPLIT)
    _, log_b = global_groups(SCORES, ELIG, 0.5, SPLIT, accept=b_accept(SNAPS))
    assert [(l.order, l.t, l.score) for l in log_plain] == [(l.order, l.t, l.score) for l in log_b]
    # unfiltered: {1,2} first, then {0,1,2}, then pair 2 capped
    assert [(l.t, l.reason) for l in log_plain] == [(1, "merged"), (0, "merged"), (2, "cap_exceeded")]
    # filtered: pair 1 rejected leaves {1},{2} untouched, pairs 0 and 2 then join normally
    assert [(l.t, l.reason) for l in log_b] == [(1, "accept_rejected"), (0, "merged"), (2, "merged")]


def test_5_no_accepted_b_group_is_empty():
    rng = np.random.default_rng(3)
    snaps = [adj([(int(a), int(b)) for a, b in rng.integers(0, 4, (2, 2))]) for _ in range(30)]
    groups, _ = global_groups(rng.random(29), [True] * 29, 0.0, ["train"] * 30, accept=b_accept(snaps))
    for g in groups:
        if g.size > 1:
            assert weighted_majority_vote(snaps[g.start:g.end + 1], N)["idx"].size(0) > 0


def test_6_7_c_and_d_same_edges_and_correct_weights():
    a0 = adj([(0, 1), (2, 3)], [12.0, 5.0])
    a1 = adj([(0, 1), (4, 5)], [36.0, 7.0])
    a2 = adj([(6, 7)], [3.0])
    c, d = union_mean_present([a0, a1, a2], N), union_time_average([a0, a1, a2], N)
    assert torch.equal(c["idx"], d["idx"])
    assert as_dict(c) == {(0, 1): 24.0, (2, 3): 5.0, (4, 5): 7.0, (6, 7): 3.0}       # [12, 36, absent] -> 24
    assert as_dict(d) == pytest.approx({(0, 1): 16.0, (2, 3): 5 / 3, (4, 5): 7 / 3, (6, 7): 1.0})  # -> 16
    # two-snapshot groups, edge present in one only
    c2, d2 = union_mean_present([a0, a2], N), union_time_average([a0, a2], N)
    assert as_dict(c2)[(6, 7)] == 3.0 and as_dict(d2)[(6, 7)] == 1.5
    # directions preserved: (1,0) is a different edge from (0,1)
    c3 = union_mean_present([adj([(0, 1)], [2.0]), adj([(1, 0)], [4.0])], N)
    assert as_dict(c3) == {(0, 1): 2.0, (1, 0): 4.0}


def test_majority_weights_and_thresholds():
    a0, a1, a2 = adj([(0, 1), (2, 3)], [12.0, 1.0]), adj([(0, 1)], [36.0]), adj([(2, 3)], [5.0])
    assert as_dict(weighted_majority_vote([a0, a1], N)) == {(0, 1): 24.0}
    assert as_dict(weighted_majority_vote([a0, a1, a2], N)) == {(0, 1): 24.0, (2, 3): 3.0}
    assert as_dict(weighted_majority_vote([a1, adj([(2, 3)])], N)) == {}


def test_8_singletons_are_original_objects():
    a = adj([(0, 1), (1, 2)], [2.0, 3.0])
    for m in "BCD":
        r = reconstruct([a], N, m)
        assert r["idx"] is a["idx"] and r["vals"] is a["vals"]


# ---------------------------------------------------------------- EvolveGCN conventions on a toy store
@pytest.fixture(scope="module")
def store():
    raw = raw_dataset()
    # integer weights 1..3 so the weighted adjacency is not trivially binary
    w = torch.tensor(np.random.default_rng(5).integers(1, 4, raw.edges_idx.size(0)), dtype=torch.float32)
    return SnapshotStore(RawDataset("toy_w", raw.edges_idx, w, raw.num_nodes, raw.min_time, raw.max_time), 1)


@pytest.mark.parametrize("method", ["B", "C", "D"])
def test_9_inputs_follow_original_utilities(store, method):
    n = store.num_nodes
    a = reconstruct([store.weighted[t] for t in (3, 4, 5)], n, method)
    g = store._prepare(a)
    norm = tu.normalize_adj(adj=a, num_nodes=n)
    ref = torch.sparse_coo_tensor(norm["idx"].t(), norm["vals"], (n, n)).to_dense()
    assert torch.allclose(g.adj.to_dense(), ref)
    deg = torch.bincount(a["idx"][:, 0], minlength=n)
    if int(deg.max()) < store.max_deg:   # no overflow: identical to the original 1-hot features
        f = tu.get_1_hot_deg_feats(a, store.max_deg, n)
        fo = torch.sparse_coo_tensor(f["idx"].t(), f["vals"].float(), (n, store.max_deg)).to_dense()
        assert torch.equal(g.feats.to_dense(), fo)
    assert torch.equal(g.mask.view(-1), tu.get_node_mask(a, n))
    assert g.feats.size(1) == store.feats_per_node


def test_9b_degree_features_use_binary_presence(store):
    n = store.num_nodes
    graphs = [store.weighted[t] for t in (3, 4, 5)]
    c, d = (store._prepare(reconstruct(graphs, n, m)) for m in "CD")
    assert torch.equal(c.feats.to_dense(), d.feats.to_dense()) and torch.equal(c.mask, d.mask)
    assert not torch.allclose(c.adj.to_dense(), d.adj.to_dense())   # weights differ -> normalized adj differs


@pytest.mark.parametrize("method", ["B", "C", "D"])
def test_10_11_13_complete_reused_clipped_rebuilt_interval_kept(store, method):
    groups = [Group(0, 0), Group(1, 3), Group(4, 5), Group(6, 6)] + [Group(t, t) for t in range(7, store.T)]
    sup = SupersnapshotStore(store, groups, method)
    built = sup.n_complete_builds
    h = method_history(groups, 1, 6, method, sup)              # both groups complete
    assert [(i.kind, i.start, i.end, i.reason) for i in h] == [
        (SUPER, 1, 3, "complete"), (SUPER, 4, 5, "complete"), (ORIGINAL, 6, 6, "singleton")]
    assert sup.adj(h[0]) is sup.complete[(1, 3)]
    h = method_history(groups, 2, 4, method, sup)              # {1,2,3} -> {2,3}; {4,5} -> {4}
    kinds = [(i.kind, i.start, i.end, i.reason) for i in h]
    assert kinds[-1] == (ORIGINAL, 4, 4, "clipped_to_1")
    if kinds[0][3] == "clipped_to_2":
        ref = reconstruct([store.weighted[2], store.weighted[3]], store.num_nodes, method)
        got = sup.adj(h[0])
        assert torch.equal(got["idx"], ref["idx"]) and torch.equal(got["vals"], ref["vals"])
    assert sup.n_complete_builds == built                       # windows never rebuild a complete group
    for ws in range(0, store.T - 3):
        hh = method_history(groups, ws, ws + 3, method, sup)
        assert [t for i in hh for t in range(i.start, i.end + 1)] == list(range(ws, ws + 4))


def test_12_b_boundary_fallback_keeps_originals():
    # E0 = {a}, E1 = {b}, E2 = {a}: majority of {0,1,2} = {a} (nonempty); clipped {1,2} has empty majority
    snaps = [adj([(0, 1)]), adj([(2, 3)]), adj([(0, 1)]), adj([(4, 5)])]
    st = ToyStore(snaps)
    groups = [Group(0, 2), Group(3, 3)]
    sup = SupersnapshotStore(st, groups, "B")
    assert sup.complete[(0, 2)]["idx"].size(0) == 1
    h = method_history(groups, 1, 3, "B", sup)
    assert [(i.kind, i.start, i.end, i.reason) for i in h] == [
        (ORIGINAL, 1, 1, "B_fallback_empty"), (ORIGINAL, 2, 2, "B_fallback_empty"), (ORIGINAL, 3, 3, "singleton")]
    for m in "CD":   # C / D rebuild the clipped part by union instead
        h = method_history(groups, 1, 3, m, SupersnapshotStore(st, groups, m))
        assert (h[0].kind, h[0].start, h[0].end, h[0].reason) == (SUPER, 1, 2, "clipped_to_2")


@pytest.mark.parametrize("model", ["egcn_o", "egcn_h"])
@pytest.mark.parametrize("method", ["B", "C", "D"])
def test_14_targets_unchanged_and_model_interface(store, model, method):
    cfg = config(model)
    groups = [Group(t, min(t + 2, store.T - 1)) for t in range(0, store.T, 3)]
    sp = compute_splits(0, store.T - 1, cfg.train_proportion, cfg.dev_proportion, cfg.num_hist_steps)
    reg = ["train"] * sp.dev.start + ["val"] * len(sp.dev) + ["test"] * (store.T - sp.test.start)
    groups = [g for g in groups if reg[g.start] == reg[g.end]] or [Group(t, t) for t in range(store.T)]
    groups = sorted(set(groups) | {Group(t, t) for t in range(store.T)
                                   if not any(g.start <= t <= g.end for g in groups)}, key=lambda g: g.start)
    sup = SupersnapshotStore(store, groups, method)
    hist = all_method_histories(groups, sp, cfg.num_hist_steps, method, sup)
    # unclamped width: wide enough for every reconstructed input of this toy grouping
    width = max([store.max_deg] + [int(torch.bincount(sup.adj(i)["idx"][:, 0], minlength=store.num_nodes).max()) + 1
                                   for h in hist.values() for i in h if i.kind == SUPER])
    exp = Experiment(cfg, store, groups=[], seed=0, device="cpu", histories=hist,
                     bank=MethodHistoryBank(store, sup, "cpu", width))
    edges = {"idx": store.raw.edges_idx, "vals": store.raw.edges_vals}
    for idx in list(sp.train) + list(sp.dev) + list(sp.test):
        assert torch.equal(exp.label(idx), tu.get_sp_adj(edges, idx + 1, False, 1)["idx"])
        assert all(i.end <= idx for i in hist[idx])
    torch.manual_seed(0)
    gcn, _ = build_model(cfg, width, "cpu")
    with torch.no_grad():
        out = exp.forward(gcn, list(sp.train)[0])             # one untrained forward pass on the toy graph
    assert out.shape[0] == store.num_nodes and torch.isfinite(out).all()


# ---------------------------------------------------------------- real data
needs_data = pytest.mark.skipif(not (Q75 / "global_groups.csv").exists(), reason="q75 outputs missing")


@needs_data
def test_2_scores_thresholds_unchanged():
    pairs = pd.read_csv(Q75 / "pairs_six_methods.csv", float_precision="round_trip")
    fus = pd.read_csv(OUT / "similarity_fusion" / "all_pairs.csv", float_precision="round_trip")
    for c in ["mult_mean", "add_mean", "soft_mean", "J_V", "S_P_mean", "merge_eligible"]:
        assert pairs[c].equals(fus[c]) or np.array_equal(pairs[c].to_numpy(), fus[c].to_numpy(), equal_nan=True)
    thr = pd.read_csv(Q75 / "thresholds_q75.csv", float_precision="round_trip")
    for r in thr.itertuples():
        tr = pairs[(pairs.dataset == r.dataset) & (pairs.split == "train") & pairs.merge_eligible]
        assert float(np.percentile(tr[r.method], 75)) == r.Q75


@needs_data
def test_real_bitcoin_empty_majority_is_rejected():
    from data.dataset_registry import load_raw
    groups_df = pd.read_csv(Q75 / "global_groups.csv")
    bad = groups_df[(groups_df.dataset == "bitcoinotc") & (groups_df["size"] > 1) & (groups_df.is_empty)]
    assert len(bad), "expected an empty unfiltered Bitcoin OTC supersnapshot"
    row = bad.iloc[0]
    pairs = pd.read_csv(Q75 / "pairs_six_methods.csv", float_precision="round_trip")
    pairs = pairs[pairs.dataset == "bitcoinotc"].sort_values("t")
    theta = float(pd.read_csv(Q75 / "thresholds_q75.csv", float_precision="round_trip")
                  .query("dataset == 'bitcoinotc' and method == @row.method").Q75.iloc[0])
    st = SnapshotStore(load_raw("bitcoinotc"), 1)
    snaps = st.weighted
    # the unfiltered majority of that group is empty although every member snapshot has edges
    assert weighted_majority_vote(snaps[row.start:row.end + 1], st.num_nodes)["idx"].size(0) == 0
    assert all(snaps[t]["idx"].size(0) > 0 for t in range(row.start, row.end + 1))
    reg = pairs.split.tolist()
    T = st.T
    split = [None] * T
    for t, s, b in zip(pairs.t, pairs.split, pairs.boundary_crossing):
        if not b:
            split[t] = split[t + 1] = s
    for t in range(T):
        split[t] = split[t] or split[t - 1]
    plain, _ = global_groups(pairs[row.method].to_numpy(), pairs.merge_eligible.to_numpy(), theta, split)
    assert Group(row.start, row.end) in plain
    groups_b, log_b = global_groups(pairs[row.method].to_numpy(), pairs.merge_eligible.to_numpy(), theta, split,
                                    accept=lambda s, e: majority_nonempty(snaps[s:e + 1], st.num_nodes))
    assert Group(row.start, row.end) not in groups_b
    assert any(l.reason == "accept_rejected" and row.start <= l.t < row.end for l in log_b)
    assert all(weighted_majority_vote(snaps[g.start:g.end + 1], st.num_nodes)["idx"].size(0) > 0
               for g in groups_b if g.size > 1)


@pytest.mark.parametrize("model", ["egcn_o", "egcn_h"])
def test_15_uncompressed_baseline_unchanged(store, model):
    """Default Experiment (no histories / bank passed, every group a singleton) feeds only original
    snapshots, each equal to link_pred_tasker.get_sample's inputs for the same steps."""
    from original import link_pred_tasker as lpt
    cfg = config(model)
    exp = Experiment(cfg, store, [Group(t, t) for t in range(store.T)], seed=0, device="cpu")
    raw, n = store.raw, store.num_nodes
    data = u.Namespace(dict(edges={"idx": raw.edges_idx, "vals": raw.edges_vals}, num_nodes=n,
                            max_time=torch.tensor(raw.max_time), min_time=torch.tensor(raw.min_time)))
    args = u.Namespace(dict(use_2_hot_node_feats=False, use_1_hot_node_feats=True, num_hist_steps=cfg.num_hist_steps,
                            adj_mat_time_window=1, smart_neg_sampling=True, negative_mult_test=5,
                            negative_mult_training=5))
    tasker = lpt.Link_Pred_Tasker(args, data)
    for idx in list(exp.splits.train) + list(exp.splits.dev) + list(exp.splits.test):
        h = exp.histories[idx]
        assert all(i.kind == ORIGINAL and i.start == i.end for i in h)
        sample = tasker.get_sample(idx, test=False)
        for i, item in enumerate(h):
            g = exp.bank.get(item)
            a = sample["hist_adj_list"][i]
            assert torch.allclose(torch.sparse_coo_tensor(a["idx"].t(), a["vals"], (n, n)).to_dense(), g.adj.to_dense())
            f = sample["hist_ndFeats_list"][i]
            assert torch.equal(torch.sparse_coo_tensor(f["idx"].t(), f["vals"].float(), (n, store.max_deg)).to_dense(),
                               g.feats.to_dense())
            assert torch.equal(sample["node_mask_list"][i].view(-1, 1), g.mask)


# ---------------------------------------------------------------- pre-training fixes
def test_strict_one_hot_raises_instead_of_clamping(store):
    from windowing.reconstruction_windows import strict_one_hot_out_degree
    big = {"idx": torch.stack([torch.zeros(5, dtype=torch.long), torch.arange(5)], 1), "vals": torch.ones(5)}
    with pytest.raises(ValueError, match="does not fit"):
        strict_one_hot_out_degree(big, 5, 6)                  # degree 5 needs width 6
    f = strict_one_hot_out_degree(big, 6, 6)
    assert f["idx"][0].tolist() == [0, 5] and f["idx"][1:, 1].eq(0).all()


def test_original_items_at_original_width_equal_baseline_inputs(store):
    from windowing.reconstruction_windows import prepared
    from windowing.boundary_handler import HistoryItem
    sup = SupersnapshotStore(store, [Group(t, t) for t in range(store.T)], "C")
    for t in range(store.T):
        a, b = prepared(store, sup, HistoryItem(ORIGINAL, t, t, "singleton")), store.original_input(t)
        assert torch.equal(a.feats.to_dense(), b.feats.to_dense()) and torch.equal(a.mask, b.mask)
        assert torch.equal(a.adj.to_dense(), b.adj.to_dense())
        w = prepared(store, sup, HistoryItem(ORIGINAL, t, t, "singleton"), store.max_deg + 7)
        assert w.feats.shape[1] == store.max_deg + 7
        assert torch.equal(w.feats.to_dense()[:, :store.max_deg], b.feats.to_dense())


def test_singleton_reconstruction_identical_under_c_and_d(store):
    n = store.num_nodes
    for t in range(store.T):
        o = store.weighted[t]
        c, d = reconstruct([o], n, "C"), reconstruct([o], n, "D")
        for r in (c, d):
            assert torch.equal(r["idx"], o["idx"]) and torch.equal(r["vals"], o["vals"])


def test_c_equals_d_exactly_on_edges_present_in_every_member(store):
    n = store.num_nodes
    adjs = [store.weighted[t] for t in (3, 4, 5)]
    c, d = reconstruct(adjs, n, "C"), reconstruct(adjs, n, "D")
    keys = [set(edge_keys(a["idx"], n).tolist()) for a in adjs]
    full = torch.tensor([k in keys[0] and k in keys[1] and k in keys[2] for k in edge_keys(c["idx"], n).tolist()])
    assert torch.equal(c["vals"] == d["vals"], full)
    assert (d["vals"][~full] < c["vals"][~full]).all()
