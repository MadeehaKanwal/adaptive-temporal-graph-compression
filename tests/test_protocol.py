"""Q75 protocol: training-derived thresholds applied in all splits; train, validation AND test histories
compressed by global-then-trim; original targets, labels and negatives in every run; uncompressed baseline
at its original width; compressed inputs at an unclamped width."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import run_experiments as rx
from compression.global_grouping import reconstruct
from compression.merging import Group
from compression.q75_inputs import SIMS, Q75_DIR, regions, splits_for
from data.dataset_registry import LINKPRED_DATASETS
from models.trainer import Experiment
from original import taskers_utils as tu
from windowing.boundary_handler import ORIGINAL, SUPER
from windowing.rolling_windows import window_for

V2 = rx.OUT
needs_q75 = pytest.mark.skipif(not (Q75_DIR / "global_groups.csv").exists(), reason="q75 outputs missing")
needs_widths = pytest.mark.skipif(not rx.widths_path(V2).exists(), reason="run `run_experiments.py widths` first")


@needs_q75
def test_thresholds_are_q75_of_eligible_training_pairs_only():
    pairs = pd.read_csv(Q75_DIR / "pairs_six_methods.csv", float_precision="round_trip")
    thr = pd.read_csv(Q75_DIR / "thresholds_q75.csv", float_precision="round_trip")
    for d in LINKPRED_DATASETS:
        p = pairs[pairs.dataset == d]
        assert not p[p.boundary_crossing].merge_eligible.any()
        assert not p[p.persistent == 0].merge_eligible.any()
        tr = p[(p.split == "train") & p.merge_eligible]
        for sim in SIMS:
            q = float(np.percentile(tr[sim].to_numpy(), 75))
            assert q == float(thr[(thr.dataset == d) & (thr.method == sim)].Q75.iloc[0])


def histories_and_inputs(dataset, variant, recon, sim):
    return rx.build_inputs(dataset, variant, recon, sim, "cpu", out=V2)


@needs_q75
@needs_widths
@pytest.mark.parametrize("recon", ["C", "D"])
def test_train_val_and_test_histories_are_compressed(recon):
    """bitcoinalpha, all six configurations, O and H: every split has compressed windows somewhere,
    each window is the global-then-trim history of the original interval, nothing reaches the target."""
    seen = {"train": 0, "val": 0, "test": 0}
    for sim in SIMS:
        for variant in ("egcn_o", "egcn_h"):
            cfg, store, groups, hist, bank, width = histories_and_inputs("bitcoinalpha", variant, recon, sim)
            reg = regions(store.raw, cfg)
            assert all(reg[g.start] == reg[g.end] and g.size <= 3 for g in groups)
            sp = splits_for(store.raw, cfg)
            for name, rng in (("train", sp.train), ("val", sp.dev), ("test", sp.test)):
                for idx in rng:
                    ws, we = window_for(idx, cfg.num_hist_steps)
                    assert [t for it in hist[idx] for t in range(it.start, it.end + 1)] == list(range(ws, we + 1))
                    seen[name] += sum(it.kind == SUPER for it in hist[idx])
    assert all(v > 0 for v in seen.values()), seen


@needs_q75
@needs_widths
def test_method_b_histories_compressed_in_all_splits_on_sbm50():
    seen = {"train": 0, "val": 0, "test": 0}
    for sim in SIMS:
        cfg, store, groups, hist, bank, width = histories_and_inputs("sbm50", "egcn_o", "B", sim)
        assert width == store.feats_per_node
        sp = splits_for(store.raw, cfg)
        for name, rng in (("train", sp.train), ("val", sp.dev), ("test", sp.test)):
            seen[name] += sum(it.kind == SUPER for idx in rng for it in hist[idx])
    assert all(v > 0 for v in seen.values()), seen


@needs_q75
@needs_widths
@pytest.mark.parametrize("variant", ["egcn_o", "egcn_h"])
def test_same_samples_targets_labels_negatives_as_uncompressed(variant):
    cfg, store, groups, hist, bank, width = histories_and_inputs("bitcoinalpha", variant, "C", "mult_mean")
    cfg.eval_all_edges = False
    base = Experiment(cfg, store, rx.singletons(store.T), 1, "cpu")
    comp = Experiment(cfg, store, groups, 2, "cpu", histories=hist, bank=bank)
    assert base.splits == comp.splits
    edges = {"idx": store.raw.edges_idx, "vals": store.raw.edges_vals}
    for idx in list(base.splits.train) + list(base.splits.dev) + list(base.splits.test):
        assert torch.equal(comp.label(idx), base.label(idx))
        assert torch.equal(comp.label(idx), tu.get_sp_adj(edges, idx + 1, False, cfg.adj_mat_time_window)["idx"])
        assert torch.equal(comp.negatives(idx, 3, (9, idx)), base.negatives(idx, 3, (9, idx)))
        assert all(it.end <= idx for it in comp.histories[idx])


@needs_q75
@needs_widths
def test_complete_groups_reused_and_clipped_parts_rebuilt_from_originals():
    cfg, store, groups, hist, bank, width = histories_and_inputs("bitcoinalpha", "egcn_o", "D", "add_b32")
    sup, n = bank.supers, store.num_nodes
    builds = sup.n_complete_builds
    for h in hist.values():
        for it in h:
            if it.reason == "complete":
                assert sup.adj(it) is sup.complete[(it.start, it.end)]
            elif it.kind == SUPER:
                ref = reconstruct([store.weighted[t] for t in range(it.start, it.end + 1)], n, "D")
                a = sup.adj(it)
                assert torch.equal(a["idx"], ref["idx"]) and torch.equal(a["vals"], ref["vals"])
            else:
                assert it.start == it.end
    assert sup.n_complete_builds == builds == sum(g.size > 1 for g in groups)


@needs_q75
@needs_widths
def test_compressed_features_fit_width_without_clamping():
    """bitcoinalpha (widened 67 -> 86): every C / D input of every configuration is a valid 1-hot of
    its binary out-degree, C and D features and masks agree, masks follow tu.get_node_mask."""
    for sim in SIMS:
        cfgC, store, groups, hC, bC, w = histories_and_inputs("bitcoinalpha", "egcn_o", "C", sim)
        _, _, _, hD, bD, wD = histories_and_inputs("bitcoinalpha", "egcn_o", "D", sim)
        assert w == wD == 86 and store.feats_per_node == 67 and hC == hD
        n = store.num_nodes
        for it in {it for h in hC.values() for it in h}:
            gC, gD = bC.get(it), bD.get(it)
            adj = store.weighted[it.start] if it.kind == ORIGINAL else bC.supers.adj(it)
            f = gC.feats.coalesce()
            assert gC.feats.shape == (n, w)
            idx = f.indices()
            assert idx[1].max() < w and idx[1].min() >= 0
            assert torch.equal(idx[0], torch.arange(n)) and torch.equal(f.values(), torch.ones(n))
            assert torch.equal(idx[1], torch.bincount(adj["idx"][:, 0], minlength=n))
            assert torch.equal(gC.feats.to_dense(), gD.feats.to_dense()) and torch.equal(gC.mask, gD.mask)
            assert torch.equal(gC.mask.view(-1), tu.get_node_mask(adj, n))


@needs_q75
@needs_widths
def test_uncompressed_baseline_keeps_original_inputs_and_width():
    cfg, store, groups, hist, bank, width = histories_and_inputs("bitcoinalpha", "egcn_h", rx.UNCOMPRESSED, "-")
    assert hist is None and bank is None and width == store.feats_per_node == store.max_deg == 67
    exp = Experiment(cfg, store, groups, 1, "cpu")
    for idx, h in exp.histories.items():
        assert all(it.kind == ORIGINAL for it in h)


def test_trainer_refuses_train_only_compression():
    from tests.test_model_integration import config, raw_dataset
    from data.snapshots import SnapshotStore
    st = SnapshotStore(raw_dataset(), 1)
    with pytest.raises(ValueError, match="train-only compression"):
        Experiment(config("egcn_o"), st, [Group(0, 1)] + [Group(t, t) for t in range(2, st.T)], 1, "cpu")
