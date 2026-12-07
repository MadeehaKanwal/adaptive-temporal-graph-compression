"""Q75 pipeline inputs for the EvolveGCN runs.

Reads the verified, unchanged outputs of scripts/q75_compression.py (outputs/q75_compression/):
  pairs_six_methods.csv  frozen-BGRL similarity of every consecutive pair, six configurations, eligibility
  thresholds_q75.csv     full-precision Q75 of the eligible TRAINING pairs, per configuration
  global_groups.csv      the Q75 global groups (methods C and D use them as they are)

Groups are rebuilt here from the scores and thresholds with the unchanged greedy rule (descending
score, ties by pair index, size <= 3, split-bounded, |P| > 0) and, for C / D, asserted equal to the
saved groups. The fixed training-derived thresholds are applied to eligible pairs in ALL splits.
Method B adds only the agreed empty-majority filter during greedy merging and is defined for
sbm50 and autonomous_syst only.

Compressed feature width (one per dataset, shared by C and D and by all six configurations):
    W = max(original width, 1 + max binary out-degree of any C/D input built from TRAINING snapshots)
over every complete group and every boundary-clipped part that a training-, validation- or test-sample
window uses (EvolveGCN-O and -H). Validation / test inputs are only checked against W, never used to
set it. B keeps the original width; its inputs are checked against it.
"""
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch

from compression.global_grouping import global_groups, majority_nonempty, validate_groups
from compression.merging import Group
from data.dataset_registry import LINKPRED_DATASETS, compute_splits
from windowing.boundary_handler import ORIGINAL, SUPER, HistoryItem
from windowing.reconstruction_windows import SupersnapshotStore, all_method_histories
from paths import OUT

ROOT = Path(__file__).resolve().parent.parent
Q75_DIR = OUT / "q75_compression"
SIMS = ["mult_mean", "add_mean", "soft_mean", "mult_b32", "add_b32", "soft_b32"]
RECONS = ("C", "D", "B")
B_DATASETS = ("sbm50", "autonomous_syst")
VARIANTS = ("egcn_o", "egcn_h")


def datasets_for(recon: str) -> List[str]:
    if recon not in RECONS:
        raise ValueError(f"unknown reconstruction method {recon!r}")
    return list(B_DATASETS) if recon == "B" else list(LINKPRED_DATASETS)


def splits_for(raw, cfg):
    return compute_splits(raw.min_time, raw.max_time, cfg.train_proportion, cfg.dev_proportion, cfg.num_hist_steps)


def regions(raw, cfg) -> List[str]:
    """Split label of every original snapshot (train = 0..dev.start-1, val = dev, test = test.start..T-1)."""
    sp = splits_for(raw, cfg)
    return ["train"] * sp.dev.start + ["val"] * len(sp.dev) + ["test"] * (raw.max_time + 1 - sp.test.start)


class Q75Inputs:
    def __init__(self, q75_dir: Path = Q75_DIR):
        self.dir = Path(q75_dir)
        self.pairs = pd.read_csv(self.dir / "pairs_six_methods.csv", float_precision="round_trip")
        self.thresholds = pd.read_csv(self.dir / "thresholds_q75.csv", float_precision="round_trip")
        self.saved = pd.read_csv(self.dir / "global_groups.csv")

    def theta(self, dataset: str, sim: str) -> float:
        row = self.thresholds[(self.thresholds.dataset == dataset) & (self.thresholds.method == sim)]
        if len(row) != 1:
            raise KeyError(f"no Q75 threshold for {dataset} / {sim}")
        return float(row.Q75.iloc[0])

    def saved_groups(self, dataset: str, sim: str) -> List[Group]:
        g = self.saved[(self.saved.dataset == dataset) & (self.saved.method == sim)]
        return [Group(int(a), int(b)) for a, b in zip(g.start, g.end)]

    def groups(self, dataset: str, sim: str, recon: str, store, reg: List[str]) -> List[Group]:
        if sim not in SIMS:
            raise ValueError(f"unknown similarity configuration {sim!r}")
        if dataset not in datasets_for(recon):
            raise ValueError(f"method {recon} is not run on {dataset}")
        sc = self.pairs[self.pairs.dataset == dataset].sort_values("t")
        if len(sc) != store.T - 1 or len(reg) != store.T:
            raise AssertionError("pair table does not match the dataset's timeline")
        accept = None
        if recon == "B":
            n = store.num_nodes
            accept = lambda s, e: majority_nonempty([store.weighted[t] for t in range(s, e + 1)], n)  # noqa: E731
        groups, _ = global_groups(sc[sim].to_numpy(), sc.merge_eligible.to_numpy(), self.theta(dataset, sim),
                                  reg, accept=accept)
        validate_groups(groups, reg)
        if recon in ("C", "D") and groups != self.saved_groups(dataset, sim):
            raise AssertionError(f"Q75 groups of {dataset} / {sim} differ from the saved global_groups.csv")
        return groups


def history_items(groups, raw, cfgs, recon, sup) -> Dict[tuple, HistoryItem]:
    """Every distinct reconstructed input: all complete groups, plus the clipped parts that any window
    of EvolveGCN-O or -H (train, validation and test samples) uses."""
    items = {(g.start, g.end): HistoryItem(SUPER, g.start, g.end, "complete") for g in groups if g.size > 1}
    for cfg in cfgs.values():
        for h in all_method_histories(groups, splits_for(raw, cfg), cfg.num_hist_steps, recon, sup).values():
            for it in h:
                if it.kind != ORIGINAL:
                    items[(it.start, it.end)] = it
    return items


def max_out_degree(adj, n) -> int:
    return int(torch.bincount(adj["idx"][:, 0], minlength=n).max())


def feature_widths(dataset: str, store, cfgs, inputs: Q75Inputs) -> dict:
    """Compressed widths for one dataset by the rule in the module docstring, with the held-out check."""
    raw, n = store.raw, store.num_nodes
    reg = regions(raw, cfgs["egcn_o"])
    if reg != regions(raw, cfgs["egcn_h"]):
        raise AssertionError("EvolveGCN-O and -H split regions differ")
    orig = store.max_deg
    deg = {"train": 0, "val": 0, "test": 0}
    per_sim = {}
    for sim in SIMS:
        groups = inputs.groups(dataset, sim, "C", store, reg)
        sup_c, sup_d = SupersnapshotStore(store, groups, "C"), SupersnapshotStore(store, groups, "D")
        sim_deg = {"train": 0, "val": 0, "test": 0}
        for (s, e), it in history_items(groups, raw, cfgs, "C", sup_c).items():
            a_c, a_d = sup_c.adj(it), sup_d.adj(it)
            if not torch.equal(a_c["idx"], a_d["idx"]):
                raise AssertionError("C and D edge identities differ")
            sim_deg[reg[s]] = max(sim_deg[reg[s]], max_out_degree(a_c, n))
        per_sim[sim] = sim_deg
        deg = {k: max(deg[k], sim_deg[k]) for k in deg}
    width = max(orig, deg["train"] + 1)
    out = {"dataset": dataset, "original_width": orig, "original_max_out_degree": orig - 1,
           "CD_width": width, "CD_max_out_degree": deg, "CD_max_out_degree_per_sim": per_sim,
           "CD_widened": width > orig, "CD_heldout_fits": deg["val"] < width and deg["test"] < width}
    if dataset in B_DATASETS:
        b_deg = {"train": 0, "val": 0, "test": 0}
        for sim in SIMS:
            groups = inputs.groups(dataset, sim, "B", store, reg)
            sup = SupersnapshotStore(store, groups, "B")
            for (s, e), it in history_items(groups, raw, cfgs, "B", sup).items():
                b_deg[reg[s]] = max(b_deg[reg[s]], max_out_degree(sup.adj(it), n))
        out.update(B_width=orig, B_max_out_degree=b_deg, B_fits=max(b_deg.values()) < orig)
    return out


def width_for(widths: dict, dataset: str, recon: str) -> int:
    w = widths[dataset]
    if recon in ("C", "D"):
        if not w["CD_heldout_fits"]:
            raise ValueError(f"{dataset}: validation/test C/D degrees exceed the training-derived width; "
                             "decision needed before running")
        return int(w["CD_width"])
    if recon == "B":
        if dataset not in B_DATASETS or not w.get("B_fits"):
            raise ValueError(f"{dataset}: method B not prepared or its degrees exceed the original width")
        return int(w["B_width"])
    raise ValueError(recon)
