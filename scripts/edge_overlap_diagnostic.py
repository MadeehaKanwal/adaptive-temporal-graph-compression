"""Diagnostic: edge overlap behind the Q75 supersnapshots. Read-only; nothing is recomputed upstream.

Reuses outputs/q75_compression/{pairs_six_methods,thresholds_q75,merge_log,global_groups}.csv.
Edge sets: the effective directed (source, target) pairs of each original coalesced snapshot
(SnapshotStore.weighted[t]['idx'], adj_mat_time_window = 1), weights ignored.
Pair status per method (within-split pairs only; boundary pairs are 'ineligible'):
  accepted          pair was used to join two groups
  qualified_capped  score >= Q75 but the join would exceed 3 snapshots
  below_q75         eligible, score < Q75
  ineligible        boundary-crossing or |P_t| = 0
"Near-zero overlap" is reported at two levels: J_E = 0 and J_E < 0.01.

Run: python scripts/edge_overlap_diagnostic.py -> outputs/edge_overlap_diagnostic/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402
from compression.global_grouping import edge_keys  # noqa: E402
from data.dataset_registry import LINKPRED_DATASETS, load_config, load_raw  # noqa: E402
from data.snapshots import SnapshotStore  # noqa: E402

V2 = OUT_ROOT
IN = V2 / "q75_compression"
OUT = V2 / "edge_overlap_diagnostic"
METHODS = ["mult_mean", "add_mean", "soft_mean", "mult_b32", "add_b32", "soft_b32"]
SPLITS = ["train", "val", "test"]
STATUS_COL = {"accepted": "#d62728", "qualified_capped": "#ff7f0e", "below_q75": "#7f7f7f", "ineligible": "#c7c7c7"}
SHORT = {"sbm50": "SBM50", "bitcoinotc": "Bitcoin OTC", "bitcoinalpha": "Bitcoin Alpha",
         "uc_irv_mess": "UCI-Message", "autonomous_syst": "AS-733"}
ORDER = ["bitcoinotc", "bitcoinalpha", "uc_irv_mess", "sbm50", "autonomous_syst"]


def edge_sets(d):
    cfg = load_config(d, "egcn_o")
    store = SnapshotStore(load_raw(d), cfg.adj_mat_time_window, use_1_hot=cfg.use_1_hot_node_feats)
    return [edge_keys(a["idx"], store.num_nodes).unique().numpy() for a in store.weighted]


def pair_table(d, E, scores, thr, log):
    rows = []
    sc = scores[scores.dataset == d].sort_values("t").reset_index(drop=True)
    for _, r in sc.iterrows():
        a, b = E[r.t], E[r.t1]
        inter = np.intersect1d(a, b, assume_unique=True).size
        union = a.size + b.size - inter
        base = {"dataset": d, "t": r.t, "t1": r.t1, "split": r.split, "eligible": bool(r.merge_eligible),
                "persistent": r.persistent, "J_V": r.J_V, "E_t": a.size, "E_t1": b.size, "E_inter": inter,
                "E_union": union, "J_E": inter / union if union else np.nan}
        for m in METHODS:
            th = thr[(d, m)]
            lg = log.get((d, m, r.t))
            if not r.merge_eligible:
                st = "ineligible"
            elif lg is not None:
                st = "accepted" if lg else "qualified_capped"
            else:
                assert not (r[m] >= th), "qualified pair missing from merge log"
                st = "below_q75"
            rows.append({**base, "method": m, "score": r[m], "Q75": th, "status": st})
    return pd.DataFrame(rows)


def group_table(d, E, groups):
    rows = []
    for _, g in groups[(groups.dataset == d) & (groups["size"] > 1)].iterrows():
        members = [E[t] for t in range(g.start, g.end + 1)]
        allk = np.concatenate(members)
        _, cnt = np.unique(allk, return_counts=True)
        exact = {k: int((cnt == k).sum()) for k in (1, 2, 3)}
        kept = exact[2] + exact[3] if g["size"] == 3 else exact[2]
        assert kept == g.retained_edges and cnt.size == g.distinct_edges  # matches the saved compression
        r = {"dataset": d, "method": g.method, "split": g.split, "start": g.start, "end": g.end, "size": g["size"],
             "orig_edges_mean": float(np.mean([m.size for m in members])),
             "orig_edges_min": int(min(m.size for m in members)), "orig_edges_max": int(max(m.size for m in members)),
             "distinct_edges": int(cnt.size), "in_exactly_1": exact[1], "in_exactly_2": exact[2],
             "in_exactly_3": exact[3], "super_edges": kept, "retained_pct": 100 * kept / cnt.size,
             "super_over_orig_mean_pct": 100 * kept / np.mean([m.size for m in members]),
             "is_empty": kept == 0}
        if g["size"] == 2:
            r["J_E"] = kept / cnt.size  # |E_t ∩ E_t+1| / |E_t ∪ E_t+1|
        else:
            r["J_E_pair_a"] = np.intersect1d(members[0], members[1]).size / np.union1d(members[0], members[1]).size
            r["J_E_pair_b"] = np.intersect1d(members[1], members[2]).size / np.union1d(members[1], members[2]).size
        rows.append(r)
    return pd.DataFrame(rows)


def selection_summary(P):
    rows = []
    for (d, m, s), g in P[P.eligible].groupby(["dataset", "method", "split"], sort=False):
        acc, qual, below = g[g.status == "accepted"], g[g.status.isin(["accepted", "qualified_capped"])], g[g.status == "below_q75"]
        rho, pv = spearmanr(g.score, g.J_E) if len(g) >= 3 and g.J_E.nunique() > 1 else (np.nan, np.nan)
        rows.append({"dataset": d, "method": m, "split": s, "eligible_pairs": len(g), "qualified": len(qual),
                     "accepted": len(acc), "qualified_capped": int((g.status == "qualified_capped").sum()),
                     "JE_med_accepted": acc.J_E.median(), "JE_mean_accepted": acc.J_E.mean(),
                     "JE_med_qualified": qual.J_E.median(), "JE_med_below": below.J_E.median(),
                     "JE_mean_below": below.J_E.mean(), "JE_max_all_eligible": g.J_E.max(),
                     "spearman_score_JE": rho, "spearman_p": pv,
                     "spearman_JV_JE": spearmanr(g.J_V, g.J_E).correlation if len(g) >= 3 else np.nan,
                     "qualified_JE_eq0": int((qual.J_E == 0).sum()), "qualified_JE_lt001": int((qual.J_E < 0.01).sum())})
    return pd.DataFrame(rows)


def quality_summary(G):
    rows = []
    for (d, m, s), g in G.groupby(["dataset", "method", "split"], sort=False):
        g2, g3 = g[g["size"] == 2], g[g["size"] == 3]
        rows.append({"dataset": d, "method": m, "split": s, "groups_size2": len(g2), "groups_size3": len(g3),
                     "JE_mean_size2": g2.J_E.mean() if len(g2) else np.nan,
                     "JE_median_size2": g2.J_E.median() if len(g2) else np.nan,
                     "retained_pct_size2": 100 * g2.super_edges.sum() / g2.distinct_edges.sum() if len(g2) else np.nan,
                     "retained_pct_size3": 100 * g3.super_edges.sum() / g3.distinct_edges.sum() if len(g3) else np.nan,
                     "size3_share_in_exactly_1_pct": 100 * g3.in_exactly_1.sum() / g3.distinct_edges.sum() if len(g3) else np.nan,
                     "size3_share_in_exactly_3_pct": 100 * g3.in_exactly_3.sum() / g3.distinct_edges.sum() if len(g3) else np.nan,
                     "empty_pct": 100 * g.is_empty.mean(),
                     "orig_edges_median": g.orig_edges_mean.median(), "super_edges_median": g.super_edges.median(),
                     "super_over_orig_median_pct": g.super_over_orig_mean_pct.median()})
    return pd.DataFrame(rows)


def score_bins(P):
    """Descriptive: J_E of eligible training pairs in score bands defined by the existing Q50/Q75/Q90
    of that training distribution (no threshold is chosen or changed)."""
    rows = []
    for (d, m), g in P[P.eligible & (P.split == "train")].groupby(["dataset", "method"], sort=False):
        q50, q75, q90 = np.percentile(g.score, [50, 75, 90])
        for name, sel in (("<Q50", g.score < q50), ("Q50-Q75", (g.score >= q50) & (g.score < q75)),
                          ("Q75-Q90", (g.score >= q75) & (g.score < q90)), (">=Q90", g.score >= q90)):
            rows.append({"dataset": d, "method": m, "band": name, "pairs": int(sel.sum()),
                         "JE_median": g.J_E[sel].median(), "JE_mean": g.J_E[sel].mean(), "JE_max": g.J_E[sel].max()})
    return pd.DataFrame(rows)


def plot_scatter(d, P):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharey=True)
    for ax, m in zip(axes.flat, METHODS):
        g = P[(P.dataset == d) & (P.method == m) & P.eligible]
        for st in ["below_q75", "qualified_capped", "accepted"]:
            h = g[g.status == st]
            for s, mk in zip(SPLITS, ("o", "s", "^")):
                hh = h[h.split == s]
                ax.scatter(hh.score, hh.J_E, s=18, marker=mk, color=STATUS_COL[st], alpha=0.8,
                           label=f"{st} ({s})" if ax is axes.flat[0] else None)
        ax.axvline(g.Q75.iloc[0], color="black", ls="--", lw=1)
        tr = g[g.split == "train"]
        rho = spearmanr(tr.score, tr.J_E).correlation
        ax.set_title(f"{m}   Spearman(train) = {rho:.2f}", fontsize=9)
        ax.set_xlabel("similarity score")
    for ax in axes[:, 0]:
        ax.set_ylabel("edge Jaccard J_E(G_t, G_t+1)")
    axes.flat[0].legend(fontsize=6, ncol=1, loc="upper left")
    fig.suptitle(f"{SHORT[d]}: similarity vs edge overlap of consecutive pairs (dashed = training Q75; "
                 "o train, ■ val, ▲ test)")
    fig.tight_layout()
    fig.savefig(OUT / f"{d}_score_vs_edge_jaccard.png", dpi=130)
    plt.close(fig)


def plot_overview(P, G):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    # (a) J_E of all eligible pairs, by dataset: accepted (any method) vs never accepted
    ax = axes[0]
    data, labels, cols = [], [], []
    for d in ORDER:
        g = P[(P.dataset == d) & P.eligible]
        acc_t = set(g[g.status == "accepted"].t)
        per = g.drop_duplicates("t")
        data += [per[per.t.isin(acc_t)].J_E.to_numpy(), per[~per.t.isin(acc_t)].J_E.to_numpy()]
        labels += [f"{SHORT[d]}\nmerged", "\nnever"]
        cols += ["#d62728", "#7f7f7f"]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_ylabel("edge Jaccard (symlog)")
    ax.set_title("(a) J_E: pairs merged by any method vs never merged")
    # (b) retained % by group size
    ax = axes[1]
    x = np.arange(len(ORDER))
    for off, sz, c in ((-0.18, 2, "#1f77b4"), (0.18, 3, "#9467bd")):
        vals = []
        for d in ORDER:
            g = G[(G.dataset == d) & (G["size"] == sz)]
            vals.append(100 * g.super_edges.sum() / g.distinct_edges.sum() if len(g) else np.nan)
        ax.bar(x + off, vals, 0.36, color=c, label=f"size-{sz} groups")
        for xi, v in zip(x + off, vals):
            if np.isfinite(v):
                ax.text(xi, v + 1, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x, [SHORT[d] for d in ORDER], fontsize=8)
    ax.set_ylabel("% of distinct edges retained (all methods pooled)")
    ax.set_title("(b) majority-vote retention by group size")
    ax.legend(fontsize=8)
    # (c) original vs supersnapshot edge counts
    ax = axes[2]
    data, labels = [], []
    for d in ORDER:
        g = G[G.dataset == d].drop_duplicates(["start", "end"])
        data += [g.orig_edges_mean.to_numpy(), np.maximum(g.super_edges.to_numpy(), 0.5)]
        labels += [f"{SHORT[d]}\norig", "\nsuper"]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("#7f7f7f" if i % 2 == 0 else "#2ca02c"); patch.set_alpha(0.6)
    ax.set_yscale("log")
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
    ax.set_ylabel("directed edges (log; empty shown at 0.5)")
    ax.set_title("(c) member-snapshot mean vs supersnapshot edge count\n(distinct merged groups)")
    fig.tight_layout()
    fig.savefig(OUT / "overview_edge_overlap.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(IN / "pairs_six_methods.csv", float_precision="round_trip")
    t = pd.read_csv(IN / "thresholds_q75.csv", float_precision="round_trip")
    thr = {(r.dataset, r.method): r.Q75 for r in t.itertuples()}
    ml = pd.read_csv(IN / "merge_log.csv")
    log = {(r.dataset, r.method, r.t): bool(r.merged) for r in ml.itertuples()}
    groups = pd.read_csv(IN / "global_groups.csv")
    P, G = [], []
    for d in LINKPRED_DATASETS:
        E = edge_sets(d)
        P.append(pair_table(d, E, scores, thr, log))
        G.append(group_table(d, E, groups))
        print(f"[{d}] edges per snapshot median {int(np.median([e.size for e in E]))}", flush=True)
    P, G = pd.concat(P, ignore_index=True), pd.concat(G, ignore_index=True)
    # the accepted pairs in the pair table are exactly the internal pairs of the saved groups
    for (d, m), g in G.groupby(["dataset", "method"]):
        internal = sorted(t for s, e in zip(g.start, g.end) for t in range(s, e))
        assert internal == sorted(P[(P.dataset == d) & (P.method == m) & (P.status == "accepted")].t)
    P.to_csv(OUT / "pairs_edge_overlap.csv", index=False)
    G.to_csv(OUT / "merged_groups_edge_overlap.csv", index=False)
    S, Q, B = selection_summary(P), quality_summary(G), score_bins(P)
    S.to_csv(OUT / "selection_vs_overlap.csv", index=False)
    Q.to_csv(OUT / "supersnapshot_quality.csv", index=False)
    B.to_csv(OUT / "edge_jaccard_by_score_band_train.csv", index=False)
    hi = P[P.status.isin(["accepted", "qualified_capped"]) & (P.J_E < 0.01)]
    hi.to_csv(OUT / "qualified_pairs_near_zero_overlap.csv", index=False)
    for d in LINKPRED_DATASETS:
        plot_scatter(d, P)
    plot_overview(P, G)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    # dataset-level pair overlap, independent of method
    per = P[P.method == METHODS[0]]
    print("== edge Jaccard of all within-split consecutive pairs (method-independent) ==")
    print(per[per.split.isin(SPLITS)].groupby(["dataset", "split"]).J_E.describe(percentiles=[.5, .9]).round(4).to_string())
    print("== selection vs overlap ==")
    print(S.round(4).to_string(index=False))
    print("== supersnapshot quality ==")
    print(Q.round(3).to_string(index=False))
    print("== J_E by training score band ==")
    print(B.round(4).to_string(index=False))
    print(f"qualified pairs with J_E < 0.01: {len(hi)} rows; J_E == 0: {int((hi.J_E == 0).sum())}")
    print("DONE")


if __name__ == "__main__":
    main()
