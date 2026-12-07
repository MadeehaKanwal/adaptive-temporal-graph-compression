"""Churn-aware similarity fusion: score distributions for initial threshold selection.

Reuses existing results only (nothing is retrained or recomputed from embeddings):
  outputs/pooling_comparison/all_pairs.csv  raw mean / bottom-20% persistent-node cosine (frozen BGRL)
  outputs/node_overlap/all_pairs.csv        node-set Jaccard (used as a cross-check of J_V)

Per pair (G_t, G_t+1):
  c_v = (1 + cos) / 2. This is linear, so mean(c_v) = (1 + mean cos) / 2, and the mean of the lowest k
  values of c_v = (1 + mean of the lowest k raw cosines) / 2, with k = max(1, ceil(0.2 |P_t|)).
  S_P  = pooled normalized cosine (mean or bottom-20%)
  J_V  = |V_t ∩ V_t+1| / |V_t ∪ V_t+1|
  mult = S_P * J_V^0.5     add = 0.8 S_P + 0.2 J_V     soft = S_P * (1 - 0.5 (1 - J_V))
  |P_t| = 0: J_V = 0 (union is nonempty), S_P and all fused scores NaN, merge_eligible = False.
Boundary-crossing pairs stay in the CSV (merge_eligible = False) and are excluded from the
distribution analysis. Percentiles come from valid training pairs (numpy linear interpolation).
No threshold is chosen here.

Run: python scripts/similarity_fusion.py   -> outputs/similarity_fusion/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402
from data.dataset_registry import LINKPRED_DATASETS  # noqa: E402

IN_POOL = OUT_ROOT / "pooling_comparison" / "all_pairs.csv"
IN_JAC = OUT_ROOT / "node_overlap" / "all_pairs.csv"
OUT = OUT_ROOT / "similarity_fusion"
SPLITS = ["train", "val", "test"]
COLORS = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}
POOLS = {"mean": "mean_cos", "b20": "bottom20_cos"}
FORMULAS = ["mult", "add", "soft"]
FCOL = {"mult": "#1f77b4", "add": "#d62728", "soft": "#2ca02c"}
QS = [50, 75, 90]


def build():
    df = pd.read_csv(IN_POOL)
    df["union"] = df.nodes_t + df.nodes_t1 - df.persistent
    assert (df.union > 0).all()
    df["J_V"] = df.persistent / df.union
    # cross-check against node_overlap Jaccard (within-split pairs only there)
    j = pd.read_csv(IN_JAC)[["dataset", "t", "jaccard"]]
    m = df.merge(j, on=["dataset", "t"], how="inner")
    assert len(m) == int((~df.boundary_crossing).sum())
    assert np.allclose(m.J_V, m.jaccard, atol=1e-12, rtol=0)
    df["k1_flag"] = (df.status == "ok") & (df.k_bottom == 1)
    df["merge_eligible"] = (df.status == "ok") & (~df.boundary_crossing)
    for p, col in POOLS.items():
        df[f"cos_raw_{p}"] = df[col]
        sp = (1 + df[col]) / 2
        df[f"S_P_{p}"] = sp
        df[f"mult_{p}"] = sp * np.sqrt(df.J_V)
        df[f"add_{p}"] = 0.8 * sp + 0.2 * df.J_V
        df[f"soft_{p}"] = sp * (1 - 0.5 * (1 - df.J_V))
    cols = ["dataset", "t", "t1", "split", "boundary_crossing", "status", "merge_eligible", "nodes_t", "nodes_t1",
            "persistent", "union", "J_V", "k_bottom", "k1_flag"]
    for p in POOLS:
        cols += [f"cos_raw_{p}", f"S_P_{p}"] + [f"{f}_{p}" for f in FORMULAS]
    return df[cols]


def score_cols():
    return [(f, p, f"{f}_{p}") for p in POOLS for f in FORMULAS]


def largest_gap(v, lo):
    """Largest difference between consecutive sorted scores among scores >= lo."""
    s = np.sort(v[v >= lo])
    if len(s) < 2:
        return np.nan, np.nan, np.nan
    d = np.diff(s)
    i = int(np.argmax(d))
    return float(d[i]), float(s[i]), float(s[i + 1])


def percentiles(df):
    rows = []
    for name in LINKPRED_DATASETS:
        tr = df[(df.dataset == name) & (df.split == "train") & df.merge_eligible]
        n = len(tr)
        for f, p, c in score_cols() + [("S_P", p, f"S_P_{p}") for p in POOLS] + [("J_V", "-", "J_V")]:
            v = tr[c].to_numpy()
            q = {k: float(np.percentile(v, k)) for k in QS}
            g, g_lo, g_hi = largest_gap(v, q[50])
            r = {"dataset": name, "score": f, "pooling": p, "valid_train_pairs": n,
                 "k1_train_pairs": int(tr.k1_flag.sum()), "min": v.min(), "max": v.max(), "sd": v.std(ddof=1)}
            for k in QS:
                r[f"Q{k}"] = q[k]
            for k in QS:
                sel = v >= q[k]
                r[f"n_ge_Q{k}"] = int(sel.sum())
                r[f"pct_ge_Q{k}"] = 100 * sel.mean()
                r[f"k1_ge_Q{k}"] = int((sel & tr.k1_flag.to_numpy()).sum())
            r.update({"upper_gap": g, "upper_gap_from": g_lo, "upper_gap_to": g_hi,
                      "n_above_upper_gap": int((v > g_lo).sum()) if np.isfinite(g) else 0,
                      "upper_gap_over_IQR": g / (q[75] - float(np.percentile(v, 25)))
                      if q[75] > np.percentile(v, 25) else np.nan})
            rows.append(r)
    return pd.DataFrame(rows)


def rankings(df):
    """Spearman correlations between scores and top-quartile overlap, valid training pairs."""
    rows = []
    for name in LINKPRED_DATASETS:
        tr = df[(df.dataset == name) & (df.split == "train") & df.merge_eligible]
        for p in POOLS:
            names = [f"S_P_{p}", "J_V"] + [f"{f}_{p}" for f in FORMULAS]
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    qa, qb = np.percentile(tr[a], 75), np.percentile(tr[b], 75)
                    ta, tb = set(tr.t[tr[a] >= qa]), set(tr.t[tr[b] >= qb])
                    rows.append({"dataset": name, "pooling": p, "a": a, "b": b,
                                 "spearman": spearmanr(tr[a], tr[b]).correlation,
                                 "top25_overlap": len(ta & tb) / max(1, min(len(ta), len(tb)))})
        for f in FORMULAS:
            a, b = f"{f}_mean", f"{f}_b20"
            qa, qb = np.percentile(tr[a], 75), np.percentile(tr[b], 75)
            ta, tb = set(tr.t[tr[a] >= qa]), set(tr.t[tr[b] >= qb])
            rows.append({"dataset": name, "pooling": "mean_vs_b20", "a": a, "b": b,
                         "spearman": spearmanr(tr[a], tr[b]).correlation,
                         "top25_overlap": len(ta & tb) / max(1, min(len(ta), len(tb)))})
    return pd.DataFrame(rows)


def plot_hist(name, df, pct):
    tr = df[(df.dataset == name) & (df.split == "train") & df.merge_eligible]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for i, p in enumerate(POOLS):
        for j, f in enumerate(FORMULAS):
            ax = axes[i, j]
            c = f"{f}_{p}"
            v = tr[c].to_numpy()
            bins = np.histogram_bin_edges(v, bins=30)
            k1 = tr.k1_flag.to_numpy()
            ax.hist([v[~k1], v[k1]], bins=bins, stacked=True, color=[FCOL[f], "#bbbbbb"],
                    label=["|P_t| > 5", "k = 1 (|P_t| <= 5)"], edgecolor="white", lw=0.3)
            r = pct[(pct.dataset == name) & (pct.score == f) & (pct.pooling == p)].iloc[0]
            for k, ls in zip(QS, (":", "--", "-")):
                ax.axvline(r[f"Q{k}"], color="black", ls=ls, lw=1, label=f"Q{k} = {r[f'Q{k}']:.4f}")
            ax.set_title(f"{f}, {p} pooling (n = {len(v)})", fontsize=10)
            ax.set_xlabel("score")
            ax.set_ylabel("training pairs")
            ax.legend(fontsize=7)
    fig.suptitle(f"{name}: training-only similarity-score histograms (valid within-train pairs)")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_train_histograms.png", dpi=140)
    plt.close(fig)


def plot_timeline(name, df):
    d = df[df.dataset == name].reset_index(drop=True)
    w = d[~d.boundary_crossing]
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.2]})
    for ax in axes:
        for s in SPLITS:
            ts = w[w.split == s].t
            if len(ts):
                ax.axvspan(ts.min() - 0.5, ts.max() + 0.5, color=COLORS[s], alpha=0.10, lw=0,
                           label=f"{s} pairs {ts.min()}-{ts.max()}" if ax is axes[0] else None)
        for x in d[d.boundary_crossing].t:
            ax.axvline(x, color="black", ls=":", lw=1)
        for t in d[d.status == "no_persistent_nodes"].t:
            ax.axvline(t, color="red", ls="--", lw=1)
    hide = lambda c: np.where(d.boundary_crossing, np.nan, d[c])  # noqa: E731
    for ax, p in zip(axes[:2], POOLS):
        for f in FORMULAS:
            ax.plot(d.t, hide(f"{f}_{p}"), color=FCOL[f], lw=1.3, marker=".", ms=3, label=f)
        ax.plot(d.t, hide(f"S_P_{p}"), color="#555555", lw=0.9, ls="--", label="S_P (normalized cosine)")
        ax.plot(d.t, hide("J_V"), color="#9467bd", lw=0.9, ls="-.", label="J_V (node Jaccard)")
        k1 = d.k1_flag & ~d.boundary_crossing
        if k1.any():
            ax.scatter(d.t[k1], d[f"S_P_{p}"][k1], s=40, facecolors="none", edgecolors="black",
                       label="k = 1 (|P_t| <= 5), circled on S_P")
        ax.set_ylabel(f"{p} pooling")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    axes[0].plot([], [], color="black", ls=":", lw=1, label="boundary-crossing pair (excluded)")
    if (d.status == "no_persistent_nodes").any():
        axes[0].plot([], [], color="red", ls="--", lw=1, label="|P_t| = 0 (fused NaN, ineligible)")
    axes[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    axes[0].set_title(f"{name}: fused similarity scores over the full timeline")
    axes[2].bar(d.t, np.where(d.boundary_crossing, 0, d.persistent), color="#7f7f7f", width=0.8)
    axes[2].set_yscale("symlog", linthresh=10)
    axes[2].set_ylabel("|P_t|")
    axes[2].set_xlabel("consecutive snapshot pair index t  (G_t, G_t+1)")
    axes[2].set_xlim(-0.5, len(d) - 0.5)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_timeline.png", dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_csv(OUT / "all_pairs.csv", index=False)
    for name in LINKPRED_DATASETS:
        df[df.dataset == name].to_csv(OUT / f"{name}_pairs.csv", index=False)
    pct = percentiles(df)
    pct.to_csv(OUT / "train_percentiles.csv", index=False)
    rk = rankings(df)
    rk.to_csv(OUT / "train_rankings.csv", index=False)
    for name in LINKPRED_DATASETS:
        plot_hist(name, df, pct)
        plot_timeline(name, df)
        d = df[df.dataset == name]
        print(f"[{name}] pairs {len(d)}, boundary {int(d.boundary_crossing.sum())}, no persistent "
              f"{int((d.status != 'ok').sum())}, merge-eligible {int(d.merge_eligible.sum())}, "
              f"valid train {int(((d.split == 'train') & d.merge_eligible).sum())}, "
              f"k1 train {int(((d.split == 'train') & d.merge_eligible & d.k1_flag).sum())}", flush=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(pct[["dataset", "score", "pooling", "valid_train_pairs", "min", "Q50", "Q75", "Q90", "max",
               "n_ge_Q75", "n_ge_Q90", "k1_ge_Q75", "upper_gap", "upper_gap_from", "upper_gap_to",
               "n_above_upper_gap", "upper_gap_over_IQR"]].round(4).to_string(index=False))
    print(rk.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
