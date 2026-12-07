"""Similarity-over-time figure and per-pair score tables for AS-733 and Bitcoin-OTC.

Reads only saved outputs of the existing pipeline (nothing is recomputed or retrained):
  outputs/q75_compression/pairs_six_methods.csv  per-pair J_V, S_P (mean / b32), mult/add/soft scores
  outputs/q75_compression/thresholds_q75.csv     Q75 theta per dataset and configuration
  outputs/q75_compression/global_groups.csv      the greedy Q75 global groups
  outputs/q75_compression/merge_log.csv          used only to cross-check the merged flags

merged = 1 when t and t+1 fall in the same mult_b32 global group (actual greedy merge, size <= 3,
split-bounded). % sequence reduction = (T - number of groups) / T * 100.

Writes results/similarity_scores/<dataset>.csv and figures/similarity_over_time.{png,pdf}.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402
Q75 = OUT_ROOT / "q75_compression"
OUT_CSV = OUT_ROOT / "similarity_scores"
OUT_FIG = OUT_ROOT / "figures"
DATASETS = [("autonomous_syst", "AS-733"), ("bitcoinotc", "Bitcoin-OTC")]
CFG = "mult_b32"
OKABE_ITO = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "sky": "#56B4E9", "black": "#000000"}


def load():
    pairs = pd.read_csv(Q75 / "pairs_six_methods.csv", float_precision="round_trip")
    th = pd.read_csv(Q75 / "thresholds_q75.csv", float_precision="round_trip")
    groups = pd.read_csv(Q75 / "global_groups.csv")
    log = pd.read_csv(Q75 / "merge_log.csv")
    return pairs, th, groups, log


def build(ds, pairs, th, groups, log):
    p = pairs[pairs.dataset == ds].sort_values("t").reset_index(drop=True)
    if p.empty:
        raise SystemExit(f"STOP: no saved pair scores for {ds}")
    if not (p.status == "ok").all() or p[["J_V", "S_P_mean", "S_P_b32", CFG]].isna().any().any():
        raise SystemExit(f"STOP: {ds} has invalid or missing pair scores")
    if not (p.t1 == p.t + 1).all() or not (p.t == range(len(p))).all():
        raise SystemExit(f"STOP: {ds} pairs are not consecutive 0..T-2")
    row = th[(th.dataset == ds) & (th.method == CFG)]
    if len(row) != 1:
        raise SystemExit(f"STOP: no Q75 theta for {ds} / {CFG}")
    theta = float(row.Q75.iloc[0])

    g = groups[(groups.dataset == ds) & (groups.method == CFG)]
    if g.empty:
        raise SystemExit(f"STOP: no global groups for {ds} / {CFG}")
    T = len(p) + 1
    gid = {}
    for k, (s, e) in enumerate(zip(g.start, g.end)):
        for t in range(int(s), int(e) + 1):
            gid[t] = k
    if sorted(gid) != list(range(T)):
        raise SystemExit(f"STOP: {ds} groups do not cover snapshots 0..{T - 1}")
    merged = [int(gid[t] == gid[t + 1]) for t in p.t]

    # cross-check against the greedy merge log
    ml = log[(log.dataset == ds) & (log.method == CFG) & (log.merged)]
    if sorted(ml.t.tolist()) != [t for t, m in zip(p.t, merged) if m]:
        raise SystemExit(f"STOP: {ds} merged flags disagree with merge_log.csv")

    out = pd.DataFrame({
        "t": p.t,
        "S_P_mean": p.S_P_mean, "S_P_b32": p.S_P_b32, "J_V": p.J_V,
        "score_mult_mean": p.mult_mean, "score_mult_b32": p.mult_b32,
        "score_add_mean": p.add_mean, "score_add_b32": p.add_b32,
        "score_soft_mean": p.soft_mean, "score_soft_b32": p.soft_b32,
        "merged": merged,
    })
    n_groups = len(g)
    summary = {
        "dataset": ds, "pairs": len(p), "snapshots_T": T, "theta_mult_b32": theta,
        "S_P_b32_mean": out.S_P_b32.mean(), "S_P_b32_std": out.S_P_b32.std(),
        "J_V_mean": out.J_V.mean(), "J_V_std": out.J_V.std(),
        "score_mult_b32_mean": out.score_mult_b32.mean(), "score_mult_b32_std": out.score_mult_b32.std(),
        "pairs_merged": int(out.merged.sum()), "groups": n_groups,
        "seq_reduction_pct": 100.0 * (T - n_groups) / T,
    }
    return out, theta, summary


def figure(data):
    plt.rcParams.update({"font.family": "serif", "font.size": 12, "axes.titlesize": 12,
                         "axes.labelsize": 12, "legend.fontsize": 10, "xtick.labelsize": 10,
                         "ytick.labelsize": 10})
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 6.5), constrained_layout=True)
    for ax, (label, df, theta) in zip(axes, data):
        for t in df.t[df.merged == 1]:
            ax.axvspan(t - 0.5, t + 0.5, color=OKABE_ITO["sky"], alpha=0.3, lw=0)
        ax.plot(df.t, df.S_P_b32, color=OKABE_ITO["blue"], lw=1.3, label=r"$S_P$ (bottom 32%)")
        ax.plot(df.t, df.J_V, color=OKABE_ITO["orange"], lw=1.3, label=r"$J_V$")
        ax.plot(df.t, df.score_mult_b32, color=OKABE_ITO["green"], lw=1.3, label=r"score$_{\mathrm{mult}}$")
        ax.axhline(theta, color=OKABE_ITO["black"], ls="--", lw=1.0, label=r"$\theta$ (Q75)")
        ax.fill_between([], [], color=OKABE_ITO["sky"], alpha=0.3, label="merged pair")
        ax.set_title(rf"{label}: $\theta$ = {theta:.4f}")
        ax.set_xlim(-0.5, df.t.max() + 0.5)
        ax.set_ylabel("similarity")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=5, frameon=False)
    axes[-1].set_xlabel(r"snapshot pair index $t$  $(t, t+1)$")
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / "similarity_over_time.png", dpi=300)
    fig.savefig(OUT_FIG / "similarity_over_time.pdf")


def main():
    pairs, th, groups, log = load()
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    data, rows = [], []
    for ds, label in DATASETS:
        df, theta, summ = build(ds, pairs, th, groups, log)
        df.to_csv(OUT_CSV / f"{ds}.csv", index=False)
        data.append((label, df, theta))
        rows.append(summ | {"dataset": label})
    figure(data)
    s = pd.DataFrame(rows).set_index("dataset")
    pd.set_option("display.width", 200)
    print("Summary (mult_b32 configuration; std = sample std, ddof=1)")
    print(s.T.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
