"""Mean vs bottom-20% pooling of persistent-node cosine, per consecutive original snapshot pair.

Embeddings: frozen ONLINE encoder of outputs/checkpoints/<dataset>/bgrl.pt (full-sequence BGRL),
CPU, original uncompressed snapshots from data.dataset_registry.load_dataset.
  P_t      = V_t ∩ V_t+1 by original global node id
  c_v      = cos(z_t[v], z_t+1[v]) (raw cosine)
  mean     = mean of c_v over P_t
  bottom20 = mean of the k_t smallest c_v, k_t = max(1, ceil(0.20 |P_t|))
  |P_t| = 0 -> both NaN, status no_persistent_nodes.
Splits: agreed snapshot regions (train incl. initial history, val, test incl. final snapshot).
Boundary-crossing pairs are saved in the CSV, labelled e.g. "train->val", and excluded from all
comparisons and summaries.

Run: python scripts/pooling_comparison.py   -> outputs/pooling_comparison/
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402
from bgrl.encoder import BGRL  # noqa: E402
from bgrl.train import snapshot_view  # noqa: E402
from data.dataset_registry import LINKPRED_DATASETS, load_dataset  # noqa: E402

CK = OUT_ROOT / "checkpoints"
OUT = OUT_ROOT / "pooling_comparison"
SPLITS = ["train", "val", "test"]
COLORS = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}
FRAC = 0.20


def regions(d):
    sp = d["splits"]
    return {"train": range(0, sp["dev"].start), "val": range(sp["dev"].start, sp["dev"].stop),
            "test": range(sp["test"].start, d["max_time"] + 1)}


def region_of(t, reg):
    return next(k for k, r in reg.items() if t in r)


@torch.no_grad()
def pair_scores(name):
    d = load_dataset(name, "egcn_o", with_identity=False)
    ck = torch.load(CK / name / "bgrl.pt", weights_only=False, map_location="cpu")
    hp = ck["hp"]
    m = BGRL(ck["num_nodes"], hp["hidden_dim"], hp["out_dim"], hp["predictor_dim"])
    m.load_state_dict(ck["state"], strict=True)
    m.eval()
    enc = m.online
    reg = regions(d)
    T = len(d["snapshots"])
    Z, IDS = [], []
    for t in range(T):
        ids, e = snapshot_view(d["snapshots"][t]["idx"])
        assert torch.equal(ids, d["active_nodes"][t])
        Z.append(F.normalize(enc(ids, e), dim=1)); IDS.append(ids)
    rows = []
    for t in range(T - 1):
        sa, sb = region_of(t, reg), region_of(t + 1, reg)
        a, b = IDS[t], IDS[t + 1]
        P = a[torch.isin(a, b)]
        n = P.numel()
        row = {"dataset": name, "t": t, "t1": t + 1, "split": sa if sa == sb else f"{sa}->{sb}",
               "boundary_crossing": sa != sb, "nodes_t": a.numel(), "nodes_t1": b.numel(), "persistent": n}
        if n == 0:
            rows.append({**row, "status": "no_persistent_nodes", "k_bottom": 0, "mean_cos": np.nan,
                         "bottom20_cos": np.nan, "min_cos": np.nan, "median_cos": np.nan})
            continue
        ia, ib = torch.searchsorted(a, P), torch.searchsorted(b, P)
        assert torch.equal(a[ia], b[ib])
        c = np.sort((Z[t][ia] * Z[t + 1][ib]).sum(1).double().numpy())
        k = max(1, math.ceil(FRAC * n))
        rows.append({**row, "status": "ok", "k_bottom": k, "mean_cos": float(c.mean()),
                     "bottom20_cos": float(c[:k].mean()), "min_cos": float(c[0]), "median_cos": float(np.median(c))})
    return pd.DataFrame(rows)


def plot(name, df):
    w = df[~df.boundary_crossing]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    for a in (ax, ax2):
        for s in SPLITS:
            ts = w[w.split == s].t
            if len(ts):
                a.axvspan(ts.min() - 0.5, ts.max() + 0.5, color=COLORS[s], alpha=0.10, lw=0,
                          label=f"{s} pairs {ts.min()}-{ts.max()}" if a is ax else None)
        for x in df[df.boundary_crossing].t:
            a.axvline(x, color="black", ls=":", lw=1)
    x = np.arange(len(df))
    mean = np.where(df.boundary_crossing, np.nan, df.mean_cos)
    bot = np.where(df.boundary_crossing, np.nan, df.bottom20_cos)
    ax.plot(x, mean, color="#1f1f1f", lw=1.3, marker=".", ms=4, label="mean cosine")
    ax.plot(x, bot, color="#C44E52", lw=1.3, marker=".", ms=4, label="bottom-20% cosine")
    small = (~df.boundary_crossing) & (df.status == "ok") & (df.k_bottom == 1)
    if small.any():
        ax.scatter(df.t[small], df.bottom20_cos[small], s=40, facecolors="none", edgecolors="#C44E52",
                   label="k_t = 1 (|P_t| <= 5): bottom-20% is a single node")
    for t in df[df.status == "no_persistent_nodes"].t:
        ax.axvline(t, color="red", ls="--", lw=1)
        ax.text(t, ax.get_ylim()[0] if False else 0.02, " |P|=0 (NaN)", color="red", fontsize=7,
                transform=ax.get_xaxis_transform(), rotation=90, va="bottom")
    ax.plot([], [], color="black", ls=":", lw=1, label="boundary-crossing pair (excluded)")
    ax.set_ylabel("pooled cosine")
    ax.set_title(f"{name}: mean vs bottom-20% persistent-node cosine")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax2.bar(x, np.where(df.boundary_crossing, 0, df.persistent), color="#7f7f7f", width=0.8)
    ax2.set_yscale("symlog", linthresh=10)
    ax2.set_ylabel("|P_t|")
    ax2.set_xlabel("consecutive snapshot pair index t  (G_t, G_t+1)")
    ax2.set_xlim(-0.5, len(df) - 0.5)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_mean_vs_bottom20.png", dpi=140)
    plt.close(fig)


def summarize(df):
    rows = []
    for (name, s), g in df[~df.boundary_crossing].groupby(["dataset", "split"], sort=False):
        ok = g[g.status == "ok"]
        gap = ok.mean_cos - ok.bottom20_cos
        rho = spearmanr(ok.mean_cos, ok.bottom20_cos).correlation if len(ok) >= 3 else np.nan
        rows.append({"dataset": name, "split": s, "pairs": len(g), "no_persistent_pairs": int((g.status != "ok").sum()),
                     "pairs_k1": int((ok.k_bottom == 1).sum()), "persistent_median": float(ok.persistent.median()),
                     "persistent_min": int(ok.persistent.min()),
                     "mean_median": ok.mean_cos.median(), "mean_min": ok.mean_cos.min(), "mean_max": ok.mean_cos.max(),
                     "mean_sd": ok.mean_cos.std(),
                     "b20_median": ok.bottom20_cos.median(), "b20_min": ok.bottom20_cos.min(),
                     "b20_max": ok.bottom20_cos.max(), "b20_sd": ok.bottom20_cos.std(),
                     "gap_median": gap.median(), "gap_max": gap.max(),
                     "cv_mean": ok.mean_cos.std() / abs(ok.mean_cos.mean()),
                     "cv_b20": ok.bottom20_cos.std() / abs(ok.bottom20_cos.mean()),
                     "spearman_mean_vs_b20": rho})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_df = []
    for name in LINKPRED_DATASETS:
        df = pair_scores(name)
        df.to_csv(OUT / f"{name}_pairs.csv", index=False)
        plot(name, df)
        all_df.append(df)
        print(f"[{name}] {len(df)} pairs, boundary {int(df.boundary_crossing.sum())}, "
              f"no persistent {int((df.status != 'ok').sum())}", flush=True)
    df = pd.concat(all_df)
    df.to_csv(OUT / "all_pairs.csv", index=False)
    s = summarize(df)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
