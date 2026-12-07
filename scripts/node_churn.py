"""Node persistence and churn for consecutive original snapshot pairs (G_t, G_t+1).

Data comes from data.dataset_registry.load_dataset (repo loaders, unchanged). V_t = active_nodes[t],
the unique edge endpoints of snapshot t (same rule as tu.get_node_mask), so never-appearing global ids
are not counted.

Snapshot regions (descriptive analysis only; the EvolveGCN sample splits are not modified):
  train = snapshots 0 .. dev.start-1   (initial-history snapshots included)
  val   = snapshots dev.start .. dev.stop-1
  test  = snapshots test.start .. max_time   (final target-only snapshot included)
These regions do not depend on num_hist_steps, so one analysis per dataset covers both EvolveGCN-O
and EvolveGCN-H (loaded with egcn_o).

Only pairs with t and t+1 in the same region are measured. Pairs that cross a region boundary are
excluded and listed in boundary_pairs_excluded.csv.

Run from the project root:  python scripts/node_churn.py
Writes outputs/node_overlap/.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402
from data.dataset_registry import LINKPRED_DATASETS, load_dataset  # noqa: E402

OUT = OUT_ROOT / "node_overlap"
SPLITS = ["train", "val", "test"]
COLORS = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}
COLS = ["dataset", "t", "t1", "split", "nodes_t", "nodes_t1", "persistent", "arriving", "departing",
        "churn", "union", "jaccard"]


def regions(d):
    sp = d["splits"]
    return {"train": range(0, sp["dev"].start),
            "val": range(sp["dev"].start, sp["dev"].stop),
            "test": range(sp["test"].start, d["max_time"] + 1)}


def region_of(t, reg):
    for k, r in reg.items():
        if t in r:
            return k
    raise AssertionError(f"snapshot {t} is in no region")


def analyse(d):
    reg = regions(d)
    # every snapshot in exactly one region
    covered = sorted(t for r in reg.values() for t in r)
    assert covered == list(range(d["max_time"] + 1)), f"regions do not tile snapshots: {reg}"
    sets = d["active_nodes"]
    rows, crossing = [], []
    for t in range(len(sets) - 1):
        sa, sb = region_of(t, reg), region_of(t + 1, reg)
        if sa != sb:
            crossing.append({"dataset": d["name"], "t": t, "t1": t + 1, "from_split": sa, "to_split": sb})
            continue
        a, b = sets[t], sets[t + 1]
        inter = int(torch.isin(a, b).sum())
        na, nb = a.numel(), b.numel()
        union = na + nb - inter
        rows.append({"dataset": d["name"], "t": t, "t1": t + 1, "split": sa, "nodes_t": na, "nodes_t1": nb,
                     "persistent": inter, "arriving": nb - inter, "departing": na - inter,
                     "churn": (nb - inter) + (na - inter), "union": union,
                     "jaccard": inter / union if union else float("nan")})
    return reg, rows, crossing


def summarize(name, rows):
    out = []
    for s in SPLITS:
        r = [x for x in rows if x["split"] == s]
        p = np.array([x["persistent"] for x in r], float)
        j = np.array([x["jaccard"] for x in r], float)
        out.append({"dataset": name, "split": s, "pairs": len(r),
                    "first_pair_t": r[0]["t"] if r else "", "last_pair_t": r[-1]["t"] if r else "",
                    "persistent_mean": p.mean() if len(r) else np.nan,
                    "persistent_min": p.min() if len(r) else np.nan,
                    "persistent_max": p.max() if len(r) else np.nan,
                    "arriving_mean": np.mean([x["arriving"] for x in r]) if r else np.nan,
                    "departing_mean": np.mean([x["departing"] for x in r]) if r else np.nan,
                    "jaccard_mean": np.nanmean(j) if len(r) else np.nan,
                    "jaccard_min": np.nanmin(j) if len(r) else np.nan,
                    "jaccard_max": np.nanmax(j) if len(r) else np.nan})
    return out


def shade(ax, rows, crossing):
    for s in SPLITS:
        ts = [x["t"] for x in rows if x["split"] == s]
        if ts:
            ax.axvspan(min(ts) - 0.5, max(ts) + 0.5, color=COLORS[s], alpha=0.10, lw=0,
                       label=f"{s} pairs {min(ts)}-{max(ts)}")
    for c in crossing:
        ax.axvline(c["t"], color="black", ls=":", lw=1)
    if crossing:
        ax.plot([], [], color="black", ls=":", lw=1,
                label="excluded boundary pair: " + ", ".join(f"({c['t']},{c['t1']})" for c in crossing))


def series(rows, key, n_pairs):
    y = np.full(n_pairs, np.nan)
    for x in rows:
        y[x["t"]] = x[key]
    return y   # NaN at excluded pairs breaks the line


def plot(name, rows, crossing, n_pairs):
    x = np.arange(n_pairs)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    shade(ax, rows, crossing)
    for key, c in (("persistent", "#1f1f1f"), ("arriving", "#2ca02c"), ("departing", "#d62728")):
        ax.plot(x, series(rows, key, n_pairs), color=c, lw=1.4, marker=".", ms=4, label=key)
    ax.set_xlabel("consecutive snapshot pair index t  (pair = G_t, G_t+1)")
    ax.set_ylabel("number of nodes")
    ax.set_title(f"{name}: node persistence and churn")
    ax.set_xlim(-0.5, n_pairs - 0.5)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_fig1_persistence_churn.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    shade(ax, rows, crossing)
    ax.plot(x, series(rows, "jaccard", n_pairs), color="#1f1f1f", lw=1.4, marker=".", ms=4, label="Jaccard J_t")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, n_pairs - 0.5)
    ax.set_xlabel("consecutive snapshot pair index t  (pair = G_t, G_t+1)")
    ax.set_ylabel("node-set Jaccard similarity")
    ax.set_title(f"{name}: node-set Jaccard similarity")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_fig2_jaccard.png", dpi=150)
    plt.close(fig)


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, all_cross, all_sum = [], [], []
    for name in LINKPRED_DATASETS:
        d = load_dataset(name, "egcn_o", with_identity=False)
        reg, rows, crossing = analyse(d)
        n_pairs = len(d["snapshots"]) - 1
        assert len(rows) + len(crossing) == n_pairs
        write_csv(OUT / f"{name}_pairs.csv", rows, COLS)
        plot(name, rows, crossing, n_pairs)
        all_rows += rows
        all_cross += crossing
        all_sum += summarize(name, rows)
        print(f"[{name}] snapshot regions: " + ", ".join(f"{k} {r.start}-{r.stop - 1}" for k, r in reg.items())
              + f" | pairs measured {len(rows)} of {n_pairs}, excluded "
              + ", ".join(f"({c['t']},{c['t1']}) {c['from_split']}->{c['to_split']}" for c in crossing), flush=True)
    write_csv(OUT / "all_pairs.csv", all_rows, COLS)
    write_csv(OUT / "boundary_pairs_excluded.csv", all_cross, ["dataset", "t", "t1", "from_split", "to_split"])
    write_csv(OUT / "summary.csv", all_sum, list(all_sum[0].keys()))

    print("\nSUMMARY (within-split pairs only)")
    hdr = f"{'dataset':16} {'split':5} {'pairs':>5} {'t range':>9} {'pers mean':>10} {'pers min':>8} {'pers max':>8} " \
          f"{'arr mean':>9} {'dep mean':>9} {'J mean':>7} {'J min':>7} {'J max':>7}"
    print(hdr)
    for s in all_sum:
        print(f"{s['dataset']:16} {s['split']:5} {s['pairs']:>5} {str(s['first_pair_t']) + '-' + str(s['last_pair_t']):>9} "
              f"{s['persistent_mean']:>10.1f} {s['persistent_min']:>8.0f} {s['persistent_max']:>8.0f} "
              f"{s['arriving_mean']:>9.1f} {s['departing_mean']:>9.1f} "
              f"{s['jaccard_mean']:>7.3f} {s['jaccard_min']:>7.3f} {s['jaccard_max']:>7.3f}")


if __name__ == "__main__":
    main()
