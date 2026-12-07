"""Dataset analysis table: size, features, and node persistence across consecutive snapshots.

Snapshots are built exactly as the models see them: original loaders, original time aggregation,
and each dataset's adj_mat_time_window (all 1 after the registry's overrides).
Per consecutive pair (S_t, S_{t+1}) with active node sets V_t, V_{t+1}:
  persistent = |V_t & V_{t+1}|, born = |V_{t+1} - V_t|, died = |V_t - V_{t+1}|,
  jaccard = |V_t & V_{t+1}| / |V_t | V_{t+1}|.  Pairs where both snapshots are empty are skipped.
Usage: python scripts/dataset_stats.py [--out results/dataset_stats.csv]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import csv
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402

from data.dataset_registry import LINKPRED_DATASETS as DATASETS, load_config, load_raw  # noqa: E402
from data.snapshots import SnapshotStore  # noqa: E402

EDGE_FEATS = {  # no edge feature vectors anywhere; scalar weight enters normalize_adj (verified)
    "bitcoinotc": "Scalar weight = #ratings per (u,v,t) (1-2); rating sign kept as label, not input",
    "bitcoinalpha": "Scalar weight = #ratings per (u,v,t) (1-2); rating sign kept as label, not input",
    "uc_irv_mess": "None (unweighted, all 1)",
    "autonomous_syst": "None (unweighted, all 1)",
    "sbm50": "None (unweighted, all 1)",
    "reddit": "Scalar weight = #hyperlinks per (u,v,t) (26 distinct values); sentiment kept as label, not input",
}


def ms(x, digits=2):
    return f"{np.mean(x):.{digits}f} ± {np.std(x):.{digits}f}"


def analyse(name):
    cfg = load_config(name, "egcn_o")
    raw = load_raw(name)
    store = SnapshotStore(raw, cfg.adj_mat_time_window, use_1_hot=bool(cfg.use_1_hot_node_feats))

    node_sets = [set(store.active_nodes(t).tolist()) for t in range(store.T)]
    n_edges = [int(store.edges(t).size(0)) for t in range(store.T)]
    ever_active = set().union(*node_sets)

    pers, born, died, jac, pers_frac = [], [], [], [], []
    for a, b in zip(node_sets[:-1], node_sets[1:]):
        union = a | b
        if not union:
            continue
        inter = a & b
        pers.append(len(inter))
        born.append(len(b - a))
        died.append(len(a - b))
        jac.append(len(inter) / len(union))
        if a:
            pers_frac.append(len(inter) / len(a))

    uniq_edges = torch.unique(raw.edges_idx[:, :2], dim=0).size(0)
    if store.use_1_hot:
        feats = f"1-hot out-degree (dim {store.feats_per_node})"
    else:
        feats = f"Given dense features (dim {store.feats_per_node})"

    return {
        "Dataset": name,
        "#Snapshots": store.T,
        "#Nodes (total)": raw.num_nodes,
        "#Nodes ever active": len(ever_active),
        "#Edges (total, temporal)": int(raw.edges_idx.size(0)),
        "#Unique edges (u,v)": uniq_edges,
        "Avg nodes / snapshot": f"{np.mean([len(s) for s in node_sets]):.1f}",
        "Avg edges / snapshot": f"{np.mean(n_edges):.1f}",
        "Node features": feats,
        "Edge features": EDGE_FEATS[name],
        "Persistent nodes / pair (mean ± std)": ms(pers, 1),
        "% of V_t persisting": f"{100 * np.mean(pers_frac):.1f}%",
        "Births / pair (mean ± std)": ms(born, 1),
        "Deaths / pair (mean ± std)": ms(died, 1),
        "Node Jaccard (mean ± std)": ms(jac, 3),
        "Node Jaccard (min / max)": f"{np.min(jac):.3f} / {np.max(jac):.3f}",
        "#Empty snapshots": sum(1 for s in node_sets if not s),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(OUT_ROOT / "dataset_stats.csv"))
    p.add_argument("--datasets", nargs="*", default=DATASETS)
    args = p.parse_args()
    rows = []
    for d in args.datasets:
        print(f"analysing {d} ...", file=sys.stderr, flush=True)
        rows.append(analyse(d))
    cols = list(rows[0])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    print(f"\nsaved {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
