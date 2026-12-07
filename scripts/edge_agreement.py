#!/usr/bin/env python
"""Edge agreement inside merged groups and what each reconstruction operator keeps (report Table S6).

Uses the saved Q75 groups (merge_log.csv / global_groups.csv, configuration mult_b32 by default) and the
original snapshots; nothing is recomputed upstream and no model is trained. This is the computation that was
run inline (terminal output only) in the research workspace on 2026-12-02, now saved as a script.

For every merged group (size 2 or 3) the distinct directed edges of its member snapshots are pooled, and
each edge is counted by how many members contain it. Each group is then rebuilt with
compression.global_grouping.reconstruct:
  B  strict majority vote (edge kept if present in > half of the members), weight = mean where present
  C  union, weight = mean over the members where the edge is present
  D  union, weight = sum / |group| (absent counts as 0)
Note: B here is the strict majority operator applied to the plain Q75 groups. Method B in training
additionally rejects joins whose majority would be empty (compression/q75_inputs.py); on AS-733 this
changes nothing because no AS-733 majority is empty.

Needs data/raw (see scripts/download_data.sh). Writes <out>/edge_agreement_{frequency,operators}.csv and
<out>/edge_agreement_example.csv (first size-3 AS-733 group, smallest edge key per agreement class).

Run: python scripts/edge_agreement.py [--datasets autonomous_syst bitcoinotc] [--config mult_b32]
                                      [--q75 reference/q75_compression] [--out outputs/tables]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402
from compression.global_grouping import edge_keys, reconstruct  # noqa: E402
from data.dataset_registry import load_config, load_raw  # noqa: E402
from data.snapshots import SnapshotStore  # noqa: E402

NAME = {"autonomous_syst": "AS-733", "bitcoinotc": "Bitcoin-OTC", "bitcoinalpha": "Bitcoin-Alpha",
        "uc_irv_mess": "UCI-Message", "sbm50": "SBM50"}


def merged_groups(ml, gg, d, cfg):
    ts = sorted(ml[(ml.dataset == d) & (ml.method == cfg) & (ml.merged)].t.tolist())
    groups = []
    for t in ts:
        if groups and groups[-1][1] == t:
            groups[-1][1] = t + 1
        else:
            groups.append([t, t + 1])
    saved = gg[(gg.dataset == d) & (gg.method == cfg) & (gg["size"] > 1)]
    assert [tuple(g) for g in groups] == list(zip(saved.start, saved.end)), "merge_log and global_groups disagree"
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["autonomous_syst", "bitcoinotc"])
    ap.add_argument("--config", default="mult_b32")
    ap.add_argument("--q75", default=str(ROOT / "reference" / "q75_compression"))
    ap.add_argument("--out", default=str(OUT_ROOT / "tables"))
    a = ap.parse_args()
    q75, out = Path(a.q75), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ml = pd.read_csv(q75 / "merge_log.csv")
    gg = pd.read_csv(q75 / "global_groups.csv")
    freq_rows, op_rows, ex_rows = [], [], []
    for d in a.datasets:
        raw = load_raw(d)
        cfg = load_config(d, "egcn_o")
        store = SnapshotStore(raw, cfg.adj_mat_time_window, use_1_hot=cfg.use_1_hot_node_feats)
        N = store.num_nodes
        groups = merged_groups(ml, gg, d, a.config)
        freq, tot, absw, rare = {}, {"union": 0, "B": 0, "C": 0, "D": 0}, {"B": [], "C": [], "D": []}, {"C": [], "D": []}
        for s, e in groups:
            n = e - s + 1
            adjs = [store.weighted[t] for t in range(s, e + 1)]
            per = {}
            for adj in adjs:
                for k, w in zip(edge_keys(adj["idx"], N).tolist(), adj["vals"].double().tolist()):
                    per.setdefault(k, []).append(w)
            tot["union"] += len(per)
            for ws in per.values():
                freq[(n, len(ws))] = freq.get((n, len(ws)), 0) + 1
            R = {m: reconstruct(adjs, N, m) for m in "BCD"}
            for m in "BCD":
                kk = edge_keys(R[m]["idx"], N).tolist()
                vv = R[m]["vals"].double().tolist()
                tot[m] += len(kk)
                absw[m] += [abs(v) for v in vv]
                for k, v in zip(kk, vv):
                    ws = per[k]
                    ref = {"B": sum(ws) / len(ws), "C": sum(ws) / len(ws), "D": sum(ws) / n}[m]
                    assert abs(ref - v) < 1e-5
                    if m in "CD" and len(ws) == 1:
                        rare[m].append(abs(v))
            if d == "autonomous_syst" and n == 3 and not ex_rows:
                W = [dict(zip(edge_keys(adj["idx"], N).tolist(), adj["vals"].tolist())) for adj in adjs]
                Rd = {m: dict(zip(edge_keys(R[m]["idx"], N).tolist(), R[m]["vals"].tolist())) for m in "BCD"}
                for c in (3, 2, 1):
                    k = min(k for k in per if len(per[k]) == c)
                    u, v = divmod(k, N)
                    ex_rows.append(dict(dataset=d, group=f"{s}-{e}", edge=f"{u}->{v}", present=f"{c} of 3",
                                        S1=W[0].get(k), S2=W[1].get(k), S3=W[2].get(k),
                                        B=Rd["B"].get(k), C=Rd["C"].get(k), D=Rd["D"].get(k)))
        n3 = sum(1 for s, e in groups if e - s == 2)
        n2 = sum(1 for s, e in groups if e - s == 1)
        print(f"\n== {NAME[d]} (config {a.config}, {len(groups)} merged groups: {n3} of size 3, {n2} of size 2; N={N})")
        for n in (3, 2):
            T = sum(v for (gn, _), v in freq.items() if gn == n)
            for c in range(n, 0, -1):
                cnt = freq.get((n, c), 0)
                freq_rows.append(dict(dataset=d, config=a.config, group_size=n, present_in=c, edges=cnt,
                                      pct_of_union=100 * cnt / T if T else float("nan")))
            if T:
                print(f"  size-{n} groups ({T} union edges): " + ", ".join(
                    f"{c} of {n}: {freq.get((n, c), 0)} ({100 * freq.get((n, c), 0) / T:.1f}%)" for c in range(n, 0, -1)))
        for m in "BCD":
            op_rows.append(dict(dataset=d, config=a.config, operator=m, union_edges=tot["union"], edges_kept=tot[m],
                                pct_dropped=100 * (1 - tot[m] / tot["union"]),
                                mean_abs_weight_kept=sum(absw[m]) / len(absw[m]) if absw[m] else float("nan"),
                                rare_edges=len(rare["C"]),
                                mean_abs_weight_rare=(sum(rare[m]) / len(rare[m])) if m in "CD" and rare[m] else float("nan")))
            print(f"  {m}: kept {tot[m]} of {tot['union']} union edges ({100 * (1 - tot[m] / tot['union']):.1f}% dropped); "
                  f"mean |w| {sum(absw[m]) / len(absw[m]):.4f}")
        print(f"  rare (1-of-n) edges: {len(rare['C'])}; mean |w| C {sum(rare['C']) / len(rare['C']):.4f}, "
              f"D {sum(rare['D']) / len(rare['D']):.4f}")
    pd.DataFrame(freq_rows).to_csv(out / "edge_agreement_frequency.csv", index=False)
    pd.DataFrame(op_rows).to_csv(out / "edge_agreement_operators.csv", index=False)
    if ex_rows:
        ex = pd.DataFrame(ex_rows)
        ex.to_csv(out / "edge_agreement_example.csv", index=False)
        print("\n" + ex.to_string(index=False))
    print(f"\nwrote {out}/edge_agreement_*.csv")


if __name__ == "__main__":
    main()
