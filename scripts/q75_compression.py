"""Q75 similarity-based temporal compression: grouping, weighted supersnapshots, rolling windows.

Inputs (reused, nothing retrained):
  outputs/similarity_fusion/all_pairs.csv               mean-pooling fused scores, J_V, eligibility
  outputs/bgrl_diagnostics/<d>_per_node_matched.csv.gz  raw persistent-node cosines (frozen BGRL)
Bottom-32%: c_v = (1 + cos) / 2, k_t = max(1, ceil(0.32 |P_t|)) (exact integer ceil),
  S_P = mean of the k_t lowest c_v; mult = S_P J_V^0.5, add = 0.8 S_P + 0.2 J_V, soft = S_P (1 - 0.5 (1 - J_V)).
Q75 thresholds: numpy linear percentile over valid within-train pairs (same as similarity_fusion.py).
Mean-pooling scores and thresholds are taken unchanged; bottom-20% files are not touched.
No EvolveGCN training or evaluation.

Run: python scripts/q75_compression.py  -> outputs/q75_compression/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402
from compression.global_grouping import edge_keys, global_groups, validate_groups, weighted_majority_vote  # noqa: E402
from data.dataset_registry import LINKPRED_DATASETS, compute_splits, load_config, load_raw  # noqa: E402
from data.snapshots import SnapshotStore  # noqa: E402
from models.trainer import Experiment  # noqa: E402
from original import taskers_utils as tu  # noqa: E402
from windowing.boundary_handler import SUPER  # noqa: E402
from windowing.global_trim import WeightedHistoryBank, all_histories, prepared_input, supersnapshot_adj, trimmed_history  # noqa: E402
from windowing.rolling_windows import window_for  # noqa: E402

V2 = OUT_ROOT
OUT = V2 / "q75_compression"
FRAC_NUM = 32  # bottom-32%
FORMULAS = ["mult", "add", "soft"]
POOLS = ["mean", "b32"]
METHODS = [f"{f}_{p}" for p in POOLS for f in FORMULAS]
MODELS = ["egcn_o", "egcn_h"]
REGIONS = ["train", "val", "test"]


def fuse(sp, jv):
    return {"mult": sp * np.sqrt(jv), "add": 0.8 * sp + 0.2 * jv, "soft": sp * (1 - 0.5 * (1 - jv))}


def build_scores():
    df = pd.read_csv(V2 / "similarity_fusion" / "all_pairs.csv", float_precision="round_trip")
    parts = []
    for d in LINKPRED_DATASETS:
        x = df[df.dataset == d].copy().reset_index(drop=True)
        nodes = pd.read_csv(V2 / "bgrl_diagnostics" / f"{d}_per_node_matched.csv.gz", float_precision="round_trip")
        by_t = {t: g.cos.to_numpy(np.float64) for t, g in nodes.groupby("t")}
        k32, sp32, chk = [], [], []
        for _, r in x.iterrows():
            if r.status != "ok":
                k32.append(0); sp32.append(np.nan); continue
            c = np.sort((1.0 + by_t[r.t]) / 2.0)
            assert len(c) == r.persistent
            k = max(1, (FRAC_NUM * len(c) + 99) // 100)
            k32.append(k); sp32.append(c[:k].mean())
            chk.append(abs(c.mean() - r.S_P_mean))
        x["k_b32"] = k32
        x["k1_flag_b32"] = (x.status == "ok") & (x.k_b32 == 1)
        x["S_P_b32"] = sp32
        for f, v in fuse(x.S_P_b32, x.J_V).items():
            x[f"{f}_b32"] = v
        x.loc[x.status != "ok", [f"{f}_b32" for f in FORMULAS]] = np.nan
        assert max(chk) < 1e-12, "node-level cosines do not reproduce the mean-pooling S_P"
        parts.append(x)
    keep = ["dataset", "t", "t1", "split", "boundary_crossing", "status", "merge_eligible", "nodes_t", "nodes_t1",
            "persistent", "union", "J_V", "k_bottom", "k1_flag", "k_b32", "k1_flag_b32", "S_P_mean", "S_P_b20",
            "S_P_b32"] + METHODS
    out = pd.concat(parts)[keep].rename(columns={"k_bottom": "k_b20", "k1_flag": "k1_flag_b20"})
    return out


def thresholds(scores):
    old = pd.read_csv(V2 / "similarity_fusion" / "train_percentiles.csv", float_precision="round_trip")
    rows = []
    for d in LINKPRED_DATASETS:
        tr = scores[(scores.dataset == d) & (scores.split == "train") & scores.merge_eligible]
        for m in METHODS:
            v = tr[m].to_numpy()
            assert np.isfinite(v).all()
            q = float(np.percentile(v, 75))
            f, p = m.split("_")
            if p == "mean":
                prev = float(old[(old.dataset == d) & (old.score == f) & (old.pooling == "mean")].Q75.iloc[0])
                assert q == prev, f"mean Q75 changed for {d} {m}: {q} vs {prev}"
            rows.append({"dataset": d, "method": m, "formula": f, "pooling": p, "valid_train_pairs": len(v),
                         "Q75": q, "Q75_repr": repr(q), "train_pairs_ge_Q75": int((v >= q).sum()),
                         "k1_train_pairs": int(tr[f"k1_flag_{'b32' if p == 'b32' else 'b20'}"].sum()) if p == "b32" else 0})
    return pd.DataFrame(rows)


def snapshot_regions(raw, cfg):
    sp = compute_splits(raw.min_time, raw.max_time, cfg.train_proportion, cfg.dev_proportion, cfg.num_hist_steps)
    T = raw.max_time + 1
    lab = ["train"] * sp.dev.start + ["val"] * len(sp.dev) + ["test"] * (T - sp.test.start)
    assert len(lab) == T and sp.dev.stop == sp.test.start
    return lab


def brute_vote(store, s, e):
    """Independent dict-based check of the weighted strict-majority vote."""
    K = e - s + 1
    seen = {}
    for t in range(s, e + 1):
        a = store.weighted[t]
        for (u, v), w in zip(a["idx"].tolist(), a["vals"].tolist()):
            seen.setdefault((u, v), []).append(w)
    return {k: sum(w) / len(w) for k, w in seen.items() if 2 * len(w) > K}, len(seen)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    scores = build_scores()
    scores.to_csv(OUT / "pairs_six_methods.csv", index=False)
    thr = thresholds(scores)
    thr.to_csv(OUT / "thresholds_q75.csv", index=False)
    print("== Q75 thresholds (training-derived) ==")
    print(thr[["dataset", "method", "valid_train_pairs", "Q75_repr", "train_pairs_ge_Q75"]].to_string(index=False))
    k1 = scores[scores.merge_eligible].groupby(["dataset", "split"]).agg(k1_b20=("k1_flag_b20", "sum"),
                                                                          k1_b32=("k1_flag_b32", "sum"))
    print(k1.to_string())

    group_rows, stat_rows, log_rows, win_rows, weight_rows, examples = [], [], [], [], [], {}
    checks = {}
    for d in LINKPRED_DATASETS:
        raw = load_raw(d)
        cfgs = {m: load_config(d, m) for m in MODELS}
        assert cfgs["egcn_o"].adj_mat_time_window == cfgs["egcn_h"].adj_mat_time_window == 1
        store = SnapshotStore(raw, cfgs["egcn_o"].adj_mat_time_window, use_1_hot=cfgs["egcn_o"].use_1_hot_node_feats)
        reg = snapshot_regions(raw, cfgs["egcn_o"])
        assert reg == snapshot_regions(raw, cfgs["egcn_h"])
        T = store.T
        sc = scores[scores.dataset == d].sort_values("t")
        assert list(sc.t) == list(range(T - 1))
        # pair split labels in the CSV agree with the snapshot regions
        assert all((s == reg[t]) == (not b) for t, s, b in zip(sc.t, sc.split, sc.boundary_crossing))
        orig_w = torch.cat([a["vals"] for a in store.weighted])
        ck = checks.setdefault(d, {"orig_weight_min": float(orig_w.min()), "orig_weight_max": float(orig_w.max()),
                                   "T": T, "regions": {r: [reg.index(r), T - 1 - reg[::-1].index(r)] for r in REGIONS}})
        super_cache, prep_cache = {}, {}

        def sup(s, e):
            if (s, e) not in super_cache:
                adj = supersnapshot_adj(store, s, e)
                distinct = torch.cat([edge_keys(store.weighted[t]["idx"], store.num_nodes)
                                      for t in range(s, e + 1)]).unique().numel()
                super_cache[(s, e)] = (adj, distinct)
            return super_cache[(s, e)]

        vote_checked = set()
        for m in METHODS:
            theta = float(thr[(thr.dataset == d) & (thr.method == m)].Q75.iloc[0])
            groups, log = global_groups(sc[m].to_numpy(), sc.merge_eligible.to_numpy(), theta, reg)
            validate_groups(groups, reg)
            # |P_t| > 0 for every merged pair, and every merged pair is >= theta and eligible
            for lg in log:
                r = sc.iloc[lg.t]
                assert r.persistent > 0 and r.merge_eligible and r[m] >= theta
                log_rows.append({"dataset": d, "method": m, "order": lg.order, "t": lg.t, "t1": lg.t + 1,
                                 "split": reg[lg.t], "score": lg.score, "merged": lg.merged, "reason": lg.reason,
                                 "group_if_joined": f"{lg.group_after[0]}-{lg.group_after[1]}"})
            for gi, g in enumerate(groups):
                row = {"dataset": d, "method": m, "split": reg[g.start], "group_id": gi, "start": g.start,
                       "end": g.end, "size": g.size, "members": " ".join(map(str, range(g.start, g.end + 1)))}
                if g.size > 1:
                    adj, distinct = sup(g.start, g.end)
                    row.update(distinct_edges=distinct, retained_edges=adj["idx"].size(0),
                               retained_pct=100 * adj["idx"].size(0) / distinct if distinct else np.nan,
                               is_empty=adj["idx"].size(0) == 0,
                               w_min=float(adj["vals"].min()) if adj["idx"].size(0) else np.nan,
                               w_max=float(adj["vals"].max()) if adj["idx"].size(0) else np.nan)
                    if (g.start, g.end) not in vote_checked:
                        ref, _ = brute_vote(store, g.start, g.end)
                        got = {(u, v): w for (u, v), w in zip(adj["idx"].tolist(), adj["vals"].tolist())}
                        assert got.keys() == ref.keys()
                        assert all(abs(got[k] - ref[k]) < 1e-6 for k in ref)
                        vote_checked.add((g.start, g.end))
                else:
                    a = store.weighted[g.start]
                    row.update(distinct_edges=a["idx"].size(0), retained_edges=a["idx"].size(0), retained_pct=100.0,
                               is_empty=a["idx"].size(0) == 0, w_min=float(a["vals"].min()), w_max=float(a["vals"].max()))
                group_rows.append(row)
            gdf = pd.DataFrame([r for r in group_rows if r["dataset"] == d and r["method"] == m])
            for rname in REGIONS:
                gg = gdf[gdf.split == rname]
                mg = gg[gg["size"] > 1]
                n_orig = int(gg["size"].sum())
                stat_rows.append({
                    "dataset": d, "method": m, "split": rname, "theta_Q75": theta,
                    "original_snapshots": n_orig, "global_groups": len(gg),
                    "size1": int((gg["size"] == 1).sum()), "size2": int((gg["size"] == 2).sum()),
                    "size3": int((gg["size"] == 3).sum()),
                    "compression_pct": 100 * (1 - len(gg) / n_orig),
                    "empty_supersnapshots": int(mg.is_empty.sum()),
                    "retained_pct_merged_groups": 100 * mg.retained_edges.sum() / mg.distinct_edges.sum()
                    if len(mg) else np.nan,
                    "retained_pct_all_groups": 100 * gg.retained_edges.sum() / gg.distinct_edges.sum(),
                    "memberships": " | ".join(gg.members),
                })

            # ---------------- rolling windows ----------------
            for model in MODELS:
                cfg = cfgs[model]
                h = cfg.num_hist_steps
                sp = compute_splits(raw.min_time, raw.max_time, cfg.train_proportion, cfg.dev_proportion, h)
                hist = all_histories(groups, sp, h)
                owner = {t: g for g in groups for t in range(g.start, g.end + 1)}
                for sname, rng in (("train", sp.train), ("val", sp.dev), ("test", sp.test)):
                    n_in = n_sup = n_trim = n_empty = 0
                    sizes = {1: 0, 2: 0, 3: 0}
                    for idx in rng:
                        ws, we = window_for(idx, h)
                        H = hist[idx]
                        assert ws >= 0
                        assert all(it.end <= idx and it.start >= ws for it in H)  # never the target idx + 1
                        for it in H:
                            g = owner[it.start]
                            assert owner[it.end] == g  # the item lies inside one global group
                            assert (it.start, it.end) == (max(g.start, ws), min(g.end, we))  # = group ∩ window
                            sizes[it.end - it.start + 1] += 1
                            n_trim += it.reason.startswith("trimmed")
                            if it.kind == SUPER:
                                n_sup += 1
                                n_empty += sup(it.start, it.end)[0]["idx"].size(0) == 0
                            key = (it.kind, it.start, it.end)
                            if key not in prep_cache:
                                gi_ = prepared_input(store, it)
                                v = gi_.adj.coalesce().values()
                                fv = gi_.feats.coalesce().values() if gi_.feats.is_sparse else gi_.feats
                                prep_cache[key] = {"finite": bool(torch.isfinite(v).all() and torch.isfinite(fv).all()),
                                                   "clamped": gi_.clamped_nodes, "nnz": int(v.numel())}
                            assert prep_cache[key]["finite"], f"non-finite normalized adjacency {key}"
                        n_in += len(H)
                    W = h + 1
                    win_rows.append({"dataset": d, "method": m, "model": model, "num_hist_steps": h, "split": sname,
                                     "samples": len(rng), "W": W, "mean_inputs_per_window": n_in / len(rng),
                                     "effective_compression_pct": 100 * (1 - n_in / (len(rng) * W)),
                                     "inputs_size1": sizes[1], "inputs_size2": sizes[2], "inputs_size3": sizes[3],
                                     "trimmed_items": n_trim, "empty_window_supersnapshots": n_empty})
                # integration: the Experiment takes these histories and the weighted bank unchanged
                if m == METHODS[0] or m == "mult_b32":
                    exp = Experiment(cfg, store, groups=[], seed=0, device="cpu", histories=hist,
                                     bank=WeightedHistoryBank(store, "cpu"))
                    assert exp.histories is hist and exp.splits == sp
                    for idx in list(sp.train) + list(sp.dev) + list(sp.test):
                        fresh = tu.get_sp_adj({"idx": raw.edges_idx, "vals": raw.edges_vals.float()}, idx + 1, True, 1)
                        assert torch.equal(exp.label(idx), fresh["idx"])  # targets: original, uncompressed

                # trim examples: one global size-3 group seen as 1, 2 and 3 members in different windows
                if model == "egcn_o" and (d, m) not in examples:
                    for g in [g for g in groups if g.size == 3]:
                        ex = {}
                        for idx in list(sp.train) + list(sp.dev) + list(sp.test):
                            ws, we = window_for(idx, h)
                            k = min(g.end, we) - max(g.start, ws) + 1
                            if k >= 1:
                                ex.setdefault(k, []).append(idx)
                        if all(k in ex for k in (1, 2, 3)):
                            rec = {"global_group": [g.start, g.end], "split": reg[g.start], "num_hist_steps": h}
                            for k in (1, 2, 3):
                                for idx in (ex[k][0], ex[k][-1]) if k < 3 else (ex[k][0],):
                                    ws, we = window_for(idx, h)
                                    H = trimmed_history(groups, ws, we)
                                    it = next(i for i in H if i.start <= g.end and i.end >= g.start)
                                    rec[f"sample_{idx}"] = {"window": [ws, we], "target": idx + 1,
                                                            "group_items": f"{it.kind}[{it.start}..{it.end}] ({it.reason})",
                                                            "history": [f"{i.kind}[{i.start}..{i.end}]" for i in H]}
                            examples[(d, m)] = rec
                            break
        # weight scales over every supersnapshot built for this dataset (global groups and trimmed)
        ws_all = torch.cat([a["vals"] for a, _ in super_cache.values()] or [torch.zeros(0)])
        weight_rows.append({"dataset": d, "supersnapshots_built": len(super_cache),
                            "empty": sum(a["idx"].size(0) == 0 for a, _ in super_cache.values()),
                            "orig_w_min": ck["orig_weight_min"], "orig_w_max": ck["orig_weight_max"],
                            "super_w_min": float(ws_all.min()) if ws_all.numel() else np.nan,
                            "super_w_max": float(ws_all.max()) if ws_all.numel() else np.nan,
                            "super_w_non_integer_pct": float(100 * (ws_all != ws_all.round()).double().mean())
                            if ws_all.numel() else np.nan,
                            "super_w_all_1": bool((ws_all == 1).all()), "super_w_all_2": bool((ws_all == 2).all()),
                            "vote_checked_bruteforce": len(vote_checked),
                            "prepared_inputs_checked_finite": len(prep_cache),
                            "inputs_with_clamped_degree": sum(v["clamped"] > 0 for v in prep_cache.values()),
                            "max_clamped_nodes": max(v["clamped"] for v in prep_cache.values())})
        print(f"[{d}] done: {len(super_cache)} supersnapshots, {len(prep_cache)} prepared inputs", flush=True)

    pd.DataFrame(group_rows).to_csv(OUT / "global_groups.csv", index=False)
    pd.DataFrame(log_rows).to_csv(OUT / "merge_log.csv", index=False)
    st = pd.DataFrame(stat_rows)
    st.to_csv(OUT / "compression_stats.csv", index=False)
    wn = pd.DataFrame(win_rows)
    wn.to_csv(OUT / "window_stats.csv", index=False)
    wt = pd.DataFrame(weight_rows)
    wt.to_csv(OUT / "weight_checks.csv", index=False)
    (OUT / "trim_examples.json").write_text(json.dumps({f"{d}|{m}": v for (d, m), v in examples.items()}, indent=1))
    (OUT / "dataset_checks.json").write_text(json.dumps(checks, indent=1))
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 1000); pd.set_option("display.max_colwidth", 400)
    print("== global compression ==")
    print(st.drop(columns="memberships").round(3).to_string(index=False))
    print("== weights ==")
    print(wt.to_string(index=False))
    print("== windows ==")
    print(wn.round(2).to_string(index=False))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
