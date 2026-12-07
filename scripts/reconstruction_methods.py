"""Reconstruction methods B / C / D: grouping, structural diagnostics and verification. No training.

Inputs reused unchanged: outputs/q75_compression/{pairs_six_methods,thresholds_q75,global_groups}.csv
(BGRL similarities, bottom-32% pooling, fusion formulas, training Q75 thresholds).
  B  filtered strict majority: a candidate join is accepted only if the strict-majority edge set of
     the joined group is nonempty (checked during greedy merging); clipped window parts whose
     majority is empty fall back to their individual originals.
  C  Q75 groups (unchanged), union, weight = mean over snapshots where present
  D  Q75 groups (unchanged), union, weight = sum / |B| (absent = 0)

Run: python scripts/reconstruction_methods.py -> outputs/reconstruction_methods/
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
from compression.global_grouping import (edge_keys, global_groups, majority_nonempty, reconstruct,  # noqa: E402
                                         validate_groups)
from data.dataset_registry import LINKPRED_DATASETS, compute_splits, load_config, load_raw  # noqa: E402
from data.snapshots import SnapshotStore  # noqa: E402
from models.trainer import Experiment  # noqa: E402
from original import taskers_utils as tu  # noqa: E402
from windowing.boundary_handler import ORIGINAL, SUPER  # noqa: E402
from windowing.reconstruction_windows import (MethodHistoryBank, SupersnapshotStore,  # noqa: E402
                                              all_method_histories)
from windowing.rolling_windows import window_for  # noqa: E402

V2 = OUT_ROOT
IN = V2 / "q75_compression"
OUT = V2 / "reconstruction_methods"
SIMS = ["mult_mean", "add_mean", "soft_mean", "mult_b32", "add_b32", "soft_b32"]
RECON = ["B", "C", "D"]
MODELS = ["egcn_o", "egcn_h"]
REGIONS = ["train", "val", "test"]


def regions(raw, cfg):
    sp = compute_splits(raw.min_time, raw.max_time, cfg.train_proportion, cfg.dev_proportion, cfg.num_hist_steps)
    T = raw.max_time + 1
    return ["train"] * sp.dev.start + ["val"] * len(sp.dev) + ["test"] * (T - sp.test.start)


def qs(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return dict(n=0, min=np.nan, q05=np.nan, median=np.nan, mean=np.nan, q95=np.nan, max=np.nan)
    return dict(n=int(x.size), min=x.min(), q05=np.quantile(x, .05), median=np.median(x), mean=x.mean(),
                q95=np.quantile(x, .95), max=x.max())


class Graphs:
    """Per-dataset cache of prepared inputs keyed by content, with the analysis values we report."""

    def __init__(self, store):
        self.store = store
        self.n = store.num_nodes

    def describe(self, adj):
        g = self.store._prepare(adj)
        v = g.adj.coalesce().values().double()
        fv = g.feats.coalesce().values() if g.feats.is_sparse else g.feats
        deg = torch.bincount(adj["idx"][:, 0], minlength=self.n)
        active = int((g.mask.view(-1) == 0).sum())
        return {"edges": int(adj["idx"].size(0)), "w": adj["vals"].double().numpy(), "norm": v.numpy(),
                "finite": bool(torch.isfinite(v).all() and torch.isfinite(fv.double()).all()),
                "deg_active": deg[deg > 0].numpy(), "deg_max": int(deg.max()) if self.n else 0,
                "overflow_nodes": int((deg >= self.store.max_deg).sum()), "clamped": g.clamped_nodes,
                "active": active, "feat_dim": int(g.feats.size(1)),
                "feat_argmax": (g.feats.to_dense().argmax(1) if g.feats.is_sparse else g.feats.argmax(1)),
                "mask": g.mask.view(-1).clone(), "adj_dense_key": None, "g": g}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    scores = pd.read_csv(IN / "pairs_six_methods.csv", float_precision="round_trip")
    thr = pd.read_csv(IN / "thresholds_q75.csv", float_precision="round_trip")
    saved_groups = pd.read_csv(IN / "global_groups.csv")
    grp_rows, split_rows, win_rows, rej_rows, adj_rows, cd_rows, ref_rows, clip_rows = [], [], [], [], [], [], [], []
    verification = {}
    for d in LINKPRED_DATASETS:
        raw = load_raw(d)
        cfgs = {m: load_config(d, m) for m in MODELS}
        store = SnapshotStore(raw, cfgs["egcn_o"].adj_mat_time_window, use_1_hot=cfgs["egcn_o"].use_1_hot_node_feats)
        reg = regions(raw, cfgs["egcn_o"])
        assert reg == regions(raw, cfgs["egcn_h"])
        T, N = store.T, store.num_nodes
        G = Graphs(store)
        sc = scores[scores.dataset == d].sort_values("t")
        orig_desc = {t: G.describe(store.weighted[t]) for t in range(T)}
        orig_keys = {t: edge_keys(store.weighted[t]["idx"], N) for t in range(T)}
        ref = {"dataset": d, "num_nodes": N, "feat_dim(max_deg)": store.max_deg, "T": T,
               "orig_empty_snapshots": sum(v["edges"] == 0 for v in orig_desc.values()),
               "orig_self_loop_edges": sum(int((store.weighted[t]["idx"][:, 0] == store.weighted[t]["idx"][:, 1]).sum())
                                           for t in range(T)),
               "orig_max_out_degree": max(v["deg_max"] for v in orig_desc.values()),
               "orig_overflow_nodes": sum(v["overflow_nodes"] for v in orig_desc.values())}
        for k, v in qs(np.concatenate([o["w"] for o in orig_desc.values()])).items():
            ref[f"w_{k}"] = v
        for k, v in qs(np.concatenate([o["norm"] for o in orig_desc.values()])).items():
            ref[f"norm_{k}"] = v
        for k, v in qs(np.concatenate([o["deg_active"] for o in orig_desc.values()])).items():
            ref[f"deg_{k}"] = v
        ref["active_nodes_median"] = float(np.median([o["active"] for o in orig_desc.values()]))
        ref_rows.append(ref)
        vchk = verification.setdefault(d, {})

        for sim in SIMS:
            theta = float(thr[(thr.dataset == d) & (thr.method == sim)].Q75.iloc[0])
            s_arr, e_arr = sc[sim].to_numpy(), sc.merge_eligible.to_numpy()
            groups_q, log_q = global_groups(s_arr, e_arr, theta, reg)
            saved = saved_groups[(saved_groups.dataset == d) & (saved_groups.method == sim)]
            assert [(g.start, g.end) for g in groups_q] == list(zip(saved.start, saved.end)), "Q75 groups changed"
            groups_b, log_b = global_groups(
                s_arr, e_arr, theta, reg,
                accept=lambda s, e: majority_nonempty([store.weighted[t] for t in range(s, e + 1)], N))
            validate_groups(groups_q, reg); validate_groups(groups_b, reg)
            # same candidate ranking in both runs; rejection never reorders
            assert [(l.order, l.t) for l in log_q] == [(l.order, l.t) for l in log_b]
            for l in log_b:
                if l.reason == "accept_rejected":
                    s, e = l.group_after
                    rej_rows.append({"dataset": d, "sim": sim, "split": reg[l.t], "order": l.order, "t": l.t,
                                     "score": l.score, "proposed_group": f"{s}-{e}", "proposed_size": e - s + 1,
                                     "unfiltered_also_merged": next(x.merged for x in log_q if x.t == l.t)})
            supers = {r: SupersnapshotStore(store, groups_b if r == "B" else groups_q, r) for r in RECON}
            # B: no accepted merged group is empty
            assert all(a["idx"].size(0) > 0 for a in supers["B"].complete.values())
            # C and D: identical memberships and edge identities
            assert supers["C"].groups == supers["D"].groups
            for key in supers["C"].complete:
                assert torch.equal(supers["C"].complete[key]["idx"], supers["D"].complete[key]["idx"])

            for r in RECON:
                groups = supers[r].groups
                desc_cache = {}

                def desc(item):
                    key = (item.kind, item.start, item.end)
                    if key not in desc_cache:
                        desc_cache[key] = orig_desc[item.start] if item.kind == ORIGINAL else G.describe(supers[r].adj(item))
                    return desc_cache[key]

                # ---- complete groups ----
                for g in groups:
                    if g.size == 1:
                        continue
                    a = supers[r].complete[(g.start, g.end)]
                    occ = sum(int(orig_keys[t].numel()) for t in range(g.start, g.end + 1))
                    distinct = int(torch.cat([orig_keys[t] for t in range(g.start, g.end + 1)]).unique().numel())
                    dd = desc(type("I", (), {"kind": SUPER, "start": g.start, "end": g.end, "reason": "complete"})())
                    mem_active = [orig_desc[t]["active"] for t in range(g.start, g.end + 1)]
                    mem_union_active = int(torch.cat([store.weighted[t]["idx"].flatten() for t in range(g.start, g.end + 1)]).unique().numel())
                    grp_rows.append({"dataset": d, "sim": sim, "recon": r, "split": reg[g.start], "start": g.start,
                                     "end": g.end, "size": g.size, "edge_occurrences": occ, "distinct_edges": distinct,
                                     "reconstructed_edges": dd["edges"], "retained_pct": 100 * dd["edges"] / distinct,
                                     "is_empty": dd["edges"] == 0,
                                     "empty_from_nonempty_originals": dd["edges"] == 0 and all(orig_desc[t]["edges"] > 0 for t in range(g.start, g.end + 1)),
                                     "active_nodes": dd["active"], "member_active_mean": float(np.mean(mem_active)),
                                     "member_active_union": mem_union_active,
                                     "max_out_degree": dd["deg_max"], "overflow_nodes": dd["overflow_nodes"],
                                     "clamped_nodes": dd["clamped"], "finite": dd["finite"],
                                     "w_min": float(dd["w"].min()) if dd["edges"] else np.nan,
                                     "w_max": float(dd["w"].max()) if dd["edges"] else np.nan})
                gdf = pd.DataFrame([x for x in grp_rows if x["dataset"] == d and x["sim"] == sim and x["recon"] == r])
                for sname in REGIONS:
                    gs = [g for g in groups if reg[g.start] == sname]
                    n_orig = sum(g.size for g in gs)
                    m = gdf[gdf.split == sname] if len(gdf) else gdf
                    rej = sum(1 for x in rej_rows if x["dataset"] == d and x["sim"] == sim and x["split"] == sname) if r == "B" else 0
                    split_rows.append({
                        "dataset": d, "sim": sim, "recon": r, "split": sname, "original_snapshots": n_orig,
                        "global_groups": len(gs), "size1": sum(g.size == 1 for g in gs),
                        "size2": sum(g.size == 2 for g in gs), "size3": sum(g.size == 3 for g in gs),
                        "global_compression_pct": 100 * (1 - len(gs) / n_orig), "B_rejected_candidates": rej,
                        "merged_groups": len(m),
                        "edge_occurrences": int(m.edge_occurrences.sum()) if len(m) else 0,
                        "distinct_edges": int(m.distinct_edges.sum()) if len(m) else 0,
                        "reconstructed_edges": int(m.reconstructed_edges.sum()) if len(m) else 0,
                        "retained_pct": 100 * m.reconstructed_edges.sum() / m.distinct_edges.sum() if len(m) else np.nan,
                        "empty_supersnapshots": int(m.is_empty.sum()) if len(m) else 0,
                        "empty_pct": 100 * m.is_empty.mean() if len(m) else np.nan,
                        "empty_from_nonempty_originals": int(m.empty_from_nonempty_originals.sum()) if len(m) else 0,
                        "groups_with_degree_overflow": int((m.overflow_nodes > 0).sum()) if len(m) else 0,
                        "memberships": " | ".join(" ".join(map(str, range(g.start, g.end + 1))) for g in gs)})

                # ---- rolling windows ----
                n_complete_before = supers[r].n_complete_builds
                for model in MODELS:
                    cfg = cfgs[model]
                    h = cfg.num_hist_steps
                    sp = compute_splits(raw.min_time, raw.max_time, cfg.train_proportion, cfg.dev_proportion, h)
                    hist = all_method_histories(groups, sp, h, r, supers[r])
                    owner = {t: g for g in groups for t in range(g.start, g.end + 1)}
                    for sname, rng in (("train", sp.train), ("val", sp.dev), ("test", sp.test)):
                        cnt = {"singleton": 0, "complete": 0, "clipped_to_1": 0, "clipped_to_2": 0, "B_fallback_empty": 0}
                        n_in = n_empty = 0
                        for idx in rng:
                            ws, we = window_for(idx, h)
                            H = hist[idx]
                            covered = [t for it in H for t in range(it.start, it.end + 1)]
                            assert covered == list(range(ws, we + 1))           # same original interval
                            for it in H:
                                g = owner[it.start]
                                assert owner[it.end] == g and it.end <= idx       # inside one group, never the target
                                cnt[it.reason] += 1
                                if it.reason == "complete":
                                    assert (g.start, g.end) == (it.start, it.end) and ws <= g.start and g.end <= we
                                    assert supers[r].adj(it) is supers[r].complete[(g.start, g.end)]  # reused object
                                elif it.reason == "clipped_to_2":
                                    assert (it.start, it.end) == (max(g.start, ws), min(g.end, we)) != (g.start, g.end)
                                    ref_adj = reconstruct([store.weighted[t] for t in range(it.start, it.end + 1)], N, r)
                                    got = supers[r].adj(it)
                                    assert torch.equal(got["idx"], ref_adj["idx"]) and torch.equal(got["vals"], ref_adj["vals"])
                                elif it.reason == "B_fallback_empty":
                                    assert r == "B" and not majority_nonempty([store.weighted[t] for t in range(max(g.start, ws), min(g.end, we) + 1)], N)
                                dsc = desc(it)
                                assert dsc["finite"], f"non-finite input {d} {sim} {r} {it}"
                                if it.kind == SUPER:
                                    n_empty += dsc["edges"] == 0
                            n_in += len(H)
                        W = h + 1
                        win_rows.append({"dataset": d, "sim": sim, "recon": r, "model": model, "num_hist_steps": h,
                                         "split": sname, "samples": len(rng), "W": W,
                                         "mean_inputs_per_window": n_in / len(rng),
                                         "effective_compression_pct": 100 * (1 - n_in / (len(rng) * W)),
                                         **{f"items_{k}": v for k, v in cnt.items()},
                                         "empty_supersnapshot_inputs": n_empty})
                    # targets / labels unchanged and the model interface accepts these histories
                    exp = Experiment(cfg, store, groups=[], seed=0, device="cpu", histories=hist,
                                     bank=MethodHistoryBank(store, supers[r], "cpu"))
                    assert exp.histories is hist
                    for idx in list(sp.train) + list(sp.dev) + list(sp.test):
                        fresh = tu.get_sp_adj({"idx": raw.edges_idx, "vals": raw.edges_vals.float()}, idx + 1, False, 1)
                        assert torch.equal(exp.label(idx), fresh["idx"])
                assert supers[r].n_complete_builds == n_complete_before  # windows never rebuilt a complete group
                # clipped parts actually built
                for (s, e), a in supers[r].clipped.items():
                    dd = desc(type("I", (), {"kind": SUPER, "start": s, "end": e, "reason": "clipped_to_2"})())
                    clip_rows.append({"dataset": d, "sim": sim, "recon": r, "start": s, "end": e,
                                      "edges": dd["edges"], "is_empty": dd["edges"] == 0,
                                      "overflow_nodes": dd["overflow_nodes"], "finite": dd["finite"]})

                # ---- adjacency / feature distributions over every reconstructed graph actually used ----
                sup_desc = [v for k, v in desc_cache.items() if k[0] == SUPER]
                row = {"dataset": d, "sim": sim, "recon": r, "reconstructed_graphs": len(sup_desc),
                       "empty_graphs": sum(v["edges"] == 0 for v in sup_desc),
                       "all_finite": all(v["finite"] for v in sup_desc),
                       "graphs_with_overflow": sum(v["overflow_nodes"] > 0 for v in sup_desc),
                       "overflow_nodes_total": sum(v["overflow_nodes"] for v in sup_desc),
                       "max_out_degree": max([v["deg_max"] for v in sup_desc], default=np.nan),
                       "feat_dim_ok": all(v["feat_dim"] == store.max_deg for v in sup_desc),
                       "active_nodes_median": float(np.median([v["active"] for v in sup_desc])) if sup_desc else np.nan}
                for k, v in qs(np.concatenate([x["w"] for x in sup_desc] or [np.zeros(0)])).items():
                    row[f"w_{k}"] = v
                w_all = np.concatenate([x["w"] for x in sup_desc] or [np.zeros(0)])
                row["w_non_integer_pct"] = 100 * float(np.mean(w_all != np.round(w_all))) if w_all.size else np.nan
                for k, v in qs(np.concatenate([x["norm"] for x in sup_desc] or [np.zeros(0)])).items():
                    row[f"norm_{k}"] = v
                for k, v in qs(np.concatenate([x["deg_active"] for x in sup_desc] or [np.zeros(0)])).items():
                    row[f"deg_{k}"] = v
                adj_rows.append(row)
                if r == "C":
                    descC = desc_cache
                elif r == "D":
                    descD = desc_cache

            # ---- C vs D: identical edge sets, degree features and masks; weights / normalized adj may differ ----
            same_items = set(descC) == set(descD)
            n_sup = n_w_diff = n_norm_diff = 0
            for key in descC:
                if key[0] != SUPER:
                    continue
                c, dd = descC[key], descD[key]
                cg, dg = c["g"], dd["g"]
                ca, da = _lookup(supers["C"], key), _lookup(supers["D"], key)
                assert torch.equal(ca["idx"], da["idx"])
                assert torch.equal(c["feat_argmax"], dd["feat_argmax"]) and torch.equal(cg.feats.to_dense(), dg.feats.to_dense())
                assert torch.equal(c["mask"], dd["mask"])
                n_sup += 1
                n_w_diff += not torch.equal(ca["vals"], da["vals"])
                n_norm_diff += not torch.equal(cg.adj.coalesce().values(), dg.adj.coalesce().values())
            cd_rows.append({"dataset": d, "sim": sim, "same_window_items": same_items, "supersnapshots_compared": n_sup,
                            "identical_edges_features_masks": True, "weights_differ": n_w_diff,
                            "normalized_adj_differ": n_norm_diff})
        vchk["done"] = True
        print(f"[{d}] done", flush=True)

    save = lambda rows, name: pd.DataFrame(rows).to_csv(OUT / name, index=False)  # noqa: E731
    save(ref_rows, "original_reference.csv"); save(grp_rows, "complete_groups.csv"); save(split_rows, "split_stats.csv")
    save(win_rows, "window_stats.csv"); save(rej_rows, "B_rejected_candidates.csv"); save(adj_rows, "adjacency_features.csv")
    save(cd_rows, "C_vs_D_checks.csv"); save(clip_rows, "clipped_parts.csv")
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 2000); pd.set_option("display.max_columns", 60)
    print("== reference ==\n", pd.DataFrame(ref_rows).round(4).to_string(index=False))
    print("== split stats ==\n", pd.DataFrame(split_rows).drop(columns="memberships").round(2).to_string(index=False))
    print("== adjacency/features ==\n", pd.DataFrame(adj_rows).round(4).to_string(index=False))
    print("== C vs D ==\n", pd.DataFrame(cd_rows).to_string(index=False))
    print("== B rejections ==\n", pd.DataFrame(rej_rows).to_string(index=False))
    print("ALL CHECKS PASSED")


def _lookup(supers, key):
    _, s, e = key
    return supers.complete[(s, e)] if (s, e) in supers.complete else supers.clipped[(s, e)]


if __name__ == "__main__":
    main()
