#!/usr/bin/env python
"""Rebuild every reported table from saved experiment outputs. No training, no GPU, nothing typed in.

Inputs (all read-only):
  --runs   result JSONs written by run_experiments.py:  <runs>/{val,test}/<dataset>/<variant>__<arm>__s<seed>.json
           default: results/q75_runs (the shipped, verified results). Point it at outputs/q75_runs/results
           to summarise your own reproduction.
  --q75    Q75 compression outputs (thresholds_q75.csv, compression_stats.csv). default: reference/q75_compression
  configs/ dataset configs (hyperparameter table), configs/published_baselines.yaml (external reference)

Outputs (--out, default outputs/tables):
  validation_runs_master.csv    every validation run (one row per JSON), with paired delta vs the same-seed baseline
  multiseed_shortlist_summary.csv  3-seed summary of C+mult_b32, D+soft_mean, D+mult_b32 vs baseline (validation)
  validation_grid_seed1234.csv  full B/C/D x six-configuration grid, seed 1234, delta vs the seed-1234 baseline
  test_results_per_seed.csv     every test JSON joined with its validation JSON (compression statistics)
  test_summary.csv              test MAP / MRR mean and sample std over seeds per dataset / model / arm
  baseline_vs_published.csv     uncompressed baseline (validation, and test where run) next to Pareja et al. Table 2
  thresholds_and_reduction.csv  Q75 theta, global groups and sequence reduction per dataset / configuration
  hyperparameters.csv           EvolveGCN settings actually loaded by data.dataset_registry.load_config
  tables.md                     Markdown rendering of the main tables

Standard deviations are sample standard deviations (ddof = 1). Percent changes are 100 * (arm - base) / base
computed on the seed means.

Run: python scripts/aggregate_results.py [--runs DIR] [--q75 DIR] [--out DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402

DS = {"autonomous_syst": "AS-733", "bitcoinalpha": "Bitcoin Alpha", "bitcoinotc": "Bitcoin OTC",
      "sbm50": "SBM50", "uc_irv_mess": "UCI-Message"}
DS_ORDER = ["bitcoinotc", "bitcoinalpha", "uc_irv_mess", "sbm50", "autonomous_syst"]
METH = {"none": "Baseline", "B": "B", "C": "C", "D": "D"}
SEEDS = (1234, 1235, 1236)
CAND = [("C", "mult_b32"), ("D", "soft_mean"), ("D", "mult_b32")]
SIMS = ["mult_mean", "add_mean", "soft_mean", "mult_b32", "add_b32", "soft_b32"]
VARIANTS = ["egcn_o", "egcn_h"]


def sd(x):
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1)) if len(x) > 1 else float("nan")


def load_runs(runs, stage):
    rows = []
    for p in sorted((runs / stage).glob("*/*.json")):
        r = json.loads(p.read_text())
        r["_path"] = str(p.relative_to(runs.parent) if runs.parent in p.parents else p)
        rows.append(r)
    return rows


def eff(r, split):
    key = f"effective_{split}"
    return r[key]["effective_compression_pct"] if key in r else 0.0


def master(val, thr):
    """Same columns and rules as the research-workspace export all_experiments_master.csv."""
    rows = []
    for r in val:
        assert r["stage"] == "val" and not any(k.startswith("test") for k in r), r["_path"]
        base = r["recon"] == "none"
        t = None if base else thr[(r["dataset"], r["sim"])]
        if t is not None:
            assert t.Q75 == r["theta"], r["_path"]
        rows.append(dict(
            dataset=DS[r["dataset"]], model="EGCN-" + r["variant"][-1].upper(), method=METH[r["recon"]],
            similarity_config="" if base else r["sim"], similarity_formula="" if base else t.formula,
            pooling="" if base else t.pooling, seed=r["seed"], val_map=r["val_map"], val_mrr=r["val_mrr"],
            best_val_epoch=r["best_epoch"], epochs_run=r["epochs_run"],
            global_compression_pct=r["global_compression_pct"], eff_train_compression_pct=eff(r, "train"),
            eff_val_compression_pct=eff(r, "val"), eff_test_compression_pct=eff(r, "test"),
            feature_width=r["feats_per_node"], num_parameters=r["num_parameters"],
            q75_threshold="" if base else r["theta"], train_seconds=r.get("train_seconds"),
            peak_gpu_mb=r.get("peak_gpu_mb"), result_json=r["_path"], checkpoint=r.get("checkpoint", ""),
            _ds=r["dataset"], _var=r["variant"]))
    df = pd.DataFrame(rows)
    b = df[df.method == "Baseline"].set_index(["_ds", "_var", "seed"])
    assert b.index.is_unique
    key = list(zip(df._ds, df._var, df.seed))
    df["baseline_val_map"] = [b.loc[k, "val_map"] if k in b.index else np.nan for k in key]   # NaN: baseline not run
    df["baseline_val_mrr"] = [b.loc[k, "val_mrr"] if k in b.index else np.nan for k in key]
    df["delta_map_vs_baseline"] = df.val_map - df.baseline_val_map
    df["delta_mrr_vs_baseline"] = df.val_mrr - df.baseline_val_mrr
    mo = {"Baseline": 0, "B": 1, "C": 2, "D": 3}
    df = df.assign(_m=df.method.map(mo)).sort_values(["dataset", "model", "_m", "similarity_config", "seed"])
    cols = ["dataset", "model", "method", "similarity_config", "similarity_formula", "pooling", "seed",
            "val_map", "val_mrr", "best_val_epoch", "epochs_run", "baseline_val_map", "baseline_val_mrr",
            "delta_map_vs_baseline", "delta_mrr_vs_baseline", "global_compression_pct",
            "eff_train_compression_pct", "eff_val_compression_pct", "eff_test_compression_pct",
            "feature_width", "num_parameters", "q75_threshold", "train_seconds", "peak_gpu_mb",
            "result_json", "checkpoint"]
    return df[cols]


def runs_frame(val):
    return pd.DataFrame([dict(dataset=r["dataset"], variant=r["variant"], recon=r["recon"], sim=r["sim"] or "-",
                              seed=r["seed"], map=r["val_map"], mrr=r["val_mrr"], ep=r["best_epoch"],
                              run=r["epochs_run"], glob=r["global_compression_pct"], tr=eff(r, "train"),
                              va=eff(r, "val"), te=eff(r, "test"), width=r["feats_per_node"],
                              params=r["num_parameters"]) for r in val])


def multiseed(df):
    """Same rules as the research-workspace multiseed_shortlist_summary.csv (paired by seed)."""
    base = df[df.recon == "none"].set_index(["dataset", "variant", "seed"])
    out = []
    for d in DS_ORDER:
        for v in VARIANTS:
            if not all((d, v, s) in base.index for s in SEEDS):
                continue                      # incomplete reproduction: cell skipped
            bb = [base.loc[(d, v, s)] for s in SEEDS]
            for k, s in CAND:
                sel = [df[(df.dataset == d) & (df.variant == v) & (df.recon == k) & (df.sim == s) & (df.seed == sd_)]
                       for sd_ in SEEDS]
                if any(len(x) == 0 for x in sel):
                    continue
                rr = [x.iloc[0] for x in sel]
                m = np.array([r["map"] for r in rr]); q = np.array([r.mrr for r in rr])
                bm = np.array([b["map"] for b in bb]); bq = np.array([b.mrr for b in bb])
                dm, dq = m - bm, q - bq
                comp = (rr[0].glob, rr[0].tr, rr[0].va, rr[0].te)
                out.append(dict(dataset=d, variant=v, cand=f"{k}+{s}", map_mean=m.mean(), map_sd=sd(m),
                                mrr_mean=q.mean(), mrr_sd=sd(q), dmap_mean=dm.mean(), dmap_sd=sd(dm),
                                dmrr_mean=dq.mean(), dmrr_sd=sd(dq), dmap_pos=int((dm > 0).sum()),
                                dmrr_pos=int((dq > 0).sum()), rel_dmap=100 * dm.mean() / bm.mean(),
                                rel_dmrr=100 * dq.mean() / bq.mean(), bmap=bm.mean(), bmap_sd=sd(bm), bmrr=bq.mean(),
                                bmrr_sd=sd(bq), eps=[int(r.ep) for r in rr], runs=[int(r.run) for r in rr],
                                comp_same=all((r.glob, r.tr, r.va, r.te) == comp for r in rr), glob=comp[0]))
    return pd.DataFrame(out)


def grid1234(df):
    s = df[df.seed == 1234]
    base = s[s.recon == "none"].set_index(["dataset", "variant"])
    rows = []
    for _, r in s[s.recon != "none"].iterrows():
        if (r.dataset, r.variant) not in base.index:
            continue
        b = base.loc[(r.dataset, r.variant)]
        rows.append(dict(dataset=r.dataset, variant=r.variant, recon=r.recon, sim=r.sim, val_map=r["map"],
                         val_mrr=r.mrr, base_val_map=b["map"], base_val_mrr=b.mrr, delta_map=r["map"] - b["map"],
                         delta_mrr=r.mrr - b.mrr, pct_map=100 * (r["map"] - b["map"]) / b["map"],
                         pct_mrr=100 * (r.mrr - b.mrr) / b.mrr, best_epoch=r.ep, global_compression_pct=r.glob,
                         eff_train_pct=r.tr, eff_val_pct=r.va, eff_test_pct=r.te, feature_width=r.width,
                         num_parameters=r.params))
    g = pd.DataFrame(rows, columns=["dataset", "variant", "recon", "sim", "val_map", "val_mrr", "base_val_map",
                                    "base_val_mrr", "delta_map", "delta_mrr", "pct_map", "pct_mrr", "best_epoch",
                                    "global_compression_pct", "eff_train_pct", "eff_val_pct", "eff_test_pct",
                                    "feature_width", "num_parameters"])
    g["_d"] = g.dataset.map(DS_ORDER.index); g["_s"] = g.sim.map(SIMS.index)
    return g.sort_values(["_d", "variant", "recon", "_s"]).drop(columns=["_d", "_s"])


def tests(test, val):
    vindex = {(r["dataset"], r["variant"], r["recon"], r["sim"] or "-", r["seed"]): r for r in val}
    rows = []
    for t in test:
        sim = t["sim"] if t["recon"] != "none" else "-"
        v = vindex[(t["dataset"], t["variant"], t["recon"], sim, t["seed"])]
        assert t["best_epoch"] == v["best_epoch"], t["_path"]
        rows.append(dict(dataset=t["dataset"], variant=t["variant"], arm="uncompressed" if t["recon"] == "none"
                         else f"{t['recon']}_{sim}", seed=t["seed"], test_map=t["test_map"], test_mrr=t["test_mrr"],
                         val_map=v["val_map"], val_mrr=v["val_mrr"], best_epoch=t["best_epoch"],
                         feature_width=t.get("feats_per_node", v["feats_per_node"]), num_parameters=v["num_parameters"],
                         global_compression_pct=v["global_compression_pct"], eff_train_pct=eff(v, "train"),
                         eff_val_pct=eff(v, "val"), eff_test_pct=eff(v, "test"), result_json=t["_path"]))
    per = pd.DataFrame(rows).sort_values(["dataset", "variant", "arm", "seed"])
    summ = []
    for (d, v, a), g in per.groupby(["dataset", "variant", "arm"], sort=False):
        b = per[(per.dataset == d) & (per.variant == v) & (per.arm == "uncompressed")].set_index("seed")
        if b.empty:
            continue
        paired = g.set_index("seed")
        common = [s for s in paired.index if s in b.index]
        summ.append(dict(dataset=d, variant=v, arm=a, seeds=len(g), seed_list=" ".join(map(str, g.seed)),
                         test_map_mean=g.test_map.mean(), test_map_sd=sd(g.test_map),
                         test_mrr_mean=g.test_mrr.mean(), test_mrr_sd=sd(g.test_mrr),
                         pct_map_vs_base=100 * (g.test_map.mean() - b.test_map.mean()) / b.test_map.mean(),
                         pct_mrr_vs_base=100 * (g.test_mrr.mean() - b.test_mrr.mean()) / b.test_mrr.mean(),
                         seeds_map_above_base=int(sum(paired.test_map[s] > b.test_map[s] for s in common)),
                         seeds_mrr_above_base=int(sum(paired.test_mrr[s] > b.test_mrr[s] for s in common)),
                         val_map_mean=g.val_map.mean(), global_compression_pct=g.global_compression_pct.iloc[0],
                         eff_test_pct=g.eff_test_pct.iloc[0], eff_train_pct=g.eff_train_pct.iloc[0],
                         feature_width=g.feature_width.iloc[0], num_parameters=g.num_parameters.iloc[0],
                         per_seed_map=" ".join(f"{x:.4f}" for x in g.test_map),
                         per_seed_mrr=" ".join(f"{x:.4f}" for x in g.test_mrr)))
    order = ["uncompressed", "B_mult_b32", "C_mult_b32", "D_mult_b32", "D_soft_mean"]
    s = pd.DataFrame(summ)
    s["_a"] = s.arm.map(lambda a: order.index(a) if a in order else 99)
    return per, s.sort_values(["dataset", "variant", "_a"]).drop(columns="_a")


def baseline_vs_published(df, test_per):
    pub = yaml.safe_load((ROOT / "configs" / "published_baselines.yaml").read_text())
    rows = []
    for d in DS_ORDER:
        for v in VARIANTS:
            b = df[(df.dataset == d) & (df.variant == v) & (df.recon == "none")]
            t = test_per[(test_per.dataset == d) & (test_per.variant == v) & (test_per.arm == "uncompressed")]
            rows.append(dict(dataset=d, variant=v, val_seeds=len(b), val_map_mean=b["map"].mean(), val_map_sd=sd(b["map"]),
                             val_mrr_mean=b.mrr.mean(), val_mrr_sd=sd(b.mrr), test_seeds=len(t),
                             test_map_mean=t.test_map.mean() if len(t) else np.nan,
                             test_map_sd=sd(t.test_map) if len(t) else np.nan,
                             test_mrr_mean=t.test_mrr.mean() if len(t) else np.nan,
                             test_mrr_sd=sd(t.test_mrr) if len(t) else np.nan,
                             published_test_map=pub[d][v]["map"], published_test_mrr=pub[d][v]["mrr"]))
    return pd.DataFrame(rows)


def thresholds(q75, df):
    thr = pd.read_csv(q75 / "thresholds_q75.csv", float_precision="round_trip")
    cs = pd.read_csv(q75 / "compression_stats.csv", float_precision="round_trip")
    rows = []
    for _, t in thr.iterrows():
        c = cs[(cs.dataset == t.dataset) & (cs.method == t.method)]
        T, G = int(c.original_snapshots.sum()), int(c.global_groups.sum())
        row = dict(dataset=t.dataset, config=t.method, formula=t.formula, pooling=t.pooling,
                   valid_train_pairs=int(t.valid_train_pairs), theta_q75=t.Q75, train_pairs_ge_theta=int(t.train_pairs_ge_Q75),
                   snapshots=T, global_groups=G, sequence_reduction_pct=100 * (1 - G / T))
        for split in ("train", "val", "test"):
            cc = c[c.split == split].iloc[0]
            row[f"{split}_reduction_pct"] = cc.compression_pct
            row[f"{split}_groups_size2"] = int(cc.size2); row[f"{split}_groups_size3"] = int(cc.size3)
        for v in VARIANTS:  # effective compression inside model windows (same for C and D; read from seed-1234 C runs)
            r = df[(df.dataset == t.dataset) & (df.variant == v) & (df.recon == "C") & (df.sim == t.method) & (df.seed == 1234)]
            if len(r):
                r = r.iloc[0]
                assert abs(r.glob - row["sequence_reduction_pct"]) < 1e-9, (t.dataset, t.method)
                row[f"{v}_eff_train_pct"], row[f"{v}_eff_val_pct"], row[f"{v}_eff_test_pct"] = r.tr, r.va, r.te
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_d"] = out.dataset.map(DS_ORDER.index); out["_s"] = out.config.map(SIMS.index)
    return out.sort_values(["_d", "_s"]).drop(columns=["_d", "_s"])


def hyperparameters():
    from data.dataset_registry import load_config
    rows = []
    for d in DS_ORDER:
        for v in VARIANTS:
            c = load_config(d, v); gp = c.gcn_parameters
            rows.append(dict(dataset=d, variant=v, num_hist_steps=c.num_hist_steps, window_W=c.num_hist_steps + 1,
                             learning_rate=c.learning_rate, num_epochs=c.num_epochs,
                             early_stop_patience=c.early_stop_patience, adj_mat_time_window=c.adj_mat_time_window,
                             layer_1_feats=gp["layer_1_feats"], layer_2_feats=gp["layer_2_feats"],
                             lstm_l1_feats=gp["lstm_l1_feats"], cls_feats=gp["cls_feats"],
                             k_top_grcu=gp.get("k_top_grcu"), class_weights=str(c.class_weights),
                             negative_mult_training=c.negative_mult_training, negative_mult_test=c.negative_mult_test,
                             smart_neg_sampling=c.smart_neg_sampling, eval_all_edges=c.eval_all_edges,
                             train_proportion=c.train_proportion, dev_proportion=c.dev_proportion,
                             use_1_hot_node_feats=c.use_1_hot_node_feats, optimizer="Adam"))
    return pd.DataFrame(rows)


def md(df, cols, fmt=None):
    fmt = fmt or {}
    if df.empty or any(c not in df.columns for c in cols):
        return "_no complete data in this run set_"
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt[c](r[c]) if c in fmt else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "q75_runs"))
    ap.add_argument("--q75", default=str(ROOT / "reference" / "q75_compression"))
    ap.add_argument("--out", default=str(OUT_ROOT / "tables"))
    a = ap.parse_args()
    runs, q75, out = Path(a.runs), Path(a.q75), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    val, test = load_runs(runs, "val"), load_runs(runs, "test")
    print(f"{len(val)} validation and {len(test)} test result files under {runs}")
    thr = {(r.dataset, r.method): r for r in pd.read_csv(q75 / "thresholds_q75.csv", float_precision="round_trip").itertuples()}

    m = master(val, thr); m.to_csv(out / "validation_runs_master.csv", index=False, float_format="%.17g")
    df = runs_frame(val)
    ms = multiseed(df); ms.to_csv(out / "multiseed_shortlist_summary.csv", index=False)
    g = grid1234(df); g.to_csv(out / "validation_grid_seed1234.csv", index=False, float_format="%.17g")
    per, ts = tests(test, val)
    per.to_csv(out / "test_results_per_seed.csv", index=False, float_format="%.17g")
    ts.to_csv(out / "test_summary.csv", index=False, float_format="%.17g")
    bp = baseline_vs_published(df, per); bp.to_csv(out / "baseline_vs_published.csv", index=False, float_format="%.17g")
    th = thresholds(q75, df); th.to_csv(out / "thresholds_and_reduction.csv", index=False, float_format="%.17g")
    hp = hyperparameters(); hp.to_csv(out / "hyperparameters.csv", index=False)

    f4 = lambda x: f"{x:.4f}"; p1 = lambda x: f"{x:+.1f}%"; f1 = lambda x: f"{x:.1f}"
    ts2 = ts if ts.empty else ts.assign(MAP=[f"{a:.4f} ± {b:.4f}" for a, b in zip(ts.test_map_mean, ts.test_map_sd)],
                    MRR=[f"{a:.4f} ± {b:.4f}" for a, b in zip(ts.test_mrr_mean, ts.test_mrr_sd)])
    ms2 = ms if ms.empty else ms.assign(MAP=[f"{a:.4f} ± {b:.4f}" for a, b in zip(ms.map_mean, ms.map_sd)],
                    base=[f"{a:.4f} ± {b:.4f}" for a, b in zip(ms.bmap, ms.bmap_sd)])
    parts = ["# Result tables (generated by scripts/aggregate_results.py; do not edit by hand)", "",
             f"Source: `{runs.resolve().relative_to(ROOT) if ROOT in runs.resolve().parents else runs}` ({len(val)} validation, "
             f"{len(test)} test JSONs). Mean ± sample std over seeds.", ""]
    for d in ("autonomous_syst", "sbm50"):
        parts += [f"## Test results: {DS[d]}", "",
                  md(ts2[ts2.dataset == d] if not ts2.empty else ts2, ["variant", "arm", "seeds", "MAP", "MRR", "pct_map_vs_base", "pct_mrr_vs_base",
                                            "seeds_map_above_base", "eff_test_pct", "global_compression_pct"],
                     {"pct_map_vs_base": p1, "pct_mrr_vs_base": p1, "eff_test_pct": f1, "global_compression_pct": f1}), ""]
    parts += ["## Validation, 3 seeds: shortlisted configurations vs uncompressed baseline", "",
              md(ms2, ["dataset", "variant", "cand", "MAP", "base", "rel_dmap", "dmap_pos", "rel_dmrr", "dmrr_pos", "glob"],
                 {"rel_dmap": p1, "rel_dmrr": p1, "glob": f1}), "",
              "## Uncompressed baseline vs published EvolveGCN (Pareja et al. 2020, Table 2; different protocol)", "",
              md(bp, ["dataset", "variant", "val_map_mean", "val_mrr_mean", "test_map_mean", "test_mrr_mean",
                      "published_test_map", "published_test_mrr"],
                 {c: f4 for c in ["val_map_mean", "val_mrr_mean", "test_map_mean", "test_mrr_mean"]}), "",
              "## Q75 thresholds and sequence reduction", "",
              md(th, ["dataset", "config", "theta_q75", "valid_train_pairs", "global_groups", "snapshots",
                      "sequence_reduction_pct", "train_reduction_pct", "val_reduction_pct", "test_reduction_pct"],
                 {"theta_q75": lambda x: f"{x:.6f}", "sequence_reduction_pct": f1, "train_reduction_pct": f1,
                  "val_reduction_pct": f1, "test_reduction_pct": f1}), ""]
    (out / "tables.md").write_text("\n".join(parts) + "\n")
    print(f"wrote {len(list(out.glob('*')))} files to {out}")


if __name__ == "__main__":
    main()
