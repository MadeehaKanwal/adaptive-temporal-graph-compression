"""Load the five link-prediction datasets with data.dataset_registry.load_dataset, print their stats,
and report every mismatch against the expected values. Nothing is patched; mismatches are only listed.

Run from the project root:  python scripts/check_datasets.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataset_registry import LINKPRED_DATASETS, VARIANTS, load_dataset  # noqa: E402

# Stats sheet, order: sbm50, bitcoinotc, bitcoinalpha, uc_irv_mess, autonomous_syst
SHEET = {
    "sbm50":           dict(snapshots=50,  num_nodes=1000, deg_dim=162),
    "bitcoinotc":      dict(snapshots=138, num_nodes=5881, deg_dim=145),
    "bitcoinalpha":    dict(snapshots=137, num_nodes=3783, deg_dim=67),
    "uc_irv_mess":     dict(snapshots=89,  num_nodes=1899, deg_dim=167),
    "autonomous_syst": dict(snapshots=100, num_nodes=7716, deg_dim=691),
}
# Expected splits as (first, last) inclusive
SPLITS = {
    "sbm50":      dict(train=(5, 33), dev=(34, 38), test=(39, 48)),
    "bitcoinotc": dict(train=(10, 94), dev=(95, 108), test=(109, 136)),
}
# Config values from the task spec
SPEC = {
    "sbm50":           dict(args="sbm50_args", aggr_time=1, train=0.7, hist={"egcn_o": 5, "egcn_h": 5}),
    "bitcoinotc":      dict(args="bitcoinotc_args", aggr_time=1200000, train=0.7, hist={"egcn_o": 10, "egcn_h": 10}),
    "bitcoinalpha":    dict(args="bitcoinalpha_args", aggr_time=1200000, train=0.7, hist={"egcn_o": 10, "egcn_h": 10}),
    "uc_irv_mess":     dict(args="uc_irc_args", aggr_time=190080, train=0.71, hist={"egcn_o": 10, "egcn_h": 10}),
    "autonomous_syst": dict(args="aut_sys_args", aggr_time=1, train=0.7, hist={"egcn_o": 5, "egcn_h": 10}),
}

problems = []


def report(ok, msg):
    if not ok:
        problems.append(msg)
        print("   MISMATCH:", msg)


def fmt(r):
    return f"{r.start}-{r.stop - 1} (size {len(r)})" if len(r) else "EMPTY"


def check_config(name, model, d):
    cfg, spec = d["config"], SPEC[name]
    dargs = getattr(cfg, spec["args"])
    dargs = dargs.__dict__ if hasattr(dargs, "__dict__") else dargs
    report(cfg.data == name, f"{name}/{model}: config data = {cfg.data}")
    report(dargs["aggr_time"] == spec["aggr_time"], f"{name}/{model}: aggr_time {dargs['aggr_time']} != {spec['aggr_time']}")
    report(cfg.adj_mat_time_window == 1, f"{name}/{model}: adj_mat_time_window {cfg.adj_mat_time_window} != 1")
    report(cfg.train_proportion == spec["train"], f"{name}/{model}: train_proportion {cfg.train_proportion} != {spec['train']}")
    report(cfg.dev_proportion == 0.1, f"{name}/{model}: dev_proportion {cfg.dev_proportion} != 0.1")
    report(cfg.num_hist_steps == spec["hist"][model], f"{name}/{model}: num_hist_steps {cfg.num_hist_steps} != {spec['hist'][model]}")
    report(cfg.use_1_hot_node_feats is True, f"{name}/{model}: use_1_hot_node_feats is {cfg.use_1_hot_node_feats}")
    if name == "autonomous_syst":
        report(dargs["steps_accounted"] == 100, f"{name}/{model}: steps_accounted {dargs['steps_accounted']} != 100")
    if name == "bitcoinotc":
        report(dargs["edges_file"] == "soc-sign-bitcoinotc.csv", f"bitcoinotc loads edges_file {dargs['edges_file']}")
    if name == "bitcoinalpha":
        report(dargs["edges_file"] == "soc-sign-bitcoinalpha.csv", f"bitcoinalpha loads edges_file {dargs['edges_file']}")


def check_integrity(name, model, d):
    n = d["num_nodes"]
    e = d["edges"]["idx"]
    report(int(e[:, :2].min()) >= 0 and int(e[:, :2].max()) < n,
           f"{name}: edge endpoint range [{int(e[:, :2].min())}, {int(e[:, :2].max())}] vs num_nodes {n}")
    for t, s in enumerate(d["snapshots"]):
        if s["idx"].numel():
            report(int(s["idx"].max()) < n, f"{name}: snapshot {t} has endpoint {int(s['idx'].max())} >= {n}")
    ids = d["node_ids"]
    report(ids.unique().numel() == ids.numel() == n, f"{name}: node_ids not unique / wrong length")
    report(torch.equal(ids, torch.arange(n)), f"{name}: node_ids != arange(num_nodes)")
    sp = d["splits"]
    report(sp["train"].stop <= sp["dev"].start and sp["dev"].stop <= sp["test"].start,
           f"{name}/{model}: splits overlap {sp}")
    last = max(r.stop - 1 for r in sp.values() if len(r))
    report(last <= d["tasker_max_time"], f"{name}/{model}: target index {last} > tasker_max_time {d['tasker_max_time']}")
    for k, r in sp.items():
        report(len(r) > 0, f"{name}/{model}: {k} split is empty")
    if len(sp["train"]):
        report(sp["train"].start - d["num_hist_steps"] >= d["min_time"],
               f"{name}/{model}: first train history starts before min_time")


def sp_bytes(feats):
    return [None if f is None else (f["idx"].numpy().tobytes(), f["vals"].numpy().tobytes(),
                                    str(f["idx"].dtype), str(f["vals"].dtype)) for f in feats]


def main():
    for name in LINKPRED_DATASETS:
        print(f"\n===== {name} =====")
        exp = SHEET[name]
        for model in VARIANTS:
            d = load_dataset(name, model, with_identity=True)
            if model == "egcn_o":
                n_snap = len(d["snapshots"])
                ever = torch.cat(d["active_nodes"]).unique().numel()
                print(f"#snapshots {n_snap} | num_nodes {d['num_nodes']} | ever-active nodes {ever} | "
                      f"degree feat dim {d['degree_feat_dim']} | identity dim {d['node_ids'].numel()} | "
                      f"min_time {d['min_time']} max_time {d['max_time']} tasker_max_time {d['tasker_max_time']}")
                report(n_snap == exp["snapshots"], f"{name}: snapshots {n_snap} != sheet {exp['snapshots']}")
                report(d["num_nodes"] == exp["num_nodes"], f"{name}: num_nodes {d['num_nodes']} != sheet {exp['num_nodes']}")
                report(d["degree_feat_dim"] == exp["deg_dim"], f"{name}: degree dim {d['degree_feat_dim']} != sheet {exp['deg_dim']}")
            sp = d["splits"]
            print(f"  [{model}] num_hist_steps {d['num_hist_steps']} | train {fmt(sp['train'])} | "
                  f"dev {fmt(sp['dev'])} | test {fmt(sp['test'])}")
            check_config(name, model, d)
            check_integrity(name, model, d)
            if name in SPLITS:
                for k, (a, b) in SPLITS[name].items():
                    got = (sp[k].start, sp[k].stop - 1)
                    report(got == (a, b), f"{name}/{model}: {k} split {got[0]}-{got[1]} != expected {a}-{b}")

            # with vs without identity: degree features and splits must be byte-identical
            d0 = load_dataset(name, model, with_identity=False)
            report("node_ids" not in d0, f"{name}/{model}: node_ids present with identity disabled")
            report(sp_bytes(d["degree_feats"]) == sp_bytes(d0["degree_feats"]),
                   f"{name}/{model}: degree features differ with/without identity")
            report(d["splits"] == d0["splits"], f"{name}/{model}: splits differ with/without identity")
            report(d["degree_feat_dim"] == d0["degree_feat_dim"], f"{name}/{model}: degree dim differs with/without identity")

    print("\n===== SUMMARY =====")
    if problems:
        print(f"{len(problems)} mismatch(es):")
        for p in problems:
            print(" -", p)
    else:
        print("No mismatches.")


if __name__ == "__main__":
    main()
