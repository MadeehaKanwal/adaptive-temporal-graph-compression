#!/usr/bin/env python
"""Pipeline driver for the Q75 similarity-compression experiments (EvolveGCN-O / -H).

  widths                       compressed 1-hot feature widths per dataset (training-free; run first)
  baseline   --datasets ...    uncompressed EvolveGCN, original feature width
  compressed --recon C|D|B     Q75-compressed histories in train, validation AND test windows,
                               all six similarity configurations (B: sbm50 and autonomous_syst only)
  test       --dataset ...     score ONE saved best-validation checkpoint on the test split
                               (only after a configuration has been selected on validation results)
  one                          a single training job (used by the scheduler)

Inputs are the verified Q75 outputs in outputs/q75_compression (frozen BGRL similarities, six fusion /
pooling configurations, training-derived Q75 thresholds); nothing here retunes them. Global groups are
built once per (dataset, configuration, method), then every history window [idx - h, idx] is trimmed
from them (windowing.reconstruction_windows): complete groups are reused, boundary-clipped groups are
rebuilt from their original in-window snapshots, a single remaining snapshot is used unchanged. Targets
(snapshot idx + 1), labels, negatives and the evaluation protocol are the original ones in every run.

Validation stage (baseline / compressed): early stopping and checkpoint selection on validation MAP;
the result holds validation MAP / MRR only. Test is never computed there.

All stages are resumable: a job whose result JSON exists is skipped.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch

from compression.merging import Group
from compression.q75_inputs import (B_DATASETS, SIMS, Q75Inputs, datasets_for, feature_widths, regions,
                                    splits_for, width_for)
from data.dataset_registry import LINKPRED_DATASETS, VARIANTS, load_config, load_raw
from data.snapshots import SnapshotStore

DATASETS = LINKPRED_DATASETS
OUT_NAME = os.environ.get("EGCN_OUT") or "outputs"     # empty counts as unset
OUT = ROOT / OUT_NAME
RUNS = "q75_runs"          # fresh subtree: results of earlier pipelines are never read or overwritten
GUARDED_COMMANDS = {"widths", "baseline", "compressed", "test", "one"}
MARGIN_GB = 3             # headroom left on each GPU
MAX_PER_GPU = 8
OOM_RETRIES = 8
# GPU memory (GB) one job holds, from measured peaks.
NEED_GB = {("uc_irv_mess", "egcn_o"): 2, ("uc_irv_mess", "egcn_h"): 2,
           ("sbm50", "egcn_o"): 5, ("sbm50", "egcn_h"): 3,
           ("bitcoinalpha", "egcn_o"): 7, ("bitcoinalpha", "egcn_h"): 3,
           ("bitcoinotc", "egcn_o"): 11, ("bitcoinotc", "egcn_h"): 9,
           ("autonomous_syst", "egcn_o"): 6, ("autonomous_syst", "egcn_h"): 12}
SEEDS = [1234]            # one seed everywhere (agreed protocol)
UNCOMPRESSED = "none"


def make_store(dataset):
    cfg = load_config(dataset, "egcn_o")
    return SnapshotStore(load_raw(dataset), cfg.adj_mat_time_window, use_1_hot=cfg.use_1_hot_node_feats)


def singletons(T):
    return [Group(t, t) for t in range(T)]


def tag(recon, sim):
    return "uncompressed" if recon == UNCOMPRESSED else f"{recon}_{sim}"


def job_path(stage, dataset, recon, sim, variant, seed, out=None):
    return (out or OUT) / RUNS / "results" / stage / dataset / f"{variant}__{tag(recon, sim)}__s{seed}.json"


def checkpoint_path(dataset, recon, sim, variant, seed, out=None):
    return (out or OUT) / RUNS / "checkpoints" / dataset / f"{variant}__{tag(recon, sim)}__s{seed}.pt"


def widths_path(out=None):
    return (out or OUT) / RUNS / "feature_widths.json"


def read_widths(out=None):
    p = widths_path(out)
    if not p.exists():
        raise SystemExit(f"{p} missing: run `run_experiments.py widths` first")
    return json.loads(p.read_text())


def compression_stats(histories, indices, h):
    """Effective compression of the windows of `indices`: 1 - items / (h + 1) original snapshots."""
    items = [len(histories[i]) for i in indices]
    return {"windows": len(items), "mean_items": sum(items) / max(1, len(items)),
            "effective_compression_pct": 100 * (1 - sum(items) / max(1, len(items) * (h + 1)))}


def build_inputs(dataset, variant, recon, sim, device, out=None, store=None, inputs=None):
    """(cfg, store, groups, histories, bank, width). Uncompressed: histories/bank None, original width."""
    from windowing.reconstruction_windows import MethodHistoryBank, SupersnapshotStore, all_method_histories
    cfg = load_config(dataset, variant)
    store = make_store(dataset) if store is None else store
    if recon == UNCOMPRESSED:
        return cfg, store, singletons(store.T), None, None, store.feats_per_node
    width = width_for(read_widths(out), dataset, recon)
    reg = regions(store.raw, cfg)
    groups = (inputs or Q75Inputs()).groups(dataset, sim, recon, store, reg)
    sup = SupersnapshotStore(store, groups, recon)
    histories = all_method_histories(groups, splits_for(store.raw, cfg), cfg.num_hist_steps, recon, sup)
    return cfg, store, groups, histories, MethodHistoryBank(store, sup, device, width), width


def cmd_widths(a):
    from models.trainer import build_model
    res = {}
    inputs = Q75Inputs()
    for d in a.datasets:
        cfgs = {v: load_config(d, v) for v in VARIANTS}
        store = make_store(d)
        w = feature_widths(d, store, cfgs, inputs)
        w["parameters"] = {}
        for v, cfg in cfgs.items():
            for name, width in (("original", w["original_width"]), ("CD", w["CD_width"])):
                torch.manual_seed(0)
                gcn, cls = build_model(cfg, width, "cpu")
                w["parameters"][f"{v}_{name}"] = sum(p.numel() for m in (gcn, cls) for p in m.parameters())
        res[d] = w
        print(f"[{d}] original width {w['original_width']}, C/D width {w['CD_width']} "
              f"(max degree train/val/test {w['CD_max_out_degree']}), held-out fits {w['CD_heldout_fits']}"
              + (f", B fits original {w['B_fits']}" if d in B_DATASETS else ""), flush=True)
    p = widths_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps({**old, **res}, indent=1))
    bad = [d for d, w in res.items() if not w["CD_heldout_fits"] or (d in B_DATASETS and not w["B_fits"])]
    if bad:
        print(f"HELD-OUT DEGREES EXCEED THE WIDTH: {bad} - decision needed before training", flush=True)
    return 1 if bad else 0


def cmd_one(a):
    torch.set_num_threads(a.threads)
    from models.trainer import run
    device = f"cuda:{a.gpu}"
    t0 = time.perf_counter()
    cfg, store, groups, histories, bank, width = build_inputs(a.dataset, a.variant, a.recon, a.sim, device)
    ckpt = checkpoint_path(a.dataset, a.recon, a.sim, a.variant, a.seed)
    res = run(cfg, store, groups, a.seed, device, max_epochs=a.epochs, patience=a.patience, checkpoint=ckpt,
              evaluate_test=False, eval_every=a.eval_every, histories=histories, bank=bank, feats_per_node=width)
    for k in ("test_map", "test_mrr", "inference_seconds", "inference_seconds_per_target"):
        res.pop(k)                                   # validation stage: no test fields at all
    h = cfg.num_hist_steps
    sp = splits_for(store.raw, cfg)
    res.update(stage="val", dataset=a.dataset, variant=a.variant, recon=a.recon,
               sim=None if a.recon == UNCOMPRESSED else a.sim,
               theta=None if a.recon == UNCOMPRESSED else Q75Inputs().theta(a.dataset, a.sim), seed=a.seed,
               num_hist_steps=h, original_width=store.feats_per_node, checkpoint=str(ckpt),
               wall_seconds=time.perf_counter() - t0,
               global_groups=len(groups), global_compression_pct=100 * (1 - len(groups) / store.T))
    if histories is not None:
        res.update(effective_train=compression_stats(histories, sp.train, h),
                   effective_val=compression_stats(histories, sp.dev, h),
                   effective_test=compression_stats(histories, sp.test, h))
    p = job_path("val", a.dataset, a.recon, a.sim, a.variant, a.seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.rename(p)
    print(f"done {p.name} val_map={res['val_map']:.4f} ep={res['epochs_run']} {res['wall_seconds']:.0f}s", flush=True)


def cmd_test(a):
    """Test score of one saved best-validation checkpoint, with the same compressed histories (all
    splits) and width it was trained with. Run only for configurations selected on validation."""
    from models.trainer import evaluate_checkpoint
    device = f"cuda:{a.gpu}"
    p = job_path("test", a.dataset, a.recon, a.sim, a.variant, a.seed)
    if p.exists():
        print(f"{p} exists", flush=True)
        return 0
    ck = checkpoint_path(a.dataset, a.recon, a.sim, a.variant, a.seed)
    if not ck.exists():
        raise SystemExit(f"{ck} missing")
    cfg, store, groups, histories, bank, width = build_inputs(a.dataset, a.variant, a.recon, a.sim, device)
    res = evaluate_checkpoint(cfg, store, groups, ck, device, histories=histories, bank=bank, feats_per_node=width)
    res.update(stage="test", dataset=a.dataset, variant=a.variant, recon=a.recon, sim=a.sim, seed=a.seed,
               feats_per_node=width)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    print(f"test {p.name} map={res['test_map']:.4f} mrr={res['test_mrr']:.4f}", flush=True)
    return 0


def gpu_state(own_pids):
    """Per-GPU {index: (total_gb, gb_held_by_other_processes)}, read live: the GPUs are shared."""
    q = lambda *a: subprocess.run(["nvidia-smi", *a, "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    gpus = [[x.strip() for x in l.split(",")] for l in q("--query-gpu=index,uuid,memory.total").splitlines()]
    state = {int(i): [float(t) / 1024, 0.0] for i, _, t in gpus}
    index = {u: int(i) for i, u, _ in gpus}
    for l in q("--query-compute-apps=gpu_uuid,pid,used_memory").splitlines():
        u, pid, mb = [x.strip() for x in l.split(",")]
        if u in index and int(pid) not in own_pids and mb.isdigit():
            state[index[u]][1] += float(mb) / 1024
    return {g: tuple(v) for g, v in state.items()}


def pick_gpu(need, state, reserved, counts, margin=MARGIN_GB, max_per_gpu=MAX_PER_GPU):
    """GPU with the most unreserved memory that can hold `need` GB, or None."""
    room = {g: t - other - reserved.get(g, 0) - margin for g, (t, other) in state.items()
            if counts.get(g, 0) < max_per_gpu}
    fits = [g for g, r in room.items() if r >= need]
    return max(fits, key=lambda g: room[g]) if fits else None


def is_oom(log_path):
    with open(log_path, errors="replace") as f:
        return "OutOfMemoryError" in f.read()


def schedule(jobs, gpus, log_dir):
    """Place each job only where its memory budget fits; largest first, so big jobs are not starved.
    A job that still runs out of memory (another user arrived) goes back in the queue."""
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    jobs = sorted(jobs, key=lambda j: -j["gb"])
    total, running, failed, finished, attempts = len(jobs), [], [], 0, {}
    while jobs or running:
        state = {g: v for g, v in gpu_state({r[0].pid for r in running}).items() if g in gpus}
        reserved, counts = {}, {}
        for r in running:
            reserved[r[1]] = reserved.get(r[1], 0) + r[2]["gb"]
            counts[r[1]] = counts.get(r[1], 0) + 1
        for job in list(jobs):
            gpu = pick_gpu(job["gb"], state, reserved, counts)
            if gpu is None:
                continue
            jobs.remove(job)
            reserved[gpu] = reserved.get(gpu, 0) + job["gb"]
            counts[gpu] = counts.get(gpu, 0) + 1
            name = hashlib.md5(" ".join(job["argv"]).encode()).hexdigest()[:10]
            path = log_dir / f"{job['name']}_{name}.log"
            log = open(path, "w")
            p = subprocess.Popen([sys.executable, str(ROOT / "run_experiments.py"), "one", "--gpu", str(gpu)] + job["argv"],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
            running.append((p, gpu, job, log, path))
        if jobs and not running:
            print(f"{time.strftime('%H:%M:%S')} waiting for GPU memory: {jobs[0]['name']} needs {jobs[0]['gb']}GB", flush=True)
            time.sleep(60)
        time.sleep(5)
        for item in list(running):
            p, gpu, job, log, path = item
            if p.poll() is None:
                continue
            running.remove(item); log.close()
            if p.returncode and is_oom(path) and attempts.get(job["name"], 0) < OOM_RETRIES:
                attempts[job["name"]] = attempts.get(job["name"], 0) + 1
                print(f"{time.strftime('%H:%M:%S')} OOM retry {attempts[job['name']]} {job['name']}", flush=True)
                jobs.append(job)
                continue
            finished += 1
            if p.returncode:
                failed.append(job["name"])
                print(f"FAILED {job['name']} rc={p.returncode} ({path})", flush=True)
            if finished % 10 == 0:
                print(f"{time.strftime('%H:%M:%S')} {finished}/{total} finished, {len(failed)} failed", flush=True)
    print(f"{time.strftime('%H:%M:%S')} stage complete: {total} jobs, {len(failed)} failed", flush=True)
    return failed


def parse_gpus(s):
    return {int(g) for g in s.split(",")}


def job(dataset, recon, sim, variant, seed, epochs=None, patience=None, eval_every=1):
    if job_path("val", dataset, recon, sim, variant, seed).exists():
        return None
    argv = ["--dataset", dataset, "--recon", recon, "--sim", sim, "--variant", variant, "--seed", str(seed)]
    if epochs:
        argv += ["--epochs", str(epochs)]
    if patience is not None:
        argv += ["--patience", str(patience)]
    argv += ["--eval_every", str(eval_every)]
    return {"name": f"{dataset}_{variant}_{tag(recon, sim)}_s{seed}", "argv": argv, "gb": NEED_GB[dataset, variant]}


def baseline_jobs(datasets, epochs=None, patience=None, seeds=None):
    return [job(d, UNCOMPRESSED, "-", v, s, epochs, patience) for d in datasets for v in VARIANTS for s in (seeds or SEEDS)]


def compressed_jobs(recon, datasets, epochs=None, patience=None, sims=None, seeds=None):
    allowed = datasets_for(recon)
    extra = [d for d in datasets if d not in allowed]
    if extra:
        raise ValueError(f"method {recon} is not run on {extra} (allowed: {allowed})")
    sims = sims or SIMS
    unknown = [x for x in sims if x not in SIMS]
    if unknown:
        raise ValueError(f"unknown similarity configuration(s) {unknown}")
    return [job(d, recon, sim, v, s, epochs, patience) for d in datasets for sim in sims for v in VARIANTS
            for s in (seeds or SEEDS)]


def cmd_baseline(a):
    jobs = [j for j in baseline_jobs(a.datasets, a.epochs, a.patience, a.seeds) if j]
    print(f"baseline: {len(jobs)} jobs", flush=True)
    return 1 if schedule(jobs, parse_gpus(a.gpus), OUT / RUNS / "logs" / "baseline") else 0


def cmd_compressed(a):
    datasets = a.datasets or datasets_for(a.recon)
    widths = read_widths()
    for d in datasets:
        width_for(widths, d, a.recon)              # refuses before any job starts if a width is unresolved
    jobs = [j for j in compressed_jobs(a.recon, datasets, a.epochs, a.patience, a.sims, a.seeds) if j]
    print(f"compressed {a.recon}: {len(jobs)} jobs", flush=True)
    return 1 if schedule(jobs, parse_gpus(a.gpus), OUT / RUNS / "logs" / f"compressed_{a.recon}") else 0


def parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("widths"); s.add_argument("--datasets", nargs="+", default=DATASETS)
    for name in ("one", "test"):
        s = sub.add_parser(name)
        for arg, typ, default in [("gpu", int, 0), ("dataset", str, None), ("recon", str, None), ("sim", str, "-"),
                                  ("variant", str, None), ("seed", int, SEEDS[0]), ("epochs", int, None),
                                  ("patience", int, None), ("threads", int, 4), ("eval_every", int, 1)]:
            s.add_argument(f"--{arg}", type=typ, default=default)
    s = sub.add_parser("baseline"); s.add_argument("--datasets", nargs="+", default=DATASETS)
    s = sub.add_parser("compressed"); s.add_argument("--recon", choices=["C", "D", "B"], required=True)
    s.add_argument("--datasets", nargs="+", default=None)
    s.add_argument("--sims", nargs="+", choices=SIMS, default=None)       # default: all six configurations
    for name in ("baseline", "compressed"):
        s = sub.choices[name]
        s.add_argument("--gpus", default="0"); s.add_argument("--epochs", type=int, default=None)
        s.add_argument("--patience", type=int, default=None)
        s.add_argument("--seeds", nargs="+", type=int, default=None)       # default: SEEDS ([1234])
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd in GUARDED_COMMANDS:
        out, root = OUT.resolve(), ROOT.resolve()
        if out == root or root not in out.parents:
            sys.exit(f"refusing to write to {out}: EGCN_OUT must name a subdirectory of the repository")
    if a.cmd in ("one", "test"):
        if a.recon != UNCOMPRESSED and a.sim not in SIMS:
            raise SystemExit(f"--sim must be one of {SIMS}")
    return {"widths": cmd_widths, "one": cmd_one, "test": cmd_test, "baseline": cmd_baseline,
            "compressed": cmd_compressed}[a.cmd](a)


if __name__ == "__main__":
    ret = main()
    sys.exit(ret if isinstance(ret, int) else 0)
