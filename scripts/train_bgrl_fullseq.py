"""Offline, full-sequence BGRL: one independent encoder per dataset, trained on EVERY original
snapshot 0..T-1 (initial history, train, val, test and the final target-only snapshot).

Uses the existing implementation unchanged: bgrl.train.train_bgrl (all hyperparameters from
bgrl.train.DEFAULTS, seed 1234) and bgrl.encoder.BGRL (one-hot identity GCN encoder, predictor,
EMA target, two edge-dropped views, BGRL loss). train_bgrl trains on range(train_end); passing
train_end = T makes that every snapshot.

Snapshots come from data.dataset_registry.load_dataset (repo loaders, get_sp_adj, unchanged).

Then: load the checkpoint into a fresh model, freeze it, embed every snapshot, verify.

Usage: python scripts/train_bgrl_fullseq.py --dataset sbm50 --gpu 0
Writes outputs/checkpoints/<dataset>/{bgrl.pt, bgrl_meta.json, verification.json, loss_curve.png}
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402
from bgrl.encoder import BGRL  # noqa: E402
from bgrl.train import DEFAULTS, FEATURES, schedule, snapshot_view, train_bgrl  # noqa: E402
from data.dataset_registry import LINKPRED_DATASETS, _build_original, load_config, load_dataset  # noqa: E402

OUT = OUT_ROOT / "checkpoints"
EPOCHS = 100


def has_real_node_features(name):
    """Does the repo loader provide actual node features? sbm_dl creates nodes_feats with torch.rand
    (random noise, not data); the other four loaders create no node features at all."""
    ds = _build_original(load_config(name, "egcn_o"))
    if not hasattr(ds, "nodes_feats"):
        return False, "loader provides no node features"
    if name == "sbm50":
        return False, "loader's nodes_feats = torch.rand(num_nodes, 3): random noise, not data features"
    return True, "loader provides nodes_feats"


@torch.no_grad()
def verify(name, d, ck_dir, device):
    """Embeddings for verification are generated on CPU, where repeated passes are bit-identical.
    On GPU, torch.sparse.mm uses atomic adds, so repeated passes differ by float32 rounding; the
    largest GPU-vs-CPU difference is recorded per snapshot."""
    ck = torch.load(ck_dir / "bgrl.pt", weights_only=False, map_location="cpu")
    hp = ck["hp"]
    model = BGRL(ck["num_nodes"], hp["hidden_dim"], hp["out_dim"], hp["predictor_dim"])
    model.load_state_dict(ck["state"], strict=True)   # raises on any missing/unexpected key
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    enc = model.online
    import copy
    enc_gpu = copy.deepcopy(enc).to(device)
    T = len(d["snapshots"])
    checks, per_snap = {}, []
    dims = set()
    for t in range(T):
        ids, e = snapshot_view(d["snapshots"][t]["idx"])
        z1 = enc(ids, e)
        z2 = enc(ids, e)
        zg = enc_gpu(ids.to(device), e.to(device)).cpu()
        gpu_cpu_diff = float((zg - z1).abs().max()) if z1.numel() else 0.0
        dims.add(z1.size(1))
        per_snap.append({
            "t": t, "active_nodes": ids.numel(), "edges": e.size(1),
            "node_ids_match_active_nodes": bool(torch.equal(ids, d["active_nodes"][t])),
            "node_ids_sorted_unique": bool(ids.numel() == ids.unique().numel() and torch.equal(ids, ids.sort().values)),
            "ids_below_num_nodes": bool(ids.numel() == 0 or int(ids.max()) < d["num_nodes"]),
            "rows_equal_active_nodes": z1.size(0) == ids.numel(),
            "finite": bool(torch.isfinite(z1).all()),
            "deterministic": bool(torch.equal(z1, z2)),
            "gpu_cpu_max_abs_diff": gpu_cpu_diff,
            "max_abs_z": float(z1.abs().max()) if z1.numel() else 0.0,
        })
    keys = [k for k in per_snap[0] if isinstance(per_snap[0][k], bool)]
    for k in keys:
        bad = [s["t"] for s in per_snap if not s[k]]
        checks[k] = {"ok": not bad, "failed_snapshots": bad}
    checks["gpu_vs_cpu_float_rounding_only"] = {
        "ok": all(s["gpu_cpu_max_abs_diff"] <= 1e-5 * max(1.0, s["max_abs_z"]) for s in per_snap),
        "max_abs_diff_over_snapshots": max(s["gpu_cpu_max_abs_diff"] for s in per_snap)}
    checks["checkpoint_loads_strict"] = {"ok": True}
    checks["all_params_frozen"] = {"ok": all(not p.requires_grad for p in model.parameters())}
    checks["W1_rows_equal_num_nodes"] = {"ok": enc.W1.size(0) == d["num_nodes"], "W1_shape": list(enc.W1.shape)}
    checks["single_embedding_dim"] = {"ok": len(dims) == 1, "dims": sorted(dims)}
    checks["embedded_snapshots"] = {"ok": len(per_snap) == T, "count": len(per_snap), "T": T}
    checks["last_snapshot_embedded"] = {"ok": per_snap[-1]["t"] == T - 1 and per_snap[-1]["rows_equal_active_nodes"],
                                        "t": T - 1, "active_nodes": per_snap[-1]["active_nodes"]}
    return {"all_ok": all(c["ok"] for c in checks.values()), "checks": checks, "per_snapshot": per_snap}


def plot_loss(name, meta, path):
    curve = meta["loss_curve"]
    steps_per_epoch = meta["steps"] // len(curve)
    hp = {**DEFAULTS, "epochs": len(curve)}
    lr = [schedule(e * steps_per_epoch, meta["steps"], hp)[0] for e in range(len(curve))]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, log in zip(ax, (False, True)):
        a.plot(range(1, len(curve) + 1), curve, color="#1f1f1f", lw=1.4, label="mean BGRL loss per epoch")
        a.set_xlabel("epoch")
        a.set_ylabel("loss" + (" (log)" if log else ""))
        if log:
            a.set_yscale("log")
        b = a.twinx()
        b.plot(range(1, len(curve) + 1), lr, color="#DD8452", lw=1, ls="--", label="learning rate (epoch start)")
        b.set_ylabel("learning rate", color="#DD8452")
        a.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{name}: full-sequence BGRL training loss ({len(curve)} epochs)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=LINKPRED_DATASETS)
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    device = f"cuda:{a.gpu}"
    name = a.dataset

    d = load_dataset(name, "egcn_o", with_identity=True)
    T, N = len(d["snapshots"]), d["num_nodes"]
    real, why = has_real_node_features(name)
    if real:
        raise SystemExit(f"{name}: real node features found ({why}); the existing encoder is identity-only. Stopping.")

    store = SimpleNamespace(num_nodes=N, edges=lambda t: d["snapshots"][t]["idx"])
    used = [t for t in range(T) if d["active_nodes"][t].numel() > 1]      # train_bgrl's own filter
    skipped = [t for t in range(T) if t not in used]
    print(f"[{name}] T={T} N={N} snapshots used {len(used)} (skipped, <=1 active node: {skipped})", flush=True)

    ck_dir = OUT / name
    meta = train_bgrl(store, T, device, ck_dir, epochs=EPOCHS)
    meta.update({
        "dataset": name,
        "protocol": "offline full-sequence: all original snapshots 0..T-1, incl. val/test and final target-only snapshot",
        "num_snapshots_T": T,
        "snapshots_used_in_training": used,
        "num_snapshots_used": len(used),
        "snapshots_skipped_le1_node": skipped,
        "last_snapshot_included": (T - 1) in used,
        "num_nodes": N,
        "feature_dim_one_hot_identity": N,
        "real_node_features": real,
        "real_node_features_reason": why,
        "snapshot_source": "data.dataset_registry.load_dataset(name, 'egcn_o') -> tu.get_sp_adj(weighted=True, window=1)",
        "encoders_trained": 1,
    })
    (ck_dir / "bgrl_meta.json").write_text(json.dumps(meta, indent=2))
    plot_loss(name, meta, ck_dir / "loss_curve.png")

    v = verify(name, d, ck_dir, device)
    (ck_dir / "verification.json").write_text(json.dumps(v, indent=2))
    print(f"[{name}] trained {meta['steps']} steps in {meta['seconds']:.0f}s, loss {meta['loss_first_epoch']:.4f} -> "
          f"{meta['loss_last_epoch']:.4f}; verification all_ok={v['all_ok']}", flush=True)
    for k, c in v["checks"].items():
        if not c["ok"]:
            print(f"   FAILED {k}: {c}", flush=True)


if __name__ == "__main__":
    main()
