"""Train BGRL on the snapshots t < train_end of one dataset.

NOTE (final pipeline): scripts/train_bgrl_fullseq.py calls train_bgrl with train_end = T, i.e. on EVERY
snapshot including validation, test and the final target-only snapshot. See FINAL_REPORT_VERIFIED_FACTS.md A.
"""
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from bgrl.encoder import BGRL, drop_edges

BGRL_SEED = 1234
FEATURES = "onehot_node_identity"   # v2: pure one-hot identity, no degree columns, no feature masking
DEFAULTS = dict(hidden_dim=256, out_dim=128, predictor_dim=512, epochs=100, lr=5e-4, weight_decay=1e-5,
                tau_base=0.99, p_edge=(0.2, 0.3), warmup_frac=0.1)


def snapshot_view(edge_idx: torch.Tensor):
    """Induced view on the snapshot's active nodes: their GLOBAL ids (sorted, used to index the
    one-hot identity rows W1) and the edges in local indices. Depends on this snapshot only."""
    node_ids = edge_idx.unique()
    remap = torch.searchsorted(node_ids, edge_idx)
    return node_ids, remap.t()


def schedule(step, total, hp):
    warm = max(1, int(total * hp["warmup_frac"]))
    lr = hp["lr"] * (step + 1) / warm if step < warm else \
        hp["lr"] * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    tau = 1 - (1 - hp["tau_base"]) * 0.5 * (1 + math.cos(math.pi * step / total))
    return lr, tau


def train_bgrl(store, train_end: int, device, out_dir: Path, **overrides) -> dict:
    """Snapshots t < train_end are the graphs that appear as training inputs. train_end itself is a
    training label and every later snapshot is validation or test; none of them are touched."""
    hp = {**DEFAULTS, **overrides}
    random.seed(BGRL_SEED); np.random.seed(BGRL_SEED); torch.manual_seed(BGRL_SEED)
    views = [snapshot_view(store.edges(t)) for t in range(train_end)]   # all t < train_end (= T in the final pipeline)
    views = [(ids.to(device), e.to(device)) for ids, e in views if ids.numel() > 1]
    model = BGRL(store.num_nodes, hp["hidden_dim"], hp["out_dim"], hp["predictor_dim"]).to(device)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    total, step, curve = hp["epochs"] * len(views), 0, []
    t0 = time.perf_counter()
    for epoch in range(hp["epochs"]):
        losses = []
        for i in torch.randperm(len(views)).tolist():
            ids, e = views[i]
            lr, tau = schedule(step, total, hp)
            for g in opt.param_groups:
                g["lr"] = lr
            e1, e2 = drop_edges(e, hp["p_edge"][0]), drop_edges(e, hp["p_edge"][1])
            loss = model.loss(ids, e1, e2)
            opt.zero_grad(); loss.backward(); opt.step()
            model.update_target(tau)
            losses.append(loss.item()); step += 1
        curve.append(float(np.mean(losses)))
    seconds = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"hyperparameters": {k: list(v) if isinstance(v, tuple) else v for k, v in hp.items()},
            "features": FEATURES, "train_snapshots": f"t < {train_end}", "seed": BGRL_SEED, "steps": step, "seconds": seconds,
            "loss_first_epoch": curve[0], "loss_last_epoch": curve[-1], "loss_curve": curve}
    torch.save({"state": model.state_dict(), "hp": hp, "num_nodes": store.num_nodes, "features": FEATURES},
               out_dir / "bgrl.pt")
    (out_dir / "bgrl_meta.json").write_text(json.dumps(meta, indent=2))
    return meta
