"""Dataset registry: verified configs, original loaders, and original split arithmetic."""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from original import utils as u

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ["bitcoinotc", "bitcoinalpha", "uc_irv_mess", "autonomous_syst", "sbm50", "reddit"]
VARIANTS = ["egcn_o", "egcn_h"]


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(dataset: str, variant: str) -> u.Namespace:
    """Original YAML plus the documented overrides. Applies the repo's own derived rule
    layer_2_feats_same_as_l1, which makes the layer_2_feats value in the YAML inert."""
    spec = yaml.safe_load((ROOT / "configs/datasets" / f"{dataset}.yaml").read_text())
    # parameters_bitcoin_otc_linkpred_egcn_h.yaml has a literal tab before its learning_rate value
    orig = yaml.safe_load((ROOT / "configs/original_yaml" / spec["original_yaml"][variant]).read_text().replace("\t", " "))
    cfg = _merge(_merge(orig, spec.get("overrides", {})), spec.get("variant_overrides", {}).get(variant, {}))
    gp = cfg["gcn_parameters"]
    if gp.get("layer_2_feats_same_as_l1"):
        gp["layer_2_feats"] = gp["layer_1_feats"]
    if gp.get("lstm_l2_feats_same_as_l1"):
        gp["lstm_l2_feats"] = gp["lstm_l1_feats"]
    cfg.setdefault("eval_all_edges", True)
    cfg["adaptation"] = bool(spec.get("adaptation", False))
    for key in ("num_hist_steps", "adj_mat_time_window", "learning_rate"):
        if str(cfg[key]).lower() == "none":
            raise ValueError(f"{dataset}/{variant}: {key} is unresolved; refusing to invent a value")
    return u.Namespace(cfg)


def _build_original(args):
    # Mirrors run_exp.build_dataset. Loaders resolve folders relative to the cwd.
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        if args.data in ("bitcoinotc", "bitcoinalpha"):
            from original import bitcoin_dl as m
            args.bitcoin_args = getattr(args, f"{args.data}_args")
            return m.bitcoin_dataset(args)
        if args.data == "uc_irv_mess":
            from original import uc_irv_mess_dl as m
            return m.Uc_Irvine_Message_Dataset(args)
        if args.data == "autonomous_syst":
            from original import auto_syst_dl as m
            return m.Autonomous_Systems_Dataset(args)
        if args.data == "reddit":
            from original import reddit_dl as m
            return m.Reddit_Dataset(args)
        if args.data == "sbm50":
            from original import sbm_dl as m
            args.sbm_args = args.sbm50_args
            return m.sbm_dataset(args)
    finally:
        os.chdir(cwd)
    raise NotImplementedError(args.data)


@dataclass
class RawDataset:
    """Plain-tensor view of an original dataset object, cacheable to disk."""
    name: str
    edges_idx: torch.Tensor     # columns: source, target, time[, label]
    edges_vals: torch.Tensor
    num_nodes: int
    min_time: int
    max_time: int
    nodes_feats: torch.Tensor = None


def load_raw(dataset: str, cache_dir=None) -> RawDataset:
    cache = Path(cache_dir or ROOT / (os.environ.get("EGCN_OUT") or "outputs") / "embeddings/raw_cache") / f"{dataset}.pt"
    if cache.exists():
        return RawDataset(**torch.load(cache, weights_only=False))
    ds = _build_original(load_config(dataset, "egcn_o"))
    raw = dict(name=dataset, edges_idx=ds.edges["idx"], edges_vals=ds.edges["vals"],
               num_nodes=int(ds.num_nodes), min_time=int(ds.min_time), max_time=int(ds.max_time),
               nodes_feats=getattr(ds, "nodes_feats", None) if dataset == "reddit" else None)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(raw, cache)
    return RawDataset(**raw)


@dataclass(frozen=True)
class Splits:
    """`idx` is the last history step; the sample's target is the snapshot idx + 1."""
    train: range
    dev: range
    test: range


def compute_splits(min_time: int, max_time: int, train_prop: float, dev_prop: float,
                   num_hist_steps: int) -> Splits:
    """Reproduces splitter.splitter exactly, including its float32 arithmetic."""
    mt = torch.tensor(max_time)
    start = min_time + num_hist_steps
    train_end = int(np.floor(mt.type(torch.float) * train_prop))
    dev_end = int(np.floor(mt.type(torch.float) * (dev_prop + train_prop)))
    test_end = int(max_time - 1) + 1  # tasker.max_time = dataset.max_time - 1
    return Splits(range(start, train_end), range(train_end, dev_end), range(dev_end, test_end))


# ---------------------------------------------------------------------------------------------
# load_dataset: the five link-prediction datasets exactly as the IBM/EvolveGCN repo builds them,
# plus a node-identity field. The repo's own loader, Link_Pred_Tasker and splitter do all the work.
# ---------------------------------------------------------------------------------------------
LINKPRED_DATASETS = ["sbm50", "bitcoinotc", "bitcoinalpha", "uc_irv_mess", "autonomous_syst"]


def load_dataset(name: str, model: str, with_identity: bool = True) -> dict:
    """Load one EvolveGCN link-prediction dataset the way the repo does, plus node identity.

    Everything except `node_ids` comes from repo code:
      - dataset object: the repo loader (sbm_dl / bitcoin_dl / uc_irv_mess_dl / auto_syst_dl)
      - snapshots[i]:   tu.get_sp_adj(edges, time=i, weighted=True, time_window=adj_mat_time_window)
      - active_nodes[i]: nodes where tu.get_node_mask(snapshots[i], num_nodes) == 0, i.e. nodes in
                         at least one edge of snapshot i. Persistent(i, i+1) = active in both.
      - degree_feats[i]: tasker.get_node_feats(snapshots[i]) from the repo's Link_Pred_Tasker
                         (get_max_degs + get_1_hot_deg_feats), the unchanged EvolveGCN input.
                         Built for i in [min_time, max_time - 1], the snapshots the repo can use as
                         history. The repo never builds features for snapshot max_time (it is only
                         ever a label), and its max_deg is computed without it, so that entry is None.
      - splits:         start/end read from the repo's splitter objects (train/dev/test).
                        Each value is a sample index idx: history = snapshots idx-num_hist_steps..idx
                        inclusive, label = edges of snapshot idx+1.

    Node identity (the only addition): node_ids = arange(num_nodes), the loader's contiguous global
    index, identical in every snapshot. The N x N identity matrix is never built. Downstream it must
    be used as
        H1 = A_hat @ Embedding(num_nodes, hidden).weight
    which equals A_hat @ I @ W1, i.e. a GCN layer whose input features are the identity matrix.
    A plain embedding lookup Embedding(node_ids) WITHOUT multiplying by A_hat is NOT equivalent:
    it gives I @ W1 = W1, with no neighbourhood aggregation.

    with_identity=False omits node_ids; every other field is produced by the same code path.
    """
    if name not in LINKPRED_DATASETS:
        raise ValueError(f"{name} is not one of {LINKPRED_DATASETS}")
    if model not in VARIANTS:
        raise ValueError(f"model must be one of {VARIANTS}")

    from original import taskers_utils as tu
    from original.link_pred_tasker import Link_Pred_Tasker
    from original.splitter import splitter

    args = load_config(name, model)
    ds = _build_original(args)
    tasker = Link_Pred_Tasker(args, ds)
    sp = splitter(args, tasker)

    num_nodes = int(ds.num_nodes)
    min_time, max_time = int(ds.min_time), int(ds.max_time)
    window = args.adj_mat_time_window

    snapshots = [tu.get_sp_adj(edges=ds.edges, time=t, weighted=True, time_window=window)
                 for t in range(max_time + 1)]
    active_nodes = [(tu.get_node_mask(s, num_nodes) == 0).nonzero().view(-1) for s in snapshots]
    degree_feats = [tasker.get_node_feats(snapshots[t]) if min_time <= t <= max_time - 1 else None
                    for t in range(max_time + 1)]

    out = dict(
        name=name,
        model=model,
        snapshots=snapshots,
        num_nodes=num_nodes,
        active_nodes=active_nodes,
        degree_feats=degree_feats,
        degree_feat_dim=int(tasker.feats_per_node),
        splits={k: range(getattr(sp, k).dataset.start, getattr(sp, k).dataset.end)
                for k in ("train", "dev", "test")},
        min_time=min_time,
        max_time=max_time,
        tasker_max_time=int(tasker.max_time),
        num_hist_steps=int(args.num_hist_steps),
        config=args,
        edges=ds.edges,
    )
    if with_identity:
        out["node_ids"] = torch.arange(num_nodes)
    return out
