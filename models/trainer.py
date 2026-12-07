"""Training loop adapted from the original trainer.py to take prepared histories.

Kept from the original: sequential target order, Adam on GCN and classifier, weighted cross-entropy,
negative_mult_training, eval only after eval_after_epochs, patience, and modules staying in train()
mode (RReLU is stochastic at evaluation too; that noise is made reproducible by a fixed eval RNG).

Changed on purpose:
- Selection uses validation MAP, the declared target_measure. In the original, log_epoch_done
  overwrites eval_measure with class-1 F1 whenever target_class is 1, so MAP was never what stopped it.
- Test runs once at the end from the best validation state, giving the same number as testing at
  each best epoch without touching test during training.
"""
import json
import time
from pathlib import Path
from typing import List, Optional, Sequence

import torch

from compression.merging import Group
from data.dataset_registry import compute_splits
from evaluation.link_prediction import sample_negatives, score_all_pairs, score_pairs
from evaluation.metrics import average_precision, mean_reciprocal_rank
from models import egcn_h, egcn_o
from models.classifier import Classifier
from original import Cross_Entropy as ce
from original import utils as u
from windowing.boundary_handler import SUPER, build_compressed_history
from windowing.rolling_windows import build_split_histories, window_for

EVAL_NEG_SEED = 20240101   # independent of the model seed: candidates are shared by every run


def build_model(cfg, feats_per_node: int, device):
    gcn_args = u.Namespace(dict(cfg.gcn_parameters))
    gcn_args.feats_per_node = feats_per_node
    module = {"egcn_o": egcn_o, "egcn_h": egcn_h}[cfg.model]
    gcn = module.EGCN(gcn_args, activation=torch.nn.RReLU(), device=device)
    classifier = Classifier(cfg, in_features=cfg.gcn_parameters["layer_2_feats"] * 2, out_features=2).to(device)
    return gcn, classifier


class HistoryBank:
    """Prepared graphs on the device. Originals and supersnapshots are each built once."""

    def __init__(self, store, device):
        self.store, self.device = store, device
        self.cache = {}

    def get(self, item):
        key = (item.kind, item.start, item.end)
        if key not in self.cache:
            if item.kind == SUPER:
                g = self.store.supersnapshot_input(Group(item.start, item.end))
            else:
                g = self.store.original_input(item.start)
            self.cache[key] = g.to(self.device)
        return self.cache[key]


class Experiment:
    def __init__(self, cfg, store, groups: Sequence[Group], seed: int, device, k_max=3,
                 histories=None, bank=None):
        """Compressed runs pass `histories` (train, validation AND test windows, built by
        windowing.reconstruction_windows) and their `bank`. Without them only the uncompressed
        baseline is allowed: every group must be a singleton, so every window is original. The old
        train-only compression path (compressed training, original validation/test) is retired."""
        self.cfg, self.store, self.seed, self.device = cfg, store, seed, device
        raw = store.raw
        self.splits = compute_splits(raw.min_time, raw.max_time, cfg.train_proportion,
                                     cfg.dev_proportion, cfg.num_hist_steps)
        self.bank = bank if bank is not None else HistoryBank(store, device)
        if histories is None:
            if any(g.size > 1 for g in groups):
                raise ValueError("compressed runs must pass histories/bank for all splits; "
                                 "train-only compression is not supported")
            self.histories = build_split_histories(groups, self.splits, cfg.num_hist_steps, k_max=k_max)
        else:
            self.histories = histories
        self.labels = {}
        self.pools = {}
        self.eval_candidates = {}
        self.cfg.device = device
        self.loss_fn = ce.Cross_Entropy(cfg, raw).to(device)

    def label(self, idx):
        if idx not in self.labels:
            self.labels[idx] = self.store.label_edges(idx + 1).to(self.device)
        return self.labels[idx]

    def pool(self, idx):
        if idx not in self.pools:
            ws, we = window_for(idx, self.cfg.num_hist_steps)
            self.pools[idx] = self.store.existing_nodes(ws, we).to(self.device)
        return self.pools[idx]

    def negatives(self, idx, mult, seed_tuple):
        g = torch.Generator(device=self.device).manual_seed(hash(seed_tuple) & 0x7fffffffffff)
        true = self.label(idx)
        return sample_negatives(true, true.size(0) * mult, self.store.num_nodes,
                                self.cfg.smart_neg_sampling, self.pool(idx), g)

    def forward(self, gcn, idx):
        graphs = [self.bank.get(h) for h in self.histories[idx]]
        return gcn([g.adj for g in graphs], [g.feats for g in graphs], [g.mask for g in graphs])

    def train_epoch(self, gcn, classifier, gcn_opt, cls_opt, epoch):
        total = 0.0
        for idx in self.splits.train:
            embs = self.forward(gcn, idx)
            true = self.label(idx)
            neg = self.negatives(idx, self.cfg.negative_mult_training, (self.seed, epoch, idx))
            pairs = torch.cat([true, neg])
            y = torch.cat([torch.ones(true.size(0), dtype=torch.long, device=self.device),
                           torch.zeros(neg.size(0), dtype=torch.long, device=self.device)])
            chunks = [classifier(torch.cat([embs[p[:, 0]], embs[p[:, 1]]], dim=1))
                      for p in pairs.split(100_000)]
            loss = self.loss_fn(torch.cat(chunks), y)
            loss.backward()
            gcn_opt.step(); cls_opt.step()
            gcn_opt.zero_grad(); cls_opt.zero_grad()
            total += loss.item()
        return total / max(1, len(self.splits.train))

    @torch.no_grad()
    def evaluate(self, gcn, classifier, indices, with_mrr: bool):
        n = self.store.num_nodes
        maps, mrrs = [], []
        devices = [self.device] if str(self.device).startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(EVAL_NEG_SEED)
            for idx in indices:
                embs = self.forward(gcn, idx)
                true = self.label(idx)
                if self.cfg.eval_all_edges:
                    scores = score_all_pairs(classifier, embs)
                    y = torch.zeros(n * n, dtype=torch.long, device=self.device)
                    y[true[:, 0] * n + true[:, 1]] = 1
                    rows = torch.arange(n, device=self.device).repeat_interleave(n) if with_mrr else None
                else:
                    if idx not in self.eval_candidates:
                        self.eval_candidates[idx] = self.negatives(idx, self.cfg.negative_mult_test,
                                                                   (EVAL_NEG_SEED, idx))
                    neg = self.eval_candidates[idx]
                    pairs = torch.cat([true, neg])
                    scores = score_pairs(classifier, embs, pairs)
                    y = torch.cat([torch.ones(true.size(0), dtype=torch.long, device=self.device),
                                   torch.zeros(neg.size(0), dtype=torch.long, device=self.device)])
                    rows = pairs[:, 0]
                maps.append(average_precision(scores, y))
                if with_mrr:
                    mrrs.append(mean_reciprocal_rank(rows, scores, y))
        mean = lambda v: float(torch.tensor(v, dtype=torch.double).nanmean()) if v else float("nan")
        return mean(maps), mean(mrrs)


def run(cfg, store, groups: Sequence[Group], seed: int, device, max_epochs: Optional[int] = None,
        patience: Optional[int] = None, checkpoint: Optional[Path] = None,
        evaluate_test: bool = True, eval_every: int = 1, histories=None, bank=None,
        feats_per_node: Optional[int] = None) -> dict:
    """evaluate_test=False: validation-only runs (configuration selection never sees test metrics).
    feats_per_node: model input width; None = the original width store.feats_per_node (baseline)."""
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if str(device).startswith("cuda"):
        torch.zeros(1, device=device)   # the allocator must exist before its stats can be reset
        torch.cuda.reset_peak_memory_stats(device)
    exp = Experiment(cfg, store, groups, seed, device, histories=histories, bank=bank)
    feats_per_node = store.feats_per_node if feats_per_node is None else feats_per_node
    gcn, classifier = build_model(cfg, feats_per_node, device)
    gcn_opt = torch.optim.Adam(gcn.parameters(), lr=cfg.learning_rate)
    cls_opt = torch.optim.Adam(classifier.parameters(), lr=cfg.learning_rate)
    gcn_opt.zero_grad(); cls_opt.zero_grad()

    max_epochs = max_epochs or cfg.num_epochs
    patience = cfg.early_stop_patience if patience is None else patience
    best_map, best_epoch, stale, best_state = -1.0, -1, 0, None
    train_seconds = val_seconds = 0.0
    curve: List[dict] = []
    for e in range(max_epochs):
        t0 = time.perf_counter()
        loss = exp.train_epoch(gcn, classifier, gcn_opt, cls_opt, e)
        train_seconds += time.perf_counter() - t0
        row = {"epoch": e, "loss": loss}
        if e > cfg.eval_after_epochs and (e + 1) % eval_every == 0:
            t0 = time.perf_counter()
            val_map, _ = exp.evaluate(gcn, classifier, exp.splits.dev, with_mrr=False)
            val_seconds += time.perf_counter() - t0
            row["val_map"] = val_map
            if val_map > best_map:
                best_map, best_epoch, stale = val_map, e, 0
                best_state = ([p.detach().clone() for p in gcn.parameters()],
                              [p.detach().clone() for p in classifier.parameters()])
            else:
                stale += 1
                if stale > patience:
                    curve.append(row)
                    break
        curve.append(row)
    if best_state is None:
        raise RuntimeError("no validation epoch ran; max_epochs must exceed eval_after_epochs + 1")
    for params, saved in ((gcn.parameters(), best_state[0]), (classifier.parameters(), best_state[1])):
        for p, s in zip(params, saved):
            p.data.copy_(s)
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"gcn": best_state[0], "classifier": best_state[1], "epoch": best_epoch}, checkpoint)
    val_map, val_mrr = exp.evaluate(gcn, classifier, exp.splits.dev, with_mrr=True)
    test_map = test_mrr = None
    inference_seconds = 0.0
    if evaluate_test:
        t0 = time.perf_counter()
        test_map, test_mrr = exp.evaluate(gcn, classifier, exp.splits.test, with_mrr=True)
        inference_seconds = time.perf_counter() - t0
    clamped = sum(g.clamped_nodes for k, g in exp.bank.cache.items() if k[0] == SUPER)
    return {"best_epoch": best_epoch, "epochs_run": len(curve), "feats_per_node": feats_per_node,
            "num_parameters": sum(p.numel() for p in gcn.parameters()) + sum(p.numel() for p in classifier.parameters()), "val_map": val_map, "val_mrr": val_mrr,
            "test_map": test_map, "test_mrr": test_mrr, "train_seconds": train_seconds,
            "val_seconds": val_seconds, "inference_seconds": inference_seconds,
            "inference_seconds_per_target": inference_seconds / len(exp.splits.test),
            "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / 2**20 if str(device).startswith("cuda") else 0.0,
            "supersnapshot_nodes_clamped": clamped,
            "input_graphs_seen": len(exp.bank.cache), "curve": curve}


@torch.no_grad()
def evaluate_checkpoint(cfg, store, groups: Sequence[Group], checkpoint: Path, device, histories=None, bank=None,
                        feats_per_node: Optional[int] = None) -> dict:
    """Restore a saved best-validation state and score the TEST split with the same histories (and
    feature width) the run was trained with. Used only after the configuration is selected on
    validation results."""
    exp = Experiment(cfg, store, groups, 0, device, histories=histories, bank=bank)
    gcn, classifier = build_model(cfg, store.feats_per_node if feats_per_node is None else feats_per_node, device)
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    for params, saved in ((gcn.parameters(), ck["gcn"]), (classifier.parameters(), ck["classifier"])):
        for p, s in zip(params, saved):
            p.data.copy_(s)
    test_map, test_mrr = exp.evaluate(gcn, classifier, exp.splits.test, with_mrr=True)
    return {"test_map": test_map, "test_mrr": test_mrr, "best_epoch": ck["epoch"]}
