"""MAP and MRR with the original logger's definitions, vectorised for N^2 candidates.

MAP matches sklearn.average_precision_score. MRR matches logger.get_MRR: per source node having at
least one true edge, the mean of 1/rank over its true edges, then the mean over those nodes. Scores
are logit margins, which rank exactly like softmax(.)[1] but do not saturate to ties at 1.0.
"""
import torch


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    positives = labels.sum().item()
    if positives == 0:
        return float("nan")
    s, order = torch.sort(scores, descending=True)
    y = labels[order].double()
    tps = torch.cumsum(y, 0)
    ends = torch.nonzero(s[1:] != s[:-1]).view(-1)
    ends = torch.cat([ends, torch.tensor([s.numel() - 1], device=ends.device)])
    tp = tps[ends]
    precision = tp / (ends.double() + 1)
    recall_delta = torch.diff(tp, prepend=torch.zeros(1, device=tp.device, dtype=tp.dtype)) / positives
    return float((precision * recall_delta).sum())


def mean_reciprocal_rank(rows: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor) -> float:
    has_positive = torch.zeros(int(rows.max()) + 1, dtype=torch.bool, device=rows.device)
    has_positive[rows[labels > 0]] = True
    keep = has_positive[rows]
    rows, scores, labels = rows[keep], scores[keep], labels[keep]
    if rows.numel() == 0:
        return float("nan")
    # A fixed shuffle first, so tied scores cannot inherit candidate order. Candidates are listed
    # true edges first, and GPU sorting keeps that order for ties, which rewards a constant model.
    g = torch.Generator(device=rows.device).manual_seed(0)
    shuffle = torch.randperm(rows.numel(), generator=g, device=rows.device)
    by_score = shuffle[torch.argsort(scores[shuffle], descending=True, stable=True)]
    by_row = torch.argsort(rows[by_score], stable=True)
    order = by_score[by_row]
    sorted_rows, sorted_labels = rows[order], labels[order]
    _, counts = torch.unique_consecutive(sorted_rows, return_counts=True)
    starts = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    ranks = (torch.arange(rows.numel(), device=rows.device) - starts + 1).double()
    group = torch.repeat_interleave(torch.arange(counts.numel(), device=rows.device), counts)
    pos = sorted_labels > 0
    rr = torch.zeros(counts.numel(), dtype=torch.double, device=rows.device)
    n = torch.zeros(counts.numel(), dtype=torch.double, device=rows.device)
    rr.index_add_(0, group[pos], 1.0 / ranks[pos])
    n.index_add_(0, group[pos], torch.ones_like(ranks[pos]))
    return float((rr / n).mean())
