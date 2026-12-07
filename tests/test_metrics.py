import numpy as np
import pytest
import torch
from scipy.sparse import coo_matrix
from sklearn.metrics import average_precision_score

from evaluation.link_prediction import sample_negatives, score_all_pairs
from evaluation.metrics import average_precision, mean_reciprocal_rank


def original_row_mrr(probs, true):
    mask = true == 1
    ordered = np.flip(probs.argsort())
    ranks = np.arange(1, true.shape[0] + 1, dtype=float)[mask[ordered]]
    return (1 / ranks).sum() / ranks.shape[0]


def original_mrr(probs, true, adj):
    pred = coo_matrix((probs, (adj[0], adj[1]))).toarray()
    tr = coo_matrix((true, (adj[0], adj[1]))).toarray()
    return np.mean([original_row_mrr(p, tr[i]) for i, p in enumerate(pred) if np.isin(1, tr[i])])


@pytest.mark.parametrize("seed", range(5))
def test_ap_matches_sklearn_with_and_without_ties(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(5000) < 0.02).astype(np.int64)
    for s in (rng.random(5000), np.round(rng.random(5000), 2)):
        got = average_precision(torch.tensor(s), torch.tensor(y))
        assert got == pytest.approx(average_precision_score(y, s), abs=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_mrr_matches_original_logger(seed):
    rng = np.random.default_rng(seed)
    n = 60
    rows, cols = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    rows, cols = rows.ravel(), cols.ravel()
    s = rng.random(n * n) + 1e-3
    y = (rng.random(n * n) < 0.03).astype(np.int64)
    got = mean_reciprocal_rank(torch.tensor(rows), torch.tensor(s), torch.tensor(y))
    assert got == pytest.approx(original_mrr(s, y, np.stack([rows, cols])), abs=1e-9)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_mrr_constant_model_gets_chance_level_not_candidate_order(device):
    # regression: true edges are listed first; with tied scores they must not rank first
    rows = torch.arange(200, device=device).repeat_interleave(101)
    y = torch.zeros(rows.numel(), dtype=torch.long, device=device)
    y[::101] = 1
    chance = sum(1 / i for i in range(1, 102)) / 101
    assert mean_reciprocal_rank(rows, torch.ones(rows.numel(), device=device), y) == pytest.approx(chance, rel=0.25)


def test_score_all_pairs_flat_index():
    embs = torch.arange(12.).view(4, 3)
    def clf(x):  # logit margin = sum of pair
        return torch.stack([torch.zeros(x.size(0)), x.sum(1)], 1)
    s = score_all_pairs(clf, embs, batch_rows=3)
    assert s.numel() == 16
    assert s[1 * 4 + 2].item() == pytest.approx(embs[1].sum() + embs[2].sum())


def negatives(seed):
    true = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]])
    return sample_negatives(true, 6, 50, True, torch.arange(10, 40), torch.Generator().manual_seed(seed))


def test_negatives_are_deterministic_valid_and_follow_smart_convention():
    a, b = negatives(1), negatives(1)
    assert torch.equal(a, b) and not torch.equal(a, negatives(2))
    assert set(a[:, 0].tolist()) <= {0, 1, 2, 3} and set(a[:, 1].tolist()) <= set(range(10, 40))
    ids = (a[:, 0] * 50 + a[:, 1]).tolist()
    assert len(set(ids)) == len(ids) == 6
