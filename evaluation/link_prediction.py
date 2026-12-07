"""Candidate generation and scoring for link prediction."""
import torch


def sample_negatives(true_idx: torch.Tensor, number: int, tot_nodes: int, smart: bool,
                     existing_nodes: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """tu.get_non_existing_edges vectorised: draw 4x, drop self-loops, true edges and repeats,
    keep the first `number`. Returns M x 2. Fully determined by `generator`."""
    device = true_idx.device
    E = true_idx.size(0)
    true_ids = true_idx[:, 0] * tot_nodes + true_idx[:, 1]
    number = min(number, E * (E - 1) - true_ids.unique().numel())
    if number <= 0:
        return torch.zeros((0, 2), dtype=torch.long, device=device)
    draws = number * 4
    if smart:
        from_id = true_idx[torch.randint(E, (draws,), generator=generator, device=device), 0]
        to_id = existing_nodes[torch.randint(existing_nodes.numel(), (draws,), generator=generator, device=device)]
    else:
        from_id = torch.randint(tot_nodes, (draws,), generator=generator, device=device)
        to_id = torch.randint(tot_nodes, (draws,), generator=generator, device=device)
    ids = from_id * tot_nodes + to_id
    ok = (from_id != to_id) & ~torch.isin(ids, true_ids)
    ids, pos = ids[ok], torch.nonzero(ok).view(-1)
    unique, inverse = ids.unique(return_inverse=True)
    first = torch.full_like(unique, pos.numel() + draws).scatter_reduce_(0, inverse, pos, "amin")
    chosen = unique[torch.argsort(first)][:number]
    return torch.stack([chosen // tot_nodes, chosen % tot_nodes], dim=1)


@torch.no_grad()
def score_pairs(classifier, embs: torch.Tensor, pairs: torch.Tensor, batch: int = 1_000_000) -> torch.Tensor:
    out = []
    for i in range(0, pairs.size(0), batch):
        p = pairs[i:i + batch]
        logits = classifier(torch.cat([embs[p[:, 0]], embs[p[:, 1]]], dim=1))
        out.append(logits[:, 1] - logits[:, 0])
    return torch.cat(out)


@torch.no_grad()
def score_all_pairs(classifier, embs: torch.Tensor, batch_rows: int = 256) -> torch.Tensor:
    """Scores for all N^2 ordered pairs, self-pairs included as in tu.get_all_non_existing_edges.
    Flat index is source * N + target."""
    n = embs.size(0)
    out = []
    for i in range(0, n, batch_rows):
        rows = embs[i:i + batch_rows]
        src = rows.repeat_interleave(n, dim=0)
        dst = embs.repeat(rows.size(0), 1)
        logits = classifier(torch.cat([src, dst], dim=1))
        out.append(logits[:, 1] - logits[:, 0])
    return torch.cat(out)
