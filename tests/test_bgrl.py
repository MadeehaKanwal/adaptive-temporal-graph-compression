import torch

from bgrl.encoder import BGRL, IdentityGCNEncoder, drop_edges, normalized_adjacency
from bgrl.train import DEFAULTS, FEATURES, schedule, snapshot_view, train_bgrl


def toy():
    """Six active nodes with global ids 2..7 in a graph of 10 nodes; local edge indices."""
    edge = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [5, 1]]).t()
    return torch.arange(2, 8), edge


def test_gradient_never_reaches_target_and_ema_moves_it():
    m = BGRL(10, 16, 8, 16)
    ids, e = toy()
    before = [p.clone() for p in m.target.parameters()]
    m.loss(ids, e, e).backward()
    assert all(p.grad is None for p in m.target.parameters())
    assert any(p.grad is not None for p in m.online.parameters())
    for p in m.online.parameters():
        p.data.add_(1.0)
    m.update_target(0.9)
    assert any(not torch.equal(a, b) for a, b in zip(before, m.target.parameters()))


def test_identity_encoder_equals_onehot_matmul():
    """W1[ids] is exactly onehot(ids) @ W1, and the layer is H1 = ReLU(Â · onehot · W1), Z = Â · H1 · W2."""
    torch.manual_seed(0)
    enc = IdentityGCNEncoder(10, 16, 8)
    ids, e = toy()
    onehot = torch.nn.functional.one_hot(ids, 10).float()
    adj = normalized_adjacency(e, ids.numel()).to_dense()
    expected = adj @ (torch.relu(adj @ (onehot @ enc.W1)) @ enc.W2)
    assert torch.allclose(enc(ids, e), expected, atol=1e-6)


def test_identity_encoder_has_one_row_per_node_and_no_other_input():
    enc = IdentityGCNEncoder(10, 16, 8)
    assert enc.W1.shape == (10, 16) and enc.W2.shape == (16, 8)
    assert {n for n, _ in enc.named_parameters()} == {"W1", "W2"}       # no bias, no batch norm


def test_normalized_adjacency_matches_evolvegcn_rule():
    e = torch.tensor([[0, 1], [1, 0], [1, 2], [2, 1]]).t()
    a = normalized_adjacency(e, 3).to_dense()
    A = torch.tensor([[1., 1, 0], [1, 1, 1], [0, 1, 1]])
    d = A.sum(1).pow(-0.5)
    assert torch.allclose(a, d[:, None] * A * d[None, :])


def test_views_differ_only_in_edges():
    """No feature masking: the only augmentation is edge dropping."""
    ids, e = toy()
    torch.manual_seed(0)
    a, b = drop_edges(e, 0.5), drop_edges(e, 0.5)
    assert not (a.shape == b.shape and torch.equal(a, b))
    assert "p_feat" not in DEFAULTS and FEATURES == "onehot_node_identity"


def test_snapshot_view_uses_global_ids_and_only_that_snapshot():
    nodes, e = snapshot_view(torch.tensor([[3, 7], [7, 11]]))
    assert nodes.tolist() == [3, 7, 11]
    assert e.t().tolist() == [[0, 1], [1, 2]]


def test_ema_schedule_runs_to_one():
    assert schedule(0, 100, DEFAULTS)[1] == 0.99
    assert schedule(100, 100, DEFAULTS)[1] == 1.0


def test_bgrl_reads_only_training_snapshots(tmp_path):
    class Store:
        num_nodes, T, seen = 20, 12, []

        def edges(self, t):
            self.seen.append(t)
            return torch.tensor([[t % 5, t % 5 + 1], [t % 5 + 1, t % 5 + 2]])
    store = Store()
    meta = train_bgrl(store, train_end=7, device="cpu", out_dir=tmp_path, epochs=1)
    assert sorted(set(store.seen)) == list(range(7)) and meta["train_snapshots"] == "t < 7"
    assert torch.load(tmp_path / "bgrl.pt", weights_only=False)["features"] == FEATURES
