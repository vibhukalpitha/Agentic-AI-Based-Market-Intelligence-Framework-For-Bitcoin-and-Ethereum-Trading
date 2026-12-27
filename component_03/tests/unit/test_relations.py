import numpy as np
import pytest

torch = pytest.importorskip("torch")

from c03.models.comovement import Comovement
from c03.models.graph import FeatureGraph, GraphNet

SHAPE = dict(features=6, width=8, place=4, neighbours=3, layers=2)


def test_comovement_sees_a_broken_relation_and_not_a_larger_move():
    rng = np.random.default_rng(0)
    common = rng.normal(size=(4000, 30, 1))
    x = (common + 0.3 * rng.normal(size=(4000, 30, 6))).astype(np.float32)
    m = Comovement().fit(x[:3000])
    broken, larger = x[3000:].copy(), x[3000:] * 1.5
    broken[:, -15:, 0] = rng.normal(size=(1000, 15))
    usual = np.quantile(m.score(x[3000:]), 0.99)
    assert (m.score(broken) > usual).mean() > 0.2 and (m.score(larger) > usual).mean() < 0.06            # 0.01 on usual windows


def test_comovement_correlation_matches_numpy(tmp_path):
    x = np.random.default_rng(1).normal(size=(5, 30, 4)).astype(np.float32)
    m = Comovement()
    m.noise = 0.0
    z = np.sign(x[2, -5:]) * np.log1p(np.abs(x[2, -5:]))
    np.testing.assert_allclose(m.correlations(x)[2, :6], np.corrcoef(z.T)[np.triu_indices(4, 1)], atol=1e-4)


@pytest.mark.parametrize("edges", [True, False])
def test_graph_looks_back_only_and_the_short_way_is_equal(edges):
    torch.manual_seed(0)
    net, x = GraphNet(**SHAPE, edges=edges).eval(), torch.randn(4, 20, 6)
    changed = x.clone()
    changed[:, 12:] += 3
    with torch.no_grad():
        a, b = net(x), net(changed)
        torch.testing.assert_close(a[:, :12], b[:, :12])
        assert (a[:, 12:] - b[:, 12:]).abs().min() > 0
        torch.testing.assert_close(net.newest(x), a[:, -1])


def test_every_feature_has_few_neighbours_and_no_edges_means_no_messages():
    torch.manual_seed(0)
    net = GraphNet(**SHAPE, edges=True)
    w = net.weights(torch.randn(3, 6, 8), 0)
    assert (w > 1e-6).sum(-1).max() <= 3
    torch.testing.assert_close(w.sum(-1), torch.ones(3, 6))
    alone = GraphNet(**SHAPE, edges=False)
    alone.look_around(torch.randn(2, 6, 8)).sum().backward()
    assert all(p.grad is None for p in alone.ask.parameters())


def test_graph_network_learns_and_loads_again(tmp_path, monkeypatch):
    for k, v in {"STEPS": "120", "BATCH": "32"}.items():
        monkeypatch.setenv(f"C03_CFG__RELATIONS__FEATURE_GRAPH__{k}", v)
    x = np.random.default_rng(0).normal(size=(4000, 6)).astype(np.float32)
    m = FeatureGraph()
    rows = np.arange(100, 4000)[:, None] + np.arange(1 - m.minutes, 1)
    m.fit_sequences(x, rows, 0)
    assert m.history[-1] < m.history[0]
    m.save(tmp_path)
    np.testing.assert_allclose(FeatureGraph.load(tmp_path).score(x[rows[:50]]), m.score(x[rows[:50]]), atol=1e-5)
