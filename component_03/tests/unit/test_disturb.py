import numpy as np
import pytest

torch = pytest.importorskip("torch")

from c03.common import config
from c03.models.disturb import disturb
from c03.models.sequence import Net


def example(seed=0, n=400):
    gen = torch.Generator().manual_seed(seed)
    x, donors = torch.randn(n, 96, 22, generator=gen), torch.randn(n, 96, 22, generator=gen) + 100
    return x, donors, *disturb(x, donors, gen, {**config.load("unseen")["sequence_transformer"]["disturb"], "clip": 1000})


def test_only_the_marked_minutes_change():
    x, _, out, label = example()
    changed = (out != x).any(dim=2)
    assert not changed[label != 1].any() and changed[label == 1].float().mean() > 0.95
    length = (label == 1).sum(dim=1)
    assert length.min() >= 1 and length.max() <= 45 and (label[:, :20] == 0).all()
    for row in label[:50].numpy():                                   # untouched, then disturbed, then not used
        assert (np.diff(np.select([row == 0, row == 1], [0, 1], 2)) >= 0).all()


def test_pasted_minutes_come_from_the_donor_and_features_vary():
    x, donors, out, label = example()
    from_donor = ((out - 100).abs() < 20).any(dim=2) & (label == 1)
    assert 0.1 < from_donor.any(dim=1).float().mean() < 0.4           # one of four kinds
    touched = (out != x).any(dim=1).sum(dim=1)
    assert touched.min() <= 2 and touched.max() == 22


def test_the_network_looks_back_only():
    net = Net(96, 22, 16, 2, 1, 0.0).eval()
    x = torch.randn(2, 96, 22)
    later = x.clone()
    later[:, 60:] = 5
    with torch.no_grad():
        torch.testing.assert_close(net(x)[:, :60], net(later)[:, :60])


def test_whole_groups_are_disturbed_together():
    from c03.common import config
    from c03.models.disturb import disturb
    gen, groups = torch.Generator().manual_seed(0), torch.tensor([0, 0, 1, 1, 2, 2])
    x, donors = torch.randn(200, 96, 6, generator=gen), torch.randn(200, 96, 6, generator=gen)
    out, label = disturb(x, donors, gen, config.load("unseen")["sequence_transformer"]["disturb"], groups)
    changed = ((out != x) & (label == 1)[:, :, None]).any(dim=1)
    assert (changed[:, ::2] == changed[:, 1::2]).float().mean() > 0.98 and not changed.all()
