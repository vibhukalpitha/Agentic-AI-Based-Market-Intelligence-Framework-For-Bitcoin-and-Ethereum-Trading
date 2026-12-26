import numpy as np
import pytest

torch = pytest.importorskip("torch")

from c03.models.sequence import JOBS, SequenceTransformer
from c03.scoring import saved


def windows(n=300, seed=0):
    return np.random.default_rng(seed).standard_t(2, (n, 24, 5)).astype(np.float32)


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = SequenceTransformer(minutes=24, features=5, width=16, heads=2, layers=3, dropout=0.1)
    m.net.eval()
    return m


def test_the_short_way_gives_the_same_numbers(model):
    x = torch.as_tensor(windows())
    with torch.no_grad():
        np.testing.assert_allclose(model.net.newest(x).numpy(), model.net(x)[:, -1].numpy(), atol=1e-5)


def test_a_stopped_run_goes_on_and_both_outputs_need_one_pass(model, tmp_path, monkeypatch):
    monkeypatch.setattr(saved, "SLOW", 0)
    x, calls, real = windows(), [], model.both
    monkeypatch.setattr(model, "both", lambda x: calls.append(len(x)) or real(x))
    expected = real(x)
    for _ in range(2):                                           # the second round is a new process: a new store on the same folder
        store = saved.Store(tmp_path / "unfinished")
        for k, job in enumerate(JOBS):
            np.testing.assert_array_equal(saved.Saved(model.job(job), "m", store).score(x), expected[:, k])
    assert calls == [300]
    saved.Saved(model.job("known"), "other model", store).score(x)
    changed = x.copy()
    changed[7, 3, 1] += 0.01                                     # an old minute of one window
    saved.Saved(model.job("known"), "m", store).score(changed)
    assert calls == [300] * 3
    store.clear()
    assert not (tmp_path / "unfinished").exists()


def test_fast_parts_are_not_written(tmp_path, monkeypatch):
    monkeypatch.setattr(saved, "SLOW", 60)
    store = saved.Store(tmp_path / "unfinished")
    store.get("a", lambda: np.ones(3), keep=False)
    assert not store.folder.exists()


def test_fingerprint_follows_the_content(tmp_path):
    (tmp_path / "w").write_bytes(b"1")
    a = saved.fingerprint(tmp_path)
    (tmp_path / "w").write_bytes(b"2")
    assert a != saved.fingerprint(tmp_path)
