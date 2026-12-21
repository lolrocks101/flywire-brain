import numpy as np
import pytest
import torch
from scipy import sparse

from experiments.stage7 import dataset, Fly, ESN, Learned, MODELS, SEEDS, TASKS, WIDTH
from experiments.stage7_report import summarize


def test_balanced_unseen_and_reproducible():
    for seed in SEEDS:
        x, y = dataset(seed)
        assert x.shape == (192, 9)
        assert torch.equal(x, dataset(seed)[0])
        assert len(torch.unique(x[:128], dim=0)) == 128
        for split in (y[:8], y[:64], y[64:]):
            assert (split.mean(0) == 0.5).all()
        bits = x[:128] > 0
        assert torch.equal(y[:, 0], bits[:, 0])
        assert torch.equal(y[:, 1], bits[:, 0] ^ bits[:, -1])
        assert torch.equal(y[:, 2], bits.sum(1) >= 5)


def test_small_reservoir_resets_and_rewires():
    graph = sparse.diags(np.arange(1, 1025), format="csr", dtype=np.float32)
    x = dataset(17)[0][:2, :2]
    with torch.no_grad():
        original = Fly(graph, 1, 17, device="cpu")
        shuffled = Fly(graph, 1, 17, rewire=True, device="cpu")
        assert torch.equal(original.code, shuffled.code)
        assert torch.equal(original.ports, shuffled.ports)
        assert not torch.equal(original.w.col_indices(), shuffled.w.col_indices())
        for model in (original, shuffled, Fly(graph, 2, 17, device="cpu")):
            features = model(x)
            assert features.shape == (2, WIDTH)
            torch.testing.assert_close(features[:1], model(x[:1]))


def test_ring_routes_previous_spikes(monkeypatch):
    from experiments import stage7

    currents = []
    original_step = stage7.batched_lif_step

    def record(v, ref, current, params):
        currents.append(current.clone())
        return original_step(v, ref, current, params)

    monkeypatch.setattr(stage7, "batched_lif_step", record)
    ring = Fly(sparse.csr_matrix((1024, 1024), dtype=np.float32), 3, 17, device="cpu")
    ring(torch.ones(1, 1))
    # An empty internal graph isolates the IBI contribution on recovery step 1.
    assert (currents[0] == 100).sum().item() == 3 * 512
    torch.testing.assert_close(currents[1], currents[0].roll(1, dims=1) / 5)


def test_baseline_shapes():
    x = dataset(29)[0][:4]
    for model in (ESN(), Learned("MLP"), Learned("LSTM"), Learned("Transformer")):
        assert model(x).shape == (4, WIDTH)


def test_report_requires_complete_paired_runs():
    rows = [dict(model=m, seed=s, clean=[0.5, 0.75, 1], few=[0.5]*3,
                 noisy=[0.5]*3, damage=[0.5]*3, ms_per_sample=2,
                 mj_per_sample=3, peak_mib=4, trainable=387)
            for s in SEEDS for m in MODELS]
    report = {"tasks": TASKS, "runs": rows}
    scores, costs, counts = summarize(report)
    assert scores.shape == (7, 3, 4, 3)
    assert (scores[:, :, 0].mean(-1) == 75).all()
    assert (costs[1] == 3).all()
    assert (counts == 387).all()
    rows.pop()
    with pytest.raises(ValueError):
        summarize(report)
