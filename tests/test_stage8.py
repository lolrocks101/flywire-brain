import numpy as np
import pytest
import torch
from scipy import sparse

from experiments.stage8 import (COPIES, Fly, LENGTHS, SEEDS, TRAIN, plasticity,
                                simulate, targets, trials)


@pytest.mark.parametrize("seed", SEEDS)
def test_balanced_unique_prefixes(seed):
    x = trials(seed)
    assert torch.equal(x, trials(seed))
    for length in LENGTHS:
        assert x[:, :length].unique(dim=0).size(0) == len(x)
        y = targets(x, length)
        assert torch.equal(y[:, 0], x[:, 0] > 0)
        assert torch.equal(y[:, 1], x[:, 0] != x[:, length - 1])
        for part in y.split(TRAIN):
            assert (part.unique(dim=0, return_counts=True)[1] == 32).all()


def test_causal_plasticity():
    gain = torch.tensor([20., 20., 30., 10., 24.])
    sent = torch.tensor([1., 1., 1., 1., 0.])
    received = torch.tensor([1., 0., 1., 0., 1.])
    torch.testing.assert_close(plasticity(gain, sent, received),
                               torch.tensor([22., 18., 30., 10., 23.8]))


def test_rings_are_isolated_causal_and_reset():
    # Cross-neuron edges retain subthreshold evidence after relays reset.
    graph = sparse.eye(2048, k=1, dtype=np.float32, format="csr")
    net = Fly(graph, COPIES, 17, device="cpu")
    x = torch.tensor([[1., -1., -1.], [-1., 1., 1.]])
    features, gains = simulate(net, x, "Adaptive", (1, 3))
    assert (gains != 20).any()
    for i in range(2):
        separate, single_gain = simulate(net, x[i:i+1], "Adaptive", (1, 3))
        torch.testing.assert_close(features[:, i:i+1], separate)
        torch.testing.assert_close(gains[:, i:i+1], single_gain)
    prefix, _ = simulate(net, x[:, :1], "Adaptive", (1,))
    torch.testing.assert_close(features[:1], prefix)
    fixed, fixed_gain = simulate(net, x, "Fixed", (1, 3))
    assert (fixed_gain == 20).all()
    assert not torch.equal(fixed, features)
    independent, _ = simulate(net, x, "Disconnected", (1, 3))
    assert not torch.equal(independent, fixed)


def test_single_matches_stage7():
    net = Fly(sparse.eye(1024, format="csr"), 1, 17, device="cpu")
    x = trials(17)[:2, :3]
    features, _ = simulate(net, x, "Single", (3,))
    torch.testing.assert_close(features[0], net(x))


def test_report_rejects_duplicate_run():
    from experiments.stage8_report import VARIANTS, scores

    rows = [dict(mode=m, head=h, seed=s, length=n, recall=1.0, xor=0.5)
            for m, h in VARIANTS for s in SEEDS for n in LENGTHS]
    values = scores(rows)
    assert values.shape == (9, 3, 3, 2)
    assert (values[..., 1] == 50).all()
    rows[-1] = rows[0]
    with pytest.raises(ValueError):
        scores(rows)
