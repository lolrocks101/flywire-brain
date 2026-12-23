import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from experiments.anatomy import observe, populations, ports
from experiments.stage15 import Artificial, Fly, SEEDS, data, rewire
from experiments.stage16 import lane


def test_graph_controls():
    row = np.repeat(np.arange(100), 2)
    col = (row + np.tile([1, 7], 100)) % 100
    graph = sp.csr_matrix((np.arange(200)-99.5, (row, col)), shape=(100, 100))
    for degree in (True, False):
        other = rewire(graph, 101, degree)
        assert not other.diagonal().any() and other.nnz == graph.nnz
        assert (other != graph).nnz
        np.testing.assert_array_equal(np.sort(other.data), np.sort(graph.data))
        if degree:
            for axis in (0, 1):
                np.testing.assert_array_equal(other.getnnz(axis), graph.getnnz(axis))
            for a, b in zip(graph.T.tocsr(), other.T.tocsr()):
                np.testing.assert_array_equal(np.sort(a.data), np.sort(b.data))


def test_split():
    for seed in SEEDS:
        x, y, extra = data(seed)
        assert x.shape == (256, 9)
        assert torch.cat([x[:128], x[192:]]).unique(dim=0).size(0) == 192
        for part in (y[:8], y[:64], y[64:], extra):
            assert (part.mean(0) == 0.5).all()
        changes = (x[:, 1:] != x[:, :-1]).float()
        assert changes[192:].mean() < changes[64:128].mean()


def test_alignment_and_controls():
    table = pd.DataFrame(dict(root_id=[5, 3, 2, 1],
                              super_class=["motor", "descending", "sensory", "sensory"],
                              sub_class=["", "", "photo_receptor", "photo_receptor"],
                              side=["", "", "right", "left"]))
    table["class"] = "visual"
    groups = populations(table, np.arange(10))
    inputs, outputs = ports(groups, 10, 101, per_side=1, outputs=1)
    assert inputs["Visual"].tolist() == [1, 2]
    assert outputs["Descending"].tolist() == [3]
    assert outputs["Motor"].tolist() == [5]
    assert len(np.unique(np.concatenate([*inputs.values(), *outputs.values()]))) == 7


def test_flash_and_lesion():
    graph = sp.csr_matrix(([2., 2.], ([2, 3], [0, 1])), shape=(4, 4))
    args = (Fly(graph, 1, 101, device="cpu"), torch.tensor([[-1.], [1.]]),
            np.array([0, 1]), {"out": np.array([2, 3])})
    v = observe(*args)["out"]
    assert v[0, 0] > v[1, 0] and v[0, 1] < v[1, 1]
    assert not observe(*args, lesion=torch.tensor([0, 1]))["out"].any()


def test_surrogate_gradient():
    model = Artificial()
    model(data(101)[0][:8]).sum().backward()
    grad = model.recur.weight.grad
    assert grad.isfinite().all() and grad.abs().sum() > 0


def test_lane():
    signs = np.array([-1, 1])
    assert lane(signs, signs, 101) == dict(success=1., mean_steps=4.)
    assert lane(-signs, signs, 101)["success"] == 0
    assert lane(np.ones_like(signs), signs, 101)["success"] == .5


def test_published_pairs_and_replay():
    from experiments.stage15_report import load, interval, PORTS
    runs, moves, _, _ = load()
    assert len(runs) == 200 and len(moves) == 70
    assert interval(np.ones(5)) == 0
    for seed in SEEDS:
        signs = data(seed)[0][64:128, -1].numpy()
        for p in PORTS:
            row = runs[("FAFB", *p, seed)]
            actions = np.array(row["actions"])
            assert (actions == signs).mean() == row["clean"][3]
            for key, value in lane(actions, signs, seed).items():
                assert moves[(*p, seed)][key] == value
