import json

import numpy as np
import scipy.sparse as sp
import torch

from experiments.stage17 import OUT, SEEDS, Fly, calibrate, data, decode, lane, stream


def circuit():
    # Two separate pathways, inhibitory cross-connection, feedback and an island.
    graph = sp.csr_matrix(([2., 3., 2., 4., -1., 5., 1.],
                           ([2, 3, 4, 5, 4, 0, 6], [0, 1, 2, 3, 3, 4, 7])), shape=(8, 8))
    return graph, np.array([0, 1]), np.array([4, 5, 6])


def test_route_preserves_signed_edges():
    graph, inputs, _ = circuit()
    route, depth, scale = calibrate(graph, inputs)
    assert depth.tolist() == [0, 0, 1, 1, 2, 2, -1, -1]
    assert route.nnz == 5 and route[4, 3] == -1
    assert (route.multiply(graph.sign().power(2)) != route).nnz == 0
    assert np.isfinite(scale).all() and (scale > 0).all()
    damaged, delay, _ = calibrate(graph, inputs, disabled=np.array([2]))
    assert not damaged[2].nnz and not damaged[:, 2].nnz
    assert delay[4] == -1 and delay[5] == 2


def test_motor_latency_and_disconnect():
    graph, inputs, outputs = circuit()
    route, depth, scale = calibrate(graph, inputs)
    net = Fly(route, 1, 101, device="cpu")
    x = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.]])
    args = (net, x, inputs, outputs, depth, scale)
    # A preceding right pulse leaves inhibitory voltage at cell 4.
    # Its next left pulse adds 1.25 to -0.625 * 0.95**3, below threshold.
    assert stream(*args).tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
    isolated = stream(net, x[:, -1:], inputs, outputs, depth, scale)
    assert isolated.tolist() == [[1, 0, 0], [0, 1, 0], [1, 0, 0]]
    assert not stream(*args, dropout=1.).any()
    assert not stream(*args, lesion=torch.tensor([2, 3])).any()
    assert not stream(*args[:-1], np.ones_like(scale)).any()


def test_ridge_uses_training_only():
    x = data(101)[0]
    z = x[:, -1:].clone()
    assert decode(z, 101)["cue"] == 1.
    z[64:128] *= -1
    assert decode(z, 101)["cue"] == 0.
    assert decode(torch.zeros_like(z), 101)["cue"] == .5


def test_stage17_replay():
    report = json.loads((OUT/"metrics.json").read_text())
    methods = {"Original", "Timing", "Routing", "Scaling", "Combined", "Dropout", "Lesion", "Cut"}
    methods.update(["Relay cut", "Refit", "Recalibrated"])
    rows = report["runs"]
    assert len(rows) == len(SEEDS)*len(methods)*2
    assert {(r["seed"], r["method"], r["dest"]) for r in rows} == {
        (s, m, d) for s in SEEDS for m in methods for d in ("Motor", "Descending")}
    for r in rows:
        seed = r["seed"]
        signs = data(seed)[0][64:128, -1].numpy()
        actions = np.array(r["actions"])
        assert r["cue"] == (actions == signs).mean()
        assert r["success"] == lane(actions, signs, seed)["success"]
        if r["method"] in ("Cut", "Relay cut"):
            assert r["variable"] == 0 and r["cue"] == .5
        if r["method"] == "Combined":
            assert r["cue"] > .9 and r["variable"] > 0
