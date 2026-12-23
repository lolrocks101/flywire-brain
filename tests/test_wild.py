import numpy as np
import scipy.sparse as sp
import torch

from environment.wild import Wild
from experiments.online_fly import Circuit
from experiments.stage21 import layers


def scene(agents=1):
    w = Wild(4, 1, agents=agents)
    w.wall[:] = False
    w.pos[:] = [1, 1]
    w.heading[:] = 0
    w.food[:] = [[4, 1], [7, 7]]
    w.rock[:] = [8, 0]
    w.enemy[:] = [8, 8]
    return w


def test_occlusion_and_odor():
    w = scene()
    x = w.sense()[0, 0]
    assert np.isclose(x[7], 1/3) and x[16] > .5
    w.wall[0, 1*9+2] = True
    z = w.sense()[0, 0]
    assert z[2] == 1 and z[7] == 0
    assert z[16] == x[16]
    w.step(np.zeros((1, 1), int))
    assert w.hits[0, 0] == 1 and w.pos[0, 0, 0] == 1


def test_limited_food_and_predation():
    w = scene(2)
    w.food[0, 0] = [2, 1]
    w.step(np.zeros((1, 2), int))
    assert w.eaten.sum() == 1 and w.available.sum() == 1
    w.enemy[:] = [3, 1]
    w.step(np.zeros((1, 2), int))
    assert not w.alive.any()
    _, active = w.step(np.ones((1, 2), int))
    assert not active.any()


def test_voltage_and_reward_plasticity():
    a = sp.csr_matrix(([.7], ([0], [0])), shape=(1, 2304), dtype=np.float32)
    c = Circuit([(np.array([10]), a)], np.array([10]), "cpu", 101)
    x = torch.ones(2, 18)
    assert c.forward(x, True)[0, 0] == 0
    assert c.forward(x, True)[0, 0] == 1
    c.reinforce(torch.ones(2))
    assert c.changed() == 1
    c.clear()
    assert c.forward(x)[0, 0] == 0 and c.changed() == 1


def test_calibration_prunes_unrelated_paths():
    w = sp.csr_matrix(([2., 3., 4.], ([2304, 2305, 2306], [0, 2304, 1])),
                      shape=(2307, 2307), dtype=np.float32)
    blocks = layers(w, np.arange(2304), np.array([2305]))
    assert [b.nnz for _, b in blocks] == [1, 1, 0, 0, 0, 0, 0, 0]
    assert blocks[0][0].tolist() == [2304]
    assert np.isclose(blocks[1][1][0, 0], 1.25)
