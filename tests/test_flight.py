"""Small CPU checks for the full-graph flight pipeline."""
import numpy as np
import scipy.sparse as sp
import torch

from experiments.flight import Flight
from experiments.flight_brain import Actor, Echo, Reservoir, damage


def arena():
    world = Flight(1, 17)
    world.pos.zero_()
    world.yaw.zero_()
    world.rock.fill_(4)
    world.food.fill_(-4)
    return world


def test_delayed_feedback_and_lesion():
    matrix = sp.csr_matrix(([1., -1., 1., 1.], ([128, 129, 0, 128], [129, 128, 128, 0])), shape=(130, 130))
    net = Reservoir(matrix, np.arange(128), np.array([128, 129]), "cpu")
    net.reset(1)
    assert net(torch.ones(1, 1))[0, 0] > 0
    assert net(torch.zeros(1, 1))[0, 1] < 0
    net.mask[129] = 0
    assert net(torch.ones(1, 1))[0, 1] == 0
    net.reset(1)
    assert not net.h.any()


def test_food_returns_and_rest_recovers():
    w = arena()
    w.food[:, 0] = 0
    w.fatigue.fill_(.6)
    w.energy.fill_(.4)
    rest = torch.tensor([5])
    w.step(rest)
    assert w.ate.item() and w.energy.item() > .8 and w.fatigue.item() < .6
    assert w.sense()[0][0, 19] == 1
    for _ in range(18):
        w.step(rest)
        assert not w.ate.item()
    w.step(rest)
    assert w.ate.item()


def test_flight_collision_memory_and_death():
    w = arena()
    w.rock[:, 0] = torch.tensor([.4, 0, 0])
    w.step(torch.tensor([0]))
    assert w.hit.item() and not w.pos.any()
    w.rock.fill_(4)
    w.step(torch.tensor([3]))
    assert w.pos[0, 2] > 0
    w.food[:, 0] = w.pos+1
    assert w.sense()[1][:, 7:].any()
    w.food[:, 0] = w.pos+2
    assert w.sense()[1][:, 7:].any()
    w.memory = False
    assert not w.sense()[1][:, 2:].any()
    w.energy.zero_()
    old = w.pos.clone()
    assert w.step(torch.tensor([0])).item() == 0
    assert torch.equal(old, w.pos)


def test_reward_sign_and_frozen_evaluation():
    w = Flight(8, 101)
    net = Echo(512, "cpu")
    actor = Actor("cpu")
    net.reset(8)
    actor.reset(8)
    x, state = w.sense()
    response = net(x)
    actor.act(response, state, True)
    actor.learn(torch.ones(8))
    assert actor.weights.abs().sum() > 0
    weights = actor.weights.clone()
    actor.act(response, state, False)
    assert torch.equal(weights, actor.weights)
    actor.baseline = 0
    actor.learn(-torch.ones(8))
    torch.testing.assert_close(actor.weights, torch.zeros_like(weights))
    assert damage(net, 101) == 51
    net.reset(8)
    assert not net(x)[:, net.mask[:, 0] == 0].any()
