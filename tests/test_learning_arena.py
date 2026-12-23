import torch
import pytest
from scipy import sparse

from environment.arena import Arena, starts
from experiments.navigation import sensors
from experiments.navigation import Messenger
from experiments.stage14 import paired
from experiments.stage10 import SpikeHead, standardize, TRAIN


def test_no_target_leakage():
    train = starts(512, 1, False, "cpu")
    test = starts(512, 2, True, "cpu")
    assert set(map(tuple, train[1].tolist())).isdisjoint(map(tuple, test[1].tolist()))
    for pos, target in (train, test):
        assert (pos != target).any(1).all()


def test_bounds_direction_and_absorbing_goal():
    arena = Arena(torch.tensor([[0, 0], [0, 0]]), torch.tensor([[0, 1], [1, 0]]))
    assert arena.sense().tolist() == [5, 7]
    obs, reward, done = arena.step(torch.tensor([2, 1]))
    assert obs.tolist() == [4, 7]
    assert done.tolist() == [True, False]
    assert reward[0] > 0 and reward[1] < 0
    _, reward, done = arena.step(torch.tensor([0, 0]))
    assert done.all() and reward[0] == 0


def test_split_views_do_not_encode_other_axis():
    graph = sparse.eye(2048, k=1, format="csr")
    views = sensors(graph, 17, "cpu")
    for i in range(9):
        torch.testing.assert_close(views["X only"][i], views["X only"][3 * (i // 3)])
        torch.testing.assert_close(views["Y only"][i], views["Y only"][i % 3])
    assert torch.equal(views["Team"], torch.cat([views["X only"], views["Y only"]], 1))


def test_hard_spikes_with_surrogate_gradient():
    head = SpikeHead(4)
    z = torch.ones(8, 4)
    _, activity = head(z)
    assert ((activity == 0) | (activity == 1)).all()
    activity.sum().backward()
    assert head.input.weight.grad.abs().sum() > 0


def test_normalization_ignores_heldout_data():
    x = torch.randn(256, 7)
    before = standardize(x)
    x[TRAIN:] += 100
    torch.testing.assert_close(standardize(x)[:TRAIN], before[:TRAIN])


def test_only_discrete_message_reaches_receiver():
    model = Messenger()
    x = torch.randn(6, 1024)
    sent = []
    model.actor.register_forward_pre_hook(lambda module, args: sent.append(args[0]))
    model(x).sum().backward()
    code = sent[0][:, :3]
    assert ((code == 0) | (code == 1)).all() and (code.sum(1) == 1).all()
    torch.testing.assert_close(sent[0][:, 3:], x[:, 512:])
    assert model.sender.weight.grad.abs().sum() > 0


def test_report_rejects_missing_or_duplicated_seeds():
    rows = [dict(seed=i, model="test") for i in (17, 17, 29)]
    with pytest.raises(ValueError):
        paired(rows, "model", "test")
