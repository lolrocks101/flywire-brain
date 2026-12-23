import json

import numpy as np
import pytest
import torch

from environment.forage import HORIZON, SIDE, World
from experiments.stage18 import OUT, SEEDS, flashes
from experiments.stage19 import MODELS, Policy, Trainer, sensors
from experiments.stage19_local import Plastic
from experiments.stage19_recovery import restore
from experiments.stage20 import evaluate


def test_layout_partitions_and_sensors():
    layouts = []
    for split, n in [("train", 6), ("test", 6), ("dense", 10)]:
        world = World(128, 42, split)
        assert (world.walls.sum(1) == n).all()
        for points in (world.pos, world.food):
            assert not world.walls[world.ids, points[:, 1]*SIDE+points[:, 0]].any()
        assert (world.distance > 0).all()
        assert ((world.obs >= 0) & (world.obs < 16)).all()
        layouts.append({tuple(row) for row in world.walls.tolist()})
    assert layouts[0].isdisjoint(layouts[1])
    assert len(flashes().unique(dim=0)) == 17


def test_turn_collision_energy_and_stop():
    w = World(1, 3)
    w.pos[:] = torch.tensor([0, 0])
    w.food[:] = torch.tensor([1, 0])
    w.walls.zero_()
    w.heading[:] = 7
    w.scan()
    assert w.obs.item() == 9
    assert w.step(torch.tensor([0])).item() < 0
    assert w.hits.item() == 1 and w.pos.sum() == 0
    w.step(torch.tensor([1]))
    assert w.obs.item() == 0
    w.step(torch.tensor([0]))
    assert w.obs.item() == 16 and not w.collected.item()
    energy = w.energy.item()
    assert w.step(torch.tensor([3])).item() > 0
    assert w.collected.item() and w.energy.item() > energy
    assert w.step(torch.tensor([0])).item() == 0 and w.steps.item() == 4


def test_timeout_and_exhaustion():
    w = World(2, 10)
    w.energy[0] = 1
    for _ in range(HORIZON+1):
        w.step(torch.tensor([3, 3]))
    assert w.steps.tolist() == [1, HORIZON]
    assert not w.live.any()


@pytest.mark.parametrize("name", MODELS)
def test_update(name):
    agent = Trainer(name, 101, "cpu")
    old = agent.policy.head.weight.detach().clone()
    reward = agent.update(World(8, 7), 0)
    assert reward.isfinite() and not torch.equal(old, agent.policy.head.weight)


def test_local_rule_and_memory():
    torch.manual_seed(101)
    codes = sensors("FlyWire", 101, "cpu")
    policy = Plastic("cpu")
    policy.update(codes, World(32, 8))
    assert policy.synapses.weight.abs().sum() > 0
    _, trace = policy(codes)
    _, updated = policy(codes, trace)
    torch.testing.assert_close(updated, codes*1.2)


def test_saved_runs_and_checkpoint():
    rows = json.loads((OUT/"metrics.json").read_text()) + json.loads((OUT/"controls.json").read_text())
    assert len(rows) == 40
    assert {(r["model"], r["seed"]) for r in rows} == {
        (m, s) for m in (*MODELS, "Local", "One-hot") for s in SEEDS}
    with np.load(OUT/"responses.npz") as cache:
        assert len(cache.files) == 20
        for z in cache.values():
            assert z.shape == (17, 550) and np.isin(z, [0, 1]).all()
    policy = Policy("FlyWire")
    restore(policy, 101)
    result = evaluate(policy, sensors("FlyWire", 101, "cpu"), 101, "test")
    reference = next(r for r in rows if r["model"] == "FlyWire" and r["seed"] == 101)
    assert result["success"] == reference["curve"][-1]["success"]
    recovery = json.loads((OUT/"recovery.json").read_text())
    for row in rows:
        if row["model"] == "FlyWire":
            curve = [r for r in recovery if r["seed"] == row["seed"]]
            assert [r["episodes"] for r in curve] == [0, 640, 1280, 2560]
            assert curve[0]["success"] == row["damage"]["success"]
