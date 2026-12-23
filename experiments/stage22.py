"""Profile one live insect in a moving environment, including sensing."""
import json
import torch

from environment.wild import Wild
from experiments.stage7 import Energy, measure
from experiments.stage21 import OUT, SEEDS
from experiments.stage23 import Agent, T


def profile(seed, meter):
    agent = Agent("FlyWire", seed)
    world = Wild(seed, 1, True)
    counter = 0
    def move():
        nonlocal world, counter
        if world.t >= T or not world.alive.any() or not world.available.any():
            counter += 1
            world = Wild(seed+counter, 1, True)
        action = agent.act(world.sense()[:, 0], None, False)[2]
        world.step(action.cpu().numpy()[:, None])
    data = measure(move, meter)
    # Stage 7 reports per sample assuming 64 lanes. This profile uses one.
    ms = data.pop("ms_per_sample")*64
    return dict(seed=seed, ms=ms, decisions_per_second=1000/ms,
                millijoules=data.pop("mj_per_sample")*64, **data)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    meter = Energy()
    runs = [profile(seed, meter) for seed in SEEDS]
    print(runs)
    (OUT/"profile.json").write_text(json.dumps(runs, indent=2)+"\n")
