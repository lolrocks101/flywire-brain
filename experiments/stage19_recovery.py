"""Resume the saved policy with fixed internal damage, using training maps only."""
import json

import numpy as np
import torch

from environment.forage import World
from experiments.stage18 import OUT, SEEDS
from experiments.stage19 import Trainer, sensors
from experiments.stage20 import BATCH, UPDATES, evaluate


def restore(policy, seed):
    with np.load(OUT/f"policy_{seed}.npz") as saved:
        policy.load_state_dict({k: torch.from_numpy(saved[k]) for k in saved})


def recover(seed, device="cuda"):
    agent = Trainer("FlyWire", seed, device)
    restore(agent.policy, seed)
    agent.codes = sensors("FlyWire", seed, device, damaged=True)
    rows = []
    for step in range(21):
        if step in (0, 5, 10, 20):
            rows.append(dict(seed=seed, episodes=step*BATCH,
                             **evaluate(agent.policy, agent.codes, seed, "test")))
        if step != 20:
            world = World(BATCH, seed*1000+UPDATES+step, "train", device)
            agent.update(world, step)
    return rows


def main():
    rows = []
    for seed in SEEDS:
        rows.extend(recover(seed))
        print(seed, [r["success"] for r in rows[-4:]], flush=True)
    (OUT/"recovery.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
