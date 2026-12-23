"""Paired foraging benchmarks and persistent decoder checkpoints."""
import json

import numpy as np
import torch

from environment.forage import World
from experiments.stage18 import OUT, SEEDS
from experiments.stage19 import GRAPHS, MODELS, Trainer, rollout, sensors

BATCH = 128
UPDATES = 40
TEST = 512


@torch.no_grad()
def evaluate(policy, codes, seed, split, count=TEST):
    world = World(count, seed+500000, split, codes.device)
    _, _, _, rewards, _, _, _ = rollout(policy, codes, world, training=False)
    return dict(success=world.collected.float().mean().item(),
                safe=(world.hits == 0).float().mean().item(),
                safe_success=((world.hits == 0) & world.collected).float().mean().item(),
                hits=world.hits.float().mean().item(), steps=world.steps.float().mean().item(),
                reward=rewards.sum(0).mean().item())


def run(name, seed, device="cuda"):
    agent = Trainer(name, seed, device)
    curve, rewards = [], []
    for step in range(UPDATES+1):
        if step in (0, 5, 10, 20, UPDATES):
            curve.append(dict(episodes=step*BATCH,
                              **evaluate(agent.policy, agent.codes, seed, "test")))
        if step < UPDATES:
            world = World(BATCH, seed*1000+step, "train", device)
            rewards.append(agent.update(world, step))
    row = dict(model=name, seed=seed, curve=curve, train=torch.stack(rewards).tolist(),
               dense=evaluate(agent.policy, agent.codes, seed, "dense"))
    if name in GRAPHS:
        damaged = sensors(name, seed, device, damaged=True)
        row["damage"] = evaluate(agent.policy, damaged, seed, "test")
    if name == "FlyWire":
        np.savez_compressed(OUT/f"policy_{seed}.npz",
                            **{k: v.detach().cpu().numpy() for k, v in agent.policy.state_dict().items()})
    return row


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    rows = []
    for seed in SEEDS:
        for name in MODELS:
            row = run(name, seed)
            rows.append(row)
            print(seed, name, [round(x["success"], 3) for x in row["curve"]],
                  round(row["dense"]["success"], 3), flush=True)
            (OUT/"metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
