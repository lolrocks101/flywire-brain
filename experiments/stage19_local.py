"""Direct three-factor motor plasticity and a non-anatomical coding control."""
import json

import torch
from torch import nn
from torch.nn import functional as F

from environment.forage import World
from experiments.stage18 import OUT, SEEDS
from experiments.stage19 import GAMMA, rollout, Trainer
from experiments.stage20 import BATCH, UPDATES, evaluate


class Plastic(nn.Module):
    """Motor trace to action synapses with a separate scalar reward baseline."""
    def __init__(self, device):
        super().__init__()
        self.synapses = nn.Linear(550, 4, bias=False, device=device)
        self.synapses.weight.requires_grad_(False)
        nn.init.zeros_(self.synapses.weight)
        self.baseline = 0.

    def forward(self, x, state=None):
        trace = x if state is None else x+.2*state
        return self.synapses(trace), trace

    @torch.no_grad()
    def update(self, codes, world):
        x, logits, actions, rewards, live, _, _ = rollout(self, codes, world)
        for t in range(1, len(x)):
            x[t] += .2*x[t-1]
        returns = rewards.clone()
        for t in reversed(range(len(x)-1)):
            returns[t] += GAMMA*returns[t+1]
        post = F.one_hot(actions, 4).float()-logits.softmax(-1)
        modulator = (returns-self.baseline)*live
        # Local pre x post eligibility, consolidated by subsequent reward.
        delta = (post*modulator[..., None]).flatten(0, 1).T @ x.flatten(0, 1)
        self.synapses.weight.add_(.5*delta/live.sum())
        self.baseline = .8*self.baseline+.2*(returns*live).sum()/live.sum()
        return rewards.sum(0).mean()


def run(seed, local, device="cuda"):
    agent = Trainer("FlyWire", seed, device)
    if local:
        policy = Plastic(device)
        codes = agent.codes
    else:
        # Same size, optimization and trace as the FlyWire head. Seventeen
        # orthogonal vectors encode the same seventeen observations.
        policy = agent.policy
        codes = agent.codes = torch.eye(17, 550, device=device)*3
    curve, rewards = [], []
    for step in range(UPDATES+1):
        if step in (0, 5, 10, 20, UPDATES):
            curve.append(dict(episodes=step*BATCH, **evaluate(policy, codes, seed, "test")))
        if step < UPDATES:
            world = World(BATCH, seed*1000+step, "train", device)
            rewards.append(policy.update(codes, world) if local else agent.update(world, step))
    return dict(model="Local" if local else "One-hot", seed=seed, curve=curve,
                train=torch.stack(rewards).tolist(), dense=evaluate(policy, codes, seed, "dense"))


if __name__ == "__main__":
    rows = []
    for seed in SEEDS:
        for local in (True, False):
            row = run(seed, local)
            print(seed, row["model"], row["curve"][-1]["success"], flush=True)
            rows.append(row)
    (OUT/"controls.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
