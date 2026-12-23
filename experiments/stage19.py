"""Reward-modulated motor readouts and conventional RL control policies."""
import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from environment.forage import HORIZON
from experiments.stage18 import OUT, flashes

GRAPHS = ("FlyWire", "Rewired")
MODELS = GRAPHS + ("PPO", "DQN", "GRU", "SNN")
GAMMA = .94


def sensors(name, seed, device, damaged=False):
    if name not in GRAPHS:
        return flashes().to(device)
    with np.load(OUT/"responses.npz") as cache:
        key = f"{name}_{seed}"
        clean = torch.tensor(cache[key], dtype=torch.float32, device=device)
        z = torch.tensor(cache[key+"_damage"], dtype=torch.float32, device=device) if damaged else clean
    return (z-clean.mean(0))*.25


class Policy(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        size = 550 if name in GRAPHS else 5
        self.body = nn.GRUCell(size, 64) if name == "GRU" else nn.Linear(size, 64)
        self.head = nn.Linear(64, 4 if name == "DQN" else 5)

    def forward(self, x, state=None):
        if self.name == "GRU":
            state = h = self.body(x, state)
        elif self.name == "SNN":
            v = self.body(x)
            if state is not None:
                v = v + .6*state
            soft = torch.sigmoid(3*(v-.5))
            h = (v >= .5).float() + (soft-soft.detach())
            state = v*(1-h)
        else:
            if self.name in GRAPHS:
                state = x if state is None else x+.2*state
                x = state
            h = self.body(x).tanh()
        return self.head(h), state


def rollout(policy, codes, world, training=True):
    state = None
    history = []
    for _ in range(HORIZON):
        x = codes[world.obs]
        scores, state = policy(x, state)
        logits = scores[:, :4]
        action = logits.argmax(1)
        if training:
            # Gumbel sampling avoids synchronizing the device for multinomial.
            action = (logits-torch.empty_like(logits).exponential_().log()).argmax(1)
        live = world.live
        reward = world.step(action)
        history.append((x, scores, action, reward, live, world.live, codes[world.obs]))
    return tuple(torch.stack(items) for items in zip(*history))


def optimize(loss, policy, opt):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
    opt.step()


class Trainer:
    def __init__(self, name, seed, device="cuda"):
        torch.manual_seed(seed)
        self.codes = sensors(name, seed, device)
        self.policy = Policy(name).to(device)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=.008)
        self.replay = []
        if name == "DQN":
            self.target = copy.deepcopy(self.policy).requires_grad_(False)

    def update(self, world, iteration):
        name = self.policy.name
        if name == "DQN":
            return self.q_update(world, iteration)
        with torch.set_grad_enabled(name != "PPO"):
            x, scores, action, reward, live, _, _ = rollout(self.policy, self.codes, world)
        ret = torch.zeros_like(reward)
        future = 0.
        for t in reversed(range(HORIZON)):
            future = ret[t] = reward[t] + GAMMA*future
        weight = live.float()/live.sum().clamp_min(1)
        # Reward-modulated policy gradient. Each synapse receives the local
        # log-policy gradient weighted by its discounted return minus baseline.
        advantage = ret-scores[..., 4].detach()
        advantage = advantage/((weight*advantage.square()).sum().sqrt()+1e-6)
        old = F.log_softmax(scores[..., :4].detach(), -1)
        for _ in range(4 if name == "PPO" else 1):
            if name == "PPO":
                scores, _ = self.policy(x)
            logp = F.log_softmax(scores[..., :4], -1)
            chosen = action.unsqueeze(-1)
            if name == "PPO":
                ratio = (logp-old).gather(-1, chosen).squeeze(-1).exp()
                gain = torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage)
            else:
                gain = logp.gather(-1, chosen).squeeze(-1)*advantage
            entropy = -(logp.exp()*logp).sum(-1)
            loss = .1*(scores[..., 4]-ret).square()-gain-.02*entropy
            optimize((weight*loss).sum(), self.policy, self.opt)
        return reward.sum(0).mean()

    def q_update(self, world, iteration):
        with torch.no_grad():
            total = 0.
            batch = []
            for _ in range(HORIZON):
                x = self.codes[world.obs]
                greedy = self.policy(x)[0].argmax(1)
                random = torch.rand_like(world.energy) < max(.08, .9-iteration*.035)
                action = torch.where(random, torch.randint_like(greedy, 4), greedy)
                live = world.live
                reward = world.step(action)
                total = total + reward
                batch.append(torch.cat([x, action[:, None], reward[:, None],
                                        world.live[:, None], self.codes[world.obs]], 1)[live])
            self.replay.append(torch.cat(batch))
            self.replay = self.replay[-8:]
            memory = torch.cat(self.replay)
        for _ in range(12):
            b = memory[torch.randint(len(memory), (512,), device=memory.device)]
            q = self.policy(b[:, :5])[0].gather(1, b[:, 5:6].long()).flatten()
            target = b[:, 6]+GAMMA*b[:, 7]*self.target(b[:, 8:])[0].amax(1)
            optimize(F.smooth_l1_loss(q, target), self.policy, self.opt)
        if iteration % 2 == 1:
            self.target.load_state_dict(self.policy.state_dict())
        return total.mean()
