"""Continual adaptation, replay, ablations and live GPU throughput."""
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from environment.wild import Wild
from experiments.online_fly import circuit
from experiments.stage19 import optimize
from experiments.stage21 import OUT, SEEDS

N = 64
T = 20
TRAIN = 12
MODELS = ("FlyWire", "Rewired", "Frozen", "No replay", "GRU", "PPO", "SNN")


class Agent:
    def __init__(self, name, seed, device="cuda", team=False, init=None):
        torch.manual_seed(seed if init is None else init)
        self.name, self.device, self.team = name, device, team
        self.brain = None if name in ("GRU", "PPO", "SNN") else circuit(
            "Rewired" if name == "Rewired" else "FlyWire", seed, device)
        self.plastic = self.brain is not None and name != "Frozen"
        width = (220 if self.brain else 18) + (2 if team else 0)
        self.body = (nn.GRUCell(width, 48) if name == "GRU" else nn.Linear(width, 48)).to(device)
        self.head = nn.Linear(48, 6 if team else 4).to(device)
        self.net = nn.ModuleList([self.body, self.head])
        self.opt = torch.optim.Adam(self.net.parameters(), lr=.009)
        self.state = None
        self.memory = []

    def policy(self, x):
        if self.name == "GRU":
            h = self.state = self.body(x, self.state)
        elif self.name == "SNN":
            v = self.body(x)
            if self.state is not None:
                v = v+.6*self.state
            soft = torch.sigmoid(3*(v-.5))
            h = (v >= .5).float()+(soft-soft.detach())
            self.state = v*(1-h)
        else:
            h = self.body(x).tanh()
        return self.head(h)

    def act(self, obs, message, train):
        x = torch.as_tensor(obs, device=self.device)
        if self.brain:
            x = self.brain.forward(x, train and self.plastic)
        if self.team:
            x = torch.cat([x, message], 1)
        scores = self.policy(x)
        def pick(logits):
            if train:
                logits = logits-torch.empty_like(logits).exponential_().log()
            return logits.argmax(1)
        action = pick(scores[:, :3])
        token = pick(scores[:, 3:5]) if self.team else action
        return (x, scores, action, token)

    def update(self, events, store=False):
        x, scores, action, token, reward, active = [torch.stack(v) for v in zip(*events)]
        if self.state is not None:
            self.state = self.state.detach()
        ret = reward.clone()
        for t in reversed(range(len(ret)-1)):
            ret[t] += .9*ret[t+1]
        weight = active.float()/active.sum().clamp_min(1)
        adv = ret-scores[..., -1].detach()
        adv = adv/((adv.square()*weight).sum().sqrt()+1e-6)
        old = scores[..., :3].detach().log_softmax(-1)
        for _ in range(3 if self.name == "PPO" else 1):
            if self.name == "PPO":
                scores = self.policy(x)
            logp = scores[..., :3].log_softmax(-1)
            chosen = action[..., None]
            gain = logp.gather(-1, chosen).squeeze(-1)*adv
            if self.name == "PPO":
                ratio = (logp-old).gather(-1, chosen).squeeze(-1).exp()
                gain = torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv)
            if self.team:
                gain += scores[..., 3:5].log_softmax(-1).gather(-1, token[..., None]).squeeze(-1)*adv
            entropy = -(logp.exp()*logp).sum(-1)
            loss = (.06*(scores[..., -1]-ret).square()-gain-.025*entropy)*weight
            optimize(loss.sum(), self.net, self.opt)
        if store and self.brain and self.name != "No replay":
            self.memory.append((x.detach(), self.policy(x).detach()[..., :3].softmax(-1), active))

    def sleep(self):
        # Consolidate prior action distributions on saved motor responses.
        for x, prob, mask in self.memory[-3:]:
            scores = self.policy(x)[..., :3]
            loss = -(prob*scores.log_softmax(-1)).sum(-1)
            optimize(.1*(loss*mask).sum()/mask.sum().clamp_min(1), self.net, self.opt)


def statistics(world):
    hidden = world.hidden
    found = world.eaten > 0
    return dict(success=float(found.mean()), hidden_n=int(hidden.sum()),
                hidden_found=int((hidden & found).sum()), survival=float(world.alive.mean()),
                collision_free=float((world.hits == 0).mean()),
                both_food=float((~world.available.any(1)).mean()),
                by_agent=world.eaten.mean(0).tolist())


def episode(agents, seed, dense, train, mode="solo", store=False, mask=None):
    device = agents[0].device
    world = Wild(seed, N, dense, len(agents))
    histories = [[] for _ in agents]
    messages = [torch.zeros(N, 2, device=device) for _ in agents]
    symbols = []
    with torch.set_grad_enabled(train):
        for _ in range(T):
            obs = world.sense()
            if mask is not None:
                obs[..., mask] = 0
            events = [a.act(obs[:, i], messages[i], train) for i, a in enumerate(agents)]
            moves = torch.stack([e[2] for e in events], 1).cpu().numpy()
            reward, active = world.step(moves)
            if mode in ("team", "muted", "shuffle"):
                reward = np.repeat(reward.mean(1, keepdims=True), 2, 1)
            for i, a in enumerate(agents):
                r = torch.as_tensor(reward[:, i], device=device)
                live = torch.as_tensor(active[:, i], device=device)
                histories[i].append((*events[i], r, live))
                if train and a.plastic:
                    a.brain.reinforce(r*live)
                if mode in ("team", "shuffle"):
                    msg = F.one_hot(events[1-i][3], 2).float()
                    msg *= torch.as_tensor(world.alive[:, 1-i, None], device=device)
                    messages[i] = msg.roll(1, 0) if mode == "shuffle" else msg
            if len(agents) == 2:
                symbols.append(torch.stack([e[3] for e in events], 1))
    if train:
        for a, h in zip(agents, histories):
            a.update(h, store)
    stats = statistics(world)
    if symbols:
        stats["message_one"] = torch.stack(symbols).float().mean((0, 1)).tolist()
    return stats


def test(agents, dense, mode="solo", mask=None):
    # Evaluate isolated copies of the dynamic state. Training continues unchanged.
    saved = [(a.state, a.brain.state[:] if a.brain else None) for a in agents]
    rows = []
    for k in range(3):
        for a in agents:
            a.state = None
            if a.brain:
                a.brain.state = [None]*len(a.brain.layers)
        rows.append(episode(agents, 90000+100*int(dense)+k, dense, False, mode, mask=mask))
    for a, (state, v) in zip(agents, saved):
        a.state = state
        if a.brain:
            a.brain.state = v
    result = {k: np.mean([r[k] for r in rows], axis=0).tolist() for k in rows[0]}
    for key in ("hidden_found", "hidden_n"):
        result[key] = sum(r[key] for r in rows)
    result["hidden"] = result["hidden_found"]/max(result["hidden_n"], 1)
    return result


def trial(name, seed):
    a = Agent(name, seed)
    row = dict(model=name, seed=seed)
    for phase in range(3):
        for step in range(TRAIN):
            episode([a], seed*1000+phase*100+step, phase == 1, True,
                    store=phase == 0 and step >= TRAIN-3)
        if phase == 0:
            row["initial"] = test([a], False)
            row["transfer"] = test([a], True)
        if phase == 1:
            row["adapted"] = test([a], True)
            if name == "FlyWire":
                row["no_odor"] = test([a], True, mask=slice(15, 18))
                row["no_vision"] = test([a], True, mask=slice(0, 15))
                row["blind"] = test([a], True, mask=slice(0, 18))
            row["before_sleep"] = test([a], False)
            a.sleep()
            row["retained"] = test([a], False)
            if not a.brain:
                break
            a.brain.damage = True
            row["damaged"] = test([a], False)
        if phase == 2:
            row["recovered"] = test([a], False)
            row["changed_edges"] = a.brain.changed()
            if name == "FlyWire":
                for group in a.opt.param_groups:
                    group["lr"] = .002
                for step in range(TRAIN*3):
                    episode([a], seed*1000+300+step, False, True)
                row["extended"] = test([a], False)
    return row


def main():
    rows = []
    for seed in SEEDS:
        for name in MODELS:
            start = time.perf_counter()
            row = trial(name, seed)
            rows.append(row)
            print(seed, name, round(time.perf_counter()-start, 1),
                  [round(v["success"], 3) for v in row.values() if isinstance(v, dict)], flush=True)
            (OUT/"continual.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
