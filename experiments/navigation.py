"""Stages 11–13: learn movement from single or split FlyWire sensory codes."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from environment.arena import Arena, HORIZON, starts
from experiments.stage10 import OUT, responses
from experiments.stage8 import Fly, SEEDS, load_graph


def sensors(matrix, seed, device):
    """Cache exact reset-on-observation responses for the finite sensory alphabet."""
    signs = torch.arange(3, device=device)
    symbols = torch.stack([signs == 0, signs == 2], 1).float() * 2 - 1
    pairs = torch.cartesian_prod(signs, signs)
    first = Fly(matrix, 1, seed, device=device)
    second = Fly(matrix, 1, seed + 100, device=device)

    def code(net, bits):
        z = responses(net, bits, (bits.size(1),))[0]
        return F.normalize(z - z.mean(0), dim=1)

    both = symbols[pairs].flatten(1)
    a = code(first, symbols)[pairs[:, 0]]
    b = code(second, symbols)[pairs[:, 1]]
    # Horizontal and vertical responses are the sole messages to the motor head.
    return {"Single": code(first, both), "Team": torch.cat([a, b], 1),
            "X only": a, "Y only": b, "Raw signs": both / 2}


class Messenger(nn.Module):
    """The horizontal observer transmits one of three symbols to the vertical actor."""
    def __init__(self):
        super().__init__()
        self.sender = nn.Linear(512, 3)
        self.actor = nn.Sequential(nn.Linear(515, 64), nn.Tanh(), nn.Linear(64, 5))

    def forward(self, features):
        prob = self.sender(features[:, :512]).softmax(1)
        hard = F.one_hot(prob.argmax(1), 3).float()
        message = hard + (prob - prob.detach())
        return self.actor(torch.cat([message, features[:, 512:]], 1))


def train(features, seed, communicate=False):
    """On-policy advantage actor-critic with a one-step bootstrap."""
    torch.manual_seed(seed)
    policy = Messenger() if communicate else nn.Sequential(
        nn.Linear(features.size(1), 64), nn.Tanh(), nn.Linear(64, 5))
    policy.to(features.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.006)
    curve = []
    for epoch in range(12):
        env = Arena(*starts(128, seed * 100 + epoch, False, features.device))
        obs = env.sense()
        live = env.distance() > 0
        for _ in range(HORIZON):
            scores = policy(features[obs])
            dist = torch.distributions.Categorical(logits=scores[:, :4], validate_args=False)
            action = dist.sample()
            obs, reward, done = env.step(action)
            with torch.no_grad():
                target = reward + 0.9 * (~done) * policy(features[obs])[:, 4]
            advantage = target - scores[:, 4]
            losses = (-dist.log_prob(action) * advantage.detach()
                      + 0.5 * advantage.square() - 0.025 * dist.entropy())
            loss = (losses * live).sum() / live.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            live = ~done
        curve.append(done.float().mean().item())
    if not torch.isfinite(policy(features)).all():
        raise ValueError("Nonfinite navigation policy")
    return policy.eval(), curve


@torch.no_grad()
def evaluate(policy, features, seed):
    env = Arena(*starts(512, seed + 50000, True, features.device))
    initial = env.distance()
    steps = torch.zeros_like(initial)
    rng = torch.Generator(device=features.device).manual_seed(seed)
    for _ in range(HORIZON):
        steps += env.distance() > 0
        if policy is None:
            action = torch.randint(4, steps.shape, generator=rng, device=features.device)
        else:
            action = policy(features[env.sense()])[:, :4].argmax(1)
        _, _, done = env.step(action)
    return dict(success=done.float().mean().item(),
                efficiency=(done * initial / steps).mean().item(),
                steps=steps.float().mean().item())


def main():
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    matrix, hashes = load_graph(Path("data/raw"))
    rows = []
    for seed in SEEDS:
        views = sensors(matrix, seed, "cuda")
        for name, features in views.items():
            policy, curve = train(features, seed)
            metrics = evaluate(policy, features, seed)
            rows.append(dict(seed=seed, model=name, curve=curve, **metrics))
            if name == "Team":
                torch.save(dict(weights=policy.state_dict(), features=features, seed=seed),
                           OUT_LOCAL / f"team-{seed}.pt")
                for channel, label in enumerate(["Mute X", "Mute Y"]):
                    muted = features.clone()
                    muted[:, channel*512:(channel+1)*512] = 0
                    rows.append(dict(seed=seed, model=label, **evaluate(policy, muted, seed)))
            print(seed, name, metrics["success"], flush=True)
        team = views["Team"]
        agent, curve = train(team, seed, communicate=True)
        codes = agent.sender(team[::3, :512]).argmax(1).tolist()
        rows.append(dict(seed=seed, model="Message", curve=curve, codes=codes,
                         **evaluate(agent, team, seed)))
        # Cycle the sender's three direction codes, preserving the receiver's view.
        scrambled = team.clone()
        scrambled[:, :512] = team.roll(3, 0)[:, :512]
        rows.append(dict(seed=seed, model="Scrambled", **evaluate(agent, scrambled, seed)))
        torch.save(dict(weights=agent.state_dict(), features=team, seed=seed),
                   OUT_LOCAL / f"message-{seed}.pt")
        print(seed, "Message", codes, rows[-2]["success"], rows[-1]["success"], flush=True)
        rows.append(dict(seed=seed, model="Random", **evaluate(None, team, seed)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "navigation.json").write_text(json.dumps(dict(hashes=hashes, runs=rows), indent=2)+"\n")


OUT_LOCAL = Path("checkpoints/navigation")

if __name__ == "__main__":
    main()
