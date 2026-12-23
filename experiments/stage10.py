"""Continual recall then XOR with a trainable spiking readout."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.stage8 import SEEDS, LENGTHS, TRAIN, Fly, batched_lif_step, load_graph, targets, trials

OUT = Path("results/stages10-14")


def standardize(z):
    return (z - z[:TRAIN].mean(0)) / z[:TRAIN].std(0).clamp_min(1e-6)


@torch.no_grad()
def responses(net, x, lengths=LENGTHS):
    # Shared with navigation. Only current voltages are observed.
    shape = (net.w.size(0), len(x))
    v = x.new_zeros(shape)
    spikes = torch.zeros_like(v)
    ref = torch.zeros(shape, device=x.device, dtype=torch.int32)
    states = []
    for i, bit in enumerate(x.T, 1):
        for tick in range(net.params.refractory_steps + 1):
            current = torch.sparse.mm(net.w, spikes)
            if tick == 0:
                current[net.ports] += (1 + net.code * bit) * 50
            v, ref, spikes = batched_lif_step(v, ref, current, net.params)
        if i in lengths:
            padded = F.pad(v, (0, 0, 0, -len(v) % 512))
            states.append(padded.view(512, -1, len(x)).mean(1).T)
    return torch.stack(states)


class SpikeHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(width, 128)
        self.output = nn.Linear(128, 2)
        self.register_buffer("threshold", torch.zeros(128))

    def forward(self, x):
        u = self.input(x) - self.threshold
        # Binary forward pass and sigmoid surrogate derivative.
        smooth = torch.sigmoid(3 * u)
        spikes = (u > 0).float() + (smooth - smooth.detach())
        return self.output(spikes), spikes


def continual(z, y, seed, stabilize):
    torch.manual_seed(seed)
    net = SpikeHead(z.size(1)).to(z.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0)
    x = standardize(z)
    scores = []
    for task in range(2):
        anchor = [p.detach().clone() for p in net.input.parameters()]
        for step in range(100):
            logits, spikes = net(x[:TRAIN])
            loss = F.binary_cross_entropy_with_logits(logits[:, task], y[:TRAIN, task])
            if task and stabilize:
                # A rotating 16-example rehearsal buffer from the first task.
                ids = (torch.arange(16, device=x.device) + step * 16) % TRAIN
                loss = loss + 0.5 * F.binary_cross_entropy_with_logits(logits[ids, 0], y[ids, 0])
                loss = loss + 0.002 * sum((p-a).square().sum()
                                          for p, a in zip(net.input.parameters(), anchor))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if stabilize:
                with torch.no_grad():
                    net.threshold.add_(0.02 * (spikes.mean(0) - 0.35)).clamp_(-1, 1)
        with torch.no_grad():
            pred, activity = net(x[TRAIN:])
            if not torch.isfinite(pred).all():
                raise ValueError("Invalid spiking readout")
            scores.append(((pred > 0) == y[TRAIN:]).float().mean(0).tolist())
    return dict(initial=scores[0][0], retained=scores[1][0], xor=scores[1][1],
                rate=activity.mean().item())


def main():
    matrix, hashes = load_graph(Path("data/raw"))
    rows = []
    for seed in SEEDS:
        x = trials(seed).cuda()
        net = Fly(matrix, 1, seed)
        states = torch.cat([responses(net, batch) for batch in x.split(64)], 1)
        for length, rich in zip(LENGTHS, states, strict=True):
            y = targets(x, length)
            for width, stable in [(128, False), (512, False), (512, True)]:
                z = rich.reshape(len(x), width, -1).mean(2)
                result = continual(z, y, seed, stable)
                rows.append(dict(seed=seed, length=length, width=width, stable=stable, **result))
                print(rows[-1], flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "continual.json").write_text(json.dumps(dict(hashes=hashes, runs=rows), indent=2)+"\n")


if __name__ == "__main__":
    main()
