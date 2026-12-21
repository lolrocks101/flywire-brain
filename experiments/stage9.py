"""Stage 9: persistent synapses and reward-guided routing across four FAFB brains."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from experiments.stage8 import (COPIES, LENGTHS, SEEDS, TRAIN, WIDTH, Fly,
                                batched_lif_step, load_graph, targets, trials)

MODES = ("Frozen", "Hebbian", "Reward", "Routed")
BATCH = 16
FIT = 64
SCALE = 128


def make_network(matrix, seed, device="cuda"):
    # Accumulate exact integer synapse counts times fixed-point gains.
    # Every partial sum must fit in the 24 significant bits of float32.
    if abs(matrix).sum(axis=1).max() * 1.5 * SCALE >= 2**24:
        raise ValueError("Graph exceeds exact accumulation bound")
    net = Fly(matrix, COPIES, seed, device=device)
    counts = net.w.values()
    counts.mul_(10).round_()
    return net


class Memory(nn.Module):
    """State that survives episodes. Relay gains scale actual outgoing FAFB synapses."""
    def __init__(self, ports=1024):
        super().__init__()
        self.register_buffer("internal", torch.ones(ports, COPIES))
        self.register_buffer("links", torch.full((ports, COPIES, COPIES), 20.))
        self.register_buffer("logits", torch.zeros(COPIES, COPIES))

    def routes(self):
        # Row = source, column = destination. No self-communication.
        mask = torch.eye(COPIES, device=self.logits.device, dtype=torch.bool)
        return self.logits.masked_fill(mask, -torch.inf).softmax(1)

    @torch.no_grad()
    def update(self, local, pair, reward, mode):
        if mode not in MODES:
            raise ValueError(mode)
        if mode == "Frozen":
            return
        modulation = torch.ones_like(reward) if mode == "Hebbian" else reward
        pre = (local * modulation[:, None, None]).mean(0)
        credit = (pair * modulation[:, None, None, None]).mean(0)
        self.internal.add_(0.15 * pre).clamp_(0.5, 1.5)
        self.internal.mul_(SCALE).round_().div_(SCALE)
        self.links.add_(3 * credit).clamp_(10, 30)
        if mode == "Routed":
            # Compete for a fixed outgoing budget using relative rewarded coincidence.
            scores = credit.mean(0)
            advantage = scores - (self.routes() * scores).sum(1, keepdim=True)
            self.logits.add_(8 * advantage).clamp_(-3, 3)
            self.logits.fill_diagonal_(0)


@torch.no_grad()
def simulate(net, memory, x, collect=False, lengths=LENGTHS):
    """Independent trial states. Collect eligibility without accessing targets."""
    batch = len(x)
    shape = (net.w.size(0), batch * COPIES)
    v = x.new_zeros(shape)
    ref = torch.zeros(shape, dtype=torch.int32, device=x.device)
    spikes = torch.zeros_like(v)
    routes = memory.routes()
    weights = routes * memory.links
    ports = net.ports
    if collect:
        pair = x.new_zeros(batch, len(ports), COPIES, COPIES)
        counts = x.new_zeros(batch, len(ports), COPIES)
        nonself = 1 - torch.eye(COPIES, device=x.device)
    outputs = []
    for index, bit in enumerate(x[:, :max(lengths)].T, 1):
        drive = 50 * (1 + net.code[:, None, :] * bit[None, :, None])
        for tick in range(net.params.refractory_steps + 1):
            sent = spikes[ports].view(len(ports), batch, COPIES)
            # Scale source columns without densifying or modifying the shared CSR.
            spikes[ports] = (sent * memory.internal[:, None, :]).flatten(1)
            current = torch.sparse.mm(net.w, spikes) * 0.1
            current[ports] += torch.bmm(sent, weights).flatten(1)
            if tick == 0:
                current[ports] += drive.flatten(1)
            v, ref, spikes = batched_lif_step(v, ref, current, net.params)
            if collect:
                pre = sent.transpose(0, 1)
                post = spikes[ports].view(len(ports), batch, COPIES).transpose(0, 1)
                counts += pre
                # Local presynaptic usage and lag-one inter-brain coincidence.
                pair += pre.unsqueeze(-1) * (2 * post.unsqueeze(-2) - 1) * nonself
        if index in lengths:
            padded = nn.functional.pad(v, (0, 0, 0, -len(v) % WIDTH))
            outputs.append(padded.view(WIDTH, -1, batch, COPIES).mean((1, 3)).T)
    features = torch.stack(outputs)
    if collect:
        return features, counts / max(lengths), pair / counts.clamp_min(1).unsqueeze(-1)
    return features


def readouts(device):
    return nn.ModuleList([nn.Sequential(nn.Linear(WIDTH, 64), nn.ReLU(), nn.Linear(64, 2))
                          for _ in LENGTHS]).to(device)


def predict(heads, mean, std, features):
    z = (features - mean) / std
    return torch.stack([head(row) for head, row in zip(heads, z, strict=True)])


def fit_heads(features, labels, seed):
    torch.manual_seed(seed)
    heads = readouts(features.device)
    mean = features.mean(1, keepdim=True)
    std = features.std(1, keepdim=True).clamp_min(1e-6)
    opt = torch.optim.AdamW(heads.parameters(), lr=0.003)
    for _ in range(150):
        loss = nn.functional.binary_cross_entropy_with_logits(
            predict(heads, mean, std, features), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return heads.eval().requires_grad_(False), mean, std


def encode(net, memory, x):
    return torch.cat([simulate(net, memory, chunk) for chunk in x.split(BATCH)], 1)


def restore(path, seed, hashes, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["seed"] != seed or saved["hashes"] != hashes:
        raise ValueError("Checkpoint seed or connectome mismatch")
    memory = Memory().to(device)
    memory.load_state_dict(saved["memory"])
    heads = readouts(device)
    heads.load_state_dict(saved["heads"])
    return memory, (heads.eval().requires_grad_(False), saved["mean"], saved["std"])


def benchmark(matrix, hashes, seed, directory):
    x = trials(seed).cuda()
    labels = torch.stack([targets(x, length) for length in LENGTHS])
    net = make_network(matrix, seed)
    baseline = Memory().cuda()
    frozen = fit_heads(encode(net, baseline, x[:FIT]), labels[:, :FIT], seed)
    heads, mean, std = frozen
    results = []
    order = torch.randperm(TRAIN - FIT, generator=torch.Generator().manual_seed(seed)) + FIT
    for mode in MODES:
        memory = Memory().cuda()
        rewards = []
        if mode != "Frozen":
            for ids in order.split(BATCH):
                features, local, pair = simulate(net, memory, x[ids], collect=True)
                logits = predict(*frozen, features)
                # Signed correctness averaged over three lengths and two tasks per trial.
                reward = ((logits > 0) == labels[:, ids]).float().mean((0, 2)) * 2 - 1
                rewards.append(reward.mean().item())
                memory.update(local, pair, reward, mode)
        path = directory / f"{seed}-{mode}.pt"
        torch.save(dict(seed=seed, hashes=hashes, mode=mode, memory=memory.state_dict(),
                        heads=heads.state_dict(), mean=mean, std=std), path)
        loaded, restored = restore(path, seed, hashes, x.device)
        for name, value in memory.state_dict().items():
            torch.testing.assert_close(value, loaded.state_dict()[name], rtol=0, atol=0)
        for name, value in heads.state_dict().items():
            torch.testing.assert_close(value, restored[0].state_dict()[name], rtol=0, atol=0)
        probe = x[:BATCH]
        before = predict(*frozen, simulate(net, memory, probe))
        after = predict(*restored, simulate(net, loaded, probe))
        torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)
        test = encode(net, loaded, x[TRAIN:])
        logits = predict(*restored, test)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Invalid predictions")
        if mode == "Frozen":
            reference = test
        elif torch.equal(reference, test):
            raise RuntimeError("Synaptic state did not change the network response")
        if mode == "Routed" and torch.equal(loaded.routes(), baseline.routes()):
            raise RuntimeError("Routing remained uniform")
        accuracy = ((logits > 0) == labels[:, TRAIN:]).float().mean(1)
        result = dict(seed=seed, mode=mode, accuracy=accuracy.tolist(),
                      routes=loaded.routes().tolist(), batch_rewards=rewards,
                      internal_delta=(loaded.internal - 1).abs().mean().item(),
                      link_delta=(loaded.links - 20).abs().sum().item() / (1024 * 12),
                      reload_max_error=(before - after).abs().max().item())
        results.append(result)
        print(seed, mode, accuracy.tolist(), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/stage9/stage9.json"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/stage9"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the full benchmark")
    matrix, hashes = load_graph(args.raw)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, hashes=hashes, neurons=matrix.shape[0],
                  edges=matrix.nnz, lengths=LENGTHS, tasks=["recall", "xor"], runs=[])
    for seed in SEEDS:
        report["runs"].extend(benchmark(matrix, hashes, seed, args.checkpoints))
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
