"""Stage 8: delayed recall and endpoint XOR with local relay plasticity."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.stage7 import Fly, Learned, SEEDS, WIDTH, batched_lif_step, load_graph

LENGTHS = (9, 17, 33)
MODES = ("Single", "Disconnected", "Fixed", "Adaptive")
HEADS = ("Linear", "Nonlinear")
TRAIN = 128
COPIES = 4


def trials(seed):
    """Unique 9-bit prefixes, stratified by first bit and all three endpoints."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, (256, 33))
    # Within each first/9th group draw 64 unique seven-bit distractor strings.
    for group in range(4):
        idx = np.arange(group, 256, 4)
        bits[idx, 0] = group // 2
        bits[idx, 8] = group % 2
        middle = rng.permutation(128)[:64]
        bits[idx, 1:8] = (middle[:, None] >> np.arange(7)) & 1
        for part in np.split(idx, 2):
            ends = rng.permutation(np.arange(32) % 4)
            bits[part, 16] = ends // 2
            bits[part, 32] = ends % 2
    return torch.tensor(2 * bits - 1, dtype=torch.float32)


def targets(x, length):
    first = x[:, 0] > 0
    return torch.stack([first, first ^ (x[:, length - 1] > 0)], 1).float()


def plasticity(gain, sent, received):
    """Causal local update after delivery. Silent synapses drift toward baseline."""
    return (gain + 0.05 * (20 - gain) + sent * (4 * received - 2)).clamp(10, 30)


@torch.no_grad()
def simulate(net, x, mode, lengths=LENGTHS):
    """Each sample has a separate ring. Record snapshots only after complete bits."""
    copies = net.copies
    batch = len(x)
    shape = (net.w.size(0), batch * copies)
    v = x.new_zeros(shape)
    ref = torch.zeros(shape, dtype=torch.int32, device=x.device)
    spikes = torch.zeros_like(v)
    relay_shape = (len(net.ports), batch, copies)
    gain = x.new_full(relay_shape, 20)
    snapshots = []
    for index, bit in enumerate(x[:, :max(lengths)].T, 1):
        drive = 50 * (1 + net.code[:, None, :] * bit[None, :, None])
        for tick in range(net.params.refractory_steps + 1):
            current = torch.sparse.mm(net.w, spikes)
            if mode in ("Fixed", "Adaptive"):
                sent = spikes[net.ports].view(relay_shape).roll(1, dims=2)
                current[net.ports] += (sent * gain).flatten(1)
            if tick == 0:
                current[net.ports] += drive.flatten(1)
            v, ref, spikes = batched_lif_step(v, ref, current, net.params)
            if mode == "Adaptive":
                received = spikes[net.ports].view(relay_shape)
                gain = plasticity(gain, sent, received)
        if index in lengths:
            padded = nn.functional.pad(v, (0, 0, 0, -len(v) % WIDTH))
            pooled = padded.view(WIDTH, -1, batch, copies).mean((1, 3))
            snapshots.append(pooled.T.contiguous())
    return torch.stack(snapshots), gain


def fit(x, y, head, seed):
    """Fit from scratch using only rows before TRAIN. Return held-out accuracies."""
    torch.manual_seed(seed)
    if head == "LSTM":
        model = nn.Sequential(Learned("LSTM"), nn.Linear(WIDTH, 2))
    else:
        train = x[:TRAIN]
        x = (x - train.mean(0)) / train.std(0).clamp_min(1e-6)
        model = nn.Linear(WIDTH, 2) if head == "Linear" else nn.Sequential(
            nn.Linear(WIDTH, 64), nn.ReLU(), nn.Linear(64, 2))
    model.to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[:TRAIN]), y[:TRAIN])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(x[TRAIN:])
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite predictions")
        return ((logits > 0) == y[TRAIN:]).float().mean(0).tolist()


def benchmark(matrix, seed, device="cuda"):
    x = trials(seed).to(device)
    rows = []
    for mode in (*MODES, "LSTM"):
        start = time.perf_counter()
        diagnostics = {}
        if mode != "LSTM":
            copies = 1 if mode == "Single" else COPIES
            net = Fly(matrix, copies, seed, device=device)
            batches, changes = [], []
            for chunk in x.split(64 // copies):
                features, gain = simulate(net, chunk, mode)
                batches.append(features)
                changes.append((gain - 20).abs().mean())
            features = torch.cat(batches, 1)
            diagnostics["mean_abs_gain_change"] = torch.stack(changes).mean().item()
            if mode == "Adaptive":
                if not diagnostics["mean_abs_gain_change"] or torch.equal(features, fixed):
                    raise RuntimeError("Adaptive connections had no effect on final states")
                diagnostics["mean_abs_feature_delta_vs_fixed"] = (features - fixed).abs().mean().item()
            if mode == "Fixed":
                fixed = features
        for i, length in enumerate(LENGTHS):
            y = targets(x, length)
            inputs = x[:, :length] if mode == "LSTM" else features[i]
            for head in (("LSTM",) if mode == "LSTM" else HEADS):
                recall, xor = fit(inputs, y, head, seed)
                rows.append(dict(seed=seed, mode=mode, head=head, length=length,
                                 recall=recall, xor=xor, **diagnostics))
        print(seed, mode, round(time.perf_counter() - start, 1), "s", diagnostics, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/stage8.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Full benchmark requires CUDA")
    matrix, hashes = load_graph(args.raw)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, neurons=matrix.shape[0], edges=matrix.nnz,
                  hashes=hashes, copies=COPIES, train=TRAIN, test=256-TRAIN, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        report["runs"].extend(benchmark(matrix, seed))
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
