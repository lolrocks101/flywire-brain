"""Paired graph, anatomical interface and conventional-model benchmarks."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from experiments.anatomy import observe, populations, ports, steer
from experiments.stage7 import Fly, Learned, dataset, load_graph

SEEDS = (101, 113, 127, 139, 151)
TASKS = ("Recall", "XOR", "Majority", "Steer")
GRAPHS = ("FAFB", "Degree", "Uniform")
BASELINES = ("RNN", "LSTM", "Transformer", "Artificial SNN")
OUT = Path("results/stages15-16")


def rewire(w, seed, degree):
    """Randomize a directed simple graph without merging parallel edges."""
    n, m = w.shape[0], w.nnz
    rng = np.random.default_rng(seed)
    post, pre = w.nonzero()
    if (post == pre).any() or m != len(w.data):
        raise ValueError("Expected a loop-free CSR with no stored zeros")
    if degree:
        # Random stub pairing. Keep the weight with the presynaptic stub.
        order = rng.permutation(m)
        for _ in range(80):
            cols = pre[order]
            keys = post.astype(np.int64) * n + cols
            idx = np.argsort(keys, kind="stable")
            bad = cols == post
            bad[idx[1:]] |= np.diff(keys[idx]) == 0
            left = np.flatnonzero(bad)
            if not len(left):
                break
            right = rng.choice(np.flatnonzero(~bad), len(left), replace=False)
            order[left], order[right] = order[right], order[left]
        else:
            raise RuntimeError("Failed to repair stub pairing")
        values = w.data[order]
    else:
        # Sample distinct directed pairs without replacement, excluding diagonal.
        keys = rng.choice(n * (n - 1), m, replace=False)
        post, cols = np.divmod(keys, n - 1)
        cols += cols >= post
        values = w.data[rng.permutation(m)]
    result = sp.csr_matrix((values, (post, cols)), shape=w.shape)
    if result.nnz != m or np.any(result.diagonal()):
        raise RuntimeError("Invalid null topology")
    if degree:
        for axis in [0, 1]:
            np.testing.assert_array_equal(result.getnnz(axis), w.getnnz(axis))
    return result


def data(seed):
    x, y = dataset(seed)
    labels = torch.cat([y, (x[:128, -1:] > 0).float()], 1)
    # Pick a previously unseen run-rich test set, balanced within joint classes.
    bits = torch.tensor((np.arange(512)[:, None] >> np.arange(9)) & 1)
    used = (x[:128] > 0).long() @ (2 ** torch.arange(9))
    candidates = bits[~torch.isin(torch.arange(512), used)]
    strata = candidates[:, 0]*4 + candidates[:, -1]*2 + (candidates.sum(1) >= 5)
    changes = (candidates[:, 1:] != candidates[:, :-1]).sum(1)
    generator = torch.Generator().manual_seed(seed)
    priority = changes + torch.rand(len(changes), generator=generator)
    selected = torch.cat([priority.masked_fill(strata != i, torch.inf).argsort()[:8]
                          for i in range(8)])
    shift = candidates[selected]
    extra = torch.stack([shift[:, 0], shift[:, 0] ^ shift[:, -1],
                         shift.sum(1) >= 5, shift[:, -1]], 1)
    return torch.cat([x, shift.float()*2-1]), labels, extra.float()


class Artificial(nn.Module):
    """Trainable recurrent LIF layer with a hard forward spike and smooth gradient."""
    def __init__(self):
        super().__init__()
        self.drive = nn.Linear(1, 128)
        self.recur = nn.Linear(128, 128, bias=False)

    def forward(self, x):
        v = spikes = x.new_zeros(len(x), 128)
        for bit in x.T:
            v = 0.9*v + self.drive(bit[:, None]) + self.recur(spikes)
            smooth = torch.sigmoid(3*(v-1))
            spikes = (v >= 1).float() + (smooth - smooth.detach())
            v = v * (1-spikes)
        return v + spikes


class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.RNN(1, 128, batch_first=True)

    def forward(self, x):
        return self.net(x.unsqueeze(-1))[0][:, -1]


def fit(name, features, y, extra, seed):
    metrics = {}
    for count in (8, 64):
        torch.manual_seed(seed)
        if name in BASELINES:
            core = (Artificial() if name == "Artificial SNN" else
                    RNN() if name == "RNN" else Learned(name))
            model = nn.Sequential(core, nn.Linear(128, 4))
            inputs = features
        else:
            train = features[:count]
            inputs = (features - train.mean(0)) / train.std(0).clamp_min(1e-5)
            model = nn.Sequential(nn.Linear(inputs.size(1), 64), nn.ReLU(), nn.Linear(64, 4))
        model.to(inputs.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(100):
            loss = F.binary_cross_entropy_with_logits(model(inputs[:count]), y[:count])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            if count == 8:
                blocks = [("few", inputs[64:128])]
            else:
                blocks = list(zip(["clean", "noise", "shift", "lesion"], inputs[64:].split(64)))
            for label, block in blocks:
                logits = model(block)
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Nonfinite logits")
                target = extra if label == "shift" else y[64:]
                correct = (logits > 0) == target
                correct[:, 3] = steer(logits[:, 3]) == target[:, 3]*2-1
                if label == "clean" and name == "FAFB":
                    metrics["actions"] = steer(logits[:, 3]).tolist()
                metrics[label] = correct.float().mean(0).tolist()
    return metrics


def benchmark(w, groups, seed, device="cuda"):
    x, y, extra = [z.to(device) for z in data(seed)]
    results = []
    inputs, outputs = ports(groups, w.shape[0], seed)
    reserved = np.concatenate([*inputs.values(), *outputs.values()])
    pool = np.setdiff1d(np.arange(w.shape[0]), reserved)
    lesion = np.random.default_rng(seed+19).choice(pool, len(pool)//10, replace=False)
    lesion = torch.as_tensor(lesion, device=device)
    for name in GRAPHS:
        graph = w if name == "FAFB" else rewire(w, seed, name == "Degree")
        overlap = w.sign().multiply(graph.sign()).nnz / w.nnz
        print(seed, name, "overlap", overlap, flush=True)
        net = Fly(graph, 1, seed, device=device)
        for gain in (1, 3):
            for source, idx in inputs.items():
                outputs_gpu = {k: torch.as_tensor(a, device=device) for k, a in outputs.items()}
                idx = torch.as_tensor(idx, device=device)
                batches = [observe(net, chunk, idx, outputs_gpu, gain=gain)
                           for chunk in x.split(64)]
                batches.append(observe(net, x[64:128], idx, outputs_gpu, lesion=lesion, gain=gain))
                for dest in outputs:
                    features = torch.cat([b[dest] for b in batches])
                    active = int((features[:64].std(0) > 1e-6).sum())
                    metrics = fit(name, features, y, extra, seed)
                    results.append(dict(model=name, seed=seed, gain=gain, source=source,
                                        dest=dest, active=active, overlap=overlap, **metrics))
    for name in BASELINES:
        results.append(dict(model=name, seed=seed, **fit(name, x, y, extra, seed)))
    return results


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    raw = Path("data/raw")
    w, hashes, roots = load_graph(raw, include_ids=True)
    table = raw / "classification.csv.gz"
    hashes[table.name] = hashlib.sha256(table.read_bytes()).hexdigest()
    groups = populations(pd.read_csv(table), roots)
    report = dict(hashes=hashes, neurons=len(roots), edges=w.nnz, tasks=TASKS,
                  populations={k: len(v) for k, v in groups.items()}, runs=[],
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    OUT.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        report["runs"].extend(benchmark(w, groups, seed))
        (OUT / "metrics.json").write_text(json.dumps(report, indent=2)+"\n")
        print(seed, "complete", flush=True)


if __name__ == "__main__":
    main()
