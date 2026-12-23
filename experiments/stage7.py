"""Stage 7: matched temporal tasks on CUDA. Run from the repository root."""
import argparse
import ctypes as ct
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from brain.neuron import LIFParams
from connectome.full_nt_connectome import FullFAFBNTConnectome
from experiments.full_brain_learning_benchmark import batched_lif_step

TASKS = ["first_bit", "endpoint_xor", "majority"]
MODELS = ["FlyWire", "FlyWire-100", "Rewired", "ESN", "MLP", "LSTM", "Transformer"]
WIDTH = 128
LENGTH = 9
SEEDS = [17, 29, 43]


def dataset(seed):
    """Eight joint label strata. Reserve 8 train and 8 test strings per stratum."""
    rng = np.random.default_rng(seed)
    bits = (np.arange(2**LENGTH)[:, None] >> np.arange(LENGTH)) & 1
    labels = np.stack([bits[:, 0], bits[:, 0] ^ bits[:, -1],
                       bits.sum(1) > LENGTH // 2], axis=1)
    strata = labels @ [4, 2, 1]
    ids = np.stack([rng.permutation(np.flatnonzero(strata == i))[:16]
                    for i in range(8)]).T.flatten()
    x = bits[ids].copy()
    noisy = x[64:] ^ (rng.random(x[64:].shape) < 0.10)
    return (torch.tensor(np.vstack([x, noisy]) * 2 - 1, dtype=torch.float32),
            torch.tensor(labels[ids], dtype=torch.float32))


def load_graph(raw, *, include_ids=False):
    paths = [raw / name for name in ("connections_princeton.csv.gz",
                                      "consolidated_cell_types.csv.gz")]
    graph = FullFAFBNTConnectome(*paths)
    graph.build()
    m = graph.matrices
    # Project's fast-current convention. Modulatory channels omitted.
    w = (m["ACH"].astype(np.float32) + m["GLUT"] - m["GABA"]).tocsr()
    w.eliminate_zeros()
    w.sort_indices()
    if w.shape != (139144, 139144) or not np.isfinite(w.data).all():
        raise ValueError("Expected the full FAFB v783 population")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if include_ids:
        return w, hashes, graph.neuron_ids
    return w, hashes


class Fly(nn.Module):
    """Columns are independent samples or 100 coupled replicas of one sample."""
    def __init__(self, matrix, copies, seed, rewire=False, device="cuda"):
        super().__init__()
        self.copies = copies
        self.params = LIFParams()
        n = matrix.shape[0]
        if rewire:
            # Permute destination rows only. Preserve row-size distribution,
            # all outgoing degrees and weights, but break source-target identity.
            matrix = matrix[np.random.default_rng(seed + 1000).permutation(n)]
        # Empty NumPy arrays can carry stride 0, which fails CSR validation.
        columns = (torch.tensor(matrix.indices, dtype=torch.int32) if matrix.nnz
                   else torch.empty(0, dtype=torch.int32))
        self.w = torch.sparse_csr_tensor(
            torch.tensor(matrix.indptr, dtype=torch.int32),
            columns,
            torch.tensor(matrix.data, dtype=torch.float32) * 0.1,
            size=matrix.shape, check_invariants=True).to(device)
        gen = torch.Generator().manual_seed(seed)
        self.ports = torch.randperm(n, generator=gen)[:1024].to(device)
        # Each brain receives a fixed balanced binary code. Brain 0 matches
        # the single-brain control. No task labels enter the dynamics.
        self.code = torch.stack([torch.randperm(1024, generator=gen) % 2
                                 for _ in range(copies)], 1).float().to(device) * 2 - 1

    def forward(self, x):
        if self.copies > 1 and len(x) > 1:
            return torch.cat([self.forward(row[None]) for row in x])
        shape = (self.w.size(0), self.copies * len(x))
        v = x.new_zeros(shape)
        ref = torch.zeros(shape, dtype=torch.int32, device=x.device)
        spikes = torch.zeros_like(v)
        for symbol in x.T:
            drive = (1 + self.code * symbol) * 50
            for tick in range(self.params.refractory_steps + 1):
                current = torch.sparse.mm(self.w, spikes)
                if self.copies > 1:
                    current[self.ports] += 20 * spikes[self.ports].roll(1, dims=1)
                if tick == 0:
                    current[self.ports] += drive
                v, ref, spikes = batched_lif_step(v, ref, current, self.params)
        # Pool the final population voltage into 128 fixed groups. Same
        # readout size regardless of the number of interconnected replicas.
        features = nn.functional.pad(v, (0, 0, 0, -v.size(0) % WIDTH))
        features = features.view(WIDTH, -1, shape[1]).mean(1).T
        return features.mean(0, keepdim=True) if self.copies > 1 else features


class ESN(nn.Module):
    def __init__(self):
        super().__init__()
        w = torch.randn(WIDTH, WIDTH)
        self.register_buffer("w", w * (0.9 / torch.linalg.eigvals(w).abs().max()))
        self.register_buffer("drive", torch.randn(WIDTH) * 0.5)
        self.register_buffer("bias", torch.randn(WIDTH) * 0.1)

    def forward(self, x):
        h = x.new_zeros(len(x), WIDTH)
        for bit in x.T:
            h = torch.tanh(h @ self.w + bit[:, None] * self.drive + self.bias)
        return h


class Learned(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == "MLP":
            self.core = nn.Sequential(nn.Linear(LENGTH, WIDTH), nn.ReLU(),
                                      nn.Linear(WIDTH, WIDTH), nn.ReLU())
        elif name == "LSTM":
            self.core = nn.LSTM(1, WIDTH, batch_first=True)
        else:
            self.embed = nn.Linear(1, WIDTH)
            self.pos = nn.Parameter(torch.randn(LENGTH, WIDTH) * 0.2)
            self.core = nn.TransformerEncoderLayer(WIDTH, 4, 256, dropout=0.,
                                                   batch_first=True)

    def forward(self, x):
        if self.name == "MLP":
            return self.core(x)
        if self.name == "LSTM":
            return self.core(x.unsqueeze(-1))[0][:, -1]
        return self.core(self.embed(x.unsqueeze(-1)) + self.pos).mean(1)


class Energy:
    """Sample whole-device power, including idle draw and other GPU work."""
    def __init__(self):
        self.lib = ct.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
        self.handle = ct.c_void_p()
        if self.lib.nvmlInit_v2() or self.lib.nvmlDeviceGetHandleByIndex_v2(
                0, ct.byref(self.handle)):
            raise RuntimeError("NVML unavailable")

    def read(self):
        value = ct.c_uint()
        if self.lib.nvmlDeviceGetPowerUsage(self.handle, ct.byref(value)) or not value.value:
            raise RuntimeError("GPU power measurement unavailable")
        return value.value / 1000


def measure(predict, meter):
    with torch.no_grad():
        start = time.perf_counter()
        while time.perf_counter() - start < 1:
            predict()
            torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        stop = threading.Event()

        def sample():
            while not stop.wait(0.05):
                samples.append((time.perf_counter(), meter.read()))

        worker = threading.Thread(target=sample, daemon=True)
        samples.append((time.perf_counter(), meter.read()))
        worker.start()
        start = time.perf_counter()
        repeats = 0
        try:
            while True:
                predict()
                repeats += 1
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if elapsed >= 3:
                    break
        finally:
            stop.set()
            worker.join()
        samples.append((time.perf_counter(), meter.read()))
        times, watts = np.array(samples).T
        if np.diff(times).max() > 1:
            raise RuntimeError("GPU power sampling gap")
        mean_w = float(np.average((watts[1:] + watts[:-1]) / 2, weights=np.diff(times)))
        return dict(ms_per_sample=elapsed * 1000 / (64 * repeats),
                    mj_per_sample=mean_w * elapsed * 1000 / (64 * repeats),
                    mean_watts=mean_w, power_samples=len(times), batches=repeats,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20)


def evaluate(name, matrix, seed, meter):
    torch.manual_seed(seed)
    x, y = [a.cuda() for a in dataset(seed)]
    fixed = name in MODELS[:4]
    if name == "ESN":
        base = ESN().cuda()
    elif fixed:
        base = Fly(matrix, 100 if name == "FlyWire-100" else 1, seed, name == "Rewired")
    else:
        base = None
    # Cache only fixed, label-independent reservoir responses.
    features = base(x) if fixed else None
    result = {"model": name, "seed": seed}
    for count in (8, 64):
        torch.manual_seed(seed)
        core = base if fixed else Learned(name).cuda()
        head = nn.Linear(WIDTH, len(TASKS)).cuda()
        model = nn.Sequential(core, head)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        if fixed:
            train = features[:count]
            mean = train.mean(0)
            scale = train.std(0).clamp_min(1e-6)
            train = (train - mean) / scale
        for _ in range(150):
            opt.zero_grad(set_to_none=True)
            logits = head(train) if fixed else model(x[:count])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[:count])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            def encode(inputs):
                z = core(inputs)
                return (z - mean) / scale if fixed else z

            def score(z):
                pred = head(z)
                if not torch.isfinite(pred).all():
                    raise ValueError("Nonfinite predictions")
                return ((pred > 0) == y[64:]).float().mean(0).tolist()

            z = (features[64:] - mean) / scale if fixed else encode(x[64:])
            clean = z[:64]
            result["few" if count == 8 else "clean"] = score(clean)
            if count == 64:
                result["noisy"] = score(z[64:])
                mask = torch.ones(WIDTH, device=x.device)
                mask[torch.randperm(WIDTH, generator=torch.Generator().manual_seed(seed))[:26]] = 0
                result["damage"] = score(clean * mask)
                result["trainable"] = sum(p.numel() for p in model.parameters())
                result.update(measure(lambda: head(encode(x[64:128])), meter))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/stage7.json"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Run with one NVIDIA GPU and NVML power support")
    meter = Energy()
    matrix, hashes = load_graph(args.raw)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, inputs=hashes, edges=matrix.nnz,
                  tasks=TASKS, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for name in MODELS:
            print("Running", name, seed, flush=True)
            start = time.perf_counter()
            result = evaluate(name, matrix, seed, meter)
            result["run_seconds"] = time.perf_counter() - start
            print(result, flush=True)
            report["runs"].append(result)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
