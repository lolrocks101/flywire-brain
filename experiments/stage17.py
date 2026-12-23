"""Latency-aligned visual steering over existing signed FlyWire edges."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from experiments.anatomy import observe, populations, ports, steer
from experiments.stage7 import Fly, batched_lif_step, load_graph
from experiments.stage15 import SEEDS, data
from experiments.stage16 import lane

OUT = Path("results/stage17")
HOPS = 8


def calibrate(w, inputs, hops=HOPS, disabled=None):
    """First positive response to either isolated half-field. No task targets."""
    depth = np.full(w.shape[0], -1, dtype=np.int32)
    depth[inputs] = 0
    if disabled is not None:
        depth[disabled] = -2
    pulse = np.zeros((len(depth), 2), dtype=np.float32)
    pulse[inputs, np.arange(len(inputs)) // (len(inputs)//2)] = 1
    scale = np.ones(len(depth), dtype=np.float32)
    for hop in range(1, hops+1):
        current = w @ pulse
        peak = current.max(axis=1)
        reached = (depth == -1) & (peak > 0)
        depth[reached] = hop
        # Fly uses 0.1 * w and dt/tau = 0.05. Set threshold at 80% of peak.
        scale[reached] = 1 / (.1 * .05 * .8 * peak[reached])
        pulse = (reached[:, None] & (current >= .8*peak[:, None])).astype(np.float32)
    edges = w.tocoo()
    keep = (depth[edges.col] >= 0) & (depth[edges.row] == depth[edges.col]+1)
    route = sp.csr_matrix((edges.data[keep], (edges.row[keep], edges.col[keep])), w.shape)
    return route, depth, scale


@torch.no_grad()
def stream(net, x, inputs, outputs, depth, scale, *, dropout=0., seed=0, lesion=None):
    """Run a continuous flash train. Sample output spikes at calibrated delays."""
    device = x.device
    gen = torch.Generator(device=device).manual_seed(seed)
    idx = torch.as_tensor(inputs, device=device)
    side = torch.arange(len(idx), device=device)[:, None] >= len(idx)//2
    out = torch.as_tensor(outputs, device=device)
    delay = torch.as_tensor(depth[outputs], device=device)
    factor = torch.as_tensor(scale, device=device)[:, None]
    v = x.new_zeros(len(depth), len(x))
    spikes = torch.zeros_like(v)
    ref = torch.zeros_like(v, dtype=torch.int32)
    final = x.new_zeros(len(out), len(x))
    last = 3*(x.size(1)-1)
    for tick in range(last+HOPS+1):
        current = torch.sparse.mm(net.w, spikes)*factor
        if tick <= last and tick % 3 == 0:
            drive = side == (x[:, tick//3] > 0)
            if dropout:
                drive &= torch.rand(drive.shape, device=device, generator=gen) >= dropout
            current[idx] += 100. * drive
        v, ref, spikes = batched_lif_step(v, ref, current, net.params)
        if lesion is not None:
            spikes[lesion] = 0
            v[lesion] = 0
            ref[lesion] = 0
        if tick > last:
            final += spikes[out] * (delay == tick-last)[:, None]
    return final.T.contiguous()


def decode(features, seed):
    """Ridge classifier in the dual, fit once on clean training responses."""
    train = features[:64]
    center = train.mean(0)
    std = train.std(0).clamp_min(1e-5)
    a = (train-center)/std
    b = (features[64:]-center)/std
    x = data(seed)[0].to(a.device)
    dual = torch.linalg.solve(a @ a.T + torch.eye(64, device=a.device), x[:64, -1])
    logits = b @ (a.T @ dual)
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid command scores")
    actions = steer(logits).cpu().numpy()
    signs = x[64:128, -1].cpu().numpy()
    result = dict(variable=int((features[64:128].std(0) > 1e-6).sum()),
                  actions=actions[:64].tolist(), **lane(actions[:64], signs, seed))
    targets = [signs, signs, x[192:, -1].cpu().numpy()]
    for key, target, pred in zip(("cue", "noise", "shift"), targets, np.split(actions, len(actions)//64)):
        result[key] = float(np.mean(pred == target))
    return result


def benchmark(w, groups, seed):
    x = data(seed)[0].cuda()
    sources, dest = ports(groups, w.shape[0], seed)
    inputs = sources["Visual"]
    outputs = np.concatenate([dest["Descending"], dest["Motor"]])
    route, depth, scale = calibrate(w, inputs)
    full = Fly(w, 1, seed)
    routed = Fly(route, 1, seed)
    rng = np.random.default_rng(seed+17)
    internal = np.setdiff1d(np.flatnonzero(depth > 0), outputs)
    lesion = torch.as_tensor(rng.choice(internal, len(internal)//10, replace=False), device=x.device)
    rows = []
    def record(name, z):
        for dest_name, s in [("Descending", slice(0, 1024)), ("Motor", slice(1024, None))]:
            rows.append(dict(seed=seed, method=name, dest=dest_name,
                             **decode(z[:, s], seed)))

    baseline = torch.cat([observe(full, batch, inputs, {"all": outputs})["all"]
                          for batch in x.split(64)])
    record("Original", baseline)
    for name, net, factor in [("Timing", full, np.ones_like(scale)),
                              ("Routing", routed, np.ones_like(scale)),
                              ("Scaling", full, scale), ("Combined", routed, scale)]:
        z = torch.cat([stream(net, batch, inputs, outputs, depth, factor)
                       for batch in x.split(64)])
        record(name, z)
        if name == "Combined":
            clean_train = z[:64]
    for name, options in [("Dropout", dict(dropout=.2)), ("Lesion", dict(lesion=lesion)),
                          ("Relay cut", dict(lesion=torch.as_tensor(np.flatnonzero(depth == 1),
                                                                   device=x.device))),
                          ("Cut", dict(dropout=1.))]:
        test = stream(routed, x[64:128], inputs, outputs, depth, scale, seed=seed, **options)
        record(name, torch.cat([clean_train, test]))
    # Known damage: keep the identical lesion and refit on the original calibration set.
    damaged = [stream(routed, batch, inputs, outputs, depth, scale, lesion=lesion)
               for batch in x[:128].split(64)]
    record("Refit", torch.cat(damaged))
    bypass, delays, gains = calibrate(w, inputs, disabled=lesion.cpu().numpy())
    repaired = Fly(bypass, 1, seed)
    record("Recalibrated", torch.cat([
        stream(repaired, batch, inputs, outputs, delays, gains, lesion=lesion)
        for batch in x[:128].split(64)]))
    info = dict(seed=seed, edges=route.nnz, reached=int((depth >= 0).sum()),
                motor_by_hop=[int((depth[dest["Motor"]] == t).sum()) for t in range(1, HOPS+1)])
    return rows, info


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the full benchmark")
    raw = Path("data/raw")
    w, hashes, ids = load_graph(raw, include_ids=True)
    path = raw/"classification.csv.gz"
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    groups = populations(pd.read_csv(path), ids)
    report = dict(hashes=hashes, neurons=len(ids), edges=w.nnz, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda, runs=[], topology=[])
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        rows, topology = benchmark(w, groups, seed)
        report["runs"].extend(rows)
        report["topology"].append(topology)
        print(seed, [(r["method"], r["variable"], r["cue"]) for r in rows if r["dest"] == "Motor"],
              flush=True)
        (OUT/"metrics.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
