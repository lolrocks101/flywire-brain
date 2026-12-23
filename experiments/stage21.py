"""Online, delay-layer propagation and local synaptic updates on FlyWire."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from experiments.anatomy import populations
from experiments.stage15 import load_graph, rewire

OUT = Path("results/stages21-24")
SEEDS = (101, 113, 127)
CHANNELS = 18


def anatomy():
    raw = Path("data/raw")
    w, hashes, ids = load_graph(raw, include_ids=True)
    path = raw/"classification.csv.gz"
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    table = pd.read_csv(path)
    groups = populations(table, ids)
    index = table.set_index("root_id").reindex(ids)
    for side in ("left", "right"):
        groups["odor_"+side] = np.flatnonzero((index["class"] == "olfactory") & (index.side == side))
    return w, groups, hashes


def receptors(groups, seed):
    rng = np.random.default_rng(seed)
    pools = {k: list(rng.permutation(v)) for k, v in groups.items()}
    indices = []
    for channel in range(CHANNELS):
        ray = channel % 5 - 2 if channel < 15 else channel-16
        prefix = "" if channel < 15 else "odor_"
        for side, count in (("left", 128 if ray > 0 else 64 if ray == 0 else 0),
                            ("right", 128 if ray < 0 else 64 if ray == 0 else 0)):
            indices.extend(pools[prefix+side].pop() for _ in range(count))
    return np.array(indices)


def layers(w, eye, motor):
    # Calibrate first response to isolated receptor groups, without labels.
    pulse = np.zeros((w.shape[0], CHANNELS), dtype=np.float32)
    pulse[eye, np.arange(len(eye))//128] = 1
    depth = np.full(len(pulse), -1)
    depth[eye] = 0
    gain = np.ones(len(depth), dtype=np.float32)
    for d in range(1, 9):
        z = w @ pulse
        peak = z.max(1)
        reached = (depth == -1) & (peak > 0)
        depth[reached] = d
        gain[reached] = 1.25/peak[reached]
        pulse = (reached[:, None] & (z >= .8*peak[:, None])).astype(np.float32)
    # Remove cells with no causal path to any sampled output.
    keep = np.zeros(len(depth), dtype=bool)
    keep[motor] = True
    blocks = []
    for d in range(8, 0, -1):
        rows = np.flatnonzero(keep & (depth == d))
        src = w[rows].indices
        keep[src[depth[src] == d-1]] = True
        cols = eye if d == 1 else np.flatnonzero(keep & (depth == d-1))
        a = w[rows][:, cols].multiply(gain[rows, None]).tocsr()
        a.sort_indices()
        blocks.append((rows, a))
    return blocks[::-1]


def build():
    w, groups, hashes = anatomy()
    OUT.mkdir(exist_ok=True, parents=True)
    meta = dict(hashes=hashes, neurons=len(w.indptr)-1, edges=w.nnz,
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, graphs={})
    for seed in SEEDS:
        for name in ("FlyWire", "Rewired"):
            graph = w if name == "FlyWire" else rewire(w, seed, True)
            blocks = layers(graph, receptors(groups, seed), groups["motor"])
            key = f"{name}_{seed}"
            arrays = {"motor": groups["motor"]}
            for i, (rows, a) in enumerate(blocks):
                arrays.update({f"{i}_{k}": v for k, v in dict(rows=rows, data=a.data,
                              indices=a.indices, indptr=a.indptr, shape=a.shape).items()})
            np.savez_compressed(OUT/f"{key}.npz", **arrays)
            meta["graphs"][key] = [dict(n=len(r), edges=a.nnz) for r, a in blocks]
            print(key, [(len(r), a.nnz) for r, a in blocks], flush=True)
    (OUT/"graph.json").write_text(json.dumps(meta, indent=2)+"\n")


def read(name, seed):
    with np.load(OUT/f"{name}_{seed}.npz") as data:
        blocks = []
        for i in range(8):
            a = sp.csr_matrix(tuple(data[f"{i}_{k}"] for k in ("data", "indices", "indptr")),
                              shape=tuple(data[f"{i}_shape"]))
            blocks.append((data[f"{i}_rows"], a))
        return blocks, data["motor"]


if __name__ == "__main__":
    build()
