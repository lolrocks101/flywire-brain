"""Build the finite retinal stimulus / motor spike dictionary for the arena."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.anatomy import populations, ports
from experiments.stage15 import load_graph, rewire
from experiments.stage17 import Fly, calibrate, stream

OUT = Path("results/stages18-20")
SEEDS = (101, 113, 127, 139, 151)


def flashes():
    # Three bearing bits, blocked ray, food contact. Contact has its own symbol.
    return ((torch.arange(17)[:, None] >> torch.arange(5)) & 1).float()*2-1


def responses(w, groups, seed, device="cuda"):
    inputs, outputs = ports(groups, w.shape[0], seed)
    eye, motor = inputs["Visual"], outputs["Motor"]
    route, depth, scale = calibrate(w, eye)
    net = Fly(route, 1, seed, device=device)
    pool = np.setdiff1d(np.flatnonzero(depth > 0), motor)
    lost = np.random.default_rng(seed+18).choice(pool, len(pool)//10, replace=False)
    x = flashes().to(device)
    def read(lesion):
        # Each prefix yields the spikes aligned to its last flash. This is causal
        # on a graph whose edges advance exactly one delay layer.
        return torch.cat([stream(net, x[:, :i], eye, motor, depth, scale, lesion=lesion)
                          for i in range(1, 6)], 1).cpu()
    return read(None), read(torch.as_tensor(lost, device=device)), route.nnz


def main():
    raw = Path("data/raw")
    w, hashes, ids = load_graph(raw, include_ids=True)
    path = raw/"classification.csv.gz"
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    groups = populations(pd.read_csv(path), ids)
    OUT.mkdir(parents=True, exist_ok=True)
    info = dict(hashes=hashes, neurons=len(ids), edges=w.nnz, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, conditions=[])
    arrays = {}
    for seed in SEEDS:
        for name in ("FlyWire", "Rewired"):
            graph = w if name == "FlyWire" else rewire(w, seed, True)
            clean, damaged, edges = responses(graph, groups, seed)
            for suffix, z in [("", clean), ("_damage", damaged)]:
                key = f"{name}_{seed}{suffix}"
                arrays[key] = z.numpy().astype(np.uint8)
                info["conditions"].append(dict(key=key, edges=edges, unique=len(z.unique(dim=0)),
                                                mean_spikes=z.sum(1).mean().item()))
            print(seed, name, info["conditions"][-2:], flush=True)
    np.savez_compressed(OUT/"responses.npz", **arrays)
    (OUT/"graph.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    main()
