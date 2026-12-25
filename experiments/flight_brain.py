"""Stages 25, 26, 28 and 31. Recurrent reservoirs and online reward learning."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.anatomy import populations
from experiments.stage7 import load_graph
from experiments.stage21 import receptors


def ports(groups, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([receptors(groups, seed),
                           rng.choice(groups["mechanosensory"], 128, replace=False),
                           rng.choice(groups["gustatory"], 128, replace=False)])


def connectome():
    raw = Path("data/raw")
    w, hashes, ids = load_graph(raw, include_ids=True)
    path = raw/"classification.csv.gz"
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    table = pd.read_csv(path)
    groups = populations(table, ids)
    index = table.set_index("root_id").reindex(ids)
    for side in ("left", "right"):
        groups["odor_"+side] = np.flatnonzero((index["class"] == "olfactory") & (index.side == side))
    for name in ("mechanosensory", "gustatory"):
        groups[name] = np.flatnonzero((index["class"] == name) & (index.super_class == "sensory"))
    return w, groups, hashes


class Reservoir:
    def __init__(self, matrix, eye, outputs, device):
        # Bound recurrent input, preserving relative incoming signed weights.
        norm = np.asarray(abs(matrix).sum(1)).ravel()
        w = matrix.multiply((1.4/np.maximum(norm, 1))[:, None]).tocsr()
        self.w = torch.sparse_csr_tensor(w.indptr, w.indices, w.data, size=w.shape,
                                         dtype=torch.float32, device=device, check_invariants=True)
        self.eye = torch.as_tensor(eye, device=device)
        self.outputs = torch.as_tensor(outputs, device=device)
        self.mask = torch.ones(len(norm), 1, device=device)

    def reset(self, batch):
        self.h = self.mask.new_zeros(len(self.mask), batch)

    def __call__(self, x):
        drive = x.T.repeat_interleave(128, dim=0)
        for _ in range(2):
            current = torch.sparse.mm(self.w, self.h)
            current[self.eye] += drive
            self.h = (.25*self.h + .75*current.tanh())*self.mask
        return self.h[self.outputs].T


class Echo:
    """Conventional dense echo-state network with the same readout width."""
    def __init__(self, width, device):
        self.w = torch.randn(width, width, device=device)*(.85/width**.5)
        self.encoder = torch.randn(20, width, device=device)*.3
        self.mask = torch.ones(width, 1, device=device)

    def reset(self, batch):
        self.h = self.mask.new_zeros(batch, len(self.mask))

    def __call__(self, x):
        for _ in range(2):
            self.h = (.25*self.h+.75*(x@self.encoder+self.h@self.w).tanh())*self.mask.T
        return self.h


def build(matrix, groups, seed, device):
    eye = ports(groups, seed)
    # Select sensory relay cells without behavioral labels.
    magnitude = np.asarray(abs(matrix[:, eye]).sum(1)).ravel()
    magnitude[np.concatenate([eye, groups["descending"]])] = 0
    relay = magnitude.argsort()[-384:]
    output = np.r_[relay, np.random.default_rng(seed).choice(groups["descending"], 128, replace=False)]
    return Reservoir(matrix, eye, output, device)


def damage(brain, seed):
    pool = np.arange(len(brain.mask))
    if isinstance(brain, Reservoir):
        pool = np.setdiff1d(pool, brain.eye.cpu().numpy())
    disabled = np.random.default_rng(seed).choice(pool, len(pool)//10, replace=False)
    brain.mask[disabled] = 0
    return len(disabled)


class Actor:
    def __init__(self, device):
        self.weights = torch.zeros(525, 6, device=device)
        self.baseline = 0.

    def reset(self, batch):
        self.trace = self.weights.new_zeros(batch, *self.weights.shape)

    def act(self, response, state, sample):
        features = torch.cat([F.normalize(response, dim=1)*3, state,
                              torch.ones_like(state[:, :1])], 1)
        logits = features@self.weights
        if not sample:
            return logits.argmax(1)
        p = logits.softmax(1)
        action = (logits-torch.empty_like(p).exponential_().log()).argmax(1)
        score = (
            (action[:, None] == torch.arange(6, device=p.device)).float()-p)
        self.trace.mul_(.75).add_(features[:, :, None]*score[:, None])
        return action

    def learn(self, reward):
        dopamine = reward-self.baseline
        self.baseline = self.baseline + .05*dopamine.mean()
        self.weights.add_((self.trace*dopamine[:, None, None]).mean(0), alpha=.12)
