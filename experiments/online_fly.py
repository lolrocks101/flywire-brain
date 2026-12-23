"""Persistent leaky spike dynamics on the causal layers from Stage 21."""
import numpy as np
import torch

from experiments.stage21 import read


class Circuit:
    def __init__(self, blocks, motor, device, seed):
        self.device = device
        self.size = len(motor)
        self.layers = []
        self.state = []
        self.damage = False
        rng = np.random.default_rng(seed)
        lookup = {cell: i for i, cell in enumerate(motor)}
        for rows, a in blocks:
            if not len(rows):
                continue
            def tensor(x):
                return torch.as_tensor(x, device=device)
            w = torch.sparse_csr_tensor(tensor(a.indptr), tensor(a.indices),
                                        tensor(a.data), size=a.shape, device=device)
            out = np.flatnonzero(np.isin(rows, motor))
            dest = np.array([lookup[r] for r in rows[out]], dtype=np.int64)
            post = np.repeat(np.arange(len(rows)), np.diff(a.indptr))
            edge = np.flatnonzero(np.isin(post, out))
            healthy = np.ones(len(rows), dtype=np.float32)
            pool = np.setdiff1d(np.arange(len(rows)), out)
            healthy[rng.choice(pool, len(pool)//10, replace=False)] = 0
            self.layers.append((w, tensor(out), tensor(dest), tensor(edge),
                                tensor(a.indices[edge]).long(), tensor(post[edge]),
                                tensor(healthy[:, None]), tensor(a.data[edge].copy())))
        self.clear()

    def clear(self):
        self.state = [None]*len(self.layers)
        self.elig = [None]*len(self.layers)

    @torch.no_grad()
    def forward(self, x, learn=False):
        # Population coding of fractional ray intensity by recruited receptors.
        threshold = (torch.arange(128, device=x.device)+.5)/128
        spikes = (x[..., None] >= threshold).float().flatten(1).T.contiguous()
        z = x.new_zeros(self.size*2, len(x))
        for i, (w, out, dest, edge, pre, post, mask, base) in enumerate(self.layers):
            v = torch.sparse.mm(w, spikes)
            if self.state[i] is not None:
                v += .65*self.state[i]
            if self.damage:
                v *= mask
            fire = (v >= 1).float()
            self.state[i] = v.clamp(-3, 1)*(1-fire)
            z[dest] = fire[out]
            z[dest+self.size] = self.state[i][out]
            if learn and len(edge):
                e = spikes[pre]*fire[post]
                self.elig[i] = e if self.elig[i] is None else .7*self.elig[i]+e
            spikes = fire
        return z.T

    @torch.no_grad()
    def reinforce(self, reward):
        for i, (w, _, _, edge, _, _, _, base) in enumerate(self.layers):
            if self.elig[i] is None:
                continue
            delta = (self.elig[i]*reward.clamp(-1, 1)).mean(1)
            gain = w.values()[edge]/base
            w.values()[edge] = base*(gain+.003*delta).clamp(.75, 1.25)

    def changed(self):
        return sum(int(((w.values()[idx]-base).abs() > 1e-6).sum())
                   for w, _, _, idx, _, _, _, base in self.layers)


def circuit(name, seed, device):
    return Circuit(*read(name, seed), device, seed)
