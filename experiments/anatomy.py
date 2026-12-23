"""Stage 16. Align FAFB annotations to graph indices and probe motor readouts."""
import numpy as np
import torch

from experiments.stage7 import batched_lif_step


def populations(table, roots):
    if not table["root_id"].is_unique:
        raise ValueError("Duplicate classification root_id")
    aligned = table.set_index("root_id").reindex(roots)
    photo = ((aligned.super_class == "sensory") & (aligned["class"] == "visual")
             & (aligned.sub_class == "photo_receptor"))
    masks = {side: photo & (aligned.side == side) for side in ("left", "right")}
    masks.update(descending=aligned.super_class == "descending",
                 motor=aligned.super_class == "motor")
    return {k: np.flatnonzero(mask.fillna(False)) for k, mask in masks.items()}


def ports(groups, n, seed, per_side=512, outputs=1024):
    rng = np.random.default_rng(seed)
    visual = np.concatenate([rng.choice(groups[k], per_side, replace=False)
                             for k in ("left", "right")])
    descending = rng.choice(groups["descending"], outputs, replace=False)
    exclude = np.concatenate(list(groups.values()))
    pool = np.setdiff1d(np.arange(n), exclude)
    control = rng.choice(pool, 2 * per_side + outputs, replace=False)
    return {"Random": control[:2*per_side], "Visual": visual}, {
        "Random": control[2*per_side:], "Descending": descending, "Motor": groups["motor"]}


def steer(logit):
    """Positive predicts the right-hand cue. Negative or zero predicts left."""
    return torch.where(logit > 0, 1, -1)


@torch.no_grad()
def observe(net, x, inputs, outputs, lesion=None, gain=1.0, tail=6):
    shape = (net.w.size(0), len(x))
    v = x.new_zeros(shape)
    spikes = torch.zeros_like(v)
    ref = torch.zeros(shape, device=x.device, dtype=torch.int32)
    side = torch.arange(len(inputs), device=x.device)[:, None] >= len(inputs)//2
    for t in range(x.size(1)*3 + tail):
        current = torch.sparse.mm(net.w, spikes) * gain
        if t % 3 == 0 and t // 3 < x.size(1):
            current[inputs] += 100.0 * (side == (x[:, t//3] > 0))
        v, ref, spikes = batched_lif_step(v, ref, current, net.params)
        if lesion is not None:
            v[lesion] = 0
            spikes[lesion] = 0
            ref[lesion] = 0
    return {k: v[indices].T.contiguous() for k, indices in outputs.items()}
