"""Replay Stage 9 checkpoints with matched refits of the frozen decoder."""
import json
from pathlib import Path

import torch

from experiments.stage9 import (FIT, LENGTHS, MODES, SEEDS, TRAIN, encode,
                                fit_heads, load_graph, make_network, predict,
                                restore, targets, trials)


def evaluate(net, memory, original, seed):
    x = trials(seed).cuda()
    y = torch.stack([targets(x, length) for length in LENGTHS])
    calibration = encode(net, memory, x[:FIT])
    refit = fit_heads(calibration, y[:, :FIT], seed)
    test = encode(net, memory, x[TRAIN:])
    results = {}
    for name, head in [("original", original), ("refit", refit)]:
        logits = predict(*head, test)
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid decoder output")
        results[name] = ((logits > 0) == y[:, TRAIN:]).float().mean(1).tolist()
    return results


def main():
    matrix, hashes = load_graph(Path("data/raw"))
    prior = json.loads(Path("results/stage9/stage9.json").read_text())
    if hashes != prior["hashes"]:
        raise ValueError("Stage 9 input hashes differ")
    rows = []
    for seed in SEEDS:
        net = make_network(matrix, seed)
        for mode in MODES:
            path = Path(f"checkpoints/stage9/{seed}-{mode}.pt")
            memory, head = restore(path, seed, hashes, "cuda")
            result = evaluate(net, memory, head, seed)
            old = next(r for r in prior["runs"] if r["seed"] == seed and r["mode"] == mode)
            result["matches_stage9"] = result["original"] == old["accuracy"]
            print(seed, mode, result, flush=True)
            rows.append(dict(seed=seed, mode=mode, **result))
    Path("results/stages10-14").mkdir(parents=True, exist_ok=True)
    Path("results/stages10-14/decoder.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
