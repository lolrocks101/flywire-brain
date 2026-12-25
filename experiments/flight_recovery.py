"""Stage 31 follow-up. Match extra practice across intact and damaged brains."""
import json

import torch

from experiments.flight_bench import OUT, episode, evaluate
from experiments.flight_brain import Actor, build, connectome, damage
from experiments.stage21 import SEEDS


@torch.no_grad()
def main():
    matrix, groups, hashes = connectome()
    if hashes != json.loads((OUT/"metrics.json").read_text())["hashes"]:
        raise ValueError("Benchmark inputs changed")
    results = []
    for seed in SEEDS:
        brain = build(matrix, groups, seed, "cuda")
        for condition in ("intact", "random", "relay"):
            brain.mask.fill_(1)
            if condition == "random":
                damage(brain, seed)
            elif condition == "relay":
                brain.mask[brain.outputs[:384]] = 0
            actor = Actor("cuda")
            actor.weights.copy_(torch.load(OUT/f"pilot_{seed}.pt", weights_only=True))
            before = evaluate(brain, actor)
            torch.manual_seed(9000+seed)
            for i in range(16):
                episode(brain, actor, seed*100+32+i, train=True)
            after = evaluate(brain, actor)
            print(seed, condition, before["collection"], after["collection"], flush=True)
            results.append(dict(seed=seed, condition=condition, before=before, after=after))
    (OUT/"recovery.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
