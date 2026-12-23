"""Closed-loop lane steering from held-out, side-specific flash sequences."""
import json
import numpy as np

from experiments.stage15 import OUT, SEEDS, data


def lane(actions, signs, seed):
    """Start four steps from the goal, simulate 12 moves and stop on contact."""
    rng = np.random.default_rng(seed)
    pos = np.tile([-4, 4], 256)
    steps = np.zeros(len(pos))
    for _ in range(12):
        # Replay a held-out sensory observation with the requested final flash.
        left = rng.choice(actions[signs < 0], len(pos))
        right = rng.choice(actions[signs > 0], len(pos))
        live = pos != 0
        steps += live
        pos += live * np.where(pos < 0, right, left)
    return dict(success=float(np.mean(pos == 0)), mean_steps=float(steps.mean()))


def main():
    runs = json.loads((OUT / "metrics.json").read_text())["runs"]
    rows = []
    for seed in SEEDS:
        signs = data(seed)[0][64:128, -1].numpy()
        trials = [r for r in runs if r["model"] == "FAFB" and r["seed"] == seed]
        if len(trials) != 12:
            raise ValueError("Incomplete Stage 15 run")
        for trial in trials:
            actions = np.asarray(trial["actions"])
            accuracy = float(np.mean(actions == signs))
            if actions.shape != signs.shape or accuracy != trial["clean"][3]:
                raise ValueError("Stage 15 action mismatch")
            rows.append(dict(seed=seed, gain=trial["gain"], source=trial["source"],
                             dest=trial["dest"], cue_accuracy=accuracy,
                             **lane(actions, signs, seed)))
        rng = np.random.default_rng(seed)
        for name, actions in [("Oracle", signs.astype(int)),
                              ("Random", rng.choice([-1, 1], len(signs)))]:
            rows.append(dict(seed=seed, source=name, dest=name, gain=0,
                             **lane(actions, signs, seed)))
        print(seed, "lane complete", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "steering.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
