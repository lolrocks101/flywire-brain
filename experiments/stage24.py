"""Two independent neural agents sharing two limited food sources."""
import json

from experiments.stage21 import OUT, SEEDS
from experiments.stage23 import Agent, TRAIN, episode, test


def pair(seed, mode):
    agents = [Agent("FlyWire", seed, team=True, init=seed+i*997) for i in range(2)]
    for step in range(TRAIN*2):
        episode(agents, seed*1000+step, step % 2, True, mode)
    conditions = ("team", "muted", "shuffle") if mode == "team" else (mode,)
    return [dict(seed=seed, mode=m, **test(agents, True, m)) for m in conditions]


if __name__ == "__main__":
    rows = []
    for seed in SEEDS:
        for mode in ("team", "compete"):
            results = pair(seed, mode)
            rows.extend(results)
            print(seed, [(r["mode"], round(r["both_food"], 3)) for r in results], flush=True)
            (OUT/"pairs.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
