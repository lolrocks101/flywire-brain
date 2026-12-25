"""Run stages 25-33 on CUDA from the repository root."""
import json
import subprocess
import time
from pathlib import Path

import torch

from experiments.flight import Flight
from experiments.flight_brain import Actor, Echo, build, connectome, damage
from experiments.stage15 import rewire
from experiments.stage21 import SEEDS

OUT = Path("results/stages25-33")
BATCH, STEPS = 32, 48


def episode(brain, actor, seed, train=False, memory=True, blind=False, record=False):
    world = Flight(BATCH, seed, actor.weights.device, memory)
    brain.reset(BATCH)
    actor.reset(BATCH)
    total = torch.zeros(BATCH, 3, device=actor.weights.device)
    path = []
    for _ in range(STEPS):
        x, state = world.sense()
        response = brain(x*0 if blind else x)
        action = actor.act(response, state, train)
        reward = world.step(action)
        if train:
            actor.learn(reward)
        total += torch.stack([world.ate, world.hit, reward], 1)
        if record:
            path.append(torch.cat([world.pos[0], world.energy[:1], action[:1]]))
    if record:
        trajectory = dict(food=world.food[0].tolist(), rocks=world.rock[0].tolist(),
                          start=world.home[0].tolist(), steps=torch.stack(path).tolist())
        (OUT/"flight.json").write_text(json.dumps(trajectory, indent=2)+"\n")
    return torch.stack([(total[:, 0]>0).float(), total[:, 0], total[:, 1],
                        total[:, 2], (world.energy>0).float(), (world.visits>0).sum(1)], 1)


def evaluate(brain, actor, record=False, **kwargs):
    trials = torch.cat([episode(brain, actor, 50000+i, record=record and i == 0, **kwargs)
                        for i in range(4)])
    if not torch.isfinite(trials).all():
        raise ValueError("Invalid metrics")
    return dict(zip(("collection", "meals", "hits", "return", "survival", "voxels"),
                    trials.mean(0).tolist()))


def profile(brain, actor):
    # Poll board telemetry over a sustained interval, excluding process startup.
    proc = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw", "--id=0",
                             "--format=csv,noheader,nounits", "-lms", "100"],
                            stdout=subprocess.PIPE, text=True, creationflags=getattr(
                                subprocess, "CREATE_NO_WINDOW", 0))
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        count = 0
        while time.perf_counter()-start < 5:
            episode(brain, actor, 60000+count)
            torch.cuda.synchronize()
            count += 1
        elapsed = time.perf_counter()-start
    finally:
        proc.terminate()
        lines = proc.communicate()[0].splitlines()
    readings = [float(line) for line in lines[10:] if line.strip()]
    rate = count*BATCH*STEPS/elapsed
    watts = sum(readings)/len(readings)
    return dict(decisions_s=rate, seconds=elapsed, watts=watts,
                samples=len(readings), mj_per_decision=1000*watts/rate)


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    w, groups, hashes = connectome()
    report = dict(neurons=w.shape[0], edges=w.nnz, hashes=hashes, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, batch=BATCH, steps=STEPS, runs=[])
    for seed in SEEDS:
        for name in ("FlyWire", "Echo", "Rewired"):
            print(seed, name, flush=True)
            torch.manual_seed(seed)
            if name == "Echo":
                brain = Echo(512, "cuda")
            else:
                matrix = w if name == "FlyWire" else rewire(w, seed, True)
                brain = build(matrix, groups, seed, "cuda")
            actor = Actor("cuda")
            run = dict(seed=seed, model=name)
            run["before"] = evaluate(brain, actor)
            torch.manual_seed(seed)
            for i in range(32):
                episode(brain, actor, seed*100+i, train=True)
            if not torch.isfinite(actor.weights).all() or not torch.isfinite(brain.h).all():
                raise ValueError("Invalid training state")
            run["trained"] = evaluate(brain, actor, record=name == "FlyWire" and seed == SEEDS[0])
            print(run["trained"], flush=True)
            run["no_map"] = evaluate(brain, actor, memory=False)
            run["blind"] = evaluate(brain, actor, blind=True)
            run["profile"] = profile(brain, actor)
            if name == "FlyWire":
                torch.save(actor.weights, OUT/f"pilot_{seed}.pt")
                if seed == SEEDS[0]:
                    save_pilot(actor.weights, hashes, seed)
            run["disabled"] = damage(brain, seed)
            run["damaged"] = evaluate(brain, actor)
            for i in range(16):
                episode(brain, actor, seed*100+32+i, train=True)
            run["retrained"] = evaluate(brain, actor)
            report["runs"].append(run)
            (OUT/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
            print(run["profile"], run["retrained"], flush=True)


def save_pilot(weights, hashes, seed):
    pilot = dict(weights=weights.tolist(), hashes=hashes, seed=seed)
    (OUT/"pilot.json").write_text(json.dumps(pilot, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
