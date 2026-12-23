"""Live foraging and motor activity viewer. Pass --train to watch learning."""
import argparse

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import torch

from environment.forage import ACTIONS, MOVES, SIDE, World
from experiments.stage18 import OUT, SEEDS
from experiments.stage19 import Trainer
from experiments.stage19_recovery import restore
from experiments.stage20 import BATCH, UPDATES


def frames(seed, training=False, episodes=12):
    agent = Trainer("FlyWire", seed, "cuda" if training else "cpu")
    if not training:
        restore(agent.policy, seed)
    with np.load(OUT/"responses.npz") as cache:
        spikes = cache[f"FlyWire_{seed}"]
    device = agent.codes.device
    returns = []
    for episode in range(UPDATES if training else episodes):
        if training:
            batch = World(BATCH, seed*1000+episode, "train", device)
            returns.append(agent.update(batch, episode).item())
        world = World(1, seed+800000+episode, "dense", device)
        trail = [world.pos[0].tolist()]
        state = None
        score = 0.
        while world.live.item():
            obs = world.obs.item()
            with torch.no_grad():
                logits, state = agent.policy(agent.codes[world.obs], state)
            action = logits[:, :4].argmax(1)
            score += world.step(action).item()
            trail.append(world.pos[0].tolist())
            if not training and not world.live.item():
                returns.append(score)
            yield (episode+1, world.walls[0].cpu().numpy().reshape(SIDE, SIDE),
                   world.food[0].tolist(), np.array(trail), MOVES[world.heading.item()],
                   ACTIONS[action.item()], world.energy.item(), spikes[obs].reshape(5, 110),
                   list(returns), score, world.collected.item())


def viewer(training):
    fig = plt.figure(figsize=(11, 5.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    arena, raster, chart = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])

    def draw(frame):
        ep, walls, food, trail, heading, action, energy, activity, values, score, ate = frame
        for ax in (arena, raster, chart):
            ax.clear()
        arena.imshow(walls, cmap="Blues", vmin=-.15, vmax=1.2, origin="lower")
        arena.plot(*food, marker="*", ms=21, color="#de7212", label="Food")
        arena.plot(*trail.T, lw=2, color="#008477")
        x, y = trail[-1]
        arena.plot(x, y, "o", ms=12, color="#008477")
        arena.arrow(x, y, .37*heading[0], .37*heading[1], width=.04, color="#192c47",
                    length_includes_head=True, head_width=.22)
        arena.set_title(f"Episode {ep}    /    {action}    /    Energy {energy:.1f}", loc="left")
        arena.set_xlabel(f"Reward {score:.2f}" + ("    •    Food collected" if ate else ""))
        raster.imshow(activity, aspect="auto", interpolation="nearest", cmap="GnBu")
        raster.set_title("Motor spikes for the last observation", loc="left")
        raster.set_ylabel("Flash")
        raster.set_xlabel("Motor neuron")
        chart.plot(range(1, len(values)+1), values, color="#008477", marker=".")
        chart.set_title("Mean training return" if training else "Completed episode return", loc="left")
        chart.set_xlabel("Training batch" if training else "Episode")
        chart.grid(alpha=.2)
    return fig, draw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    fig, draw = viewer(args.train)
    stream = frames(args.seed, args.train)
    if args.preview:
        for frame in stream:
            if frame[0] >= 6 and len(frame[3]) >= 6 and not np.array_equal(frame[3][-1], frame[2]):
                break
        draw(frame)
        fig.savefig(OUT/"arena.png", dpi=150)
    else:
        animation = FuncAnimation(fig, draw, frames=stream, interval=200,
                                  repeat=False, cache_frame_data=False)
        plt.show()


if __name__ == "__main__":
    main()
