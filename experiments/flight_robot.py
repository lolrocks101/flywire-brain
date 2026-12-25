"""Stage 33. Deploy the saved pilot in a fresh simulated world."""
import argparse
import json

import torch

from experiments.flight import Flight
from experiments.flight_brain import Actor, build, connectome
from experiments.flight_bench import OUT, STEPS


@torch.no_grad()
def fly(seed, device, show):
    pilot = json.loads((OUT/"pilot.json").read_text())
    matrix, groups, hashes = connectome()
    if hashes != pilot["hashes"]:
        raise ValueError("The pilot requires the same FlyWire inputs as training")
    brain = build(matrix, groups, pilot["seed"], device)
    brain.reset(1)
    actor = Actor(device)
    actor.weights.copy_(torch.tensor(pilot["weights"]))
    world = Flight(1, seed, device)
    path = [world.pos[0].tolist()]
    if show:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(projection="3d")
        ax.set(xlim=(-5, 5), ylim=(-5, 5), zlim=(-5, 5), xlabel="x", ylabel="y", zlabel="z")
        ax.set_box_aspect((1, 1, 1))
        ax.scatter(*world.rock[0].cpu().T, color="slategray", s=150, label="Obstacle")
        food = ax.scatter(*world.food[0].cpu().T, color="green", s=85, label="Food")
        line, = ax.plot([], [], [], lw=2, color="teal")
        robot, = ax.plot([], [], [], "o", color="darkorange", label="Robot")
        ax.legend()
    meals = hits = 0
    for step in range(STEPS):
        sensory, state = world.sense()
        action = actor.act(brain(sensory), state, False)
        world.step(action)
        meals += int(world.ate.item())
        hits += int(world.hit.item())
        path.append(world.pos[0].tolist())
        if show:
            if not plt.fignum_exists(fig.number):
                break
            food.set_color(["gray" if c else "green" for c in world.cool[0].tolist()])
            line.set_data_3d(*zip(*path))
            robot.set_data_3d(*zip(path[-1]))
            ax.set_title(f"Step {step+1}    Meals {meals}    Energy {world.energy.item():.2f}")
            plt.pause(.12)
        if world.energy.item() == 0:
            break
    print(dict(world=seed, steps=len(path)-1, meals=meals, hits=hits, energy=world.energy.item()))
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--world", type=int, default=777)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    fly(args.world, args.device, not args.headless)
