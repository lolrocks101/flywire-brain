"""Batched 2-D foraging with eight headings and isolated obstacles."""
import numpy as np
import torch

SIDE = 9
HORIZON = 24
MOVES = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
ACTIONS = ("forward", "left", "right", "stop")


class World:
    def __init__(self, count, seed, split="train", device="cpu"):
        rng = np.random.default_rng(seed)
        cells = np.arange(SIDE**2)
        sites = cells[(cells % SIDE % 2 == 1) & (cells // SIDE % 2 == 1)]
        n = 10 if split == "dense" else 6
        # Hold out an entire partition of six-obstacle layouts.
        selected = []
        while len(selected) < count:
            blocks = rng.random((count, len(sites))).argsort(1)[:, :n]
            reserved = ((1 << blocks).sum(1) % 5 == 0)
            selected.extend(blocks if split == "dense" else blocks[reserved == (split == "test")])
        masks = np.zeros((count, SIDE**2), dtype=bool)
        masks[np.arange(count)[:, None], sites[np.array(selected[:count])]] = True
        start, goal = (rng.random(masks.shape)+masks).argsort(1)[:, :2].T
        def xy(index):
            return torch.tensor(np.stack([index % SIDE, index // SIDE], 1), device=device)
        self.pos, self.food = xy(start), xy(goal)
        self.heading = torch.tensor(rng.integers(8, size=count), device=device)
        self.walls = torch.tensor(masks, device=device)
        self.ids = torch.arange(count, device=device)
        self.moves = torch.tensor(MOVES, device=device)
        self.energy = torch.full((count,), 26., device=device)
        self.collected = torch.zeros(count, dtype=torch.bool, device=device)
        self.hits = torch.zeros_like(self.heading)
        self.steps = torch.zeros_like(self.heading)
        self.scan()

    def scan(self):
        delta = self.food-self.pos
        angle = torch.atan2(delta[:, 1].float(), delta[:, 0].float())
        self.bearing = ((angle * (4/torch.pi)).round().long()-self.heading) % 8
        self.distance = delta.float().norm(dim=1)
        self.ahead = self.pos+self.moves[self.heading]
        x, y = self.ahead.clamp(0, SIDE-1).T
        self.blocked = (self.ahead != self.ahead.clamp(0, SIDE-1)).any(1) | self.walls[self.ids, y*SIDE+x]
        self.obs = torch.where(self.distance == 0, 16, self.bearing+8*self.blocked)
        self.live = ~self.collected & (self.energy > 0) & (self.steps < HORIZON)

    def step(self, action):
        live = self.live
        walk = live & (action == 0)
        collision = walk & self.blocked
        eat = live & (action == 3) & (self.distance == 0)
        before = self.distance
        error = torch.minimum(self.bearing, 8-self.bearing)
        self.pos = torch.where((walk & ~collision)[:, None], self.ahead, self.pos)
        turn = ((action == 1).long() - (action == 2).long()) * live
        self.heading = (self.heading+turn) % 8
        self.hits += collision
        self.steps += live
        cost = live.float()+.25*walk
        self.energy = (self.energy-cost+12*eat).clamp_min(0)
        self.collected |= eat
        self.scan()
        alignment = (error-torch.minimum(self.bearing, 8-self.bearing))*(turn != 0)*(before > 0)
        return before-self.distance + .25*alignment + 6*eat - collision.float() - .08*cost
