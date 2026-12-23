"""Occluded ray vision, odor sampling, shared food and moving hazards."""
import numpy as np
from environment.forage import MOVES

DIR = np.array(MOVES)
SIDE = 9


def same(a, b):
    return (a == b).all(-1)


class Wild:
    def __init__(self, seed, count, dense=False, agents=1):
        self.rng = np.random.default_rng(seed)
        self.n = count
        self.agents = agents
        cells = np.arange(SIDE**2)
        sites = cells[(cells % SIDE % 2 == 1) & (cells//SIDE % 2 == 1)]
        walls = self.rng.random((count, len(sites))).argsort(1)[:, :10 if dense else 4]
        self.wall = np.zeros((count, SIDE**2), bool)
        self.wall[np.arange(count)[:, None], sites[walls]] = True
        index = (self.rng.random(self.wall.shape)+self.wall).argsort(1)
        xy = np.stack([index % SIDE, index//SIDE], -1)
        self.food = xy[:, :2].copy()
        self.rock = xy[:, 2].copy()
        self.enemy = xy[:, 3].copy()
        self.pos = xy[:, 4:4+agents].copy()
        self.heading = self.rng.integers(8, size=(count, agents))
        self.available = np.ones((count, 2), bool)
        self.alive = np.ones((count, agents), bool)
        self.eaten = np.zeros((count, agents), int)
        self.hits = np.zeros((count, agents), int)
        self.t = 0
        self.hidden = self.sense()[..., 5:10].sum(-1) == 0

    def blocked(self, points):
        x, y = np.moveaxis(points, -1, 0)
        ids = np.arange(self.n).reshape((-1,)+(1,)*(x.ndim-1))
        return ((points < 0) | (points >= SIDE)).any(-1) | self.wall[ids, (y*SIDE+x).clip(0, SIDE**2-1)]

    def distance(self, points):
        dist = np.linalg.norm(points[..., None, :]-self.food[:, None, None, :, :], axis=-1)
        return np.where(self.available[:, None, None], dist, 30.).min(-1)

    def sense(self):
        dirs = DIR[(self.heading[..., None]+np.arange(-2, 3)) % 8]
        rays = self.pos[:, :, None, None]+dirs[..., None, :]*np.arange(1, 4)[:, None]
        blocked = self.blocked(rays) | same(rays, self.rock[:, None, None, None])
        visible = blocked.cumsum(-1)-blocked == 0
        food = (same(rays[..., None, :], self.food[:, None, None, None]) &
                self.available[:, None, None, None]).any(-1)
        danger = same(rays, self.enemy[:, None, None, None])
        strength = visible/np.arange(1, 4)
        vision = [(v*strength).max(-1) for v in (blocked, food, danger)]
        # Three antenna samples of an idealized radial odor field.
        here = self.distance(self.pos[:, :, None])
        probes = self.distance(self.pos[:, :, None]+dirs[:, :, 1:4])
        odor = ((here-probes)*.5+.5).clip(0, 1)
        return np.concatenate([*vision, odor], -1).astype(np.float32)

    def step(self, actions):
        self.t += 1
        was = self.alive.copy()
        active = was & self.available.any(1)[:, None]
        before = self.distance(self.pos[:, :, None])[..., 0]
        walk = (actions == 0) & active
        self.heading = (self.heading+active*((actions == 1).astype(int)-(actions == 2))) % 8
        nxt = self.pos+DIR[self.heading]
        hit = walk & (self.blocked(nxt) | same(nxt, self.rock[:, None]))
        self.hits += hit
        self.pos += (walk & ~hit)[..., None]*DIR[self.heading]
        after = self.distance(self.pos[:, :, None])[..., 0]
        caught = same(self.pos, self.enemy[:, None])
        for item in range(2):
            claims = same(self.pos, self.food[:, item, None]) & active & self.available[:, item, None]
            priority = self.rng.random(claims.shape)
            won = claims & (np.arange(self.agents) == (claims*priority).argmax(1)[:, None])
            if item == 0:
                wins = won.astype(int)
            else:
                wins += won
            self.available[:, item] &= ~claims.any(1)
        self.eaten += wins
        rock = self.rock+DIR[self.rng.integers(8, size=self.n)]
        valid = ~(self.blocked(rock) | same(rock[:, None], self.pos).any(1) |
                  same(rock[:, None], self.food).any(1))
        self.rock[valid] = rock[valid]
        if self.t % 4 == 0:
            dist = np.linalg.norm(self.pos-self.enemy[:, None], axis=-1)+100*(~was)
            target = self.pos[np.arange(self.n), dist.argmin(1)]
            nxt = self.enemy+np.sign(target-self.enemy)
            valid = ~self.blocked(nxt) & ~same(nxt, self.rock)
            self.enemy[valid] = nxt[valid]
            caught |= same(self.pos, self.enemy[:, None])
        self.alive &= ~(caught & active)
        reward = active*(before-after-.04-hit-3*caught)+6*wins
        return reward.astype(np.float32), active
