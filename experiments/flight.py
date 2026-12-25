"""Stages 27, 29, 30 and 33. Batched persistent 3D flying robot worlds."""
import torch
import torch.nn.functional as F


class Flight:
    """Unit timestep kinematic robot with yaw, lift and forward thrust."""

    def __init__(self, batch, seed, device="cpu", memory=True):
        gen = torch.Generator(device=device).manual_seed(seed)

        def rand(*shape):
            return torch.rand(batch, *shape, generator=gen, device=device)

        self.memory = memory
        self.pos = rand(3) * 2 - 1
        self.home = self.pos.clone()
        self.yaw = rand() * 6.283185
        self.food = (rand(3, 3)*2-1)*4
        self.rock = (rand(4, 3)*2-1)*4
        self.cool = torch.zeros_like(self.food[..., 0])
        self.energy = .65 + .25*rand()
        self.fatigue = rand()*.1
        self.hit = torch.zeros_like(self.energy)
        self.ate = self.hit.clone()
        self.visits = self.energy.new_zeros(batch, 125)
        self.known = self.cool.bool()
        self.moves = self.energy.new_tensor([[1, 0, 0], [.55, 1, 0], [.55, -1, 0],
                                             [.55, 0, 1], [.55, 0, -1], [0, 0, 0]])

    def cell(self, pos):
        x, y, z = ((pos+5)/2).long().clamp(0, 4).unbind(-1)
        return 25*x + 5*y + z

    def axes(self):
        x, y = self.yaw.cos(), self.yaw.sin()
        blank = x*0
        return (torch.stack((x, y, blank), 1), torch.stack((-y, x, blank), 1),
                torch.stack((blank, blank, blank+1), 1))

    def distance(self):
        return ((self.food-self.pos[:, None]).norm(dim=2) + 20*(self.cool > 0)).amin(1)

    def sense(self):
        forward, left, up = self.axes()
        rays = F.normalize(torch.stack([forward-left, forward-.5*left, forward,
                                        forward+.5*left, forward+left], 1), dim=2)
        channels = []
        for objects in (self.food, self.rock):
            delta = objects-self.pos[:, None]
            d = delta.norm(dim=2)
            visible = d < 3
            if objects is self.food:
                visible = visible & (self.cool == 0)
                self.known |= visible
            alignment = rays @ F.normalize(delta, dim=2).transpose(1, 2)
            channels.append(((alignment-.65).relu()*2.85*(visible/(1+d))[:, None]).amax(2))
        # Vertical odor contrast and boundary proximity.
        bearing = self.food-self.pos[:, None]
        odor = torch.exp(-bearing.norm(dim=2)/2)*(self.cool == 0)
        vertical = (bearing[..., 2].sign()*odor).sum(1)
        wall = ((self.pos[:, None]+rays).abs().amax(2)-4).clamp(0, 1)
        channels.append(torch.stack([(-vertical).relu(), wall[:, 0], wall[:, 2],
                                     wall[:, 4], vertical.relu()], 1))
        sniff = self.pos[:, None]+.45*rays[:, ::2]
        plume = torch.exp(-(self.food[:, None]-sniff[:, :, None]).norm(dim=3)/2)
        channels.append((plume*(self.cool == 0)[:, None]).sum(2))
        channels.append(torch.stack([self.hit, self.ate], 1))
        # Remember previously seen landmarks outside visual range, explore new voxels.
        options = torch.stack([forward, left, -left, up, -up], 1)
        novel = 1/(1+self.visits.gather(1, self.cell(self.pos[:, None]+options)))
        beacon = (F.normalize(bearing, dim=2)*(odor*self.known)[:, :, None]).sum(1)
        hint = (options @ beacon.unsqueeze(2)).squeeze(2)
        state = torch.cat([torch.stack([1-self.energy, self.fatigue], 1),
                           novel*self.memory, hint*self.memory], 1)
        return torch.cat(channels, 1), state

    def step(self, action):
        active = self.energy > 0
        speed, turn, climb = (self.moves[action]*active[:, None]).unbind(1)
        self.yaw += .8*turn
        forward, _, up = self.axes()
        old = self.distance()
        effort = speed + .5*climb.abs()
        candidate = self.pos + (.55-.2*self.fatigue[:, None])*(
            speed[:, None]*forward + climb[:, None]*up)
        crash = ((candidate.abs() > 5).any(1) |
                 ((candidate[:, None]-self.rock).norm(dim=2) < .55).any(1))
        self.hit = (active & crash).float()
        self.pos = torch.where(crash[:, None], self.pos, candidate)
        cell = self.cell(self.pos)[:, None]
        novelty = 1/(1+self.visits.gather(1, cell).squeeze(1))
        self.visits.scatter_add_(1, cell, active.float()[:, None])
        new = self.distance()
        # Do not reward transitions into or out of a cooldown.
        progress = (old-new)*(old < 20)
        feed = ((self.food-self.pos[:, None]).norm(dim=2) < .85) & (self.cool == 0)
        feed &= active[:, None]
        self.ate = feed.any(1).float()
        self.cool = torch.where(feed, 18., (self.cool-1).relu())
        hunger = 1-self.energy
        self.fatigue = (self.fatigue+.04*effort-.06*(action == 5)).clamp(0, 1)
        self.energy = (self.energy-.009-.011*effort-.03*self.hit+.48*self.ate).clamp(0, 1)
        return active*(progress + self.ate*(2+hunger) + .06*novelty*self.memory
                       - .4*self.hit - .02*effort*self.fatigue - .5*(self.energy == 0))
