"""Stage 11: vectorized point agents in a bounded, obstacle-free 2D arena."""
import torch

SIDE = 9
HORIZON = 20


def starts(count, seed, heldout, device):
    """Target squares in the test partition never appear during training."""
    rng = torch.Generator().manual_seed(seed)
    cells = torch.cartesian_prod(torch.arange(SIDE), torch.arange(SIDE))
    eligible = cells[((cells[:, 0] + 2 * cells[:, 1]) % 4 == 0) == heldout]
    target = eligible[torch.randint(len(eligible), (count,), generator=rng)]
    index = target[:, 0] * SIDE + target[:, 1]
    pos = cells[(index + torch.randint(1, len(cells), (count,), generator=rng)) % len(cells)]
    return pos.to(device), target.to(device)


class Arena:
    def __init__(self, pos, target):
        self.pos, self.target = pos.clone(), target.clone()
        self.moves = pos.new_tensor([[1, 0], [-1, 0], [0, 1], [0, -1]])

    def sense(self):
        # Only two direction signs are exposed, not distance or coordinates.
        signs = (self.target - self.pos).sign() + 1
        return 3 * signs[:, 0] + signs[:, 1]

    def distance(self):
        return (self.target - self.pos).abs().sum(1)

    def step(self, action):
        before = self.distance()
        active = before > 0
        self.pos = (self.pos + self.moves[action] * active[:, None]).clamp(0, SIDE - 1)
        after = self.distance()
        done = after == 0
        reward = (before - after).float() - 0.05 * active + 2 * (active & done)
        return self.sense(), reward, done
