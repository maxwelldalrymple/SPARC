"""Placeholder motion for step 1: nodes drift randomly. Replaced by weight physics in step 4."""

import torch

from .network import Network


class RandomDrift:
    """Smooth random wandering: random kicks, damped velocity, bounce off the space boundaries."""

    def __init__(self, net: Network, speed: float = 4.0, damping: float = 0.9, seed: int = 0):
        self.net = net
        self.speed = speed
        self.damping = damping
        self.gen = torch.Generator().manual_seed(seed)
        self.velocity = torch.zeros_like(net.positions)
        self.bounds = torch.tensor(net.space.bounds)

    def step(self) -> None:
        kick = torch.randn(self.velocity.shape, generator=self.gen) * self.speed * (1 - self.damping)
        self.velocity = self.velocity * self.damping + kick
        pos = self.net.positions + self.velocity

        # bounce: reflect position and flip velocity on any axis that left the space
        low, high = pos < 0, pos > self.bounds
        pos = torch.where(low, -pos, pos)
        pos = torch.where(high, 2 * self.bounds - pos, pos)
        self.velocity = torch.where(low | high, -self.velocity, self.velocity)
        pinned = self.net.pinned  # the output row stays put
        self.velocity[pinned] = 0
        pos[pinned] = self.net.positions[pinned]
        self.net.positions = pos
