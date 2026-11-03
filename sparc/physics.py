"""Resultant-vector movement: connections pull nodes, and each node moves along the sum of its pulls.

For every connection between node a and node b:
    pull on a = abs(weight) * unit vector from a toward b
    pull on b = abs(weight) * unit vector from b toward a
A node's resultant vector is the sum of the pulls from all of its connections (in and out). Its
direction is where the node moves, and its length is how strong that pull (the force) is.

Each frame every node moves along its resultant:
    "mass" mode (default) - Newton: acceleration = force / mass, with mass = max(abs(bias), MIN_MASS).
        move = resultant / mass * scale. Heavier nodes move less, stronger pulls move further.
        `scale` is one fixed number set at the start so the average node moves `unit` space units in
        the first frame; after that nothing is renormalised, so every node keeps its true F/m ratio
        to every other node. A single frame's move is capped at `max_step` so a very light node
        can't jump across the space.
    "unit" mode - exactly `unit` space units along the resultant's direction; mass and pull strength
        are ignored (the original rule).
Pinned nodes (the output row) never move. All nodes move together from the same frame's
positions, so the result doesn't depend on the order nodes are processed in.
"""

import torch

from .network import Network

MIN_MASS = 0.01  # keeps a near-zero bias from giving a node almost no mass (1% of its layer's range)
OUTPUT_MASS = 1.0  # the pinned output row never moves, so its mass is simply 1 (its bias is only for the maths)
MAX_STEP_UNITS = 5.0  # mass mode: one frame's move is capped at this many `unit`s


def resultant_vectors(net: Network) -> torch.Tensor:
    """(N, 3) sum of every connection's pull on each node."""
    pos = net.positions
    diff = pos[net.edge_dst] - pos[net.edge_src]  # from source toward destination
    dist = diff.norm(dim=1, keepdim=True)
    unit = torch.where(dist > 0, diff / dist.clamp_min(1e-12), torch.zeros_like(diff))
    pull = net.weights.abs().unsqueeze(1) * unit

    resultant = torch.zeros_like(pos)
    resultant.index_add_(0, net.edge_src, pull)  # source pulled toward destination
    resultant.index_add_(0, net.edge_dst, -pull)  # destination pulled toward source
    return resultant


def node_mass(net: Network) -> torch.Tensor:
    """Relative mass: abs(bias) / the node's starting bias range, at least MIN_MASS.

    Best-practice initialisation gives each layer a different bias range (+-1/sqrt(fan_in)), e.g.
    +-0.036 for the pixel-fed first layer vs ~+-0.2 elsewhere. Measuring mass against each node's own
    range gives every layer the same random spread of light (near 0) and heavy (near 1) nodes, while
    the biases themselves stay exactly as initialised and trained. Output-row nodes are OUTPUT_MASS.
    """
    mass = (net.biases.abs() / net.mass_scale.to(net.biases.dtype)).clamp_min(MIN_MASS)
    return torch.where(net.pinned, torch.full_like(mass, OUTPUT_MASS), mass)


class ResultantMotion:
    def __init__(self, net: Network, unit: float = 1.0, mode: str = "mass"):
        if mode not in ("mass", "unit"):
            raise ValueError(f"unknown mode {mode!r}")
        self.net = net
        self.unit = unit
        self.mode = mode
        self.max_step = MAX_STEP_UNITS * unit
        self.resultant = resultant_vectors(net)  # resultant at the current positions

        # mass mode: fix the scale once so the average moving node starts at `unit` per frame
        accel = (self.resultant.norm(dim=1) / node_mass(net))[~net.pinned]  # only nodes that move
        mean_accel = accel.mean().item() if accel.numel() else 0.0
        self.scale = unit / mean_accel if mean_accel > 0 else 0.0

    def step(self) -> None:
        net = self.net
        r = self.resultant
        if self.mode == "unit":
            length = r.norm(dim=1, keepdim=True)
            move = torch.where(length > 0, r / length.clamp_min(1e-12), torch.zeros_like(r)) * self.unit
        else:
            move = r / node_mass(net).unsqueeze(1) * self.scale
            length = move.norm(dim=1, keepdim=True)
            move = torch.where(length > self.max_step, move * (self.max_step / length.clamp_min(1e-12)), move)

        move[net.pinned] = 0  # the output row stays put
        bounds = torch.tensor(net.space.bounds, dtype=net.positions.dtype)
        net.positions = (net.positions + move).clamp(torch.zeros_like(bounds), bounds)
        self.resultant = resultant_vectors(net)
