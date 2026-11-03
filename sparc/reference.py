"""Slow, plain-Python resultant calculation used to check the fast PyTorch version.

Written the most literal way possible, one connection at a time, with no torch and no
vectorising, so it is easy to read and compare against the rule in physics.py.
"""

import math


def connection_pull(from_pos, to_pos, weight):
    """Pull on the node at from_pos by a connection to the node at to_pos: abs(weight) along the
    unit vector pointing from from_pos to to_pos. Nodes in the same spot pull with zero."""
    dx, dy, dz = (to_pos[0] - from_pos[0], to_pos[1] - from_pos[1], to_pos[2] - from_pos[2])
    distance = math.sqrt(dx * dx + dy * dy + dz * dz)
    if distance == 0:
        return (0.0, 0.0, 0.0)
    strength = abs(weight)
    return (strength * dx / distance, strength * dy / distance, strength * dz / distance)


def node_pulls(node, positions, edges, weights):
    """Every connection touching `node`, as (other node, weight, pull vector)."""
    pulls = []
    for (src, dst), w in zip(edges, weights):
        if src == node:
            pulls.append((dst, w, connection_pull(positions[node], positions[dst], w)))
        elif dst == node:
            pulls.append((src, w, connection_pull(positions[node], positions[src], w)))
    return pulls


def resultant(node, positions, edges, weights):
    """Sum of every pull on `node`."""
    total = [0.0, 0.0, 0.0]
    for _, _, pull in node_pulls(node, positions, edges, weights):
        for axis in range(3):
            total[axis] += pull[axis]
    return tuple(total)
