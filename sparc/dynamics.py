"""Real-physics movement: momentum, drag, and exact sphere collisions.

Each node is a sphere with a velocity. Every frame (dt = 1):
  1. Force F = the resultant of its connection pulls (abs(weight) along each connection, as in
     physics.py). Acceleration a = F / m * force_scale, m = relative mass (physics.node_mass).
  2. v += a * dt, then light linear drag v *= (1 - drag * dt)   (semi-implicit Euler)
  3. Move through the frame with exact collisions, in time order:
       - Two spheres touch when |d + u t| = r1 + r2 (d, u = relative position and velocity), i.e.
             (u.u) t^2 + 2 (d.u) t + (d.d - (r1 + r2)^2) = 0;
         the smallest root in the time left is the exact moment of impact.
       - A wall is hit when x + v t = r (or bound - r).
       - Everything advances to the earliest impact, that impact is resolved, then the search
         repeats for the rest of the frame. Nothing can pass through anything, however fast.
     Impact between spheres: impulse along the contact normal n,
         j = -(1 + e) (u.n) / (1/m1 + 1/m2),   v1 -= j/m1 n,   v2 += j/m2 n
     which conserves momentum exactly (and kinetic energy too when e = 1). A wall reverses the
     velocity across it, times e. Output-row nodes are pinned: infinite mass (1/m = 0).
  4. A first collision between two nodes that aren't connected creates a connection from the
     faster node to the slower one, with a random classical-init weight.

Personal space: every pair of nodes also pushes apart (like charged particles), strongest up close
and fading to nothing at REPULSION_RANGE:
    push = repulsion x (1 / d^2 - 1 / REPULSION_RANGE^2)      for d < REPULSION_RANGE
(d is at least the two radii added together, so the push stays finite). Connections pull, everything
pushes, so the network settles into a shape instead of collapsing into a ball. The force on a node
is the sum of both: the resultant vector.

Sizes: radius grows with mass at equal density, r = MAX_RADIUS * (m / m_ref)^(1/3), where m_ref
is the heaviest moving node at the start. Output nodes use MAX_RADIUS.

force_scale is fixed once at the start so the average moving node's top speed under drag
(a / drag) is `unit` space units per frame. A safety cap (MAX_SPEED_UNITS * unit) stops a nearly
weightless node from reaching absurd speeds; it is the only non-physical rule.
"""

import math

import numba
import numpy as np
import torch

from .network import Network, init_bounds
from .physics import node_mass

DEFAULT_RESTITUTION = 0.8
DEFAULT_DRAG = 0.05  # fraction of velocity lost per frame
MAX_RADIUS = 15.0
MAX_SPEED_UNITS = 20.0
MAX_EVENTS_PER_NODE = 20  # per frame, guards against pathological pile-ups
DEFAULT_REPULSION = 3000.0  # calibrated: the default network settles into a stable shape
REPULSION_RANGE = 300.0


ALL_PAIRS_UP_TO = 1500  # collision search: below this many nodes every pair is checked at once

def time_of_impact(d, u, reach):
    """Earliest t >= 0 at which two spheres touch, or inf. d = p2 - p1, u = v2 - v1 (arrays (K,3)),
    reach = r1 + r2 (K,). Only approaching pairs count; spheres already touching and still
    approaching collide at t = 0."""
    a = np.einsum("ij,ij->i", u, u)
    b = np.einsum("ij,ij->i", d, u)
    c = np.einsum("ij,ij->i", d, d) - reach * reach
    disc = b * b - a * c
    t = np.full(len(d), np.inf)
    approaching = b < 0
    touching = approaching & (c <= 0)
    t[touching] = 0.0
    hit = approaching & ~touching & (disc >= 0) & (a > 0)
    t[hit] = (-b[hit] - np.sqrt(disc[hit])) / a[hit]
    return t


def resolve_impulse(v1, v2, n, inv_m1, inv_m2, e):
    """Velocities after a collision along unit normal n (pointing from body 1 to body 2)."""
    un = float(np.dot(v2 - v1, n))
    if un >= 0 or inv_m1 + inv_m2 == 0:
        return v1, v2
    j = -(1 + e) * un / (inv_m1 + inv_m2)
    return v1 - j * inv_m1 * n, v2 + j * inv_m2 * n


@numba.njit(cache=True)
def _repulsion(pos, radii, strength, reach):
    """repulsion_forces, compiled: the same sum, node by node, without the N x N arrays. On one core: for a few
    hundred nodes waking a thread pool costs more than the sum (measured: 0.12 ms alone, 1.2 ms with the pool)."""
    n = pos.shape[0]
    f = np.zeros_like(pos)
    inv_reach2 = 1.0 / reach ** 2
    for i in range(n):
        for j in range(n):
            dx = pos[i, 0] - pos[j, 0]
            dy = pos[i, 1] - pos[j, 1]
            dz = pos[i, 2] - pos[j, 2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d <= 0 or d >= reach:
                continue
            dd = max(d, radii[i] + radii[j])
            push = strength * (1 / (dd * dd) - inv_reach2) / d
            f[i, 0] += push * dx
            f[i, 1] += push * dy
            f[i, 2] += push * dz
    return f


def repulsion_forces(pos, radii, strength=DEFAULT_REPULSION, reach=REPULSION_RANGE, chunk=512):
    """(N,3) personal-space push on every node from every other node within `reach` (compiled: _repulsion;
    repulsion_forces_numpy is the original, kept for the test that checks they agree)."""
    if strength == 0:
        return np.zeros_like(pos)
    return _repulsion(np.ascontiguousarray(pos, dtype=np.float64), np.ascontiguousarray(radii, dtype=np.float64),
                      float(strength), float(reach))


def repulsion_forces_numpy(pos, radii, strength=DEFAULT_REPULSION, reach=REPULSION_RANGE, chunk=512):
    f = np.zeros_like(pos)
    if strength == 0:
        return f
    for start in range(0, len(pos), chunk):  # in blocks, so big networks don't need N x N memory at once
        block = slice(start, start + chunk)
        diff = pos[block, None, :] - pos[None, :, :]  # from every other node toward this one
        d = np.linalg.norm(diff, axis=2)
        d_min = radii[block, None] + radii[None, :]
        near = (d < reach) & (d > 0)
        dd = np.maximum(d, d_min)
        push = np.where(near, strength * (1 / dd**2 - 1 / reach**2), 0.0)
        unit = np.divide(diff, d[..., None], out=np.zeros_like(diff), where=d[..., None] > 0)
        f[block] = (push[..., None] * unit).sum(axis=1)
    return f


def pull_forces(pos, src, dst, weights):
    """(N,3) resultant of abs(weight) pulls along every connection, both ends."""
    diff = pos[dst] - pos[src]
    dist = np.linalg.norm(diff, axis=1, keepdims=True)
    unit = np.divide(diff, dist, out=np.zeros_like(diff), where=dist > 0)
    pull = np.abs(weights)[:, None] * unit
    # every connection pulls its source forward and its target back: summed per node in one pass per axis, in the
    # same order np.add.at would (sources first, then targets), so the sums come out exactly the same, only faster
    ends = np.concatenate([src, dst])
    both = np.concatenate([pull, -pull])
    return np.stack([np.bincount(ends, weights=both[:, k], minlength=len(pos)) for k in range(3)], axis=1)


class DynamicsMotion:
    def __init__(self, net: Network, unit: float = 1.0, restitution: float = DEFAULT_RESTITUTION,
                 drag: float = DEFAULT_DRAG, collisions: bool = True, seed: int = 0,
                 repulsion: float = DEFAULT_REPULSION, repulsion_range: float = REPULSION_RANGE):
        self.net = net
        self.unit = unit
        self.restitution = restitution
        self.drag = drag
        self.collisions = collisions
        self.repulsion = repulsion
        self.repulsion_range = repulsion_range  # shorter: neighbours keep their distance without the grid's edge nodes
        #                                         being shoved outward by everything behind them
        self.max_speed = MAX_SPEED_UNITS * unit
        self.gen = torch.Generator().manual_seed(seed + 1)
        self.bounds = np.array(net.space.bounds, dtype=np.float64)
        self.pinned = net.pinned.numpy().copy()
        self.pos = net.positions.double().numpy().copy()
        self.vel = np.zeros_like(self.pos)
        self.frame = 0
        self.events = []  # this frame's impacts: (frame, time, i, j, x, y, z, new_connection)
        self.total_collisions = 0
        self.total_new_connections = 0

        moving_mass = self.mass()[~self.pinned]
        self.mass_ref = float(moving_mass.max()) if moving_mass.size else 1.0
        f = self._forces()
        self.resultant = torch.from_numpy(f.astype(np.float32))
        accel = (np.linalg.norm(f, axis=1) / self.mass())[~self.pinned]
        mean_accel = float(accel.mean()) if accel.size else 0.0
        top = drag if drag > 0 else 0.05  # with no drag, aim for the same starting acceleration
        self.force_scale = top * unit / mean_accel if mean_accel > 0 else 0.0

    # ---------- per-node properties ----------

    def mass(self):
        return node_mass(self.net).double().numpy()  # relative mass, see physics.node_mass

    def inv_mass(self):
        inv = 1.0 / self.mass()
        inv[self.pinned] = 0.0  # pinned: infinite mass
        return inv

    def radius(self):
        r = MAX_RADIUS * np.cbrt(self.mass() / self.mass_ref)
        r[self.pinned] = MAX_RADIUS
        return r

    def _forces(self):
        """Resultant on every node: connection pulls plus personal-space pushes."""
        net = self.net
        pull = pull_forces(self.pos, net.edge_src.numpy(), net.edge_dst.numpy(), net.weights.double().numpy())
        if getattr(self, "pull_scale", 1.0) != 1.0:
            pull = pull * self.pull_scale  # learned movement: the error moves the nodes, not the weight pulls
        force = pull + repulsion_forces(self.pos, self.radius(), self.repulsion, self.repulsion_range)
        if getattr(self, "external", None) is not None:
            force = force + self.external  # e.g. the learning signal's push on each node
        return force

    # ---------- one frame ----------

    def step(self, dt: float = 1.0) -> None:
        self.events = []
        # connections can be added or pruned between frames, so read them fresh (the linked pairs only when a
        # collision asks: building that set every step was a measurable share of the step)
        net = self.net
        self._connected = None
        self.fan_in = np.bincount(net.edge_dst.numpy(), minlength=net.num_nodes)
        moving = ~self.pinned
        accel = self._forces() * (self.inv_mass() * self.force_scale)[:, None]
        self.vel[moving] += accel[moving] * dt
        self.vel[moving] *= max(0.0, 1.0 - self.drag * dt)
        speed = np.linalg.norm(self.vel, axis=1, keepdims=True)
        too_fast = speed[:, 0] > self.max_speed
        self.vel[too_fast] *= self.max_speed / speed[too_fast]
        self.vel[self.pinned] = 0.0

        self._move(dt)
        self.frame += 1
        self.net.positions = torch.from_numpy(self.pos.astype(np.float32))
        self._resultant = None  # worked out when someone reads it (only saved frames do)

    @property
    def resultant(self):
        """(N,3) force on every node at the current positions."""
        if self._resultant is None:
            self._resultant = torch.from_numpy(self._forces().astype(np.float32))
        return self._resultant

    @resultant.setter
    def resultant(self, value):
        self._resultant = value

    def _candidate_pairs(self, remaining, r):
        """Pairs (i < j) that could touch within `remaining` time: a spatial grid of zones, so only
        neighbouring nodes are compared, then a reach check."""
        n = len(self.pos)
        speed = np.linalg.norm(self.vel, axis=1)
        if n <= ALL_PAIRS_UP_TO:  # small networks: checking every pair at once beats building the zones
            if getattr(self, "_all_pairs", (0,))[0] != n:
                self._all_pairs = (n, *np.triu_indices(n, k=1))
            _, I, J = self._all_pairs
            return self._within_reach(I, J, r, speed, remaining)
        cell = 2 * r.max() + 2 * speed.max() * remaining + 1e-9
        keys = np.floor(self.pos / cell).astype(np.int64)
        zones = {}
        for idx, key in enumerate(map(tuple, keys)):
            zones.setdefault(key, []).append(idx)
        offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
        I, J = [], []
        for (kx, ky, kz), members in zones.items():
            near = []
            for dx, dy, dz in offsets:
                near.extend(zones.get((kx + dx, ky + dy, kz + dz), ()))
            near = np.array(near)
            for i in members:
                others = near[near > i]
                I.append(np.full(len(others), i))
                J.append(others)
        if not I:
            return np.empty(0, int), np.empty(0, int)
        return self._within_reach(np.concatenate(I), np.concatenate(J), r, speed, remaining)

    def _within_reach(self, I, J, r, speed, remaining):
        """The pairs among (I, J) that are close enough to touch within `remaining` time."""
        both_pinned = self.pinned[I] & self.pinned[J]
        gap = np.linalg.norm(self.pos[J] - self.pos[I], axis=1) - r[I] - r[J]
        reach = (speed[I] + speed[J]) * remaining
        keep = ~both_pinned & (gap <= reach + 1e-9)
        return I[keep], J[keep]

    def _wall_times(self, r):
        """(N,) earliest time each moving node hits a wall, and which axis/side."""
        pos, vel = self.pos, self.vel
        lo = r[:, None]
        hi = self.bounds[None, :] - r[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_hi = np.where(vel > 0, (hi - pos) / vel, np.inf)
            t_lo = np.where(vel < 0, (lo - pos) / vel, np.inf)
        t = np.minimum(t_hi, t_lo).clip(min=0.0)  # already past the wall and moving out: hit now
        t[self.pinned] = np.inf
        axis = t.argmin(axis=1)
        return t[np.arange(len(t)), axis], axis

    def _move(self, dt):
        if not self.collisions:
            self.pos += self.vel * dt
            return
        r = self.radius()
        inv_m = self.inv_mass()
        e = self.restitution
        remaining = dt
        elapsed = 0.0
        I, J = self._candidate_pairs(remaining, r)
        max_events = MAX_EVENTS_PER_NODE * len(self.pos)

        for _ in range(max_events):
            pair_t = time_of_impact(self.pos[J] - self.pos[I], self.vel[J] - self.vel[I], r[I] + r[J]) \
                if len(I) else np.empty(0)
            wall_t, wall_axis = self._wall_times(r)
            k_pair = int(pair_t.argmin()) if len(pair_t) else -1
            t_pair = pair_t[k_pair] if k_pair >= 0 else np.inf
            k_wall = int(wall_t.argmin())
            t_wall = wall_t[k_wall]
            t = min(t_pair, t_wall)
            if t > remaining:
                break

            self.pos += self.vel * t
            remaining -= t
            elapsed += t

            if t_wall <= t_pair:  # wall bounce
                ax = wall_axis[k_wall]
                self.vel[k_wall, ax] *= -e
                continue

            i, j = int(I[k_pair]), int(J[k_pair])
            n = self.pos[j] - self.pos[i]
            n /= np.linalg.norm(n)
            speed_i, speed_j = np.linalg.norm(self.vel[i]), np.linalg.norm(self.vel[j])
            self.vel[i], self.vel[j] = resolve_impulse(self.vel[i], self.vel[j], n, inv_m[i], inv_m[j], e)
            contact = self.pos[i] + n * r[i]
            new = self._connect(i, j, speed_i, speed_j)
            self.events.append((self.frame + elapsed, elapsed, i, j, *contact, float(new)))
            self.total_collisions += 1

            # velocities changed: pairs involving i or j may now meet in the time left
            I2, J2 = self._pairs_for(np.array([i, j]), remaining, r)
            codes = np.unique(np.concatenate([I * len(self.pos) + J, I2 * len(self.pos) + J2]))
            I, J = codes // len(self.pos), codes % len(self.pos)

        self.pos += self.vel * remaining

    def _pairs_for(self, nodes, remaining, r):
        """Pairs between `nodes` and every other node that could touch within `remaining`."""
        speed = np.linalg.norm(self.vel, axis=1)
        I, J = [], []
        for k in nodes:
            others = np.arange(len(self.pos))
            others = others[others != k]
            gap = np.linalg.norm(self.pos[others] - self.pos[k], axis=1) - r[others] - r[k]
            ok = (gap <= (speed[others] + speed[k]) * remaining + 1e-9) & ~(self.pinned[others] & self.pinned[k])
            others = others[ok]
            I.append(np.minimum(others, k))
            J.append(np.maximum(others, k))
        return np.concatenate(I), np.concatenate(J)

    def _connect(self, i, j, speed_i, speed_j):
        """First touch between unconnected nodes: new connection from the faster to the slower."""
        key = (min(i, j), max(i, j))
        if getattr(self, "_connected", None) is None:  # this step's linked pairs, as one number per pair
            net = self.net
            a, b = net.edge_src.numpy(), net.edge_dst.numpy()
            self._connected = set((np.minimum(a, b) * net.num_nodes + np.maximum(a, b)).tolist())
        if key[0] * self.net.num_nodes + key[1] in self._connected:
            return False
        src, dst = (i, j) if speed_i >= speed_j else (j, i)
        self.fan_in[dst] += 1
        bound = float(init_bounds(torch.tensor(self.fan_in[dst])))
        w = (torch.rand(1, generator=self.gen, dtype=torch.float64) * 2 - 1) * bound
        self.net.add_edges([src], [dst], w.to(self.net.weights.dtype))
        self._connected.add(key[0] * self.net.num_nodes + key[1])
        self.total_new_connections += 1
        return True

    def kinetic_energy(self):
        m = self.mass()
        moving = ~self.pinned
        return 0.5 * float((m[moving] * (self.vel[moving] ** 2).sum(axis=1)).sum())

    def momentum(self):
        moving = ~self.pinned
        return (self.mass()[moving, None] * self.vel[moving]).sum(axis=0)
