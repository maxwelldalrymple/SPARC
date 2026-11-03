"""Structural plasticity: the wiring itself changes with activity, like real neurons.

Every frame, after learning:
  * Growth. Each neuron that fired grows a new connection with probability GROWTH_RATE x its firing
    rate (spikes per tick over the pass; for smooth neurons, whether it was active). The new branch
    searches the previous, same and next layer (and the output row from the last layer); a target is
    picked with probability proportional to exp(-distance / REACH), so nearby neurons are likelier.
    The connection runs from the growing neuron to the target, unless they're already connected
    that way, and starts with a small random classical-init weight; learning takes it from there.
  * Pruning ("use it or lose it"). Each connection keeps a running average of the signal it carries:
    source firing rate x abs(weight). Once a connection is at least MIN_AGE frames old, if that average
    is below PRUNE_FRACTION of the network's average it is removed with probability PRUNE_RATE per
    frame. A neuron's last incoming or outgoing connection is never removed, so signal always has a
    path. Connections made by collisions follow the same rules.

Guided rewiring (rule="guided", SPARC-dev-2 experiment): growth follows the learning signal. A new connection
grows from a firing neuron to the nearby neuron (previous, same or next layer) whose input the loss most wants
changed: score = source firing rate x the target's error (its bias gradient) x exp(-distance / REACH). It starts
at weight 0, so it changes nothing until learning finds a use for it (as in RigL). The same number of the
weakest connections (smallest abs weight, older than MIN_AGE) are pruned, so the size stays the same.

Settling (settle=True): a critical period. Growth and pruning start at full strength and fade as training goes
on (scale = 0.05 + 0.95 exp(-progress / 0.2)), and connections that stay among the strongest half once old enough
are consolidated: never pruned.
"""

import torch

from .network import Network, init_bounds

GROWTH_RATE = 0.15
REACH = 150.0  # growth search: likelihood falls by e per this distance
PRUNE_FRACTION = 0.1
PRUNE_RATE = 0.05
MIN_AGE = 40
USAGE_MEMORY = 0.95  # running average keeps this much of its old value each frame


def settle_scale(progress: float) -> float:
    """Critical period: rewiring (and movement) strength, from 1 at the start fading to 0.05."""
    import math
    return 0.05 + 0.95 * math.exp(-progress / 0.2)


def activity(model) -> torch.Tensor:
    """(N,) firing rate in the latest pass, 0..1: spikes per tick (or for smooth neurons 1 if active),
    averaged over every image in the batch."""
    if getattr(model, "last_spikes", None) is not None:
        return model.last_spikes.float().mean(dim=(0, 1))
    return (model.last_activations > 0).float().mean(dim=0)


class StructuralPlasticity:
    def __init__(self, net: Network, seed: int = 0, growth_rate: float = GROWTH_RATE,
                 prune: bool = True, input_size: int = 784, rule: str = "usage", settle: bool = False,
                 layer_reach: int = 1):
        self.net = net
        self.gen = torch.Generator().manual_seed(seed + 3)
        self.growth_rate = growth_rate
        self.prune = prune
        self.input_size = input_size
        self.frame = 0
        self.born: dict[int, int] = {int(u): 0 for u in net.uids()}
        self.usage: dict[int, float] = {}
        self.grown = 0  # this frame
        self.pruned = 0
        self.total_grown = 0
        self.total_pruned = 0
        self.rule = rule
        self.settle = settle
        self.scale = 1.0  # settling: how strong rewiring is right now
        self.locked: set[int] = set()  # consolidated connections, never pruned
        self.layer_reach = layer_reach  # guided growth: how many layers ahead a new branch may reach (1 = next only)

    def step(self, rate: torch.Tensor, error: torch.Tensor | None = None, progress: float = 0.0) -> None:
        self.frame += 1
        if self.settle:
            self.scale = settle_scale(progress)
            self._consolidate()
        if self.rule == "guided" and error is not None:
            self.grown = self._grow_guided(rate, error)
            self.pruned = self._prune_weakest(self.grown) if self.prune else 0
        else:
            self.grown = self._grow(rate)
            self.pruned = self._prune(rate) if self.prune else 0
        self.total_grown += self.grown
        self.total_pruned += self.pruned

    # ---------- growth ----------

    def _grow(self, rate: torch.Tensor) -> int:
        net = self.net
        layer = net.node_layer
        chance = (self.growth_rate * self.scale * rate).clamp(max=1.0)
        chance[net.pinned] = 0  # output neurons don't grow branches
        growers = torch.nonzero(torch.rand(len(rate), generator=self.gen) < chance).flatten()
        existing = set(zip(net.edge_src.tolist(), net.edge_dst.tolist()))
        fan_in = torch.bincount(net.edge_dst, minlength=net.num_nodes)
        src, dst, weights = [], [], []
        for g in growers.tolist():
            # previous, same and next layer (for the last layer, the next layer is the output row)
            candidates = torch.nonzero((layer - layer[g]).abs() <= 1).flatten()
            candidates = [c for c in candidates.tolist() if c != g and (g, c) not in existing]
            if not candidates:
                continue
            candidates = torch.tensor(candidates)
            d = (net.positions[candidates] - net.positions[g]).norm(dim=1)
            pick = candidates[torch.multinomial(torch.exp(-d / REACH), 1, generator=self.gen)].item()
            bound = float(init_bounds(fan_in[pick] + 1))
            w = (torch.rand(1, generator=self.gen).item() * 2 - 1) * bound
            src.append(g)
            dst.append(pick)
            weights.append(w)
            existing.add((g, pick))
            fan_in[pick] += 1
        if src:
            net.add_edges(src, dst, weights)
            for u in net.uids()[-len(src):].tolist():
                self.born[u] = self.frame
        return len(src)

    # ---------- pruning ----------

    def _prune(self, rate: torch.Tensor) -> int:
        net = self.net
        uids = net.uids().tolist()
        signal = (rate[net.edge_src] * net.weights.detach().abs()).tolist()
        for u, s in zip(uids, signal):
            self.usage[u] = USAGE_MEMORY * self.usage.get(u, s) + (1 - USAGE_MEMORY) * s
        usage = torch.tensor([self.usage[u] for u in uids])
        age = torch.tensor([self.frame - self.born.get(u, 0) for u in uids])
        weak = (usage < PRUNE_FRACTION * usage.mean()) & (age >= MIN_AGE)
        unlucky = torch.rand(len(uids), generator=self.gen) < PRUNE_RATE * self.scale
        unlucky &= torch.tensor([u not in self.locked for u in uids])
        remove = weak & unlucky
        if not remove.any():
            return 0
        # never cut a neuron's last way in or out
        fan_in = torch.bincount(net.edge_dst, minlength=net.num_nodes)
        fan_out = torch.bincount(net.edge_src, minlength=net.num_nodes)
        for e in torch.nonzero(remove).flatten().tolist():
            s, d = int(net.edge_src[e]), int(net.edge_dst[e])
            if fan_in[d] <= 1 or fan_out[s] <= 1:
                remove[e] = False
                continue
            fan_in[d] -= 1
            fan_out[s] -= 1
        net.remove_edges(~remove)
        for u in torch.tensor(uids)[remove].tolist():
            self.usage.pop(u, None)
            self.born.pop(u, None)
        return int(remove.sum())

    # ---------- guided rewiring (growth follows the learning signal) ----------

    def _grow_guided(self, rate: torch.Tensor, error: torch.Tensor) -> int:
        net = self.net
        layer = net.node_layer
        n = net.num_nodes
        # as many new branches as random growth would make on average
        budget = int(round(float((self.growth_rate * self.scale * rate[~net.pinned]).clamp(max=1).sum())))
        if budget <= 0:
            return 0
        d = torch.cdist(net.positions.detach(), net.positions.detach())
        score = rate[:, None] * error[None, :] * torch.exp(-d / REACH)
        gap = layer[None, :] - layer[:, None]  # target layer minus source layer
        allowed = (gap.abs() <= 1) | ((gap > 1) & (gap <= self.layer_reach))  # shortcuts only go forward
        allowed &= ~torch.eye(n, dtype=torch.bool)
        allowed[net.pinned, :] = False  # output neurons don't grow branches
        allowed[net.edge_src, net.edge_dst] = False  # already connected that way
        score = torch.where(allowed, score, torch.zeros_like(score))
        top = torch.topk(score.flatten(), budget)
        pairs = [(int(k) // n, int(k) % n) for k, s in zip(top.indices, top.values) if s > 0]
        if not pairs:
            return 0
        src, dst = zip(*pairs)
        net.add_edges(list(src), list(dst), [0.0] * len(pairs))  # weight 0: changes nothing until it's learned
        for u in net.uids()[-len(pairs):].tolist():
            self.born[u] = self.frame
        return len(pairs)

    def _prune_weakest(self, count: int) -> int:
        """Remove the `count` weakest connections (smallest abs weight) old enough and not consolidated."""
        net = self.net
        if count <= 0:
            return 0
        uids = net.uids().tolist()
        w = net.weights.detach().abs().clone()
        for e, u in enumerate(uids):
            if self.frame - self.born.get(u, 0) < MIN_AGE or u in self.locked:
                w[e] = float("inf")
        remove = torch.zeros(len(uids), dtype=torch.bool)
        fan_in = torch.bincount(net.edge_dst, minlength=net.num_nodes)
        fan_out = torch.bincount(net.edge_src, minlength=net.num_nodes)
        for e in torch.argsort(w).tolist():
            if int(remove.sum()) >= count or w[e] == float("inf"):
                break
            s, d = int(net.edge_src[e]), int(net.edge_dst[e])
            if fan_in[d] <= 1 or fan_out[s] <= 1:  # never cut a neuron's last way in or out
                continue
            remove[e] = True
            fan_in[d] -= 1
            fan_out[s] -= 1
        if remove.any():
            net.remove_edges(~remove)
            for u in torch.tensor(uids)[remove].tolist():
                self.usage.pop(u, None)
                self.born.pop(u, None)
        return int(remove.sum())

    def _consolidate(self) -> None:
        """Lock in connections that are old enough and among the strongest half: they're never pruned."""
        net = self.net
        w = net.weights.detach().abs()
        if len(w) == 0:
            return
        strong = w >= w.median()
        for u, s in zip(net.uids().tolist(), strong.tolist()):
            if s and self.frame - self.born.get(u, 0) >= MIN_AGE:
                self.locked.add(u)
