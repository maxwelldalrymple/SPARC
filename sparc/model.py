import os
"""The neural-network maths on the physical network: forward prop in ticks, backprop, gradient descent.

Signals travel one connection per tick, so any connection direction works and loops (from
collisions) carry signal back around, giving the network a short memory.

Every tick, for every node:
    incoming = sum over its incoming connections of   weight * falloff(distance) * activation[source]
    pre      = incoming + bias + input drive (first layer only: the image through a dense layer)
    activation = relu(pre)            (output-row nodes stay linear: their values are the logits)
falloff(d) = 1 / (1 + d / FALLOFF_SCALE): the further apart two nodes are, the weaker their signal,
so the physics changes what the network computes. With falloff off it is exactly an ordinary
multi-layer perceptron.

The image enters through input weights W_in (pixels x first-layer nodes). They are learned too but
are not physical: pixels are not nodes.

The answer is read from the output row after `ticks` ticks (default: enough for the signal to cross
every layer, plus EXTRA_TICKS so loops can feed back). Loss is cross-entropy against the label.
Backprop runs through all the ticks (PyTorch autograd), and gradient descent updates every
connection weight, every node bias (which is also its mass) and W_in:
    parameter <- parameter - learning_rate * gradient
"""

import numba
import numpy as np
import torch

from .network import MNIST_PIXELS, Network, init_bounds

FALLOFF_SCALE = 200.0  # distance at which a signal is halved
EXTRA_TICKS = 2


@numba.njit(cache=True)
def _adam_step(p, g, m, v, b1, one_b1, b2, one_b2, c1, c2, lr, eps):
    """One Adam update in place, every number rounded as the tensor version rounds it (float32 throughout, the same
    order of operations), for a whole parameter in one compiled loop instead of a dozen tensor operations."""
    for k in range(p.shape[0]):
        gk = g[k]
        mk = b1 * m[k] + one_b1 * gk
        vk = b2 * v[k] + (one_b2 * gk) * gk
        m[k] = mk
        v[k] = vk
        p[k] = p[k] - (lr * (mk / c1)) / (np.sqrt(vk / c2) + eps)


def falloff(distance: torch.Tensor, scale: float | None = FALLOFF_SCALE) -> torch.Tensor:
    if scale is None:
        return torch.ones_like(distance)
    return 1.0 / (1.0 + distance / scale)


class SignalModel:
    def __init__(self, net: Network, input_size: int = MNIST_PIXELS, ticks: int | None = None,
                 falloff_scale: float | None = FALLOFF_SCALE, seed: int = 0):
        self.net = net
        self.falloff_scale = falloff_scale
        self.ticks = ticks if ticks is not None else len(net.layers) + EXTRA_TICKS
        self.first = torch.nonzero(net.node_layer == 0).flatten()  # nodes fed by the image
        self.outputs = torch.nonzero(net.pinned).flatten()
        if len(self.outputs) == 0:  # no output row: read the answer from the last layer
            self.outputs = torch.nonzero(net.node_layer == net.node_layer.max()).flatten()
        self.is_output = torch.zeros(net.num_nodes, dtype=torch.bool)
        self.is_output[self.outputs] = True
        gen = torch.Generator().manual_seed(seed + 2)
        bound = init_bounds(torch.tensor(input_size))
        self.w_in = (torch.rand(input_size, len(self.first), generator=gen) * 2 - 1) * bound
        self.last_activations = None

    def effective_weights(self) -> torch.Tensor:
        """Each connection's weight times the falloff for its current length."""
        net = self.net
        length = (net.positions[net.edge_dst] - net.positions[net.edge_src]).norm(dim=1)
        if not getattr(self, "learn_positions", False):  # learned movement: the error reaches the positions
            length = length.detach()
        return net.weights * falloff(length, self.falloff_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, input_size) pixels scaled to 0..1. Returns logits (batch, outputs)."""
        net = self.net
        batch = x.shape[0]
        drive = torch.zeros(batch, net.num_nodes, dtype=x.dtype)
        drive[:, self.first] = x @ self.w_in.to(x.dtype)
        bias = net.biases.to(x.dtype)
        eff = self.effective_weights().to(x.dtype)
        h = torch.zeros(batch, net.num_nodes, dtype=x.dtype)
        for _ in range(self.ticks):
            incoming = torch.zeros_like(h).index_add(1, net.edge_dst, h[:, net.edge_src] * eff)
            pre = incoming + bias + drive
            h = torch.where(self.is_output, pre, torch.relu(pre))
        self.last_activations = h.detach()
        return h[:, self.outputs]

    def parameters(self):
        return [self.net.weights, self.net.biases, self.w_in]


OPTIMIZERS = ("sgd", "momentum", "adam")
LOSSES = ("ce", "count")
MIN_RATE = 0.005  # activity rule: spikes per tick (5 Hz at 1 ms ticks) every neuron should at least reach
COUNT_TARGET = (8.0, 1.0)  # count loss: spikes wanted from the right answer neuron, and from each wrong one


def task_loss(kind: str, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """ce: cross-entropy (softmax of the outputs). count: mean squared error between each answer
    neuron's spike count and a target (COUNT_TARGET: right high, wrong low but not zero), as in
    snnTorch's mse_count_loss, so the wrong answers are never pushed into silence."""
    if kind == "ce":
        return torch.nn.functional.cross_entropy(logits, labels)
    right, wrong = COUNT_TARGET
    target = torch.full_like(logits, wrong)
    target[torch.arange(len(labels)), labels] = right
    return ((logits - target) ** 2).mean()


def activity_penalty(model, min_rate: float = MIN_RATE, max_rate: float | None = None) -> torch.Tensor:
    """Keeps neurons alive: for every neuron firing less than min_rate on average over the batch,
    (shortfall / min_rate) squared, averaged over all neurons. Zero once everything fires a little.
    max_rate (optional) caps it the same way from above, like homeostasis: (excess / max_rate) squared."""
    rate = model.rates.mean(dim=0)
    penalty = ((torch.relu(min_rate - rate) / min_rate) ** 2).mean()
    if max_rate:
        penalty = penalty + ((torch.relu(rate - max_rate) / max_rate) ** 2).mean()
    return penalty


class Trainer:
    """Gradient descent. sgd: parameter <- parameter - learning_rate * gradient (the default).
    momentum: SGD with momentum 0.9 (PyTorch's SGD formula). adam: Adam (PyTorch's defaults).
    Momentum and Adam keep a memory per parameter; for connection weights it follows each connection
    by its permanent id, so connections that grow start from zero and pruned ones are forgotten."""

    def __init__(self, model: SignalModel, learning_rate: float = 0.05, optimizer: str = "sgd",
                 momentum: float = 0.9, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 loss: str = "ce", activity: float = 0.0, max_rate: float | None = None):
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}")
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}")
        self.loss_kind = loss
        self.activity = activity  # weight of the keep-neurons-alive rule (spiking neurons only; 0 = off)
        self.max_rate = max_rate  # spikes per tick the same rule caps every neuron at (None = no cap)
        self.model = model
        self.lr = learning_rate
        self.optimizer = optimizer
        self.momentum = momentum
        self.betas = betas
        self.eps = eps
        self.steps = 0
        self.state = []  # per parameter: {"uids": connection ids (weights only), buffers...}
        self.loss = None
        self.probs = None
        self.grad_norm = None  # size of the whole gradient (all parameters) at the latest step

    def _buffers(self, i: int, grad: torch.Tensor) -> dict:
        """Parameter i's optimiser memory, lined up with its current shape (weights: by connection id)."""
        while len(self.state) <= i:
            self.state.append(None)
        names = ("m", "v") if self.optimizer == "adam" else ("m",)
        uids = self.model.net.uids() if i == 0 else None
        st = self.state[i]
        if st is None or st["m"].shape != grad.shape or (uids is not None and not torch.equal(st["uids"], uids)):
            fresh = {n: torch.zeros_like(grad) for n in names}
            if st is not None and uids is not None:  # keep the memory of connections that still exist
                row = {u: r for r, u in enumerate(st["uids"].tolist())}
                pairs = [(k, row[u]) for k, u in enumerate(uids.tolist()) if u in row]
                if pairs:
                    new_rows, old_rows = map(torch.tensor, zip(*pairs))
                    for n in names:
                        fresh[n][new_rows] = st[n][old_rows]
            st = {"uids": None if uids is None else uids.clone(), **fresh}
            self.state[i] = st
        return st

    def _delta(self, i: int, grad: torch.Tensor) -> torch.Tensor:
        """How much to subtract from parameter i."""
        if self.optimizer == "sgd":
            return self.lr * grad
        st = self._buffers(i, grad)
        if self.optimizer == "momentum":
            st["m"] = self.momentum * st["m"] + grad
            return self.lr * st["m"]
        b1, b2 = self.betas
        st["m"] = b1 * st["m"] + (1 - b1) * grad
        st["v"] = b2 * st["v"] + (1 - b2) * grad * grad
        m_hat = st["m"] / (1 - b1 ** self.steps)
        v_hat = st["v"] / (1 - b2 ** self.steps)
        return self.lr * m_hat / (v_hat.sqrt() + self.eps)

    def _alignment(self, x, labels):
        """Print how well the local rule's layer-1 / layer-2 position signal lines up with the exact gradient."""
        net, m = self.model.net, self.model
        grads = []
        for exact in (True, False):
            net.positions = net.positions.detach().requires_grad_(True)
            if exact:
                task_loss(self.loss_kind, m.forward(x), labels).backward()
            else:
                with torch.no_grad():
                    lg = m.forward(x)
                m.local_loss(x, lg, labels).backward()
            grads.append(net.positions.grad[:, 1:].clone())
            for p in self.model.parameters():
                p.grad = None
        rates = torch.from_numpy(m._count).float().mean(0) / m.ticks
        out = []
        for l in (0, 1):
            sel = net.node_layer == l
            cos = torch.nn.functional.cosine_similarity(grads[0][sel].flatten(), grads[1][sel].flatten(), dim=0)
            out.append(f"layer {l + 1} {float(cos):+.2f}")
        print(f"align step {self.steps}: " + ", ".join(out) + f", layer-1 rate {float(rates[net.node_layer == 0].mean()) * 1000:.0f} Hz",
              flush=True)

    def step(self, x: torch.Tensor, labels: torch.Tensor) -> float:
        params = self.model.parameters()
        for p in params:
            p.requires_grad_(True)
            p.grad = None
        if getattr(self.model, "learn_positions", False):  # positions get a gradient but aren't stepped here:
            self.model.net.positions = self.model.net.positions.detach().requires_grad_(True)  # physics moves them
        local = getattr(self.model, "local_learning", False)
        if local and os.environ.get("SPARC_ALIGN") and self.steps % 50 == 0:  # diagnostic: local vs exact signal
            self._alignment(x, labels)
        if local:  # no backpropagation: look, then learn by the local rule (realistic.local_loss)
            with torch.no_grad():
                logits = self.model.forward(x)
            loss = task_loss(self.loss_kind, logits, labels)
            total = self.model.local_loss(x, logits, labels)
        else:
            logits = self.model.forward(x)
            loss = task_loss(self.loss_kind, logits, labels)
            total = loss
            if self.activity > 0 and getattr(self.model, "rates", None) is not None:
                total = loss + self.activity * activity_penalty(self.model, max_rate=self.max_rate)
        total.backward()
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        self.grad_norm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in params)))
        # how much each neuron's input matters to the loss (local learning: its need)
        self.node_error = self.model.node_need.clone() if local else params[1].grad.detach().abs().clone()
        net_pos = self.model.net.positions
        self.position_grad = net_pos.grad.detach().clone() if net_pos.grad is not None else None
        self.steps += 1
        with torch.no_grad():
            for i, p in enumerate(params):
                if self.optimizer == "adam" and p.dtype == torch.float32 and p.is_contiguous() and p.grad.is_contiguous():
                    st = self._buffers(i, p.grad)
                    b1, b2 = self.betas
                    f = np.float32
                    _adam_step(p.detach().view(-1).numpy(), p.grad.view(-1).numpy(), st["m"].view(-1).numpy(),
                               st["v"].view(-1).numpy(), f(b1), f(1 - b1), f(b2), f(1 - b2), f(1 - b1 ** self.steps),
                               f(1 - b2 ** self.steps), f(self.lr), f(self.eps))
                else:
                    p -= self._delta(i, p.grad)
        net = self.model.net
        # store plain tensors again so the physics (and the recorder) see the new values
        net.weights = net.weights.detach()
        net.biases = net.biases.detach()
        net.positions = net.positions.detach()
        self.model.w_in = self.model.w_in.detach()
        if hasattr(self.model, "after_step"):
            self.model.after_step()
        self.loss = loss.item()
        self.probs = torch.softmax(logits.detach(), dim=1)
        return self.loss
