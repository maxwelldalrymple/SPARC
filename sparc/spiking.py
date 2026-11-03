"""Spiking neurons: all-or-none firing after charge builds up to a threshold.

Every node is a leaky integrate-and-fire (LIF) neuron, the standard model in spiking networks.
Each tick:
    V <- beta * V + input
        input = sum over incoming connections of  weight * falloff(distance) * spike[source] (last tick)
              + bias
              + the image through the dense input weights (first layer only)
    spike = 1 if V >= threshold else 0          (all or none: a neuron never sends a partial signal)
    V <- V - spike * threshold                  (reset by subtraction: leftover charge carries over)
beta < 1 is the leak: charge drains away if input stops, like a real cell membrane. Each neuron has
its own threshold, learned along with the weights and biases (kept above MIN_THRESHOLD).

The answer: output-row neurons spike too, and the digit whose neuron fires most often over all the
ticks wins. Loss is cross-entropy on the spike counts.

Learning: a spike is a step (0 below threshold, 1 at or above), whose slope is zero everywhere except
at the jump, so plain backprop can't get through it. The standard fix (as in snnTorch) is a surrogate
gradient: the forward pass fires for real, while backprop uses the slope of a smooth stand-in,
    d spike / dV = 1 / (1 + SLOPE * |V - threshold|)^2      ("fast sigmoid")
The reset is left out of the gradient (snnTorch's default), so the gradient follows the charge.
"""

import torch

from .model import FALLOFF_SCALE, falloff
from .network import MNIST_PIXELS, Network, init_bounds

TICKS = 30
BETA = 0.9  # charge kept per tick (10% leaks away)
THRESHOLD = 1.0  # starting threshold for every neuron
MIN_THRESHOLD = 0.05
SLOPE = 25.0  # surrogate gradient sharpness (snnTorch default)


class Spike(torch.autograd.Function):
    """Forward: all-or-none step at 0. Backward: fast-sigmoid surrogate slope."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad / (1 + SLOPE * x.abs()) ** 2


spike_fn = Spike.apply


class SpikingModel:
    def __init__(self, net: Network, input_size: int = MNIST_PIXELS, ticks: int = TICKS, beta: float = BETA,
                 falloff_scale: float | None = FALLOFF_SCALE, seed: int = 0):
        self.net = net
        self.ticks = ticks
        self.beta = beta
        self.falloff_scale = falloff_scale
        self.first = torch.nonzero(net.node_layer == 0).flatten()
        self.outputs = torch.nonzero(net.pinned).flatten()
        if len(self.outputs) == 0:
            self.outputs = torch.nonzero(net.node_layer == net.node_layer.max()).flatten()
        gen = torch.Generator().manual_seed(seed + 2)
        bound = init_bounds(torch.tensor(input_size))
        self.w_in = (torch.rand(input_size, len(self.first), generator=gen) * 2 - 1) * bound
        self.threshold = torch.full((net.num_nodes,), THRESHOLD)
        self.last_spikes = None  # (ticks, batch, N) from the latest forward pass
        self.last_charge = None  # (ticks, batch, N) potential / threshold just before firing
        self.edgewise = False  # route spikes connection by connection (the original, slower way; tests compare)

    def effective_weights(self) -> torch.Tensor:
        net = self.net
        length = (net.positions[net.edge_dst] - net.positions[net.edge_src]).norm(dim=1)
        if not getattr(self, "learn_positions", False):  # learned movement: the error reaches the positions
            length = length.detach()
        return net.weights * falloff(length, self.falloff_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, input_size) pixels 0..1. Returns spike counts per output (batch, outputs)."""
        net = self.net
        batch = x.shape[0]
        drive = torch.zeros(batch, net.num_nodes, dtype=x.dtype)
        drive[:, self.first] = x @ self.w_in.to(x.dtype)
        constant = drive + net.biases.to(x.dtype)  # input that arrives every tick
        eff = self.effective_weights().to(x.dtype)
        threshold = self.threshold.to(x.dtype)

        v = torch.zeros(batch, net.num_nodes, dtype=x.dtype)
        s = torch.zeros_like(v)
        spikes, charge = [], []
        # all connections as one N x N matrix: each tick's incoming signal is one matrix multiply (fast both ways);
        # edgewise (for tests) routes every connection one by one instead, the original way
        n = net.num_nodes
        w = None if self.edgewise else torch.zeros(n, n, dtype=x.dtype).index_put(
            (net.edge_src, net.edge_dst), eff, accumulate=True)
        for _ in range(self.ticks):
            if self.edgewise:
                incoming = torch.zeros_like(v).index_add(1, net.edge_dst, s[:, net.edge_src] * eff)
            else:
                incoming = s @ w
            v = self.beta * v + incoming + constant
            charge.append((v / threshold).detach())
            s = spike_fn(v - threshold)
            v = v - s.detach() * threshold  # reset by subtraction, kept out of the gradient
            spikes.append(s)
        spikes = torch.stack(spikes)
        self.rates = spikes.mean(dim=0)  # (batch, N) spikes per tick, still in the gradient (for the activity rule)
        self.last_spikes = spikes.detach()
        self.last_charge = torch.stack(charge)
        return spikes.sum(dim=0)[:, self.outputs]

    def parameters(self):
        return [self.net.weights, self.net.biases, self.w_in, self.threshold]

    def after_step(self):
        """Keep every threshold positive after a gradient step."""
        self.threshold = self.threshold.detach().clamp_min(MIN_THRESHOLD)
