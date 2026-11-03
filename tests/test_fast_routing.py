"""Proof that the fast spike routing (matrix multiplies) gives exactly the old per-connection answers and gradients."""

import pytest
import torch

from sparc import realistic as R
from sparc import spiking as S
from sparc.network import build_network, default_layers


def answers_and_grads(make_model, edgewise):
    net = build_network(default_layers(), outputs=10, seed=3)
    model = make_model(net)
    model.edgewise = edgewise
    model.fast = False  # the two PyTorch routings (the compiled look has its own test: test_fastspike.py)
    leaves = [net.weights, net.biases, model.w_in]
    for t in leaves:
        t.requires_grad_(True)
    x = torch.rand(8, model.w_in.shape[0], generator=torch.Generator().manual_seed(0))
    out = model.forward(x)
    out.pow(2).sum().backward()
    return out.detach(), [t.grad.clone() for t in leaves]


@pytest.mark.parametrize("make_model", [
    lambda net: R.RealisticModel(net),
    lambda net: R.RealisticModel(net, readout="voltage", conduction_speed=300.0),
    lambda net: S.SpikingModel(net),
], ids=["lifelike", "lifelike-voltage", "spiking"])
def test_fast_routing_matches_per_connection_routing(make_model):
    out_fast, grads_fast = answers_and_grads(make_model, edgewise=False)
    out_slow, grads_slow = answers_and_grads(make_model, edgewise=True)
    assert out_fast.abs().sum() > 0
    assert torch.allclose(out_fast, out_slow, atol=1e-5)
    for fast, slow in zip(grads_fast, grads_slow):
        assert torch.allclose(fast, slow, atol=1e-5)
