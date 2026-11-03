"""The compiled look (fastspike) is the same model as the PyTorch tick loop: same answers, same firing, same
gradients for every learned tensor, with either readout and with the activity rule's firing rates in the loss."""

import pytest
import torch

from sparc import realistic as R
from sparc import spiking
from sparc.network import LayerSpec, SpaceSpec, build_network


def run(fast, readout, seed=3):
    torch.manual_seed(0)
    net = build_network([LayerSpec(6, 6, "exposed"), LayerSpec(4, 4, "exposed")],
                        SpaceSpec(bounds=(550.0, 1000.0, 1000.0)), seed=seed, outputs=10, density=0.4)
    model = R.RealisticModel(net, gain=0.6, readout=readout, conduction_speed=300.0, seed=seed)
    model.fast = fast
    model.ticks = 30
    leaves = [net.weights, net.biases, model.w_in, model.threshold, net.positions]
    for t in leaves:
        t.requires_grad_(True)
        t.grad = None
    model.learn_positions = True
    x = (torch.rand(12, 784, generator=torch.Generator().manual_seed(1), dtype=torch.float64) - 0.3)
    model.w_in = model.w_in.double().detach().requires_grad_(True)
    leaves[2] = model.w_in
    out = model.forward(x)
    loss = torch.nn.functional.cross_entropy(out, torch.arange(12) % 10) + ((model.rates - 0.02) ** 2).sum()
    loss.backward()
    return out.detach(), model.last_spikes.clone(), [t.grad.clone() for t in leaves]


@pytest.mark.parametrize("readout", ["voltage", "spikes"])
def test_compiled_look_matches_the_tick_loop(readout):
    spiking.SLOPE, old = 5.0, spiking.SLOPE
    try:
        out_f, spikes_f, grads_f = run(True, readout)
        out_s, spikes_s, grads_s = run(False, readout)
    finally:
        spiking.SLOPE = old
    assert spikes_f.sum() > 0
    assert torch.equal(spikes_f.float(), spikes_s.float())
    assert torch.allclose(out_f.double(), out_s.double(), rtol=1e-4, atol=1e-5)
    for f, s in zip(grads_f, grads_s):
        assert torch.allclose(f.double(), s.double(), rtol=1e-3, atol=1e-6), (f - s).abs().max()
