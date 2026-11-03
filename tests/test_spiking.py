"""Proof that the spiking (all-or-none, threshold) neurons behave as specified."""

import pytest
import torch

from sparc.model import Trainer
from sparc.network import LayerSpec, Network, SpaceSpec, build_network, default_layers
from sparc.spiking import BETA, MIN_THRESHOLD, SLOPE, SpikingModel, spike_fn


def chain(n=3, weight=1.0):
    """Nodes in a line 0 -> 1 -> 2 ..., one node per layer, all at the same spot (falloff 1)."""
    layers = [LayerSpec(1, 1, "exposed")] + [LayerSpec(1, 1) for _ in range(n - 1)]
    return Network(
        layers=layers,
        space=SpaceSpec(),
        positions=torch.full((n, 3), 500.0),
        biases=torch.zeros(n),
        node_layer=torch.arange(n),
        edge_src=torch.arange(n - 1),
        edge_dst=torch.arange(1, n),
        weights=torch.full((n - 1,), weight),
        node_ids=[f"N{i}" for i in range(n)],
    )


def single_neuron_trace(current, ticks, beta=BETA, threshold=1.0):
    """Hand simulation of one LIF neuron with constant input: V <- beta V + I; fire at >= threshold;
    subtract threshold."""
    v, spikes = 0.0, []
    for _ in range(ticks):
        v = beta * v + current
        fired = v >= threshold
        spikes.append(int(fired))
        if fired:
            v -= threshold
    return spikes


# ---------- the spike itself ----------

def test_all_or_none_fires_at_threshold_and_never_below():
    x = torch.tensor([-1.0, -1e-6, 0.0, 1e-6, 5.0])  # V - threshold
    assert spike_fn(x).tolist() == [0, 0, 1, 1, 1]


def test_surrogate_gradient_is_the_fast_sigmoid_slope():
    x = torch.tensor([-0.5, -0.02, 0.0, 0.1, 2.0], requires_grad=True)
    spike_fn(x).sum().backward()
    assert torch.allclose(x.grad, 1 / (1 + SLOPE * x.detach().abs()) ** 2)


# ---------- one neuron, against a hand simulation ----------

@pytest.mark.parametrize("current", [0.05, 0.15, 0.3, 0.75, 1.6])
def test_charge_leak_fire_and_subtract_reset_match_hand_simulation(current):
    net = chain(1)
    model = SpikingModel(net, input_size=1, ticks=40, falloff_scale=None)
    net.biases = torch.tensor([current])  # constant input every tick
    model.w_in = torch.zeros(1, 1)
    model.forward(torch.zeros(1, 1))
    got = model.last_spikes[:, 0, 0].int().tolist()
    assert got == single_neuron_trace(current, 40)


def test_leak_means_weak_input_never_fires():
    # steady charge with constant input I is I / (1 - beta) = 10 I; below threshold for I < 0.1
    net = chain(1)
    model = SpikingModel(net, input_size=1, ticks=200, falloff_scale=None)
    net.biases = torch.tensor([0.099])
    model.w_in = torch.zeros(1, 1)
    model.forward(torch.zeros(1, 1))
    assert model.last_spikes.sum() == 0


def test_stronger_input_fires_more_often():
    counts = [sum(single_neuron_trace(i, 60)) for i in (0.2, 0.4, 0.8)]
    assert counts[0] < counts[1] < counts[2]


def test_outputs_are_only_ever_zero_or_one():
    net = build_network(default_layers(), outputs=10, seed=2)
    model = SpikingModel(net, seed=2)
    model.forward(torch.rand(3, 784))
    assert set(model.last_spikes.unique().tolist()) <= {0.0, 1.0}


# ---------- signals between neurons ----------

def test_a_spike_takes_one_tick_per_connection():
    # first neuron fires every tick; each next one is driven only by the spike before it
    net = chain(4, weight=2.0)
    model = SpikingModel(net, input_size=1, ticks=10, falloff_scale=None)
    net.biases = torch.tensor([2.0, 0.0, 0.0, 0.0])
    model.w_in = torch.zeros(1, 1)
    model.forward(torch.zeros(1, 1))
    first_spike = [int(torch.nonzero(model.last_spikes[:, 0, i])[0]) for i in range(4)]
    assert first_spike == [0, 1, 2, 3]


def test_silent_neuron_sends_nothing():
    # a neuron below threshold passes on no signal at all, however large its weight
    net = chain(2, weight=100.0)
    model = SpikingModel(net, input_size=1, ticks=30, falloff_scale=None)
    net.biases = torch.tensor([0.05, 0.0])  # never reaches threshold (steady charge 0.5)
    model.w_in = torch.zeros(1, 1)
    model.forward(torch.zeros(1, 1))
    assert model.last_spikes[:, 0, 1].sum() == 0


def test_answer_is_spike_count_of_each_output():
    net = build_network(default_layers(), outputs=10, seed=4)
    model = SpikingModel(net, seed=4)
    counts = model.forward(torch.rand(2, 784))
    assert torch.equal(counts, model.last_spikes.sum(dim=0)[:, model.outputs])


# ---------- learning ----------

def test_thresholds_are_learned_and_stay_positive():
    net = build_network(default_layers(), outputs=10, seed=1)
    model = SpikingModel(net, seed=1)
    before = model.threshold.clone()
    trainer = Trainer(model, learning_rate=5.0)  # huge steps, to push thresholds hard
    x, y = torch.rand(1, 784), torch.tensor([3])
    for _ in range(5):
        trainer.step(x, y)
    assert not torch.equal(model.threshold, before)
    assert (model.threshold >= MIN_THRESHOLD).all()


def test_learns_a_digit_by_firing_its_output_most():
    from sparc.data import load_mnist
    images, labels = load_mnist("train")
    x = torch.tensor(images[8].reshape(1, -1) / 255.0, dtype=torch.float32)
    y = int(labels[8])
    model = SpikingModel(build_network(default_layers(), outputs=10, seed=1), seed=1)
    trainer = Trainer(model, learning_rate=0.05)
    first = trainer.step(x, torch.tensor([y]))
    for _ in range(80):
        last = trainer.step(x, torch.tensor([y]))
    counts = model.forward(x)[0]
    assert last < first
    assert counts.argmax().item() == y and counts[y] > counts.sum() / 2
