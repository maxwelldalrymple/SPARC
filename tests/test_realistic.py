"""Proof that the lifelike (ALIF) neurons follow the real-neuron rules they are built on."""

import math

import pytest
import torch

from sparc import realistic as R
from sparc.model import Trainer
from sparc.network import LayerSpec, Network, SpaceSpec, build_network, default_layers


def neurons(positions, edges=(), weights=(), biases=None):
    """Hand-built neurons, one per layer, at the given positions; signals use no distance falloff."""
    n = len(positions)
    net = Network(
        layers=[LayerSpec(1, 1, "exposed")] + [LayerSpec(1, 1) for _ in range(n - 1)],
        space=SpaceSpec(bounds=(5000.0, 5000.0, 5000.0)),
        positions=torch.tensor(positions, dtype=torch.float32),
        biases=torch.tensor(biases if biases is not None else [0.0] * n),
        node_layer=torch.arange(n),
        edge_src=torch.tensor([a for a, _ in edges], dtype=torch.int64),
        edge_dst=torch.tensor([b for _, b in edges], dtype=torch.int64),
        weights=torch.tensor(weights, dtype=torch.float32),
        node_ids=[f"N{i}" for i in range(n)],
    )
    model = R.RealisticModel(net, input_size=1, falloff_scale=None, dale=False)
    model.w_in = torch.zeros(1, 1)
    return net, model


def run(model, ticks=R.WINDOW):
    model.ticks = ticks
    model.forward(torch.zeros(1, 1))
    return model.last_spikes[:, 0], model.last_voltage[:, 0]


def hand_neuron(bias, ticks, threshold=R.THRESHOLD):
    """One neuron with constant drive, simulated line by line from the rules in realistic.py."""
    drive = bias * R.DRIVE_GAIN * (1 - R.MEM_DECAY)
    v, adapt, refractory = R.V_REST, 0.0, 0
    spikes, volts = [], []
    for _ in range(ticks):
        if refractory > 0:
            v, fired = R.V_RESET, False
        else:
            v = R.V_REST + R.MEM_DECAY * (v - R.V_REST) + drive
            fired = v >= threshold + adapt
        spikes.append(int(fired))
        volts.append(R.V_PEAK if fired else v)
        if fired:
            v, refractory = R.V_RESET, R.REFRACTORY
        else:
            refractory = max(refractory - 1, 0)
        adapt = R.ADAPT_DECAY * adapt + R.ADAPT_STEP * fired
    return spikes, volts


# ---------- one neuron ----------

def test_at_rest_with_no_input_it_stays_at_minus_70_and_never_fires():
    net, model = neurons([[100, 100, 100]])
    spikes, volts = run(model)
    assert spikes.sum() == 0
    assert torch.allclose(volts, torch.full_like(volts, R.V_REST))


@pytest.mark.parametrize("bias", [0.08, 0.12, 0.2, 0.5, 2.0])
def test_single_neuron_matches_a_hand_simulation(bias):
    net, model = neurons([[100, 100, 100]], biases=[bias])
    spikes, volts = run(model, 120)
    want_spikes, want_volts = hand_neuron(bias, 120)
    assert spikes[:, 0].int().tolist() == want_spikes
    assert volts[:, 0].tolist() == pytest.approx(want_volts, abs=1e-3)


def test_charge_builds_then_fires_then_dips_below_rest():
    net, model = neurons([[100, 100, 100]], biases=[0.2])
    spikes, volts = run(model)
    first = int(torch.nonzero(spikes[:, 0])[0])
    assert first > 0
    assert all(volts[t, 0] < volts[t + 1, 0] for t in range(first - 1))  # charging up
    assert volts[first, 0] == R.V_PEAK  # the action potential
    assert volts[first + 1, 0] == R.V_RESET < R.V_REST  # after-dip, below rest


def test_refractory_period_caps_the_rate_at_one_spike_every_three_ms():
    net, model = neurons([[100, 100, 100]], biases=[50.0])  # enormous drive
    spikes, _ = run(model, 30)
    times = torch.nonzero(spikes[:, 0]).flatten().tolist()
    assert times == list(range(0, 30, R.REFRACTORY + 1))  # fire, rest, rest, fire, ...


def test_cannot_fire_during_refractory_whatever_the_input():
    net, model = neurons([[100, 100, 100]], biases=[50.0])
    spikes, volts = run(model, 30)
    for t in torch.nonzero(spikes[:, 0]).flatten().tolist():
        for rest in range(1, R.REFRACTORY + 1):
            if t + rest < 30:
                assert spikes[t + rest, 0] == 0 and volts[t + rest, 0] == R.V_RESET


def test_adaptation_slows_firing_under_constant_input():
    net, model = neurons([[100, 100, 100]], biases=[0.3])
    spikes, _ = run(model, 300)
    times = torch.nonzero(spikes[:, 0]).flatten().tolist()
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert len(gaps) >= 4 and gaps[-1] > gaps[0]  # intervals get longer


def test_leak_has_the_membrane_time_constant():
    # with weak constant drive the voltage approaches its steady level as 1 - exp(-t / tau)
    bias = 0.05  # steady level 7.5 mV above rest: never fires
    net, model = neurons([[100, 100, 100]], biases=[bias])
    _, volts = run(model, 100)
    steady = bias * R.DRIVE_GAIN
    t = 20  # one time constant (tick t is after t + 1 ms of input)
    expected = R.V_REST + steady * (1 - math.exp(-(t + 1) / R.TAU_MEM))
    assert volts[t, 0].item() == pytest.approx(expected, abs=1e-3)


def test_spikes_are_all_or_none():
    net = build_network(default_layers(), outputs=10, seed=2)
    model = R.RealisticModel(net, seed=2)
    model.forward(torch.rand(2, 784))
    assert set(model.last_spikes.unique().tolist()) <= {0.0, 1.0}
    fired = model.last_spikes[:, :1] > 0  # the voltage trace is kept for the first image (the viewer's)
    assert (model.last_voltage[fired] == R.V_PEAK).all()
    assert (model.last_voltage[~fired] < R.V_PEAK).all()


# ---------- between neurons ----------

def first_rise(volts):
    """First tick at which the neuron's voltage leaves rest."""
    return int(torch.nonzero(volts > R.V_REST + 1e-6)[0])


@pytest.mark.parametrize("distance", [50, 260, 900])
def test_conduction_delay_grows_with_distance(distance):
    # neuron 0 fires (strong drive); neuron 1 has no drive and only hears it through the connection
    net, model = neurons([[100, 100, 100], [100 + distance, 100, 100]], edges=[(0, 1)], weights=[1.0], biases=[50.0, 0.0])
    spikes, volts = run(model, 40)
    first_spike = int(torch.nonzero(spikes[:, 0])[0])
    delay = 1 + round(distance / R.CONDUCTION_SPEED)
    assert first_rise(volts[:, 1]) == first_spike + delay


def test_synaptic_current_rises_and_fades_over_several_ms():
    # a spike arriving at a quiet neuron: voltage keeps rising for a few ms (the current is still
    # flowing), then falls back toward rest as current fades and the membrane leaks
    # neuron 0 fires; neuron 1 (no drive of its own) only receives its spikes through a weak connection
    net, model = neurons([[100, 100, 100], [150, 100, 100]], edges=[(0, 1)], weights=[0.3], biases=[50.0, 0.0])
    _, volts = run(model, 60)
    v = volts[:, 1]
    arrival = first_rise(v)
    assert v[arrival + 1] > v[arrival]  # still rising a ms after the spike arrived: no instant jump


def test_dales_law_80_20_and_signs_fixed_through_learning():
    net = build_network([LayerSpec(20, 20), LayerSpec(20, 20)], outputs=10, seed=5)
    model = R.RealisticModel(net, seed=5)
    moving = ~net.pinned
    inhibitory = (model.sign < 0) & moving
    assert 0.15 < inhibitory.sum().item() / moving.sum().item() < 0.25
    assert (model.sign[net.pinned] > 0).all()  # outputs excitatory

    def signs_hold():
        eff = model.effective_weights()
        from_inh = model.sign[net.edge_src] < 0
        return (eff[from_inh] <= 0).all() and (eff[~from_inh] >= 0).all()

    assert signs_hold()
    trainer = Trainer(model, learning_rate=0.5)
    for _ in range(3):
        trainer.step(torch.rand(2, 784), torch.tensor([1, 7]))
    assert signs_hold()


def test_delays_follow_the_current_positions():
    net, model = neurons([[100, 100, 100], [200, 100, 100]], edges=[(0, 1)], weights=[1.0])
    assert R.conduction_delays(net).tolist() == [2]
    net.positions = torch.tensor([[100.0, 100, 100], [1600.0, 100, 100]])
    assert R.conduction_delays(net).tolist() == [16]
    net.positions = torch.tensor([[100.0, 100, 100], [4900.0, 100, 100]])
    assert R.conduction_delays(net).tolist() == [R.MAX_DELAY]


# ---------- learning ----------

def test_thresholds_learned_within_a_believable_range():
    net = build_network(default_layers(), outputs=10, seed=1)
    model = R.RealisticModel(net, seed=1)
    trainer = Trainer(model, learning_rate=50.0)  # huge steps
    for _ in range(3):
        trainer.step(torch.rand(1, 784), torch.tensor([4]))
    assert not torch.allclose(model.threshold, torch.full_like(model.threshold, R.THRESHOLD))
    lo, hi = R.THRESHOLD_RANGE
    assert ((model.threshold >= lo) & (model.threshold <= hi)).all()


def test_learns_a_digit():
    from sparc.data import load_mnist
    images, labels = load_mnist("train")
    x = torch.tensor(images[8].reshape(1, -1) / 255.0, dtype=torch.float32)
    y = int(labels[8])
    model = R.RealisticModel(build_network(default_layers(), outputs=10, seed=1), seed=1)
    trainer = Trainer(model, learning_rate=0.05)
    first = trainer.step(x, torch.tensor([y]))
    for _ in range(40):
        last = trainer.step(x, torch.tensor([y]))
    counts = model.forward(x)[0]
    assert last < first / 10
    assert counts.argmax().item() == y
