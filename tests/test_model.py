"""Proof that forward prop, backprop and gradient descent on the physical network are correct."""

import pytest
import torch

from sparc.model import FALLOFF_SCALE, SignalModel, Trainer, falloff
from sparc.network import LayerSpec, build_network

LAYERS = [LayerSpec(2, 2, "exposed"), LayerSpec(2, 3), LayerSpec(1, 3, "exposed")]  # 4 -> 6 -> 3 -> outputs


def tiny(outputs=3, seed=30, double=True):
    """A small network whose random start leaves every layer active: with a whole layer at relu 0
    ("dead"), no signal or gradient could get through and the tests would prove nothing."""
    net = build_network(LAYERS, seed=seed, input_size=5, outputs=outputs)
    if double:
        net.positions = net.positions.double()
        net.weights = net.weights.double()
        net.biases = net.biases.double()
    model = SignalModel(net, input_size=5)
    model.forward(batch(double=double))
    for li in range(len(LAYERS)):
        assert (model.last_activations[:, net.node_layer == li] > 0).any(), f"layer {li} is dead"
    return net


def dense_mlp(net, model, x):
    """Ordinary layer-by-layer MLP built from the same numbers: W matrices from the edge list."""
    layer_of = net.node_layer
    n_layers = len(net.layers)
    h = torch.relu(x @ model.w_in + net.biases[layer_of == 0])
    for li in range(1, n_layers):
        src_nodes = torch.nonzero(layer_of == li - 1).flatten()
        dst_nodes = torch.nonzero(layer_of == li).flatten()
        W = torch.zeros(len(src_nodes), len(dst_nodes), dtype=x.dtype)
        for s, d, w in zip(net.edge_src.tolist(), net.edge_dst.tolist(), net.weights.tolist()):
            if layer_of[s] == li - 1 and layer_of[d] == li:
                W[(src_nodes == s).nonzero().item(), (dst_nodes == d).nonzero().item()] = w
        pre = h @ W + net.biases[dst_nodes]
        h = pre if li == n_layers - 1 else torch.relu(pre)  # output row is linear
    return h


def batch(seed=0, n=4, double=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 5, generator=g)
    return x.double() if double else x


# ---------- forward pass ----------

def test_without_falloff_it_is_exactly_an_ordinary_mlp():
    net = tiny()
    model = SignalModel(net, input_size=5, falloff_scale=None)
    model.w_in = model.w_in.double()
    x = batch()
    assert torch.allclose(model.forward(x), dense_mlp(net, model, x), atol=1e-12)


def test_signal_needs_one_tick_per_layer_to_reach_the_answer():
    net = tiny()
    layers = len(net.layers)  # 3 layers + the output row
    model = SignalModel(net, input_size=5, ticks=layers - 1)
    model.w_in = model.w_in.double()
    a, b = batch(1), batch(2)
    assert torch.allclose(model.forward(a), model.forward(b))  # too few ticks: the image hasn't arrived
    model.ticks = layers
    assert not torch.allclose(model.forward(a), model.forward(b))


def test_extra_ticks_change_nothing_without_loops():
    net = tiny()
    model = SignalModel(net, input_size=5, ticks=len(net.layers))
    model.w_in = model.w_in.double()
    x = batch()
    exact = model.forward(x)
    model.ticks += 5
    assert torch.allclose(model.forward(x), exact, atol=1e-12)


def test_loops_feed_back_and_change_the_answer_over_ticks():
    net = tiny()
    last_hidden = torch.nonzero(net.node_layer == 1).flatten()[0]
    first = torch.nonzero(net.node_layer == 0).flatten()[0]
    net.edge_src = torch.cat([net.edge_src, last_hidden.view(1)])  # backwards connection: a loop
    net.edge_dst = torch.cat([net.edge_dst, first.view(1)])
    net.weights = torch.cat([net.weights, torch.tensor([0.9], dtype=torch.float64)])
    model = SignalModel(net, input_size=5, ticks=len(net.layers))
    model.w_in = model.w_in.double()
    x = batch()
    short = model.forward(x)
    model.ticks += 3
    assert not torch.allclose(model.forward(x), short)


def test_falloff_formula_and_effect():
    assert falloff(torch.tensor([0.0, FALLOFF_SCALE, 3 * FALLOFF_SCALE])).tolist() == pytest.approx([1, 0.5, 0.25])
    net = tiny()
    model = SignalModel(net, input_size=5)
    length = (net.positions[net.edge_dst] - net.positions[net.edge_src]).norm(dim=1)
    assert torch.allclose(model.effective_weights(), net.weights / (1 + length / FALLOFF_SCALE))
    # moving every node twice as far apart weakens every connection
    before = model.effective_weights().abs()
    net.positions = net.positions * 2
    assert torch.all(model.effective_weights().abs() < before)


# ---------- backprop ----------

def test_backprop_matches_finite_differences():
    # torch.autograd.gradcheck compares every gradient with (f(p + h) - f(p - h)) / 2h, in double
    net = tiny(seed=4)
    first = torch.nonzero(net.node_layer == 0).flatten()[1]
    hidden = torch.nonzero(net.node_layer == 1).flatten()[2]
    net.edge_src = torch.cat([net.edge_src, hidden.view(1)])  # include a loop, so this is through time
    net.edge_dst = torch.cat([net.edge_dst, first.view(1)])
    net.weights = torch.cat([net.weights, torch.tensor([0.4], dtype=torch.float64)])
    model = SignalModel(net, input_size=5)
    model.w_in = model.w_in.double()
    x, labels = batch(3), torch.tensor([0, 1, 2, 1])

    def loss(weights, biases, w_in):
        net.weights, net.biases, model.w_in = weights, biases, w_in
        return torch.nn.functional.cross_entropy(model.forward(x), labels)

    params = [p.detach().clone().requires_grad_(True) for p in (net.weights, net.biases, model.w_in)]
    assert torch.autograd.gradcheck(loss, params, eps=1e-6, atol=1e-6)


# ---------- gradient descent ----------

def test_one_step_is_exactly_parameter_minus_lr_times_gradient():
    net = tiny()
    model = SignalModel(net, input_size=5)
    model.w_in = model.w_in.double()
    x, labels = batch(), torch.tensor([0, 1, 2, 0])
    params = [p.detach().clone().requires_grad_(True) for p in (net.weights, net.biases, model.w_in)]
    net.weights, net.biases, model.w_in = params
    torch.nn.functional.cross_entropy(model.forward(x), labels).backward()
    expected = [p.detach() - 0.1 * p.grad for p in params]
    net.weights, net.biases, model.w_in = [p.detach() for p in params]

    trainer = Trainer(model, learning_rate=0.1)
    trainer.step(x, labels)
    for got, want in zip((net.weights, net.biases, model.w_in), expected):
        assert torch.allclose(got, want, atol=1e-12)
    # the recorded gradient size is the L2 norm of every parameter's gradient together
    want_norm = torch.sqrt(sum((p.grad ** 2).sum() for p in params)).item()
    assert abs(trainer.grad_norm - want_norm) < 1e-9


def test_learns_a_digit():
    from sparc.data import load_mnist
    from sparc.network import default_layers
    images, labels = load_mnist("train")
    x = torch.tensor(images[8].reshape(1, -1) / 255.0, dtype=torch.float32)
    y = torch.tensor([int(labels[8])])
    model = SignalModel(build_network(default_layers(), outputs=10))
    trainer = Trainer(model, learning_rate=0.05)
    losses = [trainer.step(x, y) for _ in range(150)]
    assert losses[-1] < losses[0] / 5
    assert trainer.probs.argmax().item() == y.item() and trainer.probs[0, y].item() > 0.8


def test_new_connections_from_collisions_are_learned_too():
    net = tiny(double=False)
    model = SignalModel(net, input_size=5)
    trainer = Trainer(model, learning_rate=0.1)
    x, labels = batch(double=False), torch.tensor([0, 1, 2, 0])
    trainer.step(x, labels)
    # a collision adds a connection between two hidden nodes
    hidden = torch.nonzero(net.node_layer == 1).flatten()
    net.edge_src = torch.cat([net.edge_src, hidden[0].view(1)])
    net.edge_dst = torch.cat([net.edge_dst, hidden[1].view(1)])
    net.weights = torch.cat([net.weights, torch.tensor([0.3])])
    before = net.weights[-1].item()
    trainer.step(x, labels)
    assert net.weights.shape[0] == net.edge_src.shape[0]
    assert net.weights[-1].item() != before


def test_biases_change_so_mass_changes():
    from sparc.dynamics import DynamicsMotion
    net = tiny(double=False)
    model = SignalModel(net, input_size=5)
    motion = DynamicsMotion(net)
    mass_before = motion.mass().copy()
    Trainer(model, learning_rate=0.5).step(batch(double=False), torch.tensor([0, 1, 2, 0]))
    assert not (motion.mass() == mass_before).all()
