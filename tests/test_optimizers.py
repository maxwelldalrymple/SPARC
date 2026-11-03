"""Momentum and Adam: the same updates PyTorch's own optimisers make, and the memory of each connection
follows it through rewiring (grown connections start fresh, pruned ones are forgotten)."""

import torch

from sparc.model import SignalModel, Trainer
from sparc.network import build_network
from tests.test_model import LAYERS, batch


def fresh(seed=30):
    net = build_network(LAYERS, seed=seed, input_size=5, outputs=3)
    net.positions, net.weights, net.biases = net.positions.double(), net.weights.double(), net.biases.double()
    model = SignalModel(net, input_size=5)
    model.w_in = model.w_in.double()
    return model


def reference_steps(optimizer, steps, **kwargs):
    """The parameters after `steps` steps of torch.optim on a copy of the same network."""
    model = fresh()
    params = [p.detach().clone().requires_grad_(True) for p in model.parameters()]
    opt = optimizer(params, **kwargs)
    x, labels = batch(), torch.tensor([0, 1, 2, 0])
    for _ in range(steps):
        model.net.weights, model.net.biases, model.w_in = params[:3]
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model.forward(x), labels).backward()
        opt.step()
    return [p.detach() for p in params]


def our_steps(name, steps, lr):
    model = fresh()
    trainer = Trainer(model, learning_rate=lr, optimizer=name)
    x, labels = batch(), torch.tensor([0, 1, 2, 0])
    for _ in range(steps):
        trainer.step(x, labels)
    return [p.detach() for p in model.parameters()]


def test_momentum_matches_torch_sgd_momentum():
    want = reference_steps(torch.optim.SGD, 5, lr=0.1, momentum=0.9)
    for got, w in zip(our_steps("momentum", 5, 0.1), want):
        assert torch.allclose(got, w, atol=1e-10)


def test_adam_matches_torch_adam():
    want = reference_steps(torch.optim.Adam, 5, lr=0.01)
    for got, w in zip(our_steps("adam", 5, 0.01), want):
        assert torch.allclose(got, w, atol=1e-10)


def test_adam_memory_follows_connections_through_rewiring():
    model = fresh()
    trainer = Trainer(model, learning_rate=0.01, optimizer="adam")
    x, labels = batch(), torch.tensor([0, 1, 2, 0])
    trainer.step(x, labels)
    before = dict(zip(model.net.uids().tolist(), trainer.state[0]["m"].tolist()))
    keep = torch.ones(model.net.num_edges, dtype=torch.bool)
    keep[::3] = False  # prune every third connection
    model.net.remove_edges(keep)
    model.net.add_edges([0], [model.net.num_nodes - 1], torch.tensor([0.1], dtype=torch.float64))
    new_uid = int(model.net.uids()[-1])
    trainer._buffers(0, torch.zeros(model.net.num_edges, dtype=torch.float64))
    after = dict(zip(model.net.uids().tolist(), trainer.state[0]["m"].tolist()))
    assert after[new_uid] == 0.0  # grown: fresh memory
    for uid, m in after.items():
        if uid != new_uid:
            assert m == before[uid]  # survivors keep theirs
    assert not set(after) - set(before) - {new_uid}  # pruned ones are gone
