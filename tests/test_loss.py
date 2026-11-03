"""The count loss and the keep-alive activity rule."""

import torch

from sparc.model import COUNT_TARGET, MIN_RATE, Trainer, activity_penalty, task_loss
from sparc.network import build_network, default_layers
from sparc.realistic import RealisticModel


def test_count_loss_is_squared_error_to_right_high_wrong_low():
    right, wrong = COUNT_TARGET
    counts = torch.full((2, 10), wrong)
    labels = torch.tensor([3, 7])
    counts[0, 3] = counts[1, 7] = right
    assert task_loss("count", counts, labels) == 0  # exactly on target
    counts[0, 0] = wrong + 2  # one wrong answer fires 2 too many
    assert torch.isclose(task_loss("count", counts, labels), torch.tensor(4 / 20))


def test_ce_loss_is_cross_entropy():
    logits, labels = torch.randn(4, 10), torch.tensor([0, 1, 2, 3])
    assert torch.equal(task_loss("ce", logits, labels), torch.nn.functional.cross_entropy(logits, labels))


class Rates:
    def __init__(self, rates):
        self.rates = rates


def test_activity_penalty_only_counts_neurons_below_the_minimum():
    busy = torch.full((8, 4), MIN_RATE * 3)
    assert activity_penalty(Rates(busy)) == 0
    half = busy.clone()
    half[:, 0] = MIN_RATE / 2  # one of four neurons fires half the minimum
    assert torch.isclose(activity_penalty(Rates(half)), torch.tensor(0.25 / 4))


def test_activity_rule_wakes_silent_neurons():
    net = build_network(default_layers(), seed=3, outputs=10, density=0.2)
    model = RealisticModel(net, seed=3)
    x = torch.rand(16, 784) * 0.5
    labels = torch.randint(0, 10, (16,))
    with torch.no_grad():
        model.forward(x)
    dead_before = (model.last_spikes.mean(dim=(0, 1)) == 0).sum()
    trainer = Trainer(model, learning_rate=0.01, optimizer="adam", activity=10.0)
    for _ in range(30):
        trainer.step(x, labels)
    with torch.no_grad():
        model.forward(x)
    assert (model.last_spikes.mean(dim=(0, 1)) == 0).sum() < dead_before
