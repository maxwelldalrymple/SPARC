"""Biases (node mass) and weights start random the way PyTorch recommends: uniform in +-1/sqrt(fan_in)."""

import math

import torch

from sparc.network import LayerSpec, build_network, default_layers

LAYERS = default_layers()  # 5x5 -> 6x6 -> 6x6 -> 6x6 -> 5x5


def layer_mask(net, li):
    return net.node_layer == li


def test_bias_ranges_follow_fan_in_per_layer():
    net = build_network(LAYERS)
    # layer 0 is fed by 784 pixels; layer 1 by 25 nodes; layers 2-4 by 36 nodes each
    expected = {0: 1 / math.sqrt(784), 1: 1 / math.sqrt(25), 2: 1 / 6, 3: 1 / 6, 4: 1 / 6}
    for li, bound in expected.items():
        b = net.biases[layer_mask(net, li)]
        assert b.abs().max() <= bound
        assert b.abs().max() > bound * 0.7  # actually spread out, not squashed near zero


def test_weight_range_follows_fan_in_of_the_node_fed():
    net = build_network(LAYERS)
    fan_in = torch.bincount(net.edge_dst, minlength=net.num_nodes).float()
    bound = 1 / fan_in[net.edge_dst].sqrt()
    assert (net.weights.abs() <= bound).all()


def test_values_are_random_with_both_signs_and_vary_by_seed():
    a = build_network(LAYERS, seed=0)
    b = build_network(LAYERS, seed=1)
    assert (a.biases < 0).any() and (a.biases > 0).any()
    assert (a.weights < 0).any() and (a.weights > 0).any()
    assert len(set(a.biases.tolist())) == a.num_nodes  # every node gets its own value
    assert not torch.equal(a.biases, b.biases)
    assert torch.equal(a.biases, build_network(LAYERS, seed=0).biases)  # same seed, same network


def test_values_are_roughly_uniform():
    # big layers: about half the values should fall in the inner half of the range
    net = build_network([LayerSpec(30, 30), LayerSpec(30, 30)], input_size=100)
    w = net.weights / (1 / 30)  # scale to [-1, 1]
    inner = (w.abs() < 0.5).float().mean().item()
    assert 0.47 < inner < 0.53
    assert abs(w.mean().item()) < 0.01


def test_first_layer_input_size_sets_its_weight_range():
    net = build_network(LAYERS, input_size=4)
    # weights into layer 1 are fed by 25 first-layer nodes, unaffected by input_size
    assert net.weights.abs().max() <= 1 / 5
