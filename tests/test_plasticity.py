"""Proof for the living wiring: sparse local starting connections, growth from activity, pruning of
unused connections, personal-space repulsion, and recording connections that come and go."""

import json

import numpy as np
import pytest
import torch

from sparc import plasticity as P
from sparc.dynamics import REPULSION_RANGE, DynamicsMotion, repulsion_forces
from sparc.network import LayerSpec, build_network, default_layers, sparse_by_distance
from sparc.recorder import RunRecorder


# ---------- sparse starting wiring ----------

def test_sparse_wiring_density_and_locality():
    gen = torch.Generator().manual_seed(0)
    pa = torch.rand(400, 3) * 1000
    pb = torch.rand(400, 3) * 1000
    keep = sparse_by_distance(pa, pb, 0.2, gen)
    assert 0.18 < keep.float().mean().item() < 0.24
    d = torch.cdist(pa, pb)
    assert d[keep].mean() < d.mean() * 0.85  # kept connections are clearly shorter: local wiring
    assert keep.any(dim=1).all() and keep.any(dim=0).all()  # everyone has a way in and out


def test_sparse_network_keeps_every_node_connected():
    net = build_network(default_layers(), outputs=10, seed=2, density=0.2)
    full = build_network(default_layers(), outputs=10, seed=2)
    assert 0.15 < net.num_edges / full.num_edges < 0.3
    fan_in = torch.bincount(net.edge_dst, minlength=net.num_nodes)
    fan_out = torch.bincount(net.edge_src, minlength=net.num_nodes)
    assert (fan_in[net.node_layer > 0] >= 1).all()
    assert (fan_out[~net.pinned] >= 1).all()


def test_no_density_means_fully_connected_as_before():
    a = build_network(default_layers(), seed=4)
    b = build_network(default_layers(), seed=4, density=None)
    assert torch.equal(a.edge_src, b.edge_src) and a.num_edges == 25 * 36 + 36 * 36 * 2 + 36 * 25


# ---------- connection ids ----------

def test_connection_ids_survive_adding_and_pruning():
    net = build_network([LayerSpec(2, 2), LayerSpec(2, 2)])
    assert net.uids().tolist() == list(range(16))
    net.add_edges([0, 1], [2, 3], [0.1, 0.2])
    assert net.uids().tolist()[-2:] == [16, 17]
    keep = torch.ones(net.num_edges, dtype=torch.bool)
    keep[[0, 5, 16]] = False
    net.remove_edges(keep)
    assert 16 not in net.uids().tolist() and 17 in net.uids().tolist()
    net.add_edges([0], [3], [0.3])
    assert net.uids().tolist()[-1] == 18  # ids are never reused
    assert len(set(net.uids().tolist())) == net.num_edges


# ---------- growth ----------

def test_silent_neurons_grow_nothing():
    net = build_network(default_layers(), outputs=10, density=0.2, seed=1)
    sp = P.StructuralPlasticity(net, seed=1)
    before = net.num_edges
    sp.step(torch.zeros(net.num_nodes))
    assert net.num_edges == before and sp.grown == 0


def test_active_neurons_grow_to_neighbouring_layers_only():
    net = build_network(default_layers(), outputs=10, density=0.2, seed=1)
    sp = P.StructuralPlasticity(net, seed=1, growth_rate=1.0, prune=False)
    before = net.num_edges
    sp.step(torch.ones(net.num_nodes))  # everyone fully active: every neuron grows one
    new_src, new_dst = net.edge_src[before:], net.edge_dst[before:]
    assert sp.grown == len(new_src) > 100
    assert ((net.node_layer[new_dst] - net.node_layer[new_src]).abs() <= 1).all()  # previous, same, next
    assert not net.pinned[new_src].any()  # outputs don't grow
    assert (new_src != new_dst).all()
    pairs = list(zip(net.edge_src.tolist(), net.edge_dst.tolist()))
    assert len(pairs) == len(set(pairs))  # never a duplicate connection


def test_growth_prefers_nearby_neurons():
    net = build_network(default_layers(), outputs=10, density=0.2, seed=3)
    sp = P.StructuralPlasticity(net, seed=3, growth_rate=1.0, prune=False)
    before = net.num_edges
    sp.step(torch.ones(net.num_nodes))
    grown_len = (net.positions[net.edge_dst[before:]] - net.positions[net.edge_src[before:]]).norm(dim=1).mean()
    near = (net.node_layer[:, None] - net.node_layer[None, :]).abs() <= 1
    all_len = torch.cdist(net.positions, net.positions)[near & ~torch.eye(net.num_nodes, dtype=torch.bool)].mean()
    assert grown_len < 0.75 * all_len


def test_more_active_neurons_grow_more():
    net = build_network(default_layers(), outputs=10, density=0.2, seed=5)
    sp = P.StructuralPlasticity(net, seed=5, prune=False)
    rate = torch.zeros(net.num_nodes)
    busy = torch.nonzero(net.node_layer == 1).flatten()
    rate[busy] = 1.0
    before = net.num_edges
    for _ in range(30):
        sp.step(rate)
    growers = set(net.edge_src[before:].tolist())
    assert growers <= set(busy.tolist())  # only the active neurons grew


def test_new_connections_start_with_a_small_classical_weight():
    net = build_network(default_layers(), outputs=10, density=0.2, seed=6)
    sp = P.StructuralPlasticity(net, seed=6, growth_rate=1.0, prune=False)
    before = net.num_edges
    fan_in_before = torch.bincount(net.edge_dst, minlength=net.num_nodes).float()
    sp.step(torch.ones(net.num_nodes))
    # each new weight is within +-1/sqrt(fan_in) of its target at the moment it grew (at least one more
    # input than before), so never more than +-1/sqrt(fan_in_before + 1)
    bound = 1 / (fan_in_before[net.edge_dst[before:]] + 1).sqrt()
    assert (net.weights[before:].abs() <= bound + 1e-6).all()


# ---------- pruning ----------

def test_unused_old_connections_are_pruned_used_ones_survive():
    net = build_network(default_layers(), outputs=10, seed=7)  # fully connected: plenty to prune
    sp = P.StructuralPlasticity(net, seed=7, growth_rate=0.0)
    rate = torch.zeros(net.num_nodes)
    used = torch.nonzero(net.node_layer == 2).flatten()
    rate[used] = 1.0  # only layer 2 fires: connections out of it carry signal, the rest carry none
    for _ in range(P.MIN_AGE + 60):
        sp.step(rate)
    from_used = net.node_layer[net.edge_src] == 2
    assert sp.total_pruned > 1000  # silent connections went
    gone = 36 * 36 - from_used.sum()  # connections carrying signal survived, except the few whose
    assert gone < 0.05 * 36 * 36  # weight is almost zero (they carry next to nothing)


def test_young_connections_are_never_pruned():
    net = build_network(default_layers(), outputs=10, seed=8)
    sp = P.StructuralPlasticity(net, seed=8, growth_rate=0.0)
    for _ in range(P.MIN_AGE - 1):
        sp.step(torch.zeros(net.num_nodes))
    assert sp.total_pruned == 0


def test_pruning_never_cuts_a_neurons_last_way_in_or_out():
    net = build_network(default_layers(), outputs=10, density=0.2, seed=9)
    sp = P.StructuralPlasticity(net, seed=9, growth_rate=0.0)
    for _ in range(400):
        sp.step(torch.zeros(net.num_nodes))  # nothing fires: everything is "unused"
    fan_in = torch.bincount(net.edge_dst, minlength=net.num_nodes)
    fan_out = torch.bincount(net.edge_src, minlength=net.num_nodes)
    assert (fan_in[net.node_layer > 0] >= 1).all() and (fan_out[~net.pinned] >= 1).all()


# ---------- personal space ----------

def test_repulsion_formula_equal_and_opposite_and_range():
    pos = np.array([[100.0, 100, 100], [200.0, 100, 100], [100.0 + REPULSION_RANGE + 50, 400, 100]])
    radii = np.array([5.0, 5.0, 5.0])
    f = repulsion_forces(pos, radii, strength=3000.0)
    expected = 3000.0 * (1 / 100**2 - 1 / REPULSION_RANGE**2)
    assert f[0] == pytest.approx([-expected, 0, 0])  # pushed away from node 1
    assert f[1] == pytest.approx([expected, 0, 0])
    assert f[2] == pytest.approx([0, 0, 0])  # out of range of both


def test_repulsion_is_finite_when_nodes_touch():
    f = repulsion_forces(np.array([[0.0, 0, 0], [1e-3, 0, 0]]), np.array([10.0, 10.0]))
    assert np.isfinite(f).all()


def test_personal_space_stops_the_collapse():
    def spread(rep):
        net = build_network(default_layers(), outputs=10, seed=1, density=0.2)
        m = DynamicsMotion(net, repulsion=rep, seed=1)
        for _ in range(600):
            m.step()
        p = m.pos[~m.pinned]
        return np.linalg.norm(p - p.mean(0), axis=1).mean()
    assert spread(3000.0) > 1.5 * spread(0.0)


# ---------- recording connections that come and go ----------

def test_recorder_tracks_growth_and_pruning(tmp_path):
    net = build_network([LayerSpec(2, 2), LayerSpec(2, 2)], seed=1)
    rec = RunRecorder(tmp_path, net)
    rec.record()  # frame 0: 16 connections
    keep = torch.ones(16, dtype=torch.bool)
    keep[3] = False
    net.remove_edges(keep)  # prune one
    rec.record()  # frame 1
    net.add_edges([0], [1], [0.5])  # grow one
    rec.record()  # frame 2
    rec.close()
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["edges"] == 17 and m["edge_counts"] == [16, 15, 16]
    life = np.fromfile(tmp_path / "edge_life.bin", dtype="<i4").reshape(-1, 2)
    assert life[3].tolist() == [0, 1]  # pruned at frame 1
    assert life[16].tolist() == [2, -1]  # grown at frame 2, still there
    assert (life[[0, 1, 2]] == [0, -1]).all()
    snaps = np.fromfile(tmp_path / "weights.bin", dtype="<f4")
    offsets = np.cumsum([0] + m["weight_counts"])
    last = snaps[offsets[-2]:offsets[-1]]
    assert len(last) == 17 and last[3] == 0 and last[16] == pytest.approx(0.5)
