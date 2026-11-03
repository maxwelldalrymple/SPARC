"""Proof that resultant vectors are calculated correctly, from four angles:

1. Worked examples: small cases whose answers are calculated by hand in the comments.
2. Reference check: the fast PyTorch version matches a slow, literal, one-connection-at-a-time
   version (sparc/reference.py) on random and real networks.
3. Physical laws the rule must obey: equal and opposite pulls, symmetry, scaling.
4. End to end: the resultants saved in a recorded run (what the viewer draws) match a fresh
   calculation from that run's saved positions and weights, and each node really moved one unit
   along its resultant.
"""

import json
import math
import random

import numpy as np
import pytest
import torch

from sparc import reference
from sparc.network import LayerSpec, Network, SpaceSpec, build_network, default_layers
from sparc.physics import ResultantMotion, resultant_vectors
from sparc.recorder import RunRecorder


def tiny(positions, edges, weights):
    n = len(positions)
    src, dst = zip(*edges)
    return Network(
        layers=[LayerSpec(n, 1)],
        space=SpaceSpec(),
        positions=torch.tensor(positions, dtype=torch.float64),
        biases=torch.ones(n, dtype=torch.float64),
        node_layer=torch.zeros(n, dtype=torch.int64),
        edge_src=torch.tensor(src),
        edge_dst=torch.tensor(dst),
        weights=torch.tensor(weights, dtype=torch.float64),
        node_ids=[f"N{i}" for i in range(n)],
    )


def close(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


# ---------- 1. worked examples ----------

def test_worked_example_3_4_5_triangle():
    # Node 0 at (100,100,100). Node 1 is 3 right and 4 up: distance 5, so the unit vector is
    # (0.6, 0.8, 0). Weight 0.5 -> pull (0.3, 0.4, 0).
    # Node 2 is 2 behind (z - 2): unit vector (0, 0, -1). Weight -1.5 -> magnitude 1.5 -> (0, 0, -1.5).
    # Resultant on node 0 = (0.3, 0.4, -1.5), length sqrt(0.09 + 0.16 + 2.25) = sqrt(2.5).
    net = tiny([[100, 100, 100], [103, 104, 100], [100, 100, 98]], [(0, 1), (2, 0)], [0.5, -1.5])
    r = resultant_vectors(net)[0].tolist()
    assert close(r, [0.3, 0.4, -1.5])
    assert math.isclose(math.dist(r, [0, 0, 0]), math.sqrt(2.5))


def test_worked_example_pulls_cancel():
    # Node 0 in the middle, equal weights left and right: (-1,0,0) + (1,0,0) = 0. No movement.
    net = tiny([[500, 500, 500], [400, 500, 500], [600, 500, 500]], [(1, 0), (0, 2)], [1.0, 1.0])
    assert close(resultant_vectors(net)[0].tolist(), [0, 0, 0])


def test_worked_example_stronger_side_wins():
    # Same as above but the right connection has weight 3: (-1,0,0) + (3,0,0) = (2,0,0).
    net = tiny([[500, 500, 500], [400, 500, 500], [600, 500, 500]], [(1, 0), (0, 2)], [1.0, 3.0])
    assert close(resultant_vectors(net)[0].tolist(), [2, 0, 0])


def test_distance_does_not_change_pull_strength():
    # The rule uses only the direction and the weight, not the distance: a node 10 away and one
    # 900 away in the same direction pull equally hard.
    near = tiny([[100, 100, 100], [110, 100, 100]], [(0, 1)], [0.7])
    far = tiny([[100, 100, 100], [1000, 100, 100]], [(0, 1)], [0.7])
    assert close(resultant_vectors(near)[0].tolist(), resultant_vectors(far)[0].tolist())


def test_connection_direction_in_the_network_does_not_matter():
    # Whether the connection is stored as 0->1 or 1->0, both nodes are pulled toward each other.
    a = tiny([[100, 100, 100], [100, 150, 100]], [(0, 1)], [2.0])
    b = tiny([[100, 100, 100], [100, 150, 100]], [(1, 0)], [2.0])
    assert torch.allclose(resultant_vectors(a), resultant_vectors(b))


def test_nodes_in_the_same_spot_do_not_pull():
    net = tiny([[300, 300, 300], [300, 300, 300], [310, 300, 300]], [(0, 1), (0, 2)], [5.0, 1.0])
    assert close(resultant_vectors(net)[0].tolist(), [1, 0, 0])


# ---------- 2. matches the slow reference ----------

def random_network(seed, n=12, e=40):
    rng = random.Random(seed)
    positions = [[rng.uniform(0, 1000) for _ in range(3)] for _ in range(n)]
    edges = []
    while len(edges) < e:
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b and (a, b) not in edges:
            edges.append((a, b))
    weights = [rng.uniform(-2, 2) for _ in range(e)]
    return tiny(positions, edges, weights), positions, edges, weights


@pytest.mark.parametrize("seed", range(20))
def test_matches_reference_on_random_networks(seed):
    net, positions, edges, weights = random_network(seed)
    fast = resultant_vectors(net)
    for node in range(net.num_nodes):
        assert close(fast[node].tolist(), reference.resultant(node, positions, edges, weights), 1e-9)


def test_matches_reference_on_the_real_default_network():
    net = build_network(default_layers(), seed=3)
    net.positions = net.positions.double() + torch.rand(net.positions.shape, dtype=torch.float64) * 50
    net.weights = net.weights.double()
    positions = net.positions.tolist()
    edges = list(zip(net.edge_src.tolist(), net.edge_dst.tolist()))
    weights = net.weights.tolist()
    fast = resultant_vectors(net)
    for node in range(net.num_nodes):
        assert close(fast[node].tolist(), reference.resultant(node, positions, edges, weights), 1e-9)


# ---------- 3. physical laws ----------

@pytest.mark.parametrize("seed", range(5))
def test_every_pull_has_an_equal_and_opposite_pull(seed):
    # Each connection pulls its two ends toward each other equally, so all resultants add to zero.
    net, *_ = random_network(seed)
    assert torch.allclose(resultant_vectors(net).sum(dim=0), torch.zeros(3, dtype=torch.float64), atol=1e-9)


def test_symmetric_neighbours_cancel_in_3d():
    # A centre node connected with equal weights to the 6 corners of an octahedron feels no pull.
    c = 500
    pts = [[c, c, c], [c + 50, c, c], [c - 50, c, c], [c, c + 50, c], [c, c - 50, c], [c, c, c + 50], [c, c, c - 50]]
    net = tiny(pts, [(0, i) for i in range(1, 7)], [1.3] * 6)
    assert close(resultant_vectors(net)[0].tolist(), [0, 0, 0])


def test_doubling_weights_doubles_resultants():
    net, *_ = random_network(7)
    before = resultant_vectors(net)
    net.weights = net.weights * 2
    assert torch.allclose(resultant_vectors(net), before * 2)


def test_flipping_weight_signs_changes_nothing():
    net, *_ = random_network(8)
    before = resultant_vectors(net)
    net.weights = -net.weights
    assert torch.allclose(resultant_vectors(net), before)


def test_moving_the_whole_network_changes_nothing():
    net, *_ = random_network(9)
    before = resultant_vectors(net)
    net.positions = net.positions + torch.tensor([-37.0, 12.5, 80.0], dtype=torch.float64)
    assert torch.allclose(resultant_vectors(net), before)


# ---------- 4. end to end: the recorded run ----------

def test_recorded_run_matches_fresh_calculation_and_moves_one_unit_in_unit_mode(tmp_path):
    frames = 40
    net = build_network(default_layers(), seed=1)
    motion = ResultantMotion(net, unit=1.0, mode="unit")
    rec = RunRecorder(tmp_path / "run", net)
    rec.record(motion.resultant)
    for _ in range(frames - 1):
        motion.step()
        rec.record(motion.resultant)
    rec.close()

    d = tmp_path / "run"
    m = json.loads((d / "manifest.json").read_text())
    n, e = m["nodes"], m["edges"]
    positions = np.fromfile(d / "positions.bin", dtype="<f4").reshape(frames, n, 3).astype(np.float64)
    saved = np.fromfile(d / "resultants.bin", dtype="<f4").reshape(frames, n, 3)
    edges = [tuple(x) for x in np.fromfile(d / "edges.bin", dtype="<u4").reshape(e, 2).tolist()]
    weights = np.fromfile(d / "weights.bin", dtype="<f4").reshape(-1, e)[0].tolist()

    for f in (0, 1, frames // 2, frames - 1):
        for node in range(0, n, 7):  # every 7th node, through the slow reference
            expected = reference.resultant(node, positions[f].tolist(), edges, weights)
            assert np.allclose(saved[f, node], expected, atol=1e-3)

    # each frame, every node moved 1 unit along the resultant saved for the frame before
    # (nodes stay well inside the space in 40 frames, so no boundary clamping happens here)
    move = positions[1:] - positions[:-1]
    length = np.linalg.norm(saved[:-1], axis=2, keepdims=True)
    expected_move = saved[:-1] / length
    assert np.allclose(np.linalg.norm(move, axis=2), 1.0, atol=1e-3)
    assert np.allclose(move, expected_move, atol=1e-3)
