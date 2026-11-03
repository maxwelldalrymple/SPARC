"""Mass in the movement physics (move = resultant / mass * scale) and the pinned output row."""

import json

import numpy as np
import pytest
import torch

from sparc.motion import RandomDrift
from sparc.network import LayerSpec, Network, SpaceSpec, build_network, default_layers
from sparc.physics import MAX_STEP_UNITS, MIN_MASS, OUTPUT_MASS, ResultantMotion, node_mass, resultant_vectors
from sparc.recorder import RunRecorder


def tiny(positions, edges, weights, biases):
    n = len(positions)
    src, dst = zip(*edges)
    return Network(
        layers=[LayerSpec(n, 1)],
        space=SpaceSpec(),
        positions=torch.tensor(positions, dtype=torch.float64),
        biases=torch.tensor(biases, dtype=torch.float64),
        node_layer=torch.zeros(n, dtype=torch.int64),
        edge_src=torch.tensor(src),
        edge_dst=torch.tensor(dst),
        weights=torch.tensor(weights, dtype=torch.float64),
        node_ids=[f"N{i}" for i in range(n)],
    )


# ---------- mass ----------

def test_heavier_node_moves_less_by_exactly_the_mass_ratio():
    # One connection: both nodes feel the same force (0.6) in opposite directions.
    # Masses 0.1 and 0.4 -> accelerations 6 and 1.5 -> the light node moves 4x as far.
    net = tiny([[500, 500, 500], [600, 500, 500]], [(0, 1)], [0.6], biases=[0.1, -0.4])
    before = net.positions.clone()
    ResultantMotion(net, unit=1.0).step()
    move = net.positions - before
    assert move[0, 0] > 0 and move[1, 0] < 0  # toward each other
    assert move[0, 0] / -move[1, 0] == pytest.approx(4.0)
    # scale is set so the average node moves 1 unit in the first frame: (1.6 + 0.4) / 2 = 1
    assert move[0, 0].item() == pytest.approx(1.6)
    assert -move[1, 0].item() == pytest.approx(0.4)


def test_negative_bias_counts_as_positive_mass():
    net = tiny([[500, 500, 500], [600, 500, 500]], [(0, 1)], [1.0], biases=[-0.3, 0.3])
    before = net.positions.clone()
    ResultantMotion(net).step()
    move = net.positions - before
    assert move[0, 0].item() == pytest.approx(-move[1, 0].item())


def test_stronger_pull_moves_further_at_the_same_mass():
    # node 0 has two connections pulling right, node 2 just one: same mass, twice the force
    net = tiny(
        [[400, 500, 500], [500, 500, 500], [700, 500, 500], [800, 500, 500]],
        [(0, 1), (0, 1), (2, 3)],  # two parallel connections 0-1, one connection 2-3
        [0.5, 0.5, 0.5],
        biases=[0.2, 1e6, 0.2, 1e6],  # nodes 1 and 3 are near-immovable anchors
    )
    before = net.positions.clone()
    ResultantMotion(net).step()
    move = net.positions - before
    assert move[0, 0] / move[2, 0] == pytest.approx(2.0)


def test_move_direction_is_the_resultant_direction():
    net = build_network(default_layers(), seed=2)
    motion = ResultantMotion(net)
    r = motion.resultant.clone()
    before = net.positions.clone()
    motion.step()
    move = net.positions - before
    cos = torch.nn.functional.cosine_similarity(move, r, dim=1)
    assert torch.all(cos > 0.9999)


def test_scale_is_fixed_after_the_first_frame():
    # nothing is renormalised later: every frame's move is exactly resultant / mass * the same scale
    net = build_network(default_layers(), seed=4)
    motion = ResultantMotion(net)
    scale = motion.scale
    for _ in range(20):
        r = motion.resultant.clone()
        before = net.positions.clone()
        motion.step()
        expected = r / node_mass(net).unsqueeze(1) * scale
        length = expected.norm(dim=1, keepdim=True)  # nearly weightless nodes hit the step cap
        expected = torch.where(length > MAX_STEP_UNITS, expected * MAX_STEP_UNITS / length, expected)
        expected[net.pinned] = 0
        assert torch.allclose(net.positions - before, expected, atol=1e-3)
    assert motion.scale == scale


def test_very_light_node_is_capped():
    # node 0 has zero bias (minimum mass); with scale 1 its raw step is 1 / 0.01 = 100 units,
    # so it is cut to the cap. Node 1 (mass 1, step 1) is under the cap and moves normally.
    net = tiny([[300, 500, 500], [700, 500, 500]], [(0, 1)], [1.0], biases=[0.0, 1.0])
    motion = ResultantMotion(net, unit=1.0)
    motion.scale = 1.0
    before = net.positions.clone()
    motion.step()
    move = net.positions - before
    assert move[0].norm().item() == pytest.approx(MAX_STEP_UNITS)
    assert move[0, 0] > 0  # still along the resultant
    assert move[1].norm().item() == pytest.approx(1.0)


def test_unit_mode_ignores_mass():
    net = tiny([[500, 500, 500], [600, 500, 500]], [(0, 1)], [0.6], biases=[0.1, -0.4])
    before = net.positions.clone()
    ResultantMotion(net, mode="unit").step()
    assert torch.allclose((net.positions - before).norm(dim=1), torch.ones(2, dtype=torch.float64))


# ---------- output row ----------

def test_output_row_layout_and_names():
    net = build_network(default_layers(), outputs=10)
    out = net.pinned
    assert out.sum() == 10
    assert [net.node_ids[i] for i in torch.nonzero(out).flatten()] == [str(d) for d in range(10)]
    pos = net.positions[out]
    assert torch.all(pos[:, 0] == 1000)  # glued to the right wall
    assert torch.all(pos[:, 1] == 500)  # middle height
    assert torch.all(pos[1:, 2] > pos[:-1, 2])  # 0..9 left to right along z
    assert pos[:, 2].mean().item() == pytest.approx(500)  # centred


def test_output_row_connects_to_every_node_of_the_last_layer_only():
    net = build_network(default_layers(), outputs=10)
    out = torch.nonzero(net.pinned).flatten()
    last_layer = len(default_layers()) - 1
    last = torch.nonzero(net.node_layer == last_layer).flatten()
    into_out = net.pinned[net.edge_dst]
    assert into_out.sum() == len(last) * len(out)
    assert torch.all(net.node_layer[net.edge_src[into_out]] == last_layer)
    assert not net.pinned[net.edge_src].any()  # outputs feed nothing


def test_output_row_does_not_change_the_other_layers():
    a = build_network(default_layers(), seed=5)
    b = build_network(default_layers(), seed=5, outputs=10)
    n = a.num_nodes
    assert torch.equal(a.positions, b.positions[:n])
    assert a.node_ids == b.node_ids[:n]


@pytest.mark.parametrize("make_motion", [
    lambda net: ResultantMotion(net),
    lambda net: ResultantMotion(net, mode="unit"),
    lambda net: RandomDrift(net, speed=20),
])
def test_output_row_never_moves(make_motion):
    net = build_network(default_layers(), outputs=10)
    start = net.positions[net.pinned].clone()
    motion = make_motion(net)
    for _ in range(100):
        motion.step()
    assert torch.equal(net.positions[net.pinned], start)
    assert not torch.equal(net.positions[~net.pinned], build_network(default_layers(), outputs=10).positions[~net.pinned])


def test_relative_mass_gives_every_layer_the_same_spread():
    # biases follow best practice (first layer +-1/28, others ~+-0.2), but mass is measured against each
    # node's own starting range, so every layer has light and heavy nodes alike
    net = build_network(default_layers(), outputs=10, seed=11)
    mass = node_mass(net)
    first = net.node_layer == 0
    assert net.biases[first].abs().max() <= 1 / 28  # biases untouched: still best practice
    for li in range(len(default_layers())):
        layer = mass[net.node_layer == li]
        assert layer.max() > 0.8 and layer.min() < 0.2  # heavy and light nodes in every layer
        assert 0.3 < layer.mean().item() < 0.7  # about the same average weight everywhere
    # the same bias counts as heavier in a layer whose range is smaller
    i_first = torch.nonzero(first).flatten()[0]
    i_hidden = torch.nonzero(net.node_layer == 1).flatten()[0]
    net.biases[i_first] = net.biases[i_hidden] = 0.03
    assert node_mass(net)[i_first] > node_mass(net)[i_hidden]


def test_output_nodes_all_have_mass_one_but_keep_their_biases():
    net = build_network(default_layers(), outputs=10)
    out = net.pinned
    assert torch.all(node_mass(net)[out] == OUTPUT_MASS)
    assert torch.equal(node_mass(net)[~out], (net.biases.abs() / net.bias_scale)[~out].clamp_min(MIN_MASS))
    assert len(set(net.biases[out].tolist())) == 10  # biases still random, for the network maths


def test_output_row_pulls_the_last_layer_toward_it():
    a = build_network(default_layers(), seed=6)
    b = build_network(default_layers(), seed=6, outputs=10)
    last = torch.nonzero(a.node_layer == len(default_layers()) - 1).flatten()
    # the output row sits to the right, so it adds a +x pull on the last layer
    assert torch.all(resultant_vectors(b)[last, 0] > resultant_vectors(a)[last, 0])


# ---------- end to end: the recorded run ----------

def test_recorded_mass_run_moves_by_force_over_mass(tmp_path):
    frames = 30
    net = build_network(default_layers(), seed=1, outputs=10)
    motion = ResultantMotion(net)
    rec = RunRecorder(tmp_path / "run", net)
    rec.record(motion.resultant)
    for _ in range(frames - 1):
        motion.step()
        rec.record(motion.resultant)
    rec.close()

    d = tmp_path / "run"
    m = json.loads((d / "manifest.json").read_text())
    n = m["nodes"]
    pos = np.fromfile(d / "positions.bin", dtype="<f4").reshape(frames, n, 3).astype(np.float64)
    res = np.fromfile(d / "resultants.bin", dtype="<f4").reshape(frames, n, 3).astype(np.float64)
    bias = np.fromfile(d / "biases.bin", dtype="<f4").reshape(-1, n)[0].astype(np.float64)
    pinned = np.array([m["layers"][li]["kind"] == "output" for li in m["node_layer"]])
    scale = np.array(m["bias_scale"])
    mass = np.where(pinned, OUTPUT_MASS, np.maximum(np.abs(bias) / scale, MIN_MASS))

    expected = res[:-1] / mass[None, :, None] * motion.scale
    length = np.linalg.norm(expected, axis=2, keepdims=True)
    expected = np.where(length > MAX_STEP_UNITS, expected * MAX_STEP_UNITS / length, expected)
    expected[:, pinned] = 0
    assert np.allclose(pos[1:] - pos[:-1], expected, atol=1e-3)
    # the scale makes the average node's uncapped first step exactly 1 unit
    raw = np.linalg.norm(res[0] / mass[:, None] * motion.scale, axis=1)[~pinned]
    assert raw.mean() == pytest.approx(1.0, abs=1e-3)
