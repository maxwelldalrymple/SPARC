import json

import numpy as np
import torch

from sparc.motion import RandomDrift
from sparc.network import LayerSpec, build_network
from sparc.recorder import RunRecorder

LAYERS = [LayerSpec(2, 3, "exposed"), LayerSpec(4, 1), LayerSpec(1, 2, "exposed")]


def test_layout_and_connections():
    net = build_network(LAYERS)
    assert net.num_nodes == 6 + 4 + 2
    assert net.num_edges == 6 * 4 + 4 * 2
    # every connection goes from one layer to the next
    assert torch.all(net.node_layer[net.edge_dst] - net.node_layer[net.edge_src] == 1)
    assert len(set(net.node_ids)) == net.num_nodes


def test_node_naming_matches_original_scheme():
    net = build_network([LayerSpec(2, 3, "exposed"), LayerSpec(6, 5), LayerSpec(1, 2, "exposed")])
    assert net.node_ids[:6] == ["A0", "B0", "C0", "D0", "E0", "F0"]
    layer1 = net.node_ids[6:36]
    assert layer1[0] == "A1" and layer1[25] == "Z1" and layer1[26] == "AA1" and layer1[29] == "DD1"
    # bottom left first, then right along the row (z), then up (y): A0 B0 C0 / D0 E0 F0
    p = net.positions
    assert p[0, 1] == p[1, 1] == p[2, 1] and p[0, 2] < p[1, 2] < p[2, 2]
    assert p[3, 1] > p[0, 1] and p[3, 2] == p[0, 2]


def test_drift_stays_in_bounds():
    net = build_network(LAYERS)
    drift = RandomDrift(net, speed=50.0)
    for _ in range(500):
        drift.step()
    assert torch.all(net.positions >= 0) and torch.all(net.positions <= 1000)


def test_recorder_round_trip(tmp_path):
    net = build_network(LAYERS)
    drift = RandomDrift(net)
    rec = RunRecorder(tmp_path, net)
    rec.record()
    drift.step()
    rec.record()
    rec.close()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["frames"] == 2 and manifest["nodes"] == 12 and manifest["edges"] == 32
    pos = np.fromfile(tmp_path / "positions.bin", dtype="<f4").reshape(2, 12, 3)
    assert np.allclose(pos[1], net.positions.numpy())
    edges = np.fromfile(tmp_path / "edges.bin", dtype="<u4").reshape(-1, 2)
    assert np.array_equal(edges[:, 0], net.edge_src.numpy())
    # weights didn't change, so only one snapshot was written
    assert manifest["weight_frames"] == [0]
    assert np.fromfile(tmp_path / "weights.bin", dtype="<f4").size == 32


def test_recorder_snapshots_changed_weights(tmp_path):
    net = build_network(LAYERS)
    rec = RunRecorder(tmp_path, net)
    rec.record()
    rec.record()
    net.weights = net.weights * 0.5
    rec.record()
    rec.close()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["weight_frames"] == [0, 2]


def test_recorder_saves_input_image(tmp_path):
    net = build_network(LAYERS)
    rec = RunRecorder(tmp_path, net)
    image = np.arange(28 * 28, dtype=np.uint16).reshape(28, 28) % 256
    rec.set_input_image(image, label=7, index=12)
    rec.record()
    rec.close()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["input_image"] == {"rows": 28, "cols": 28, "label": 7, "index": 12}
    saved = np.fromfile(tmp_path / "image.bin", dtype=np.uint8).reshape(28, 28)
    assert np.array_equal(saved, image)


def test_mnist_loads_labelled_digits():
    from sparc.data import load_mnist
    images, labels = load_mnist("train")
    assert images.shape == (42000, 28, 28) and images.dtype == np.uint8
    assert labels.shape == (42000,) and set(np.unique(labels)) == set(range(10))
    assert images.max() == 255 and images[0].sum() > 0


def test_layer_and_space_options_from_the_command_line():
    from sparc.run import parse_layers, parse_xyz
    layers = parse_layers("e5x5,e4x3,h6x6,e5x5")
    assert [(l.rows, l.cols, l.kind) for l in layers] == [
        (5, 5, "exposed"), (4, 3, "exposed"), (6, 6, "hidden"), (5, 5, "exposed")]
    assert [l.kind for l in parse_layers("5x5,6x6,5x5")] == ["exposed", "hidden", "exposed"]
    assert parse_xyz("800") == (800.0, 800.0, 800.0)
    assert parse_xyz("1000,600,900") == (1000.0, 600.0, 900.0)
