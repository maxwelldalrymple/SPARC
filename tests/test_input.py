"""The image's pixels reach the first exposed layer intact: from the raw CSV, through the loader, into
the network input, through the dense input weights, into every first-layer node and only those."""

import zipfile

import numpy as np
import pytest
import torch

from sparc.data import DATA_SETS, load_mnist
from sparc.model import SignalModel
from sparc.network import build_network, default_layers

ROW = 8


@pytest.fixture(scope="module")
def raw_row():
    """Row 8 of train.csv read straight from the zip, bypassing the loader and its cache."""
    with zipfile.ZipFile(DATA_SETS / "train.csv.zip") as z:
        lines = z.read("train.csv").decode().splitlines()
    header = lines[0].split(",")
    assert header[0] == "label" and header[1] == "pixel0" and header[-1] == "pixel783"
    return np.array(lines[1 + ROW].split(","), dtype=int)


@pytest.fixture(scope="module")
def setup():
    images, labels = load_mnist()
    net = build_network(default_layers(), outputs=10, seed=1)
    model = SignalModel(net, seed=1)
    x = torch.tensor(images[ROW].reshape(1, -1) / 255.0, dtype=torch.float32)
    return images, labels, net, model, x


def test_loader_matches_the_raw_csv_pixel_for_pixel(raw_row, setup):
    images, labels, *_ = setup
    assert labels[ROW] == raw_row[0]
    assert np.array_equal(images[ROW].reshape(-1), raw_row[1:])  # same 784 values, same order


def test_network_input_is_every_pixel_scaled_to_0_1(raw_row, setup):
    *_, x = setup
    assert x.shape == (1, 784)
    assert torch.allclose(x[0], torch.tensor(raw_row[1:] / 255.0, dtype=torch.float32))


def test_every_pixel_connects_to_every_first_layer_node(setup):
    _, _, net, model, _ = setup
    assert model.w_in.shape == (784, len(model.first)) == (784, 25)
    assert (model.w_in != 0).all()
    assert (net.node_layer[model.first] == 0).all()


def test_each_pixel_change_reaches_all_first_layer_nodes_by_pixel_times_weight(setup):
    *_, model, x = setup
    base = x @ model.w_in
    for p in range(784):
        x2 = x.clone()
        x2[0, p] += 0.5
        change = (x2 @ model.w_in - base)[0]
        assert torch.allclose(change, 0.5 * model.w_in[p], atol=1e-6)
        assert (change != 0).all()


def test_the_image_drives_only_the_first_layer(setup):
    # one tick: anything a node receives beyond its bias must come from the image
    _, _, net, model, x = setup
    model.ticks = 1
    model.forward(x)
    h_image = model.last_activations
    model.forward(torch.zeros_like(x))
    h_blank = model.last_activations
    model.ticks = len(net.layers) + 2  # back to normal for the other tests
    differs = (h_image != h_blank)[0]
    assert differs[model.first].any()
    assert not differs[net.node_layer != 0].any()


def test_learning_updates_input_weights_of_inked_pixels_only(setup):
    _, labels, _, model, x = setup
    model.w_in.requires_grad_(True)
    torch.nn.functional.cross_entropy(model.forward(x), torch.tensor([int(labels[ROW])])).backward()
    grad = model.w_in.grad.abs().sum(dim=1)
    model.w_in = model.w_in.detach()
    ink = x[0] > 0
    assert (grad[ink] > 0).all()  # every inked pixel is used
    assert (grad[~ink] == 0).all()  # a blank pixel sends 0, so it can't teach anything


def test_image_saved_for_the_wall_matches_the_input(tmp_path, raw_row):
    from sparc.recorder import RunRecorder
    images, labels = load_mnist()
    net = build_network(default_layers())
    rec = RunRecorder(tmp_path, net)
    rec.set_input_image(images[ROW], labels[ROW], ROW)
    rec.record()
    rec.close()
    assert np.array_equal(np.fromfile(tmp_path / "image.bin", dtype=np.uint8), raw_row[1:])
