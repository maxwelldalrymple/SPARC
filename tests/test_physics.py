import json

import numpy as np
import torch

from sparc.network import LayerSpec, Network, SpaceSpec, build_network
from sparc.physics import ResultantMotion, resultant_vectors
from sparc.recorder import RunRecorder


def tiny(positions, edges, weights, biases=None):
    """A hand-built network: positions (N,3), edges [(src, dst)], one weight per edge."""
    pos = torch.tensor(positions, dtype=torch.float32)
    n = len(positions)
    src, dst = zip(*edges)
    return Network(
        layers=[LayerSpec(n, 1)],
        space=SpaceSpec(),
        positions=pos,
        biases=torch.tensor(biases if biases is not None else [1.0] * n),
        node_layer=torch.zeros(n, dtype=torch.int64),
        edge_src=torch.tensor(src),
        edge_dst=torch.tensor(dst),
        weights=torch.tensor(weights, dtype=torch.float32),
        node_ids=[f"N{i}" for i in range(n)],
    )


def test_single_connection_pulls_both_ends_together_using_magnitude():
    net = tiny([[100, 100, 100], [110, 100, 100]], [(0, 1)], [-2.0])  # negative weight still pulls
    r = resultant_vectors(net)
    assert torch.allclose(r[0], torch.tensor([2.0, 0, 0]))
    assert torch.allclose(r[1], torch.tensor([-2.0, 0, 0]))


def test_resultant_is_sum_of_pulls():
    # node 0 pulled right by 1 (to node 1) and up by 3 (to node 2)
    net = tiny([[500, 500, 500], [600, 500, 500], [500, 700, 500]], [(0, 1), (2, 0)], [1.0, 3.0])
    assert torch.allclose(resultant_vectors(net)[0], torch.tensor([1.0, 3.0, 0.0]))


def test_unit_mode_moves_exactly_one_unit_along_resultant():
    net = tiny([[500, 500, 500], [600, 500, 500], [500, 700, 500]], [(0, 1), (2, 0)], [1.0, 3.0])
    before = net.positions.clone()
    ResultantMotion(net, unit=1.0, mode="unit").step()
    move = net.positions - before
    # float32 positions near 500 keep ~4 decimal places, hence the tolerance
    assert torch.allclose(move.norm(dim=1), torch.ones(3), atol=1e-4)
    assert torch.allclose(move[0], torch.tensor([1.0, 3.0, 0.0]) / 10**0.5, atol=1e-4)


def test_nodes_stay_in_bounds_and_overlapping_nodes_do_not_break():
    net = tiny([[0, 0, 0], [0, 0, 0], [1000, 0, 0]], [(0, 1), (0, 2)], [1.0, 1.0])
    motion = ResultantMotion(net, unit=5.0)
    for _ in range(50):
        motion.step()
    assert torch.isfinite(net.positions).all()
    assert (net.positions >= 0).all() and (net.positions <= 1000).all()


def test_recorder_saves_resultants(tmp_path):
    net = build_network([LayerSpec(2, 2), LayerSpec(1, 2)])
    motion = ResultantMotion(net)
    rec = RunRecorder(tmp_path, net)
    rec.record(motion.resultant)
    motion.step()
    rec.record(motion.resultant)
    rec.close()
    assert json.loads((tmp_path / "manifest.json").read_text())["resultants"] is True
    saved = np.fromfile(tmp_path / "resultants.bin", dtype="<f4").reshape(2, 6, 3)
    assert np.allclose(saved[1], motion.resultant.numpy())
