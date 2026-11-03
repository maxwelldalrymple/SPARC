"""Proof that the collision physics is real mechanics, from hand-solved cases to whole systems.

Most tests switch off the connection pulls and drag (empty network, drag 0) so the only thing
acting is the collision being tested, and compare against textbook formulas.
"""

import json
import math

import numpy as np
import pytest
import torch

from sparc.dynamics import MAX_RADIUS, DynamicsMotion, pull_forces, repulsion_forces, resolve_impulse, time_of_impact
from sparc.network import LayerSpec, Network, SpaceSpec, build_network, default_layers
from sparc.recorder import RunRecorder


def world(positions, biases, velocities, pinned_last=0, edges=(), weights=(), e=1.0, drag=0.0, bounds=1000.0):
    """Hand-built system. Masses = abs(bias); the last `pinned_last` nodes are an output row."""
    n = len(positions)
    layers = [LayerSpec(n - pinned_last, 1)] + ([LayerSpec(1, pinned_last, "output")] if pinned_last else [])
    node_layer = torch.tensor([0] * (n - pinned_last) + [1] * pinned_last)
    src = torch.tensor([a for a, _ in edges], dtype=torch.int64)
    dst = torch.tensor([b for _, b in edges], dtype=torch.int64)
    net = Network(
        layers=layers,
        space=SpaceSpec(bounds=(bounds, bounds, bounds)),
        positions=torch.tensor(positions, dtype=torch.float32),
        biases=torch.tensor(biases, dtype=torch.float32),
        node_layer=node_layer,
        edge_src=src,
        edge_dst=dst,
        weights=torch.tensor(weights, dtype=torch.float32),
        node_ids=[f"N{i}" for i in range(n)],
    )
    m = DynamicsMotion(net, restitution=e, drag=drag, repulsion=0.0)  # isolate the collisions
    m.max_speed = 1e9  # pure physics: no safety speed cap in these tests
    m.pos = np.array(positions, dtype=np.float64)
    m.vel = np.array(velocities, dtype=np.float64)
    return m


def radius_for(m, i):
    return m.radius()[i]


# ---------- exact time of impact ----------

def test_time_of_impact_head_on_by_hand():
    # centres 100 apart, radii 10 + 10: gap 80, closing at 10 + 10 = 20 per frame -> t = 4
    d = np.array([[100.0, 0, 0]])
    u = np.array([[-20.0, 0, 0]])
    assert time_of_impact(d, u, np.array([20.0]))[0] == pytest.approx(4.0)


def test_time_of_impact_glancing_by_hand():
    # body 2 at (100, 12, 0) moving -x at 10; reach 20. Contact when (100 - 10t)^2 + 12^2 = 20^2
    # -> 100 - 10t = 16 -> t = 8.4
    t = time_of_impact(np.array([[100.0, 12, 0]]), np.array([[-10.0, 0, 0]]), np.array([20.0]))[0]
    assert t == pytest.approx(8.4)


def test_no_impact_when_missing_or_separating():
    reach = np.array([20.0, 20.0, 20.0])
    d = np.array([[100.0, 30, 0], [100.0, 0, 0], [100.0, 0, 0]])
    u = np.array([[-10.0, 0, 0], [10.0, 0, 0], [0.0, 0, 0]])  # passes 30 > 20 apart; moving apart; still
    assert np.all(np.isinf(time_of_impact(d, u, reach)))


# ---------- the impulse, against textbook 1-D formulas ----------

@pytest.mark.parametrize("m1,m2,v1,v2,e", [
    (1.0, 1.0, 5.0, 0.0, 1.0), (1.0, 3.0, 4.0, -2.0, 1.0), (2.0, 0.5, 1.0, -3.0, 0.8), (1.0, 1.0, 6.0, 0.0, 0.0),
])
def test_impulse_matches_textbook_1d(m1, m2, v1, v2, e):
    # standard result for a 1-D collision with restitution e
    v1_after = (m1 * v1 + m2 * v2 + m2 * e * (v2 - v1)) / (m1 + m2)
    v2_after = (m1 * v1 + m2 * v2 + m1 * e * (v1 - v2)) / (m1 + m2)
    a, b = resolve_impulse(np.array([v1, 0, 0]), np.array([v2, 0, 0]), np.array([1.0, 0, 0]), 1 / m1, 1 / m2, e)
    assert a[0] == pytest.approx(v1_after) and b[0] == pytest.approx(v2_after)
    # relative speed after = e x relative speed before
    assert (b[0] - a[0]) == pytest.approx(-e * (v2 - v1))


def test_equal_masses_elastic_head_on_swap_velocities_in_the_full_engine():
    m = world([[300, 500, 500], [500, 500, 500]], [0.2, 0.2], [[10, 0, 0], [0, 0, 0]])
    r = radius_for(m, 0)
    for _ in range(30):
        m.step()
    assert m.vel[0] == pytest.approx([0, 0, 0], abs=1e-9)
    assert m.vel[1] == pytest.approx([10, 0, 0], abs=1e-9)
    assert m.total_collisions == 1
    # the exact contact point: centres exactly 2r apart at impact
    assert np.linalg.norm(m.pos[1] - m.pos[0]) >= 2 * r - 1e-9


def test_glancing_collision_splits_at_right_angles_for_equal_masses():
    # classic result: equal masses, elastic, one at rest -> they leave at 90 degrees
    m = world([[300, 505, 500], [500, 500, 500]], [0.2, 0.2], [[10, 0, 0], [0, 0, 0]])
    for _ in range(40):
        m.step()
    assert m.total_collisions == 1
    assert np.dot(m.vel[0], m.vel[1]) == pytest.approx(0, abs=1e-6)
    assert np.linalg.norm(m.vel[0]) ** 2 + np.linalg.norm(m.vel[1]) ** 2 == pytest.approx(100)


def test_newtons_cradle():
    # three equal balls in a row, the first moving: all its momentum ends up in the last one
    m = world([[300, 500, 500], [500, 500, 500], [530, 500, 500]], [0.2] * 3,
              [[10, 0, 0], [0, 0, 0], [0, 0, 0]])
    for _ in range(25):
        m.step()
    assert m.vel[0][0] == pytest.approx(0, abs=1e-9)
    assert m.vel[1][0] == pytest.approx(0, abs=1e-9)
    assert m.vel[2][0] == pytest.approx(10)


# ---------- whole systems: conservation laws ----------

def random_box(seed, n=40, e=1.0, speed=8.0):
    rng = np.random.default_rng(seed)
    pos = []  # packed together so collisions happen often, but not starting inside each other
    while len(pos) < n:
        p = rng.uniform(400, 600, 3)
        if all(np.linalg.norm(p - q) > 2 * MAX_RADIUS + 1 for q in pos):
            pos.append(p)
    pos = np.array(pos)
    vel = rng.normal(0, speed, (n, 3))
    biases = rng.uniform(0.05, 0.3, n) * rng.choice([-1, 1], n)
    return world(pos.tolist(), biases.tolist(), vel.tolist(), e=e, bounds=1000.0)


@pytest.mark.parametrize("seed", range(4))
def test_momentum_conserved_between_wall_hits(seed):
    # a huge box so nothing reaches a wall: only node-node collisions change velocities
    rng = np.random.default_rng(seed)
    n = 30
    pos = rng.uniform(4900, 5100, (n, 3))
    vel = rng.normal(0, 5, (n, 3))
    biases = rng.uniform(0.05, 0.3, n)
    m = world(pos.tolist(), biases.tolist(), vel.tolist(), e=0.8, bounds=10000.0)
    p0 = m.momentum()
    for _ in range(60):
        m.step()
    assert m.total_collisions > 5
    assert m.momentum() == pytest.approx(p0, abs=1e-6)


@pytest.mark.parametrize("seed", range(4))
def test_energy_conserved_when_perfectly_elastic(seed):
    m = random_box(seed, e=1.0)
    k0 = m.kinetic_energy()
    for _ in range(60):
        m.step()
    assert m.total_collisions > 5
    assert m.kinetic_energy() == pytest.approx(k0, rel=1e-9)


def test_energy_lost_when_inelastic():
    m = random_box(1, e=0.8)
    k0 = m.kinetic_energy()
    for _ in range(60):
        m.step()
    assert m.kinetic_energy() < k0


@pytest.mark.parametrize("seed", range(4))
def test_spheres_never_overlap_and_stay_in_the_box(seed):
    m = random_box(seed, e=0.8, speed=15)
    r = m.radius()
    for _ in range(80):
        m.step()
        d = np.linalg.norm(m.pos[:, None] - m.pos[None], axis=2)
        reach = r[:, None] + r[None]
        np.fill_diagonal(d, np.inf)
        assert np.all(d >= reach - 1e-6)
        assert np.all(m.pos >= r[:, None] - 1e-6) and np.all(m.pos <= 1000 - r[:, None] + 1e-6)


def test_no_tunnelling_at_high_speed():
    # moving 500 units per frame at a node only 30 across: still hits it, mid-frame
    m = world([[100, 500, 500], [500, 500, 500]], [0.2, 0.2], [[500, 0, 0], [0, 0, 0]])
    m.step()
    assert m.total_collisions == 1 and m.vel[1][0] == pytest.approx(500)


# ---------- walls, pinned outputs, drag, sizes ----------

def test_wall_bounce_reverses_and_scales_by_restitution():
    m = world([[975, 500, 500]], [0.2], [[20, 0, 0]], e=0.8)
    r = radius_for(m, 0)  # 15: the sphere touches the wall when its centre reaches 985
    m.step()
    t_hit = (1000 - r - 975) / 20  # half way through the frame
    assert m.vel[0][0] == pytest.approx(-16.0)
    assert m.pos[0][0] == pytest.approx(1000 - r - 16.0 * (1 - t_hit))  # 977


def test_output_nodes_are_immovable_walls():
    # node 1 is a pinned output: the moving node bounces straight back (times e), output stays
    m = world([[800, 500, 500], [1000, 500, 500]], [0.2, 0.5], [[10, 0, 0], [0, 0, 0]], pinned_last=1, e=0.8)
    for _ in range(30):
        m.step()
    assert m.pos[1] == pytest.approx([1000, 500, 500])
    assert m.vel[0][0] == pytest.approx(-8.0)


def test_drag_removes_a_fixed_fraction_per_frame():
    m = world([[500, 500, 500]], [0.2], [[10, 0, 0]], drag=0.05)
    m.step()
    assert m.vel[0][0] == pytest.approx(9.5)
    m.step()
    assert m.vel[0][0] == pytest.approx(9.025)


def test_radius_grows_with_cube_root_of_mass():
    m = world([[300, 500, 500], [600, 500, 500]], [0.2, 0.025], [[0, 0, 0], [0, 0, 0]])
    r = m.radius()
    assert r[0] == pytest.approx(MAX_RADIUS)  # heaviest node
    assert r[1] == pytest.approx(MAX_RADIUS / 2)  # 1/8 the mass -> half the radius


def test_pull_accelerates_by_force_over_mass():
    # one connection, weight 0.6, no drag: equal and opposite force, accelerations in mass ratio
    m = world([[400, 500, 500], [600, 500, 500]], [0.1, 0.4], [[0, 0, 0], [0, 0, 0]], edges=[(0, 1)], weights=[0.6])
    m.step()
    a0, a1 = m.vel[0][0], -m.vel[1][0]
    assert a0 / a1 == pytest.approx(4.0)
    assert a0 == pytest.approx(0.6 / 0.1 * m.force_scale)


# ---------- new connections ----------

def test_collision_creates_one_connection_from_faster_to_slower():
    m = world([[300, 500, 500], [500, 500, 500]], [0.2, 0.2], [[10, 0, 0], [2, 0, 0]], e=1.0)
    for _ in range(40):
        m.step()
    net = m.net
    assert net.num_edges == 1
    assert (net.edge_src[0].item(), net.edge_dst[0].item()) == (0, 1)  # node 0 was faster
    assert abs(net.weights[0].item()) <= 1.0  # classical init, fan_in 1 -> +-1
    assert m.total_new_connections == 1


def test_already_connected_nodes_get_no_new_connection():
    m = world([[300, 500, 500], [500, 500, 500]], [0.2, 0.2], [[10, 0, 0], [0, 0, 0]],
              edges=[(1, 0)], weights=[1e-12])  # connected, with a negligible pull
    for _ in range(40):
        m.step()
    assert m.total_collisions >= 1 and m.net.num_edges == 1


def test_real_network_runs_and_records_growing_connections(tmp_path):
    net = build_network(default_layers(), outputs=10, seed=3)
    m = DynamicsMotion(net, repulsion=0.0)  # personal space keeps nodes apart; this test needs collisions
    rec = RunRecorder(tmp_path, net)
    rec.record(m.resultant, m.events)
    for _ in range(150):
        m.step()
        rec.record(m.resultant, m.events)
    rec.close()
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["collisions"] == m.total_collisions > 0
    assert man["edge_counts"][-1] == net.num_edges == man["edge_counts"][0] + m.total_new_connections
    assert man["edge_counts"] == sorted(man["edge_counts"])
    assert sum(man["weight_counts"]) * 4 == (tmp_path / "weights.bin").stat().st_size
    rows = np.fromfile(tmp_path / "collisions.bin", dtype="<f4").reshape(-1, 8)
    assert len(rows) == m.total_collisions and rows[:, 7].sum() == m.total_new_connections
    assert torch.equal(net.positions[net.pinned], build_network(default_layers(), outputs=10, seed=3).positions[net.pinned])


def test_speed_cap_is_the_only_non_physical_rule():
    m = world([[500, 500, 500]], [0.2], [[50, 0, 0]])
    m.max_speed = 20.0
    m.step()
    assert np.linalg.norm(m.vel[0]) == pytest.approx(20.0)


# ---------- new connections feed straight into the resultant vectors ----------

def test_new_connection_pulls_its_two_nodes_from_the_next_frame():
    # two unconnected nodes collide head-on and become connected; nothing else is connected,
    # so before the hit their resultants are zero and after it each is pulled toward the other
    # with exactly abs(new weight)
    m = world([[300, 500, 500], [500, 500, 500]], [0.2, 0.2], [[10, 0, 0], [0, 0, 0]], e=1.0)
    assert np.allclose(m.resultant.numpy(), 0)
    while m.total_new_connections == 0:
        m.step()
    w = abs(m.net.weights[0].item())
    toward_1 = (m.pos[1] - m.pos[0]) / np.linalg.norm(m.pos[1] - m.pos[0])
    assert np.allclose(m.resultant.numpy()[0], w * toward_1, atol=1e-6)
    assert np.allclose(m.resultant.numpy()[1], -w * toward_1, atol=1e-6)


def test_resultants_always_match_every_current_connection_in_a_real_run():
    # after every frame, the resultant used for the next move (and recorded for the viewer) equals a
    # fresh one-connection-at-a-time calculation over ALL connections that exist now, new ones included
    # (personal space off here, so the resultant is purely the connection pulls)
    from sparc import reference
    net = build_network(default_layers(), outputs=10, seed=3)
    m = DynamicsMotion(net, repulsion=0.0)
    checked_new = 0
    for _ in range(300):
        before = net.num_edges
        m.step()
        if net.num_edges == before:
            continue
        pos = m.pos.tolist()
        edges = list(zip(net.edge_src.tolist(), net.edge_dst.tolist()))
        weights = net.weights.double().tolist()
        new_nodes = {n for e in edges[before:] for n in e}
        for node in new_nodes:  # every node that just gained a connection
            expected = reference.resultant(node, pos, edges, weights)
            assert np.allclose(m.resultant.numpy()[node], expected, atol=1e-4)
            # and the new pull really is in there: without the new connections it would differ
            without = reference.resultant(node, pos, edges[:before], weights[:before])
            assert not np.allclose(expected, without, atol=1e-9)
        checked_new += len(new_nodes)
    assert checked_new > 10


def test_next_acceleration_uses_the_new_connections():
    # the very next step accelerates each node by (resultant including new connections) / mass
    net = build_network(default_layers(), outputs=10, seed=3)
    m = DynamicsMotion(net, drag=0.0)
    m.max_speed = 1e9
    while m.total_new_connections == 0:
        m.step()
    expected_force = pull_forces(m.pos, net.edge_src.numpy(), net.edge_dst.numpy(), net.weights.double().numpy()) \
        + repulsion_forces(m.pos, m.radius(), m.repulsion)
    v_before = m.vel.copy()
    m.collisions = False  # isolate the force step from any impacts this frame
    m.step()
    moving = ~m.pinned
    dv = m.vel - v_before
    assert np.allclose(dv[moving], (expected_force * (m.inv_mass() * m.force_scale)[:, None])[moving], atol=1e-9)


def test_all_pairs_search_finds_exactly_the_zone_search_pairs(monkeypatch):
    from sparc import dynamics
    net = build_network(default_layers(), outputs=10, seed=3)
    motion = dynamics.DynamicsMotion(net)
    motion.vel = np.random.default_rng(0).normal(0, 3, motion.vel.shape)
    r = motion.radius()
    found = {}
    for limit in (10**9, 0):  # every pair at once, then the spatial zones
        monkeypatch.setattr(dynamics, "ALL_PAIRS_UP_TO", limit)
        I, J = motion._candidate_pairs(5.0, r)
        found[limit] = set(zip(I.tolist(), J.tolist()))
    assert found[0] and found[0] == found[10**9]
