"""The compiled personal-space push gives the same forces as the original numpy version."""

import numpy as np

from sparc.dynamics import repulsion_forces, repulsion_forces_numpy


def test_compiled_repulsion_matches_numpy():
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 600, (150, 3))
    pos[5] = pos[4]  # two nodes on the same spot: no push between them, as before
    radii = rng.uniform(5, 15, 150)
    for reach in (300.0, 90.0):
        assert np.allclose(repulsion_forces(pos, radii, 3000.0, reach), repulsion_forces_numpy(pos, radii, 3000.0, reach),
                           rtol=1e-9, atol=1e-12)
