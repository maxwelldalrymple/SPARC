# SPARC — Build Plan

Follows the decisions in DESIGN.md (docs/DESIGN.md). Each milestone ends with something you can run and look at.

## How it fits together

```
MNIST pixels ──dense──▶ first exposed layer ──▶ physical network (3D) ──▶ 10 output nodes
                                                     │
                       each training step:           │
                       1. forward  (signals hop node to node in ticks, so loops = memory)
                       2. backprop (through the ticks) updates connection weights + biases
                       3. physics  (weighted pulls → resultant vector → move by mass = abs(bias))
                       4. collisions (bounce + new random-weight connection)
                       5. record a frame ──▶ binary file ──▶ three.js viewer
```

- **Signal** between two nodes = weight × activation × falloff(distance).
  For backprop the distance factor is treated as fixed for that step: positions move only by physics.
- **Connections** are stored as flat arrays (from, to, weight), so new connections from collisions
  are just appended and any direction / loops work.
- **Physics per node:** sum over its connections of abs(weight) × unit vector toward the other node
  = resultant force; acceleration = force / max(abs(bias), floor); velocity with damping, clamped
  to the vector-space boundaries.
- **Collisions:** spatial grid of detection zones (as in the original code), so only nearby nodes are
  checked.

## Folder layout (original plan; see the README for the current layout)

```
sparc/          Python: network, training, physics, collisions, recording, data loading
runs/           recorded training runs (frames for the viewer)
tests/
docs/           DESIGN.md (lab notebook), this plan, NEURON-CHECKLIST.md
results/        benchmark reports and the final benchmark
```
The viewer that was planned here is now its own repo (Axon Atlas).

## Milestones (owner's order, 2026-11-01)

1. **Environment.** 3D nodes and all their connections visible in the three.js viewer, nodes moving
   randomly for now. Python (PyTorch) builds the network and writes frames; the viewer plays them
   with an orbit camera and play/pause. Done when you can open it, rotate around, and watch the
   network move smoothly.
2. **Learning machinery.** Hook the network up to forward prop, backprop and gradient descent (PyTorch,
   tick-based so loops work). Done when a training step runs on dummy input, weights and biases update,
   and the viewer shows them changing.
   *Done (2026-11-01):* learns one MNIST digit per run (loss 2.41 -> 0.02 in 600 frames) while the
   physics runs; viewer shows loss, prediction and glowing outputs. Distance falloff in the signal is in.
3. **Dataset + training.** Connect MNIST and train. Done when it clearly learns (test accuracy well
   above chance) and the run plays back in the viewer.
   *Started (2026-11-02):* `--dataset` trains on 40,000 images in batches with a 2,000-image held-out set and
   plays back in the viewer. First 3-epoch run (runs/mnist, seed 27524136): held-out 11% -> 21%, flat after
   ~150 steps. Cause: Adam 0.01 knocked the answer row silent (see DESIGN.md). With Adam 0.003 + the keep-alive
   rule, the same seed: held-out 11% -> 68% in 3 epochs (peak 71%), training 67%, almost no dead neurons.
4. **Movement.** Replace random motion with the real physics: distance falloff in the signal, and
   resultant vectors from abs(weight) pulls with mass = abs(bias). Done when nodes move by the
   weights during training and the network still learns.
   *Started early (2026-11-01):* resultant-vector movement is built and tested (sparc/physics.py,
   tests/test_resultant.py, tests/test_mass.py, viewer arrows). Nodes move resultant / mass × a fixed
   scale (F = ma; "unit" mode: 1 unit along the resultant). The pinned output row (0-9) is in. With
   pull-only forces the network collapses toward a point until collisions exist. Still to do here: distance falloff in the signal, once training exists.
5. **Collisions.** Spatial zones, bounce, new connections with random weights. Done when collisions
   happen, new connections appear, and training stays stable.
   *Built early (2026-11-01):* momentum + drag + exact time-of-impact collisions with restitution
   (default 0.8), radius from mass, walls, pinned outputs, new connections faster -> slower; viewer
   flashes, new-connection highlights and counters. Still to check once training exists: stability.
6. **Viewer for insight** (after the core): timeline scrubbing, click/hover values, colour by digit
   for spatial regions, connection-strength slider; then scale and comparing runs.
