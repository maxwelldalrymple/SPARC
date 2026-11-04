# SPARC

**SPARC-dev-1**: **S**patial **P**hysics-driven **A**daptive-spiking **R**ewiring **C**ircuit (named 2026-11-02).
Lifelike spiking neurons placed in 3D space, moved by collision physics, rewiring themselves while they learn.
Later versions are SPARC-dev-2, SPARC-dev-3, ... (compare them with the benchmark).
Latest: **SPARC-dev-10** = SPARC-dev-9 trained until it stops improving; final benchmark in benchmarks/2026-11-03_2012_final-benchmark_sparc-dev-10_run01.pdf. SPARC-dev-11: 36 first-layer neurons with receptive fields that move to where the information is (beats the same network frozen).

The viewer is the **Spatial Neural Inspection Tool**: it plays back recorded runs so you can see inside the
network (`.venv/bin/python -m sparc.serve`, then http://localhost:8765/viewer/).
Saved layouts (boxes, runs, every setting, camera) are JSON files in `layouts/`.

See DESIGN.md (decisions) and BUILD-PLAN.md (milestones).

```bash
# record a run: a fresh random network learns the digit on the wall (one gradient-descent step per frame)
# while it moves with real physics (default: momentum, drag, exact collisions). Every run starts from new
# random weights and biases; the seed is printed and saved, --seed N repeats a run exactly.
.venv/bin/python -m sparc.run --frames 600 --image 8 --name lifelike      # learn digit #8 (a 5), lifelike neurons
.venv/bin/python -m sparc.run --neuron spiking --image 8 --name spiking   # the simple threshold neuron instead
.venv/bin/python -m sparc.run --density 1 --growth 0 --no-prune --repulsion 0   # old behaviour: fixed full wiring, pull only
.venv/bin/python -m sparc.run --neuron smooth --image 8 --name learning    # the ordinary relu network instead
.venv/bin/python -m sparc.run --lr 0.1 --falloff 0                        # learning rate; distance doesn't weaken signals
.venv/bin/python -m sparc.run --no-train                                  # physics only, weights stay random
.venv/bin/python -m sparc.run --frames 600                                # -> runs/dynamics (bounciness 0.8)
.venv/bin/python -m sparc.run --restitution 1.0 --name dynamics-elastic   # perfectly elastic collisions
.venv/bin/python -m sparc.run --drag 0.02 --no-collisions                 # other physics settings
.venv/bin/python -m sparc.run --motion resultant --frames 600            # -> runs/resultant (force / mass, no momentum)
.venv/bin/python -m sparc.run --mode unit --name resultant-unit           # 1 unit per frame, ignoring mass
.venv/bin/python -m sparc.run --outputs 0                                 # no output row (default is 10: digits 0-9)
.venv/bin/python -m sparc.run --motion random --name random-drift
.venv/bin/python -m sparc.run --name resultant-stress --layers 20x20,30x30,30x30,30x30,10x10 --frames 300

# learn the whole MNIST training set: shuffled batches of 64, Adam (lr 0.01), 3 passes (epochs); the last 2000
# training images are held out and tested every 10 frames. One learning step + one physics step each; about
# 600 frames are saved (every few steps), each with the batch's first image on the wall. ~1 min per epoch.
.venv/bin/python -m sparc.run --dataset --epochs 3 --name mnist
.venv/bin/python -m sparc.run --dataset --optimizer sgd --batch 128 --record-every 2   # other settings

# benchmark SPARC against basic networks (logistic, dense nets, a small CNN, SPARC frozen in place) on the same
# split, 3 seeds: report + raw numbers in benchmarks/, one row per model and seed appended to benchmarks/history.csv
.venv/bin/python -m sparc.benchmark --label SPARC-dev-1
.venv/bin/python -m sparc.benchmark --models logistic,sparc --seeds 1 --epochs 1   # a quick look
.venv/bin/python -m sparc.benchmark_pdf    # the newest benchmark as a PDF report with charts (needs Google Chrome)

# check one node's resultant by hand: every connection's pull, the sum, what was recorded, the actual move
.venv/bin/python -m sparc.explain --run resultant --node H2 --frame 10

# serve and open the viewer at http://localhost:8765/viewer/ (also lets the Vector space panel build runs)
.venv/bin/python -m sparc.serve

# any layer layout and space from the command line (e = exposed, h = hidden)
.venv/bin/python -m sparc.run --layers e4x4,h7x3,h7x3,e4x4 --bounds 1000,800,1000 --padding 200

# tests
.venv/bin/python -m pytest -q tests
```

Viewer: drag to orbit, scroll to zoom, space to play/pause, frame slider to scrub, C / L or the checkboxes
to show/hide connections and node names, connections slider shows the strongest connections first.
Hover any control for a tooltip. V or "Resultant vectors" draws each node's resultant as an arrow
(length = pull strength; colour and head size = actual speed, slow to fast along the "Arrow colours"
scheme, e.g. indigo -> green -> yellow).
O or "Output nodes" shows the pinned answer row (0-9, teal), off by default. I or "Input image" shows
the MNIST digit on the left wall (28 x 28 pixel grid, 20% opacity; pick it with `--image N`). M or "Size by mass"
sizes nodes by abs(bias) (in collision runs: the true collision sphere, radius ∝ mass^(1/3)).
Spiking runs: each frame's forward pass takes 30 ticks. With F or "Firing" on, Play steps through every tick
then on to the next frame: neurons heat toward orange as charge builds, burst bright yellow when they fire,
then reset. Pause freezes it; the Tick slider (or , and .) steps through ticks.
Learning runs: the readout shows loss and the network's current pick (✓ when right); with Output
nodes on, each output glows and grows with its probability.
Collision runs: K or "Collision flashes" shows each impact. Rewiring, each part on its own switch: N "New links"
(white, fading), P "Pruned links" (red, fading), G "Gold/violet nodes" (gold = growing, violet = lost a connection).

Vector space panel (left): set exposed and hidden layers (how many, rows x columns, or each layer on its
own), the output row (10 for MNIST), the box size and padding (which set the spacing, shown live), and the
simulation settings, then "Build & run" builds a fresh random network and opens it.

Custom connections panel (right): type node names one at a time into a group. 1 name = that node's
connections, 2 = a line between the pair with its distance, 3+ = lines between all of them (a shape).
Each group has its own colour; "Show" picks lines, only those nodes, or both; "Colour" can show
nodes moving apart (red) or closer (blue). Groups are remembered in the browser.
