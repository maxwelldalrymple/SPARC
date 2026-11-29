# SPARC — Design

> **Lab notebook.** Dated entries, oldest first, each with its setup, numbers and conclusion. Paths are as they
> were when written: `benchmarks/` and `final/` now live under `results/`, and the viewer (`viewer/`,
> `sparc/serve.py`, `layouts/`) is now its own repo, the Axon Atlas.

A neural network whose nodes are physical neurons in 3D space. It trains with normal ML
(forward prop, backprop, gradient descent) while the nodes move, collide and grow new
connections. The goal is not better accuracy; it is to *see inside* a network: how its shape
changes over training and which spatial regions form for which outputs.

Built from scratch here. The original code in `../new-version/src` is reference only.

## Decisions (2026-11-01)

| Topic | Decision |
|---|---|
| Nodes | Each physical node is a real NN node: own bias, own position in 3D. |
| Weights | Live on connections, one weight per connection. |
| Signal | Distance is part of the maths: signal weakens the further apart two nodes are, so movement changes the network's output. |
| Movement | Not from backprop. Each connection pulls its node along the direction to the other node, scaled by the connection weight. Sum all of a node's connection vectors into a resultant vector = direction and strength of movement for one iteration. |
| Node mass | The bias is the node's own weight (its mass) and factors into how the node moves. |
| Collisions | Nodes that collide bounce off each other, and get a new connection with a random starting weight if they weren't already connected. |
| Connection direction | Any direction, loops allowed. Loops are meant to give the network lingering memory. |
| Input | Images are not one node per pixel. Pixels feed the first exposed layer like a normal dense layer; only the network's own nodes are physical. |
| Data | MNIST digits (`../Data_sets/train.csv`, `test.csv`): label + 784 pixels. Full size. |
| Speed | PyTorch for the network maths and backprop (runs on the Mac GPU); three.js viewer. |
| Visuals | Priority: network shape over training time, and spatial regions per digit. |
| Relative mass (2026-11-01) | Mass = abs(bias) / the node's starting bias range (its ±1/sqrt(fan_in) bound), at least 0.01. Biases stay best practice (PyTorch init) for learning, but every layer gets the same random spread of light and heavy nodes; otherwise the pixel-fed first layer was ~5× lighter and dominated the collisions. Output nodes: mass 1. |
| Initialisation | Biases (node mass) and connection weights start random the classical way (PyTorch nn.Linear default): uniform in ±1/sqrt(fan_in), fan_in = inputs feeding the node. The first layer is fed by the 784 pixels, so it starts with the smallest values (±0.036); hidden layers about ±0.17–0.2. |
| Movement (built) | Each frame a node moves resultant / mass × scale (Newton, F = ma): heavier nodes move less, stronger pulls further. `scale` is fixed once so the average node starts at 1 unit/frame; one frame's move is capped at 5 units. Optional "unit" mode: exactly 1 unit along the resultant, ignoring mass. |
| Output row | A pinned 1 × N row (N = number of answers, 10 for digits), nodes named 0..9, glued to the right wall at mid height, left to right. Every node of the last layer connects to each. They never move but do pull on the last layer. Their mass is always 1 (their biases stay random, for the network maths). Viewer toggle "Output nodes", off by default. |
| Input image | The MNIST digit being fed in, drawn on the left wall (opposite the output row) as a 28 × 28 grid, one cell per pixel, filling the whole wall at 20% opacity so nodes stay visible through it. Saved per run (`image.bin`, `--image N` picks the train.csv row). Viewer toggle "Input image" (I). |
| Node names | Shown with E (exposed) or H (hidden) in front, e.g. EA0, HB2 (viewer labels and Custom connections; plain ids stay underneath, outputs stay 0-9). Owner's original scheme: letters for the node's place in its layer (A..Z, then AA..ZZ), then the 0-based layer number. Numbered from the bottom left, right along the row, then up a row. |
| Viewer defaults (2026-11-01) | On at load: Size by mass, Input image, Output nodes, Labels, Output labels. Everything else off; both side panels collapsed. |
| Viewer controls | Every control and readout gets a hover tooltip (`data-tip` attribute) explaining what it does; required for every new setting. |

| Negative values | Physics always uses the magnitude: a negative weight pulls with strength abs(weight) (no repulsion); node mass = abs(bias). The signed values still drive forward/backprop as normal. |

## Learning the whole data set (built 2026-11-02: sparc/run.py --dataset, Trainer optimisers)

- `--dataset`: shuffled mini-batches (default 64) over the training images for `--epochs` passes. One learning
  step + one physics step each, as before. A frame is saved every `--record-every` steps (default: about 600
  frames for the whole run); loss / accuracy / confidence / gradient size are averaged over the steps between
  saved frames. Collisions between saved frames are kept, re-timed into saved-frame units.
- Held-out test set: Kaggle's test.csv has no answers, so the last `--holdout` (2000) rows of train.csv are
  never trained on and are tested every `--eval-every` (10) frames. 40,000 images are trained on.
- The wall shows the first image of each saved frame's batch (images.bin, one per frame); firing and the Answer
  card are that image's. Rewiring uses firing averaged over the whole batch.
- Optimisers: sgd (plain, the default for one image), momentum 0.9 and Adam, written out by hand so their memory
  follows each connection by its permanent id through growing and pruning; tests prove they match torch.optim.
  Test on 1 epoch (2026-11-02): plain SGD 0.05 -> 14% held-out, momentum stalled at chance, Adam 0.01 -> 63%,
  so Adam was chosen for the dataset.
- Why some random starts barely learned (diagnosed 2026-11-02): at the start the answer neurons hardly react to
  the image (their spike counts vary by ~0.07 between images) and ~45% of hidden neurons never fire. Cross-
  entropy pushes the nine wrong answers down on every image; with Adam at 0.01 that knocked the whole answer row
  silent on some starts (80% of outputs dead, 0.2 spikes), and silent neurons give almost no gradient, so it
  stuck at ~20%. Tested on 4 starts x 400 steps (held-out accuracy, mean):
    Adam 0.01: 33%   + keep-alive rule 0.1: 37%   Adam 0.003: 52%   Adam 0.001: 41% (slower)
    count loss, Adam 0.003: 52%   Adam 0.003 + keep-alive rule 0.1: 57% (worst start 22% -> 44%, ~1% dead)
  Dataset defaults now: cross-entropy ("most spikes wins" unchanged), Adam 0.003, keep-alive rule 0.1
  (`--activity`: for each neuron below 5 Hz over the batch, (shortfall / 5 Hz) squared, averaged). The count
  loss (`--loss count`, snnTorch's mse_count_loss idea: right 8 spikes, wrong 1) is kept as an option. The
  chart's loss is always cross-entropy.

## Benchmark (sparc/benchmark.py; first run 2026-11-02, benchmarks/2026-11-02_0048_benchmark_sparc-1_run01.md)

Same split for all (40,000 train / 2,000 held-out), batches of 64, 3 epochs, seeds 1-3. Held-out accuracy:
  small CNN 97.8%   dense 784-128-10 95.7%   dense with SPARC's layout 92.0%   logistic 91.4%
  SPARC neurons frozen in place, no rewiring 88.4%   SPARC-dev-1 (full) 77.3% (still flat/falling in epoch 3)
Tiered rerun (owner: "is it fair?", 2026-11-02 03:02, benchmarks/2026-11-02_0302_benchmark_sparc-1_run01.pdf): peers =
dense with SPARC's layout 92.0%, standard spiking net (textbook spiking neurons, same layout, all connections, no space)
90.8%; ablations = SPARC-dev-1 77.3, no movement 83.4, no rewiring 87.2, frozen 88.4; references = logistic 91.4, dense
784-128-10 95.7, CNN 97.8 (ceiling: built-in image knowledge). Every model sees the same images: speed changes time, not
scores. Rewiring is the bigger cost (-9.9 vs -6.0 for movement, each relative to the full model).
SPARC-dev-2 experiments (2026-11-02 03:29, 1 epoch x 2 seeds, side by side; benchmarks/2026-11-02_0329_*): physics that
follows the learning signal. --rewire guided (grow where rate x target error is highest, start at weight 0; prune the
weakest by |w|) 80.3% (+5.1 vs SPARC-dev-1 75.2, above frozen 78.3); --move learned (error moves the nodes through
distance falloff; weight pulls off) 60.7% (-14.5, unstable alone); --settle (critical period + consolidation) 72.9%
(-2.2); all three 82.1% (+6.9, best; standard spiking net 86.7, dense same layout 87.8). Quick and noisy: confirm
with the full 3-epoch, 3-seed benchmark before calling it SPARC-dev-2.
Full benchmark of the candidates (2026-11-02 03:44, 3 epochs x 3 seeds, each alone;
benchmarks/2026-11-02_0344_benchmark_sparc-2-experiments-full_run01.pdf): SPARC-dev-1 77.3 -> guided rewiring 87.2 ->
all three (SPARC-dev-2 candidate) 87.8 +-1.7 (+10.5); frozen 88.4, standard spiking net 90.8, dense same layout 92.0. With
the physics following the learning signal it now costs only ~0.6 points against frozen instead of 11.
SPARC-dev-3 sweep (2026-11-02 04:07, 1 epoch x 2 seeds, side by side; each = SPARC-dev-2 82.1% + one change): faster conduction
x3 84.8 (+2.7), 120 ms window 84.5 (+2.4), voltage readout 83.3 (+1.2), no Dale's law 82.0 (no cost), cross-layer
growth 82.1 (identical: distance preference REACH=150 means no far shortcut ever wins), denser start 73.4 (unstable),
firing x2.5 61.8 (far too much). Timing is the bottleneck: delays eat the 60 ms window.
SPARC-dev-3 (2026-11-02 04:16, full benchmark; benchmarks/2026-11-02_0416_*): SPARC-dev-2 + conduction x3 (myelin) + voltage
readout = 89.6% +-0.9 (seeds 88.6 / 89.8 / 90.2); with a 120 ms window 89.4 (no further gain). Standard spiking net 90.8,
dense same layout 92.0. Progress: SPARC-dev-1 77.3 -> SPARC-dev-2 87.8 -> SPARC-dev-3 89.6, all with the physics on.
Earlier finding: the spiking neurons alone get close to the dense nets, but movement + rewiring currently cost ~11 points
and make results vary more between seeds. Next step for SPARC-dev-2: find which part (movement, distance falloff
changing as nodes move, growth, pruning) does the damage. benchmarks/history.csv keeps every result per version.

## Viewer layout + colours (built 2026-11-02: viewer/index.html, style.css, dashboard.js, palette.js)

- Layout chosen by the owner: controls sidebar on the left (foldable sections: View, Connections, Neurons,
  Rewiring, Physics, Custom connections, Build network), lab dashboard on the right (answer, 0-9 probabilities,
  loss and connection charts with a playhead, a colour key that lists only what is switched on), slim timeline
  at the bottom. The top-bar buttons hide either panel. Under 1100px wide the dashboard starts hidden; under
  640px the panels go full width and the sidebar starts hidden too.
- Palette "Classic bright, white answer" (all colours in palette.js): blue exposed, red hidden, white answer row,
  orange/violet weights, gold growing, orchid pruned.
- Training charts (owner, 2026-11-02): loss (log), accuracy, confidence in the right digit, gradient size (log),
  weight size, connections. Violet = the training image (accuracy averaged over the last 20 frames); cyan = 200
  held-out images (the last rows of train.csv, never trained on), tested every 10 frames (`--eval-every`,
  `--eval-size`). Today it trains on one image, so held-out accuracy sits near chance; these charts matter once
  Step 3 trains on the full dataset. Recorded in manifest training.grad_norm / weight_norm / validation.
- Hiding nodes (owner, 2026-11-02): View has Exposed nodes / Hidden nodes switches; the Nodes section takes
  picks like Custom connections: a node (HB2), a layer (L2, L1-3), a row or column of a layer (L2 row 0, L2 col 3;
  rows from the bottom, columns from the left, from 0) or of every layer (row 0, col 3), or whole kinds: output
  (the answer row), exposed, hidden; an answer by its digit (7). Hovering the section or box lists all of this. Hide these / Show only
  these; click a pick to switch it off, x to remove; saved in the browser. Hidden nodes take their lines and names.
- Several runs in one space (owner, 2026-11-02): every run sits in its own box, and boxes stand edge to edge
  (sharing walls) on a floor grid in the one 3D scene: columns along x, rows along z. Click a box to select it
  (blue outline): the menu, run picker, timeline, speed and charts then show and control that box; every box keeps
  its own settings and its own playback, so boxes can show different runs or the same run at different moments.
  Each empty slot next to a box, in all 8 directions, holds a dashed ghost box with a "+"; clicking it adds a box
  there with the selected box's run and settings: one click only picks (lights up) a ghost, a double-click fills it.
  Ghosts only exist in the overview: while you're in a box they're hidden and can't be clicked (owner: zoomed in, a
  click could add a box by accident). Remove box / View all in the top bar; double-click a box to
  turn the camera around it. The layout (slots + runs) is remembered in the browser. (A first version with
  separate viewers in a 2D grid was rejected: "only 1 3d space", "the boxes are connected to each other".)
- Defaults (owner, 2026-11-02): a run opens on its last frame (the trained network), paused until Play; the answer row
  and the input image start switched off, and so do node names: a run opens as just the nodes. Boxes can also stack: ghosts straight above and below every box.
- In and out of boxes (owner, 2026-11-02): the page opens on the whole space with only the title and View all.
  Clicking a box goes "into" it (blue outline) and the camera glides over to centre and frame it (also for a
  newly added box once it loads; grabbing the view stops the glide): its menu, charts, timeline and run picker appear. Clicking empty space
  or pressing Esc steps back out and hides them; keyboard shortcuts only act while in a box.
- Top bar (owner, 2026-11-02, "looks shit"): logo + name + "SPARC-dev-1 · MNIST digits" on the left; while in a box, a
  middle group with the box chip, run picker, a short size line (full detail on hover) and Remove; on the right View
  all, Layouts, Reset (and the charts toggle in a box), all icon buttons of one height. Reset (with a confirm) clears
  every box and setting back to the starting view: one box with the first run; saved layouts are kept.
- Autosave (owner, 2026-11-02, "where did the settings go?"): the whole session (every box, its settings, moment,
  playback, range; the camera) is saved in the browser every 2 s and when the page closes, and restored on open.
- Saved layouts (owner, 2026-11-02): the top bar's Layouts menu saves everything under a name (every box: slot, run,
  all its switches and menus, custom groups, hidden-node picks, frame and play state, connections slider; which box
  was selected; the camera) as layouts/<name>.json via the viewer's server, and loads it back. Ghost boxes are
  invisible until the mouse comes near one (they were in the line of sight).
- Clean start (owner, 2026-11-02): custom-connection groups and hidden-node picks are no longer restored from browser
  memory on load (an old saved group drew a white star in a box); a saved layout is how to keep them.
- Box label (owner, 2026-11-02): a per-box switch in View (off by default) puts a label above the box with its model and
  run, e.g. "SPARC-dev-1 · mnist". The global Settings menu (options for every box) is kept but hidden until it has a setting.
  sparc.run records the model in each run ("SPARC-dev-1", or "SPARC-dev-1 variant" when physics, rewiring or lifelike neurons are off).
- Box size (owner, 2026-11-02): per box, Width (x), Height (y) and Depth (z) sliders cut the box down to a window,
  each with an "at" slider for where the window sits. Nothing is squashed: clipping planes cut nodes, lines, arrows
  and the image at the window's faces (a node on the edge shows only its inside part; nodes are drawn double-sided
  so cut ones look solid). Size 0 is a cross-section: the plane keeps a 1-unit slab and each node it passes through
  is drawn as the disc where it's cut (radius from how far its centre is off the plane). Only one size can be 0;
  the others then stay at least 1. Node names show only for nodes inside the window. Whole box resets it. A box cut
  down to a sliver stays clickable (its click area is never thinner than 6% of the box).
  Boxes are packed along each line of the grid (owner: "stay touching always"): a stack (same column and row) packs
  up and down, a row packs side to side, a column front to back. When a box is cut down, the boxes right next to it
  on that axis move in to touch it, keeping their own size; empty slots count as whole boxes.
  Picking a box by clicking: a node under the mouse picks its box; otherwise, of the boxes the ray passes through,
  one you're not already in wins (the ray to a neighbour often passes through the current box first). In the overview,
  by what you see: the mouse on a ghost's + sign picks that ghost (beside a cut-down box a ghost, being a whole box,
  overlaps neighbours); anywhere else over a box picks the box; a ghost's outline only where no box is under the mouse.
- New boxes start with the page's default settings (empty groups and node picks), never the settings of the box
  you were in (owner, 2026-11-02).
  Cut nodes are always solid (owner: "never hollow"): every face of the window that cuts into the box draws a
  filled cap, the disc where it slices each node, in the node's colour.
- Build network → Training (owner, 2026-11-02): replaces "Image #". Quick test (every image, 1 pass, the default),
  Full training (every image, 3 passes), One digit (the first training image of a chosen digit, with Frames).
  Learning rate blank = the best default for that kind of training.
- Playback (owner, 2026-11-02): speeds up to 10,000x; a Forward / Backward button (shortcut B); two yellow handles
  on the timeline set the start and end of the part to watch, and playback loops inside them either way (nothing is
  cut from the run; Full run resets). Direction and range are per box and saved in layouts.
  Arrow keys (in a box): right / left step one frame on / back and pause; holding repeats.
  The speed picker opens upward with every speed visible. Space plays / pauses the selected box from anywhere
  (also right after clicking Play, which used to cancel out).
- Settings rail (owner, 2026-11-02, "hard to use"): the sidebar list is replaced by a strip of labelled icons on the
  left (View, Links, Firing, Rewire, Physics, Slice, Nodes, Groups, Build; viewer/rail.js). Clicking one opens just
  that group's panel, sized to its settings, with a header saying in plain words what it's for; clicking it again or
  the x closes it. One panel at a time; the rail shows only while you're in a box.
- Tooltips (owner, 2026-11-02): normal cursor (no question mark); a tip appears only after the mouse rests ~0.9 s on
  something, any movement restarts the wait, clicking or scrolling hides it, and focusing a box never shows one.
- The "Input: digit N" caption has its own switch (Image caption), off by default (owner, 2026-11-02).

## Vector space panel (built 2026-11-01: viewer/vectorSpace.js, sparc/serve.py)

Left-side panel to design a network and build it without the command line: exposed and hidden layer
counts with their rows × columns (exposed layers placed first and last, as in the original code), each
layer editable on its own, output row on/off (10 = MNIST), box size and padding per axis (resulting
spacing shown live), and simulation settings (neurons, image, learn, learning rate, frames, bounciness,
drag, falloff, seed, run name). "Build & run" posts to the local server (sparc/serve.py, 127.0.0.1 only),
which validates everything against fixed limits and runs sparc.run; the viewer then opens the new run.

## Living wiring + personal space (built 2026-11-01: sparc/plasticity.py, tests/test_plasticity.py)

Owner noticed pull-only movement always clumps to the centre, so the shape showed the wiring diagram, not
what the network does. Now:
- **Sparse, local starting wiring:** each possible next-layer connection exists with probability
  ∝ exp(−distance / half the median distance), about 20 % overall (`--density`); every neuron keeps ≥ 1 in/out.
- **Growth (structural plasticity):** each frame a neuron grows a connection with probability 0.15 × its
  firing rate, to the previous, same or next layer (output row for the last layer), nearer targets likelier
  (exp(−d/150)); small classical-init weight. Collisions still make connections too (owner's choice).
- **Pruning (use it or lose it):** a connection older than 40 frames whose running average of carried
  signal (source rate × |weight|) is under 10 % of the network average is removed with 5 % chance per
  frame; a neuron's last way in or out is never cut.
- **Personal space:** every pair of nodes pushes apart, repulsion × (1/d² − 1/300²) within 300 units
  (default 3000, calibrated so the network settles instead of collapsing; `--repulsion 0` turns it off).
- Result: same random start, digit 0 vs digit 5 → layouts ~53 units apart per node after 400 frames,
  spread stays ~300 (before: always collapsed to the same ball). Viewer: Rewiring toggle (green = grown,
  red = pruned), readout counts.

## Lifelike neurons (built 2026-11-01: sparc/realistic.py, tests/test_realistic.py) - the default

Adaptive leaky integrate-and-fire (ALIF), 1 tick = 1 ms, 60 ms per look at the image. Owner chose all of:
- **Real voltages:** rest −70 mV, learned threshold starting at −55 mV (kept within −65…−40), spike shown
  at +30 mV, then the **after-dip** to −75 mV (below rest) instead of subtracting the threshold.
- **Refractory period:** 2 ms held at −75 mV, unable to fire; the after-dip and adaptation make it harder
  to fire for a while after (relative refractory). Max rate: one spike every 3 ms.
- **Synaptic currents** (τ 5 ms) and membrane leak (τ 20 ms); **adaptation**: each spike raises the
  threshold 2 mV, recovering with τ 100 ms, so steady input fires fast then slows.
- **Conduction delays:** 1 + distance / 100 units per ms (max 20 ms), from current positions each frame.
- **Dale's law:** ~80 % excitatory / 20 % inhibitory, signs fixed for life (effective weight =
  sign(source) × |weight|); outputs excitatory. Owner: roll back if too costly (`--no-dale`).
Calibrated so neurons fire at 10–50 Hz at the start (realistic cortical rates; ~7–16 % silent). Learns a
digit (loss 3.3 → 0.001). About 20 ms per learning step (3× the simple spiking model).

## Simple spiking neurons (built 2026-11-01: sparc/spiking.py, tests/test_spiking.py) - `--neuron spiking`

All-or-none, like real neurons: leaky integrate-and-fire (LIF). Each tick V ← 0.9·V + input (incoming
spikes × weight × falloff, + bias, + image for the first layer); if V ≥ the neuron's threshold it fires a
spike (1) and V drops by the threshold (reset by subtraction, leftover charge kept). Below threshold it
sends nothing. 30 ticks per pass. Each neuron's threshold is learned (starts 1.0, kept ≥ 0.05). Output
neurons spike too: the digit whose neuron fires most wins (cross-entropy on spike counts). Learning uses
a surrogate gradient (fast sigmoid, slope 25, as in snnTorch); the reset is kept out of the gradient. The
smooth relu network stays available (`--neuron smooth`). Viewer: with Firing on, playback steps through every
tick of every frame on one timeline (orange = charging, yellow burst = spike); Pause freezes it.

## Learning (built 2026-11-01: sparc/model.py, tests/test_model.py)

- **Forward in ticks:** each tick every node sums weight × falloff(distance) × activation over its incoming
  connections, adds its bias (first layer: plus the image through dense input weights W_in), then relu
  (output row linear = logits). Ticks = number of layers + 2, so loops from collisions feed back.
  falloff(d) = 1 / (1 + d / 200). With falloff off it is exactly an ordinary MLP (tested).
- **Backprop** through the ticks with PyTorch autograd (checked against finite differences).
- **Gradient descent:** plain, parameter ← parameter − lr × gradient, on connection weights, biases (so
  mass changes as it learns) and W_in. Default lr 0.05. Cross-entropy loss.
- **Each frame:** one learning step on the image (at the current positions), then one physics step.
- **Fresh start every run:** new random weights, biases and W_in (classical init) from a new random seed;
  the seed is saved in the run so it can be repeated.

## Collision physics (built 2026-11-01: sparc/dynamics.py, tests/test_collisions.py)

Goal: as close to real-life physics as possible, with exact trajectories.

- **Momentum.** Nodes get velocity. Each frame: a = F/m from the connection pulls, then v += a·Δt and
  x += v·Δt (semi-implicit Euler), with light linear drag (v -= c·v·Δt) so the system calms over a few
  hundred frames instead of oscillating forever.
- **Spheres.** Collision radius from mass at equal density: r ∝ mass^(1/3), matching "Size by mass".
- **Exact time of impact.** For a pair with relative position d and relative velocity u, contact is
  (u·u)t² + 2(d·u)t + (d·d − (r₁+r₂)²) = 0; the smallest root in [0, Δt] is when they touch. No tunnelling.
- **Event order.** Within a frame, find the earliest collision, advance everything to that instant,
  resolve it, repeat for the rest of the frame. Spatial grid of zones (as in the original code) so only
  neighbouring nodes are checked.
- **Impulse.** Along the contact normal n: j = −(1+e)(u·n)/(1/m₁+1/m₂); v₁ −= (j/m₁)n, v₂ += (j/m₂)n.
  Momentum conserved exactly. Restitution e is adjustable per run, **default 0.8** (some energy lost per
  hit, like real objects); e = 1 is perfectly elastic.
- **Walls and outputs.** Box walls are exact elastic-with-e bounces at the time of impact (replacing the
  clamp). The pinned output row counts as infinite mass.
- **New connections.** A first collision between two unconnected nodes creates a connection with a
  random (classical-init) weight, pointing **from the faster node to the slower one**. The recorder and
  viewer support connections appearing mid-run; new ones are highlighted.
- **Proof.** Tests: equal-mass head-on swap, textbook unequal-mass 1-D results for any e, hand-solved
  impact times, momentum conservation (and energy when e = 1) on random systems, no tunnelling, wall
  bounces, outputs immovable, one new connection per pair at most.

## Viewer: library comparison (2026-11-01, decided: three.js)

| Library | Smooth to roughly | Interaction | Animation over training | Verdict |
|---|---|---|---|---|
| matplotlib | hundreds of points (CPU-drawn) | basic rotate, laggy | slow, redraws every frame | fine for quick plots only |
| Plotly | ~100k points; lines get heavy fast | good: rotate, hover, zoom | frame-based, rebuilds traces, sluggish when large | good for quick dashboards, not this |
| PyVista / VTK | millions (GPU) | good, desktop window | possible, clunky timelines and UI | strong for science, weak for custom UI |
| three.js | 100k+ nodes, millions of line segments (GPU, instanced) | full control: orbit, click, hover, timeline scrubbing | update GPU buffers in place each frame, 60 fps | best fit |

Plan: Python (numpy) simulates and writes compact binary frames; a three.js page in the browser loads
and plays them. Nodes = one instanced mesh, connections = one line-segment buffer, so both stay one draw
call each. Very large networks: show the strongest connections by default (threshold / top-k) so the
picture stays readable.

## Speed: spikes travel by matrix multiplies (2026-11-02)
- Profiling a SPARC-dev-3 pass showed most time went to moving spikes along each connection one by one (stacking history, gathering, index_add).
- Now the connections are grouped by conduction delay: one neuron-by-neuron weight matrix per delay, and each tick adds `history[-d] @ W_d`. The standard spiking net uses a single matrix. Same maths, same gradients (tests/test_fast_routing.py checks both paths against each other; `model.edgewise = True` keeps the old path).
- A training batch of 64 went from 136 ms to 31 ms for SPARC-dev-3, and from 57 ms to 5 ms for the standard spiking net. Accuracy is unchanged, since the maths is identical.
- Held-out checks run every 25 frames and at every epoch end (each epoch end is now always a saved frame).
- Held-out checks between epoch ends use the first 500 held-out images (`QUICK_CHECK` in run.py; `validation.images` says how many each check used). The start, every epoch end and the finish use all of them, so the benchmark's per-epoch numbers still come from the full set.
- Collision search: networks up to 1,500 nodes check every pair at once (one numpy step) instead of building spatial zones in Python; both find exactly the same pairs (test in test_collisions.py). The force on each node is now worked out only when it is read (saved frames), not after every physics step.
- One SPARC-dev-3 epoch: about 70 s at first, then 44 s with the matrix routing, and now 30 s. The results are identical (same seed: same loss and accuracies).
- Tried torch.compile (PyTorch 2.15, Mac CPU). Compiling one tick gave the same answers but no gain (33 vs 31 ms per batch); compiling the whole 60-tick loop was slower (57 ms; the delay grouping breaks the graph). Not used. What remains is Python overhead per tick: about 15 small operations, times 60 ticks.
- The per-tick traces only the viewer uses (charge, voltage shown) are now kept for the batch's first image only, the one the viewer plays. One SPARC-dev-3 epoch: 24 s, same results.

## Layout: a wide first layer (2026-11-02)
- The accuracy map showed the image entering through only 25 neurons; a dense net with SPARC's layout tops out at 92%. Test: the same neurons or fewer, rearranged wide (benchmarks/2026-11-02_0534_benchmark_sparc-3-layouts_run01), the box narrowed so connections stay about 300 units long, about 1,000 connections each, 3 seeds.
- SPARC-dev-3 25-36-36-36-25: 90.8%. SPARC-dev-3 100-36-20 (w3): 93.0%. SPARC-dev-3 121-36 (w2): 94.5% +-0.1. Dense twins: 92.0 / 95.0 / 95.7%.
- SPARC-dev-3-w2 beats both fair peers of the old layout and the logistic floor, and is 1.2 points under its own dense twin (the same gap as before): the layout was the ceiling, not the spiking physics. Cost: more input weights (121 x 784).
- SPARC-dev-3 now reads 90.8%, not 89.6%: the old per-epoch figure could come from a check before the epoch's end (fixed with the speed work).
- Fair peers in the new layouts (benchmarks/2026-11-02_0550_benchmark_sparc-3-layout-peers_run01): standard spiking net, every connection, no space or physics. 121-36: SPARC-dev-3 94.5% vs 93.8% (SPARC higher on every seed: 94.5-94.7 vs 93.5-94.0). 100-36-20: 93.0% vs 93.2% (a tie within noise). SPARC uses about 20% of the connections between neurons; the standard net trains about 5x faster (11 s vs 55 s).

## SPARC-dev-4 and the five-data-set test (2026-11-02)
- SPARC-dev-4 = SPARC-dev-3 in the wide 121-36 layout (box 550 x 1000 x 1000 so connections stay ~300 units long). `sparc.run --layers 11x11,6x6 --bounds 550,1000,1000` plus the SPARC-dev-3 flags names a run SPARC-dev-4.
- To check SPARC is not tuned to handwritten digits, every model now also runs on four more data sets, all 28 x 28 grayscale (`--data` in sparc.run and sparc.benchmark; loader in sparc/data.py, downloads in ../Data_sets/<name>/):
  - fashion: Fashion-MNIST, Zalando's S3 bucket (idx files)
  - kmnist: Kuzushiji-MNIST, the Hugging Face mirror tanganke/kmnist (the CODH server did not answer)
  - organamnist: MedMNIST OrganAMNIST, Zenodo record 10519652 (11 classes; train, val and test pooled, since its train split has under 42,000)
  - cifar10: CIFAR-10 via the Hugging Face mirror uoft-cs/cifar10, grayscale and shrunk to 28 x 28
  - The two parquet mirrors were converted once to .npz with a throwaway uv environment (pyarrow, pillow), so the project needs neither.
- Every data set uses the same fixed draw of 42,000 labelled images (seed 0), like the MNIST set: 40,000 to learn, 2,000 held out. The answer row has one neuron per class.
- sparc.benchmark_suite combines one benchmark per data set into one report: accuracy table, average place, and each SPARC version against the standard spiking net of the same shape.
- Result (benchmarks/2026-11-02_0709_benchmark-suite_sparc-4_run01): SPARC-dev-4 averages 69.0% over the five sets (MNIST 94.5, Fashion 82.1, KMNIST 89.3, Organs 60.3, CIFAR 18.7); SPARC-dev-3 62.6, SPARC-dev-2 55.9.
  - The wide layout helps on all five (+6.4 points on average): it is not tuned to digits.
  - SPARC-dev-4 beats the standard spiking net of its shape on all five, but where both work the margin is small (MNIST +0.7, Fashion +4.1, KMNIST +0.4). The big gaps (Organs +35.6, CIFAR +8.8) come from the standard net failing: CIFAR 9.9% on every seed, which is chance.
  - On the brighter, harder sets every spiking model falls below logistic regression (Organs 60 vs 67, CIFAR 19 vs 26, Fashion 82 vs 84.5). Likely cause: inputs are raw 0..1 pixels, all positive. MNIST is mostly black (mean pixel 33 of 255), while Organs and CIFAR average ~120, so the first layer gets strong, similar drive on every image. Next: normalise the input.

### Input normalisation (2026-11-02, `--norm pixel`)
Each pixel is centred on its training-image mean and divided by its training spread, for every model alike
(`sparc.data.pixels`; default stays raw 0..1). Five-data-set rerun: benchmarks/2026-11-02_1203_benchmark-suite_sparc-4-norm_run01.

| SPARC-dev-4 | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| raw | 94.5 | 82.1 | 89.3 | 60.3 ±7 | 18.7 | 69.0 |
| pixel norm | 93.0 | 82.3 | 87.7 | 78.1 ±1 | 27.7 | 73.8 |

- The bright-image hypothesis holds: Organs +17.8 and CIFAR +9.0, with the seed spread down from ±7 to ±1.
  SPARC-dev-4 now beats logistic regression on Organs (78.1 vs 70.7) and roughly ties it on CIFAR (27.7 vs 28.2).
- Small cost on the dark digit sets (MNIST -1.5, KMNIST -1.6). Normalisation also lifts the dense models, so the gap to them barely closes.
- SPARC-dev-4 still beats the same-shape standard spiking net on all 5 (+5.1 on average); that peer now works on Organs (72.5)
  but still nearly fails on CIFAR (12.5).
- Next: a per-data-set choice, or a gentler norm (centre only), could keep the digit-set accuracy.

### Centre-only input (2026-11-02, `--norm centre`)
Subtract each pixel's training mean, keep the 0..1 scale. Report: benchmarks/2026-11-02_1443_benchmark-suite_sparc-4-centre_run01.

| SPARC-dev-4 | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| raw | 94.5 | 82.1 | 89.3 | 60.3 | 18.7 | 69.0 |
| pixel (centre + scale) | 93.0 | 82.3 | 87.7 | 78.1 | 27.7 | 73.8 |
| centre only | **94.9** | **84.6** | **90.2** | **83.9** | **31.7** | **77.0** |

- Centre-only is best for SPARC-dev-4 on all 5 data sets: the scaling step was what hurt the digit sets.
- SPARC-dev-4 now beats logistic regression on all 5 and equals the small CNN on Organs (83.9 vs 84.0).
  It ties the dense net in the old SPARC layout on average (77.0 vs 76.9); the same-shape dense net is still ahead (81.7).
- SPARC-dev-4 beats the same-shape spiking net on all 5 (+4.7 average). Where that net works the gap is small (+0.6 to +2.1); on CIFAR it still fails (13.6).
- SPARC-dev-3 now only ties its own peer (+0.5), so the SPARC advantage lives mainly in the wide layout.
- Decision (owner, 2026-11-02): centre-only is the default input for SPARC and every benchmark model (`--norm centre`).
  `--norm none` reproduces the raw-input results from before this date; the benchmark refuses to reuse runs with a different input mode.

### Learning: how the spiking net is trained (2026-11-02)
SPARC-dev-4 plus one change each, 3 seeds, 3 epochs unless stated. Reports: benchmarks/2026-11-02_1702_benchmark_sparc-4-learning-organamnist_run01
and benchmarks/2026-11-02_1729_benchmark_sparc-4-learning-cifar10_run01.

| Change | Organs | CIFAR |
|---|---|---|
| none (SPARC-dev-4) | 83.9 | 31.7 |
| cosine learning-rate decay (`--lr-decay cosine`) | 87.8 | 35.4 |
| 9 epochs + cosine | **92.4** | **37.3** |
| softer surrogate gradient (`--slope 5`, was 25) | 86.5 | 31.9 |
| stronger readout (`--readout-scale 15`, was 5) | 82.7 | 27.6 |
| no activity rule (`--activity 0`) | 83.8 | 32.6 |

- SPARC-dev-4 was under-trained: still improving at epoch 3, with held-out accuracy bouncing about 2 points late on. Cosine decay fixes the bounce.
- The softer gradient helps on Organs; the stronger readout hurts; the activity rule is neutral. SPARC-dev-5 = SPARC-dev-4 + `--slope 5`.

### SPARC-dev-5, every model with 9 epochs + cosine (2026-11-02)
Report: benchmarks/2026-11-02_2030_benchmark-suite_sparc-5_run01.

| Model | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| SPARC-dev-5 | 96.2 | 88.3 | 93.1 | 93.4 | 37.8 | 81.7 |
| SPARC-dev-4 | 96.1 | 88.1 | 92.6 | 92.4 | 37.3 | 81.3 |
| standard spiking net 121-36 | 96.4 | 87.5 | 93.3 | 92.5 | 22.8 ±4.5 | 78.5 |
| dense 121-36 | 96.9 | 88.6 | 95.0 | 93.7 | 44.3 | 83.7 |
| small CNN | 98.6 | 87.4 | 97.1 | 89.8 | 49.8 | 84.5 |

- With equal training the gap to the same-shape dense net shrinks from 4.7 to 2.0 points on average; on Fashion and Organs it is
  within 0.3 points, and SPARC-dev-5 beats the small CNN on Organs (93.4 vs 89.8) and Fashion (88.3 vs 87.4).
- The remaining gap is mostly CIFAR (-6.5) and KMNIST (-1.9). The standard spiking net catches up on the digit sets with longer
  training, so SPARC's edge over it is now CIFAR (+15.0), Organs (+0.9) and Fashion (+0.8); MNIST and KMNIST are ties (-0.2).

### SPARC-dev-5 is the reference model (owner, 2026-11-02)
Default training stays 3 epochs, no learning-rate decay ("not longer training yet").
Probe of runs/sparc-5-cifar10 and runs/sparc-5-kmnist (3 epochs, seed 1):
- CIFAR underfits (train 32.9 vs held-out 32.1) and has flattened; KMNIST overfits a little (92.3 vs 89.8) and is still improving.
- Middle layer on CIFAR: 11 of 36 neurons fire on every image (up to 208 Hz), so about a third of it carries no information (KMNIST: 4).
- First layer fires at about 93 Hz for every neuron on both sets: little sparsity, close to its 128 Hz maximum.
- Connections between neurons: about 1,100 of the 4,716 a full 121-36-10 net has (24%); pixels to the first layer are fully connected.
- Answer neurons barely spike (0 to 0.2 per image); fine, since the readout is their voltage.
- Candidates: cap firing (stop always-on middle neurons), more connections (`--density`), lower first-layer drive (`--gain`).

### SPARC-dev-5 bottleneck fixes, all five data sets (2026-11-02, 3 epochs, 3 seeds)
Report: benchmarks/2026-11-02_2321_benchmark-suite_sparc-5-fixes_run01.

| Model | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| SPARC-dev-5 | 95.1 | 85.2 | 90.3 | 86.5 | 31.9 | 77.8 |
| s5-cap (firing capped at 100 Hz, `--max-rate 100`) | 94.9 | 85.5 | 91.1 | 85.3 | 31.5 | 77.7 |
| s5-dense (50% starting connections) | 94.9 | 85.1 | 91.0 | 86.3 | 31.8 | 77.8 |
| s5-gain (signals x0.6, `--gain 0.6`) | **95.3** | **86.1** | **91.3** | **88.4** | **34.5** | **79.1** |
| dense 121-36 | 96.4 | 87.4 | 93.6 | 89.8 | 41.5 | 81.7 |

- Weaker signals win on all 5 (+0.2 to +2.6, +1.3 on average) and cut the gap to the same-shape dense net from 3.9 to 2.6 points.
  The saturated first layer was a real limit.
- The firing cap and extra connections do nothing on average: CIFAR's underfitting is not about connection count or always-on neurons.

### Signal strength sweep, 5 seeds (2026-11-03, 3 epochs)
Report: benchmarks/2026-11-03_0107_benchmark-suite_sparc-5-gain_run01.

| Model | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| SPARC-dev-5 (gain 1) | 95.1 | 85.0 | 90.3 | 86.5 | 32.0 | 77.8 |
| gain 0.6 | 95.4 | 86.2 | 91.2 | 88.6 | 34.6 | 79.2 |
| gain 0.5 | 95.5 | 86.1 | 91.6 | 88.9 | 34.9 | 79.4 |
| gain 0.4 | **95.7** | 86.1 | **91.9** | 88.7 | **35.1** | **79.5** |
| dense 121-36 | 96.3 | 87.4 | 93.5 | 89.9 | 41.7 | 81.8 |

- Confirmed with 5 seeds: every weaker setting beats gain 1 on all 5 data sets (+1.4 to +1.7 points on average).
- 0.4 to 0.6 is a plateau: their differences are within the seed spread. 0.4 has the best average and average place (2.4).
- Gap to the same-shape dense net: 4.0 -> 2.3 points. It is now within about 1 point on MNIST, Fashion and Organs; CIFAR (-6.6) is most of what is left.
- Gain 0.3 added (report: benchmarks/2026-11-03_0139_benchmark-suite_sparc-5-gain-03_run01): 95.8 / 86.4 / 91.4 / 88.3 / 35.5, average 79.5,
  the same as 0.4 (same average place, 3.0). The optimum is a flat plateau from 0.3 to 0.5; 0.4 sits in its middle.

### SPARC-dev-6 (owner, 2026-11-03)
SPARC-dev-6 = SPARC-dev-5 with every signal at 0.4x (`--gain 0.4`), the middle of the 0.3-0.5 plateau.
Flags: `--rewire guided --move learned --settle --conduction-speed 300 --readout voltage --layers 11x11,6x6
--bounds 550,1000,1000 --slope 5 --gain 0.4`; benchmark model `sparc-6`. 5-seed result (3 epochs):
95.7 / 86.1 / 91.9 / 88.7 / 35.1, average 79.5 (SPARC-dev-5 77.8, same-shape dense 81.8).

### Speed (2026-11-03)
SPARC-dev-5/6 trains at about 0.7 ms per image: ~45x the same-shape dense net, ~5x the standard spiking net, ~4x the small CNN,
with about the same arithmetic per image (~100k operations). Profile of one SPARC-dev-6 epoch: the 60 one-ms ticks per image
(forward ~45%), the backward pass through them (~35%), physics, rewiring and recording (~15%). Each tick is a dozen
operations on tiny (64 x 168) tensors, so per-operation overhead, not arithmetic, sets the time.
Changes that cannot alter results, measured (A/B, alternating runs, identical held-out accuracy):
- one multiply for all delays instead of one per delay: no gain (only a few delays at 300 units/ms); reverted.
- `torch.compile` on the tick: no gain on these tensor sizes; not used.
- viewer traces (charge, voltage) only on steps that become a saved frame (`model.trace`): ~15% on a synthetic batch,
  within noise (0-5%) in real runs; kept, it is free.
- 1 CPU thread instead of 4: ~5%, within noise.
What does move the time is per-step work: batch 128 is 1.5x faster per image than 64 (256 is slower again), and the time
is proportional to the window (60 ms per image; the standard spiking net uses 30). Both can change accuracy.

### SPARC-dev-6 speed, all five data sets (2026-11-03, 3 epochs, 5 seeds, each run timed alone)
Report: the newest benchmarks/*benchmark-suite_sparc-6-speed_run01. Trained models: checkpoints/sparc-6-speed-*/.

| Model | MNIST | Fashion | KMNIST | Organs | CIFAR | Average | Training time | Speed-up |
|---|---|---|---|---|---|---|---|---|
| SPARC-dev-6 | 95.7 | 86.1 | 91.9 | 88.7 | 35.1 | 79.5 | 55 s | 1x |
| batch 128 | 95.4 | 86.4 | 91.4 | 87.9 | 35.1 | 79.2 | 37 s | 1.5x |
| 30 ms per image | 95.8 | 86.9 | 92.0 | 88.5 | 36.6 | **80.0** | 34 s | 1.6x |
| both | 95.4 | 86.9 | 91.7 | 88.1 | 36.6 | 79.7 | 21 s | **2.6x** |
| dense 121-36 | 96.3 | 87.4 | 93.5 | 89.9 | 41.7 | 81.8 | 1.4 s | |

- 30 ms per image is faster and better: +0.5 on average, ahead on 4 of 5 (Organs -0.2, inside the seed spread of ±1.1).
- Both together: 2.6x faster for +0.2 on average; MNIST -0.3, KMNIST -0.2 and Organs -0.6 are all inside their seed spreads.
- Batch 128 alone costs a little (-0.3) and is the slower of the two single changes.

### SPARC-dev-7 (owner, 2026-11-03)
SPARC-dev-7 = SPARC-dev-6 learning from 128 images per step (`--batch 128`) and looking at each image for 30 ms (`--ticks 30`).
Flags: `--rewire guided --move learned --settle --conduction-speed 300 --readout voltage --layers 11x11,6x6
--bounds 550,1000,1000 --slope 5 --gain 0.4 --batch 128 --ticks 30`; benchmark model `sparc-7`.
5-seed result (3 epochs): 95.4 / 86.9 / 91.7 / 88.1 / 36.6, average 79.7 (SPARC-dev-6 79.5), training 2.6x faster (21 s vs 55 s).
Every per-data-set difference from SPARC-dev-6 is inside the seed spread. SPARC-dev-6 is kept (git tag sparc-6) to restore or compare.

### Edge neurons (2026-11-03, SPARC-dev-6 base, 3 epochs, 5 seeds, 4 runs at a time)
Report: benchmarks/2026-11-03_0416_benchmark-suite_sparc-6-edges_run01.

| Model | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| SPARC-dev-6 | 95.7 | 86.1 | 91.9 | 88.7 | 35.1 | 79.5 |
| personal space 150 (`--repulsion-range 150`) | 95.5 | 86.3 | 91.9 | 88.4 | 35.9 | 79.6 |
| personal space 90 | 95.8 | 86.4 | 91.9 | 88.8 | 35.2 | 79.6 |
| half the connection pull kept (`--pull-share 0.5`) | 95.5 | 86.2 | 92.1 | 88.3 | 35.8 | 79.6 |
| connections within layers (`--lateral 0.2`) | 95.5 | 86.4 | 91.1 | 88.0 | 34.4 | 79.1 |
| within-layer + pull | 95.5 | 86.2 | 91.1 | 87.7 | 34.2 | 78.9 |

- None helps beyond the seed spread: the outward drift of edge neurons is not what holds accuracy back (the owner's
  ~2-point estimate did not hold). Within-layer connections cost a little (KMNIST -0.8, CIFAR -0.7). Nothing adopted;
  the options stay, off by default. 4-at-a-time runs gave identical accuracy to one at a time (MNIST seeds 1-4).

### Compiled engine (2026-11-03)
The lifelike neurons' look at a batch (every tick forward, the learning signal back through every tick) runs as two
numba routines (sparc/fastspike.py) instead of a dozen PyTorch operations per tick plus autograd; the personal-space
push is compiled too. Same model: tests check identical spikes, the same answers and gradients for every learned tensor
(tests/test_fastspike.py, test_fast_repulsion.py); `model.fast = False` runs the original loop.
- One learning step (batch 128): 21.7 ms -> 7.4 ms. SPARC-dev-7, 3 epochs: 21.8 s -> 11.1 s (dense same shape: 1.4 s).
- Accuracy, 5 seeds, old engine vs compiled: MNIST 95.43 / 95.38, Fashion 86.88 / 86.57, KMNIST 91.71 / 91.80,
  Organs 88.09 / 87.89, CIFAR 36.58 / 36.46 - all inside the seed spread (float rounding differs over a whole run).

### SPARC-dev-7 speed round 2 (2026-11-03, compiled engine, 5 seeds; times: MNIST, each model alone)
Report: the newest benchmarks/*benchmark-suite_sparc-7-speed_run01.

| Model | MNIST | Fashion | KMNIST | Organs | CIFAR | Average | Training time |
|---|---|---|---|---|---|---|---|
| SPARC-dev-7 | 95.4 | 86.6 | 91.8 | 87.9 | 36.5 | 79.6 | 11.3 s |
| 20 ms per image | 95.5 | 86.8 | 91.4 | 86.5 | 36.6 | 79.3 | 9.2 s (1.2x) |
| batch 256 | 94.7 | 86.4 | 91.1 | 84.7 | 35.2 | 78.5 | 8.6 s (1.3x) |
| both | 94.7 | 86.2 | 90.5 | 83.1 | 35.0 | 77.9 | 6.7 s (1.7x) |

- Batch 256 costs accuracy (Organs -3.2, average -1.1) with the learning rate unchanged; worth retrying with the rate
  raised for the bigger batch before ruling it out. 20 ms is close (average -0.3, Organs -1.4 inside a ±1.5 spread).
  Nothing adopted.
- Retest with the learning rate raised for batch 256 (report: newest *benchmark-suite_sparc-7-rate_run01; times from the
  fair timing run above): batch 256 + rate 0.006 = 95.3 / 86.9 / 91.5 / 87.2 / 36.6, average 79.5 (SPARC-dev-7 79.6), 8.6 s
  (1.3x). 20 ms + batch 256 + rate 0.006 = 95.5 / 86.6 / 91.3 / 87.1 / 36.1, average 79.3, 6.7 s (1.7x); every
  per-data-set difference from SPARC-dev-7 inside its seed spread. Rate 0.0042 recovers less. The doubled batch needed the
  doubled rate.

### SPARC-dev-8 (owner, 2026-11-03: "Safe (1.3x)")
SPARC-dev-8 = SPARC-dev-7 learning from 256 images per step (`--batch 256`) at learning rate 0.006 (`--lr 0.006`, twice the
default, for the doubled batch). Flags: `--rewire guided --move learned --settle --conduction-speed 300 --readout voltage
--layers 11x11,6x6 --bounds 550,1000,1000 --slope 5 --gain 0.4 --batch 256 --ticks 30 --lr 0.006`; benchmark model
`sparc-8`. 5 seeds, 3 epochs: 95.3 / 86.9 / 91.5 / 87.2 / 36.6, average 79.5 (SPARC-dev-7 79.6); trains in 8.6 s (SPARC-dev-7
11.3 s, dense same shape 1.4 s). SPARC-dev-7 is kept (git tag sparc-7). Held back: 20 ms per image (1.7x with it, -0.3).

### Profiling the learning step, and engine 2 (2026-11-03)
`python -m sparc.profile_train` times every stage of a learning step (wall, CPU, cores busy). SPARC-dev-8, per step of 256
images, on a quiet machine: compiled ticks forward 4.6 ms, backward 6.6 ms, the rest of forward/backward 2.4 ms, Adam
0.8 ms, physics 1.2 ms, rewiring 0.6 ms; 14.6 ms in all. No duplicated work (the second personal-space push per step is
the recorder's, after learning changed the node sizes). Both compiled routines walked all ~1,100 connections on every
tick for every image, though only 6% of neurons fire on a tick and 12% are resting.

Engine 2 (sparc/fastspike.py): connections grouped by the neuron they leave (`by_source`). Forward: a neuron that fires
pushes its spike down its own connections into a small ring of upcoming ticks (every delay is at least one tick).
Backward: each neuron gathers its spike's gradient from the targets it reaches d ticks later, resting neurons are
skipped (their surrogate is zero), and connection-strength gradients are added only where a spike travelled. Same maths;
only the order of float additions changes (spikes identical on a captured real batch, gradients within 1e-9).
- Routines alone: forward 3.9 -> 2.5 ms, backward 6.7 -> 4.1 ms (6 threads); 15.8 -> 9.2 and 30.1 -> 16.3 ms on one.
- Training, MNIST 3 epochs, each run alone, alternating old/new: 7.7 s -> 5.85 s (1.3x); same accuracy (95.4 / 95.5).
- 5 data sets, 5 seeds (old = the SPARC-dev-8 runs above): 95.3 / 95.3, 86.9 / 86.6, 91.5 / 91.8, 87.2 / 87.3, 36.6 / 35.9;
  average 79.5 -> 79.4, every difference inside its seed spread (reports: *benchmark_engine-2-*). Side-by-side times
  (4 workers) don't show the gain: each run starts 6 compiled threads, so 24 share 8 cores. Giving each one thread was
  slower still (14.5 s a run; only 4 cores busy), so that stays as it is.
- Old engine: git tag sparc-8 (and the PyTorch loop, `model.fast = False`).

### The wide comparison (owner, 2026-11-03: "make sure the model I'm using is actually good")
15 models on 12 data sets, 3 epochs, 3 seeds (seven data sets at once on one core each, to finish within the owner's
hour); speed and size from MNIST with each model alone. Report: newest benchmarks/*wide-comparison_15-models-12-sets*
(`python -m sparc.wide_report`). New data sets: EMNIST letters, SVHN (Hugging Face mirror, converted once), OCTMNIST,
BloodMNIST, DermaMNIST, OrganCMNIST, PneumoniaMNIST. New models: SPARC-dev-8 frozen, tiny depthwise CNN, row GRU, linear
SVM, 5-nearest-neighbours, random forest, gradient-boosted trees. Average accuracy: boosted trees 83.4, forest 81.4, CNN
80.9, dense 121-36 79.6, dense 784-128 79.6, GRU 77.7, SPARC-dev-6 77.1, dev-7 77.0, dev-8 frozen 76.6, dev-8 76.5,
depthwise CNN 75.6, kNN 75.2, standard SNN 68.8, logistic 66.0, linear SVM 65.3.
- SPARC-dev-8 is 10th of 15. Best spiking model (dev-6, then dev-7 and dev-8, all inside seed noise of each other
  except dev-6 clearly ahead of dev-8 on 3 sets). +7.7 over the standard spiking net of its shape (which collapses on
  SVHN and CIFAR-10); -3.1 against the dense net of its shape (clearly worse on 7 sets, level on 5).
- Frozen (no movement, no rewiring) is level with full SPARC-dev-8 (76.6 vs 76.5) and trains faster (3.9 s vs 4.8 s):
  on this budget, the physics and rewiring cost speed and add no accuracy.
- Speed (MNIST, alone): SPARC-dev-8 trains in 4.8 s (dense same shape 1.4 s, CNN 17.7 s, boosted trees 70 s) and
  predicts in 0.012 ms per image (dense 0.0003 ms: about 40x faster).

### Distance means delay at light speed, not weaker signals (owner, 2026-11-03)
"The signal moves at the speed of c, so it should be a negligible difference for small nets" - distance was only meant to
matter for very large models in a large space (50M+ nodes). The strength falloff (1 / (1 + d / 200), about 40% of each
weight getting through at the typical length) was never the intent. Test: `s8-light` = SPARC-dev-8 with no falloff and
light-speed conduction (every delay one tick, the shortest the tick-by-tick simulation allows).

### Wiring and training-length tests (2026-11-03, SPARC-dev-8 + one change each, 5 data sets x 5 seeds)
Why the wiring barely changes (MNIST run): first -> middle layer 978 of 4,356 possible connections at the start, 975 at
the end; middle -> answers 100 of 360 -> 117; over the run 112 grown, 79 pruned (+3%); the critical period stops growth
about a quarter of the way in; the distance falloff let ~40% of each weight through at the typical length.
Average over MNIST / Fashion / KMNIST / Organs A / CIFAR (dev-8 79.39): 9 epochs + cosine 81.62 (clearly better on all 5),
light-speed distance 79.94, no falloff 79.83, 50% wiring 79.77, full wiring 79.72 (training 2x slower), no critical
period 79.34, growth x4 79.33. Reports: *benchmark_wiring-*, *benchmark_light-*.
Combinations (9 epochs, cosine), with the dense net of the same shape also given 9 epochs (reports *benchmark_combo-*):
| | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| dev-8, 9 epochs | 96.2 | 88.3 | 92.8 | 92.2 | 38.6 | 81.62 |
| light + 9 epochs | 96.5 | 88.4 | 93.5 | 93.5 | 39.3 | 82.26 |
| light + 50% wiring + 9 epochs | 96.9 | 88.6 | 94.2 | 94.3 | 41.8 | 83.16 |
| dense 121-36, 9 epochs | 96.8 | 88.7 | 94.9 | 93.6 | 44.3 | 83.67 |
The gap to the dense net falls from 2.4 points (3 epochs each, these sets) to 0.5; SPARC is ahead on Organs, level on
MNIST and Fashion, behind on KMNIST (-0.7) and CIFAR (-2.5). Light speed helps more with longer training (KMNIST, Organs
clearly better than dev-8 at 9 epochs). Awaiting the owner's choice (accuracy vs training time).

### SPARC-dev-9 (owner, 2026-11-03: "All three changes", then find where the speed goes)
SPARC-dev-9 = SPARC-dev-8 + `--falloff 0 --conduction-speed 1e9` (distance is light-speed delay only) + `--density 0.5`
+ `--epochs 9 --lr-decay cosine`; benchmark model `sparc-9`. 5 sets x 5 seeds: 96.9 / 88.6 / 94.2 / 94.3 / 41.8,
average 83.2 (dense 121-36 at 9 epochs 83.7). Old version: git tag sparc-8-engine2.
Speed, MNIST, each alone, 9 epochs each: SPARC-dev-9 trains in 23.5 s, the dense net of its shape in 4.6 s (5.1x);
0.065 vs 0.013 ms per training image; prediction 0.0146 vs 0.0003 ms per image (~50x).
Per learning step (256 images; profile_train, 3 epochs): compiled backward 6.8 ms (it walks every connection, now
2,373 instead of 1,114, so it doubled), compiled forward 2.7 ms (spike-driven, so it hardly grew), rest of forward
1.4 ms (the image's input weights: the dense net does the same multiply), rest of backward 0.9, Adam 1.0, physics 1.7,
rewiring 0.75, recording 0.6: ~16 ms against the dense net's ~3.3 ms.

### Engine 3 (2026-11-03): the learning pass works through images side by side
sparc/fastspike.py `_backward`: the batch is split into one run of neighbouring images per thread, and every step works
through a run's images together, so each connection is looked up once per tick for all of them (it reads the forward
pass's layout directly; reshuffling into an image-last layout cost 2.2 ms, more than it saved). Same maths; gradients
match engine 2 to ~5e-9. Forward kept as engine 2: the same treatment made it slower (it only works where spikes fire).
- On a captured SPARC-dev-9 batch (2,348 connections): backward 6.9 -> 3.5 ms; learning step 13.4 -> 10.0 ms.
- SPARC-dev-9, MNIST, 9 epochs, alone: 23.5 -> 18.3 s (dense same shape 4.6 s: 4.0x, was 5.1x).
- 5 sets x 5 seeds: 96.8 / 88.6 / 94.1 / 94.6 / 42.1, average 83.25 (engine 2: 83.16), inside seed noise.
- Per look (the owner's normalisation: a spiking net simulates each image 30 times, one per 1 ms tick): SPARC-dev-8
  trains at 0.0013 ms per image-look against the dense net's 0.012 per image; the report's speed table has the columns.

### Bookkeeping cut (2026-11-03)
Call-by-call profile of SPARC-dev-9 found Python bookkeeping around the compiled engine; each fix was checked against
a reference run (held-out results and a hash of every saved position: identical) and the usage-rule path likewise:
- physics: the set of linked pairs (2,400 Python comparisons a step) is built only when a collision needs it, as one
  number per pair; the all-pairs list for the collision check is kept between steps
- rewiring: each connection's age, use and lock are arrays by connection id (`ByUid`), not dictionaries walked one
  connection at a time (rewiring 0.72 -> 0.26 ms a step)
- spikes stay in the engine's (image, tick, neuron) layout and are turned round only when read; the engine counts
  spikes as it goes, so firing rates and the activity rule read the counts (exactly the same whole numbers)
- connection pulls summed with one bincount per axis in np.add.at's order (the same sums)
- Adam as one compiled loop per parameter, every number rounded as the tensor version rounds it
Five sets x five seeds reproduce engine 3's run seed for seed (identical accuracy and loss). SPARC-dev-9, MNIST, 9
epochs, alone: 18.3 -> 16.4 s (dense same shape 4.6 s: 3.6x). Learning step ~10.3 -> ~9.4 ms; what's left is the two
compiled routines (~6.8 ms) and the image's input weights.

### SPARC-dev-9 with fewer ticks (2026-11-03; 5 sets x 5 seeds; times MNIST 9 epochs, each alone)
| ms per image | MNIST | Fashion | KMNIST | Organs | CIFAR | Average | Training | Prediction per image |
|---|---|---|---|---|---|---|---|---|
| 30 (SPARC-dev-9) | 96.8 | 88.6 | 94.1 | 94.6 | 42.1 | 83.25 | 16.3 s | 0.0117 ms |
| 25 | 96.9 | 88.8 | 94.1 | 94.2 | 41.5 | 83.11 | 15.0 s | 0.0112 ms |
| 20 | 97.0 | 88.2 (clearly worse) | 93.9 | 94.4 | 41.9 | 83.10 | 14.3 s | 0.0089 ms |
A third fewer ticks buys only 1.14x (expected ~1.3x from the profile): the per-step costs that don't scale with ticks
(the image's input weights, physics, rewiring, Adam) are a larger share than the profile suggested. Owner
(2026-11-03): "Keep 30 ms" - SPARC-dev-9 stays at 30 ms per image. Reports: *benchmark_ticks-*, *ticks-timing*.

## 2026-11-03: SPARC-dev-10 (= SPARC-dev-9 trained until it stops improving), final benchmark
- 12 models x 12 data sets, official test splits, every model trained until it stopped improving (halve the rate after
  2 epochs without a better validation score, stop after 3, at most 25), best version scored once on the test set.
- SPARC-dev-10 76.2% average (8th of 12); dense net of the same shape 78.0 (-1.8, level on 7 sets), standard SNN 73.0
  (+3.3), SPARC-dev-10 frozen 76.4 (level on all 12: movement and rewiring add nothing measurable yet), small CNN 82.4.
- Speed on MNIST: 54.5 s / 18 epochs vs dense 5.4 s / 10; 0.0018 ms per look (30 looks per image).
- Report: benchmarks/2026-11-03_2012_final-benchmark_sparc-dev-10_run01.pdf; raw results in final/.
- Owner, 2026-11-03: no release name. Back to dev names: the benchmarked model is SPARC-dev-10, the next is SPARC-dev-11.
  "If frozen is better then this is pointless": the point is to inspect the model's shaping, so dev-11 must make
  position and movement matter to what the network computes.

## 2026-11-03: SPARC-dev-11 test: receptive fields (--receptive 3), 5 sets x 5 seeds, 9 epochs
- Why frozen matched full until now: 95% of the learned values (pixels -> first layer) were a dense layer position
  never touched, and with falloff 0 the loss had no gradient to positions, so learned movement had no error signal.
- dev-11: the image lies on the left wall; each first-layer neuron sees pixels near it (Gaussian, 3 pixels wide),
  so the error now reaches positions. Averages: dev-9 83.24, dev-9 frozen 83.02, dev-11 80.86, dev-11 frozen 81.18.
  Organ A: 94.6 -> 86.8 (needs a wide view); others within ~1.5.
- Verdict: fails both tests. Movement still adds nothing (dev-11 vs its frozen -0.3), and 3-pixel fields cost 2.4.
  Not adopted as the default; --receptive stays as an option. Next: measure how far fields actually move, then
  try a stronger push and wider fields, one at a time.

## 2026-11-03: dev-11 movement measured, then pushed harder (--push)
- At the old push, first-layer neurons moved 0.8 pixels in 9 epochs (neighbours sit 2.5 apart): effectively frozen.
  MNIST seed 1 by push: 1x 96.05, 4x 96.40, 16x 96.55, 64x 97.00 (6.7 px), 256x 96.95 (jitters). Picked 64x.
- 5 sets x 5 seeds, push 64 vs dev-11 frozen: MNIST 96.9 vs 96.5 (better on 4 of 5 seeds), Fashion 87.4 vs 87.6,
  KMNIST 92.4 vs 92.6, Organ A 86.6 vs 87.7 (worse on every seed), CIFAR 39.5 vs 41.5 (worse on 4 of 5). Avg 80.56 vs 81.18.
- Reading: position now changes results (by up to 2 points), but the greedy push only helps where the useful
  pixels sit together (centred digits). On spread-out images the fields likely crowd and leave parts unseen.
  Next candidates: tiling (neurons of a layer keep their spacing, like retinal mosaics) and wider fields.

## 2026-11-03: dev-11 retina (--retina) and tiling (--tiling), 5 sets x 5 seeds, push 64
- Push 64 alone left 16 of 121 first-layer neurons off the image (seeing nothing). --retina holds them on it: 0 off.
  Tiling at full strength oscillated and threw the layer to the walls; 0.1 was stable once a 0/0 at the edge was fixed.
- Averages: dev-9 83.24, dev-11 frozen 81.18, push 64 80.56, push 64 + retina 81.08, + tiling 0.1 79.64.
  Retina vs frozen per set: MNIST +0.2, Fashion 0, KMNIST -0.1, Organ A +0.3, CIFAR -0.9: level. Tiling: worse on
  every set (-1 to -2). Not adopted.
- Reading: with 121 overlapping fields an even fixed grid already covers the image; moving them can only rearrange
  coverage, and the weights adapt to any placement. Position will only pay where placement is scarce (fewer fields
  than the image needs, like a fovea) or where it decides who connects to whom deeper in the network.

## 2026-11-03: fovea test: 36 receptive fields (6x6 first layer), moving vs frozen, 5 sets x 5 seeds
- fov-move (push 64, retina) vs fov-static, per seed: MNIST +1.3 (better on 5/5), Fashion +0.4 (4/5, 1 tie),
  KMNIST +1.7 (5/5), Organ A -0.2 (level), CIFAR +1.0 (3/5). Averages 75.64 vs 74.80.
- FIRST TIME MOVEMENT BEATS FROZEN: when fields are scarce, they gather where the information is (seed 1 MNIST:
  centre-heavy, empty corners thinned), like a fovea. Organ A (information spread out) gains nothing.
- Reference: the same 36 neurons each seeing every pixel (dev-9, 6x6) 79.54: fields still cost ~4 points vs a
  whole-image view. Next: close that gap while keeping the movement gain (wider fields, or more of them).

## 2026-11-03: wider fovea fields, and a bouncing image edge (owner's idea), 5 sets x 5 seeds, 36 fields
- Field width, moving vs frozen (average): 3 px 75.64 vs 74.80 (+0.84), 5 px 78.14 vs 77.52 (+0.62),
  8 px 79.10 vs 79.14 (0). Whole-image reference 79.54. Wider fields close the gap to the whole-image view, but the
  movement gain fades: there is less reason to move when the image is already covered. 5 px is the sweet spot so
  far (moving wins KMNIST +1.3, Organ A +1.7, MNIST +0.5; Fashion, CIFAR level).
- The box walls already bounced (restitution 0.8); the retina edge was a dead stop. --retina-bounce makes it bounce
  like the walls. 3 px fields, bounce vs stop: MNIST 95.1 vs 94.8, Fashion 85.4 vs 85.3, KMNIST 87.3 vs 87.2,
  Organ A 78.4 vs 78.0 (better on 4/5 seeds), CIFAR 33.5 vs 32.9 (noisy). Avg 75.94 vs 75.64 (+0.3): small, never
  worse, mostly inside the noise. vs frozen: +1.14.
- Candidate dev-11: 5 px fields + bounce (not yet tested together).

## 2026-11-03: dev-11 candidate test: 36 fields, 5 px, moving, bouncing edge (fov-combo), 5 sets x 5 seeds
- fov-combo 77.98 avg (MNIST 95.8, Fashion 86.5, KMNIST 90.3, Organ A 81.6, CIFAR 35.7); same fields with a dead-stop
  edge 78.14; frozen 77.52; same 36 neurons seeing the whole image 79.54; dev-9 (121 whole-image neurons) 83.24.
- vs frozen, per seed: MNIST +0.5 (4/5), KMNIST +1.3 (4/5), Organ A +0.8 (noisy), Fashion and CIFAR level.
- The bounce gain seen with 3 px fields (+0.3) is gone at 5 px (-0.16, inside the noise): wider fields park fewer
  neurons half off the image, so there is less for the bounce to fix.
- Owner, 2026-11-03: "Yes, with bounce": SPARC-dev-11 = SPARC-dev-9's settings with a 6x6 first layer of receptive
  fields 5 px wide (--receptive 5), the error pushing them 64x (--push 64), held on the image by an edge they bounce off
  (--retina --retina-bounce). Benchmark id sparc-11 now means this; the first receptive-field test is s11-r3 (its
  saved results still say sparc-11). Tag sparc-dev-11.

## 2026-11-03: more fields (64 = 8x8, 81 = 9x9), dev-11 rules, 5 sets x 5 seeds
- Averages, moving / frozen / whole-image reference: 36: 77.98 / 77.52 / 79.54; 64: 80.36 / 80.14 / 81.60;
  81: 81.54 / 81.40 / 82.48. dev-9 (121 whole-image) 83.24.
- Movement gain shrinks as fields get denser (+0.46, +0.22, +0.14) but stays consistent on handwriting:
  KMNIST 64 +0.9 (5/5 seeds), 81 +0.4 (5/5); MNIST 81 +0.5 (moving 97.1 beats its whole-image reference 96.7 and
  dev-9 96.8). Fashion, Organ A, CIFAR: level.
- Most of the gap to whole-image neurons is Organ A (-4 to -6 at every size): its information is spread out and a
  5 px patch can't see it. Without Organ A, 81 moving fields are within 0.7 of dev-9.
- Next idea: let each neuron learn its own field width (real receptive fields vary: small at the fovea, large
  in the periphery), so organ-like images can widen their view.

## 2026-11-03: learned field widths (--learn-width), 5 sets x 5 seeds
- Each first-layer neuron learns its own field width (from 5 px, 1 px .. whole image). Seed 1: widths grew to a
  median ~7-8 px (range 5-10).
- 36 fields (dev-11 + learned widths) 79.26 vs dev-11 77.98 (+1.28): Organ A 85.7 vs 81.6 (+4.1), Fashion +0.9,
  KMNIST +0.9, CIFAR +0.7, MNIST -0.2. Level with the same 36 neurons seeing the whole image (79.54).
- 81 fields + learned widths 82.02 vs fixed 81.54 (+0.48): Organ A 90.8 vs 88.8 (+2.0), MNIST -0.4, others +0.2-0.3.
  0.46 below its whole-image reference (82.48), 1.2 below dev-9 (83.24).
- Not yet tested: frozen fields with learned widths (does movement still beat frozen once widths adapt?).

## 2026-11-03: frozen fields with learned widths, 5 sets x 5 seeds
- 36 fields: moving 79.26 vs frozen 79.10 (+0.16). Organ A +0.9 (moving better on 5/5 seeds), KMNIST +0.6 (4/5),
  CIFAR -0.7, MNIST/Fashion level.
- 81 fields: moving 82.02 vs frozen 82.20 (-0.18). KMNIST -0.5 (frozen better 5/5), Organ A +0.5, CIFAR -0.8, rest level.
- Verdict: once widths adapt, widening does most of what movement did; position pays only a little, and only with
  few fields. Best so far: 81 frozen fields with learned widths, 82.20 (1.0 below dev-9).
- Next idea: make position decide wiring deeper in (each second-layer neuron hears only first-layer neurons near it,
  like V1 -> V2), so where neurons sit shapes the network's structure, not just what pixels it sees.

## 2026-11-03: local wiring between layers 1 and 2 (--local-wiring 8), 81 fields + learned widths, 5 sets x 5 seeds
- Moving 81.36 vs frozen 81.62 (-0.26); without local wiring 82.02 / 82.20. Local wiring costs ~0.6 and movement still
  doesn't pay (level on MNIST, Fashion, KMNIST, Organ A; CIFAR -0.9).
- Pattern across every test today: position helps only when something scarce depends on it AND nothing else can
  adapt instead. Trainable weights (and learned widths) compensate for wherever a neuron sits, so the error barely
  needs to move it. Next idea: make position the only way to adapt (e.g. layer 1 -> 2 weights not learned, wiring
  set purely by distance), so learning has to move neurons.

## 2026-11-03: fixed wiring (--fixed-wiring): layer 1 -> 2 weights not learned, strength set by distance only
- 81 fields + learned widths + local wiring 8 px, layer 1 -> 2 all one strength x distance reach; moving vs frozen:
  MNIST 95.6 vs 95.1, Fashion 86.8 vs 86.5, KMNIST 91.7 vs 91.2, Organ A 84.7 vs 83.5, CIFAR 37.7 vs 34.5 (5/5 seeds).
  Average 79.30 vs 78.16 (+1.14); moving better on 21 of 25 seed pairs, worse on 1. The biggest, most consistent
  movement win so far: when position is the only way the wiring can change, learning really does move neurons into
  a better structure (seed 1: both layers moved ~8-9 px).
- Cost: 2.1 below the same model with learned layer 1 -> 2 weights (81.36), 2.9 below the best so far (82.20).

## 2026-11-03: hybrid (--wiring-rate 0.1): layer 1 -> 2 weights learn at a tenth of the rate
- Moving 80.46 vs frozen 80.38 (+0.08): level on every set. Even slow weight learning lets the frozen network catch up.
- The whole arc (81 fields + learned widths + local wiring), average moving / frozen:
  layer 1 -> 2 weights fixed 79.30 / 78.16 (+1.14); learning at 0.1x 80.46 / 80.38; learning normally 81.36 / 81.62.
  Movement pays only when the weights it sits behind can't adapt; every bit of weight learning given back buys
  accuracy and takes movement's job. A choice for the owner: position as SPARC's way of learning (fixed wiring,
  ~79.3, movement clearly matters) or as a layout that weights adapt to (~82, movement doesn't matter).

## 2026-11-03: SPARC-dev-12: movement dictates learning (owner)
- Owner: "ultimately I want the movement to dictate the learning". dev-12 = 81 receptive fields (5 px start, learned
  widths, held on the image, bouncing), layer 1 -> 2 wiring by distance only (8 px, not learned), input weights not
  learned (random, fixed): weights learn only into the answer neurons (+ biases, thresholds); moving, resizing and
  rewiring do the rest. Benchmark id sparc-12 (= s12-cand). Tag sparc-dev-12.
- 5 sets x 5 seeds, moving vs frozen: MNIST 73.9 vs 59.5, Fashion 73.4 vs 66.4, KMNIST 61.5 vs 46.6, Organ A 54.3 vs
  44.4, CIFAR 26.0 vs 21.6. Average 57.82 vs 47.70 (+10.1); moving better on all 25 seed pairs.
- Cost: ~24 points below weight-trained versions (~82). Movement now carries the learning; accuracy is the next job.
- NEURON-CHECKLIST.md: 50 real-neuron properties vs SPARC (17 done, 12 partly, 21 missing). Owner: add local learning,
  chemical fields, noise; neuron birth/death noted (SPARC prunes connections, never neurons).

## 2026-11-04: local learning + growth-factor field (--local-learning), first version
- No backpropagation: answer neurons get a teaching signal (target - softmax); each neuron's need is passed back one
  synapse at a time (retrograde growth factor); every connection learns sender rate x receiver need; positions and
  field widths climb the growth-factor field (the same local products through distance); thresholds by homeostasis
  (20 Hz), biases fixed; answer neurons integrate without firing (SILENT threshold), so the voltage readout grows
  with input as the local rule assumes (that fix: MNIST 1 epoch 23% -> 40%).
- MNIST seed 1, 9 epochs, dev-12 settings: local moving 36.5%, local frozen 35.8% (dev-12 with backprop: 76.2 / 61.7).
  It learns, but plateaus by epoch 2 and movement adds little yet. Not adopted. Open: why the readout plateaus
  (dev-12's backprop also tuned biases, thresholds and widths), then noise (owner: yes).

## 2026-11-04: debugging local learning (MNIST seed 1, dev-12 settings, 9 epochs)
- Readout rule was right (0.85 aligned with backprop's gradient) but layer 2 was silent at the start, then
  homeostasis on thresholds hit its floor (-65 mV). Homeostasis now moves biases (intrinsic excitability): ~20 Hz in
  ~45 steps.
- The real ceiling: a linear classifier on layer-2 rates gets 30.7% (layer 1: 73.4%, pixels 89.3%). The fixed
  distance-only layer 1 -> 2 wiring blurs most information away. --shortcut (answer neurons also hear layer 1, as
  in cortex): local frozen 80.7%.
- Depolarisation gate (NMDA-like: a neuron's synapses change only near its firing point, from its own voltage) and the
  need now passed back through shortcuts: layer-1 position signal 0.47 -> 0.88 aligned with the exact gradient.
  Local frozen 84.1% with NO backpropagation (dev-12 with backprop: 76.2 moving, 61.7 frozen).
- Movement under local learning still loses: push 64 66.2, push 8 82.2, push 2 83.2 vs frozen 84.1. Moving runs peak
  early (~77%) then decline, even with movement stopped after 15% or 30% of training (--move-until): the layout movement
  leaves behind degrades later, the frozen grid doesn't. Fading push (--push-fades): worse (the local signal grows).
  Physics alone (push 0) is harmless (80.9). Next: find what decays after movement (fields piling up, layer-2 inputs
  lost, biases running away).

## 2026-11-04: the decay of moving runs under local learning (MNIST seed 1)
- Moving (push 64): layer-1 fields bunch (spread 8.7 -> 4.7 px) and layer-1 biases sink (+0.33 frozen vs -0.38).
- Not the cause: crowding (--tiling 0.1 keeps the spread at 8.3 px, still 67%), widths (fixed widths: 64%), physics
  (push 0: 80.9%), continued movement (--move-until 0.15: still decays), push size (gentler is better but < frozen).
- The cause is layer-1 movement: --move-layers 1 (only layer 2 moves) 84.25%, level with frozen 84.1; --move-layers 0
  (only layer 1) peaks at 76% and decays to 61%. Moving receptive fields under the local signal makes the network
  worse over time; the open question is why the local layer-1 signal (0.88 aligned at the start) goes wrong later.
- Owner (same day): add ion channels (sodium, potassium: Hodgkin-Huxley).

## 2026-11-04: layer-1 decay fixed: sliding baseline for the need (BCM-like)
- Tracking (SPARC_ALIGN=1 prints it): the layer-1 position signal stays +0.4..+0.8 aligned with the exact gradient
  all through training, so the direction isn't lost. Backprop + shortcut + moving fields is fine (88.9%), so the
  shortcut isn't the cause. Time-averaging the push (--push-smooth 0.9 / 0.99) is worse (60.8 / 57.4): a steady bias,
  not noise.
- The bias: the local need carried each neuron's average as well as its deviations, so the fields drifted toward
  wherever input is biggest. Centring each neuron's need on its batch average (homeostasis owns the average, learning
  follows deviations, as in the BCM rule) fixes it: MNIST seed 1 moving 86.15%, frozen 83.9% (+2.25), no decay.
  Now always on in --local-learning. Five-set test (s12-local vs s12-local-static) running.
- Five-set result (s12-local vs s12-local-static, 5 seeds): MNIST 85.8 vs 84.4, Fashion 79.8 vs 79.1, KMNIST 74.7 vs
  69.2, Organ A 64.7 vs 58.3, CIFAR 28.4 vs 23.6. Average 66.68 vs 62.92 (+3.76); moving better on 24 of 25 seed pairs.
  vs dev-12 (backprop into the answers, 57.82): +8.9, with no backpropagation anywhere. Candidate for dev-13.
- Owner, 2026-11-04 ("Yes, both"): this is SPARC-dev-13 (benchmark id sparc-13 = s12-local; tag sparc-dev-13).
  Next: Hodgkin-Huxley ion channels.

## 2026-11-04: ion-channel neurons (--ion-channels, sparc/ionchannels.py)
- Owner: "the sodium, potassium, all the ion channels that actually make a neuron fire", with rigorous equations.
  The classic 1952 squid-axon Hodgkin-Huxley model can't fire slowly (type II: silent or >~50 Hz), unlike cortex, so
  SPARC uses the Hodgkin-Huxley-type regular-spiking cortical neuron of Pospischil et al. 2008 (Traub & Miles 1991):
  fast Na (m^3 h), delayed-rectifier K (n^4), slow M-type K (adaptation), leak; published constants. Gates by
  Rush-Larsen, V by forward Euler, DT 0.025 ms (40 steps per ms). No threshold/reset/refractory rule: spikes counted
  when V rises through -20 mV. Answer neurons stay passive integrators. Needs --local-learning (no backward pass).
- Single neuron: rests at -70.4 mV; threshold 2-3 uA/cm^2; spikes peak +48 mV at every input; 28 / 84 / 151 / 212 Hz
  at 3 / 5 / 8 / 12 uA/cm^2 (fires slowly, like cortex); inter-spike gap stretches x2.2 over a second at 3 uA/cm^2.
- dev-13 + ion channels, MNIST seed 1, 1 epoch: 63% (121 s per epoch, ~40x integrate-and-fire). 9-epoch moving vs
  frozen running.
- 9 epochs, MNIST seed 1, dev-13 + ion channels: moving 74.15%, frozen 81.85% (integrate-and-fire dev-13: 86.15 /
  83.9). Ion channels cost 2 points frozen and break movement again (-7.7). Likely cause: the local gate reads V at
  the end of each 1 ms tick, which for a channel neuron lands anywhere on the spike (+48 mV peak, after-dip, rising
  phase), so "how close to firing" is noisy and the layer-1 signal misleads, as before the sliding-baseline fix.
  Candidate fix: gate from the tick's average subthreshold voltage. Not adopted yet.
- Gate from the tick's average subthreshold voltage (SUBTHRESHOLD_CAP -40 mV): moving 72.35%, frozen 81.45% - no
  better, so instant sampling wasn't the cause (kept: it is the more faithful gate).
- What the runs show: homeostasis drives every bias to ~+1.3-1.5 (about rheobase: ~2 uA/cm^2 from the bias alone), so
  the channel network is bias-dominated and the image only nudges it (INPUT_GAIN 0.5 is likely too low). Moving fields
  travel only ~4.5 px with no crowding, but some moved layer-1 neurons get overdriven (bias pushed down to ~0, vs
  >= 1.42 frozen). Next candidate: calibrate INPUT_GAIN so the image, not the bias, drives firing.
- Input gain calibrated (homeostasis only, then a linear readout on each layer's firing): gain 0.5 still silent after
  60 steps (10%), 2: layer 1 68.9%, 8: layer 1 72.0% (integrate-and-fire 73.4%) with biases settling near 0, so the
  image drives firing. INPUT_GAIN = 8.
- MNIST seed 1, 9 epochs, gain 8: moving 83.3%, frozen 84.3% (gain 0.5: 72.4 / 81.5). Frozen now matches
  integrate-and-fire (83.9); moving is close to level but not ahead yet (integrate-and-fire dev-13: 86.15 moving).
- Push for ion-channel neurons, MNIST seed 1, 9 epochs: push 64 83.3%, 16 84.55%, 4 87.8% (frozen 84.3). Push 4:
  +3.5 over frozen and above integrate-and-fire dev-13 (86.15). One seed so far.

## 2026-11-04: the rest of the checklist (owner: "Let's do the rest of the list"), batch 1 (ion-channel engine)
- Switches (all off by default): --interneurons (inhibitory neurons are fast-spiking: g_Kd 10, g_L 0.15, no M
  current; Pospischil 2008), --conductance-synapses (AMPA tau 5 ms / NMDA tau 100 ms with Jahr-Stevens Mg block,
  E 0 mV / GABA-A tau 10 ms, E -80 mV; SYN_G = INPUT_GAIN / 60 per unit weight), --stp (Tsodyks-Markram: excitatory
  depressing U 0.5, tau_rec 800 ms; inhibitory facilitating U 0.03, tau_rec 100, tau_fac 1000), --release-p (each
  vesicle release succeeds with this probability), --noise (Langevin membrane noise, mV/sqrt(ms)), and realistic
  conduction speed via --conduction-speed 300 (space units per ms).
- All on, 1 epoch MNIST: 56%, ~1,570 synaptic events per image. Each alone + all combined, 9 epochs, running.
- Batch 2 (structure): --dendrites (two compartments, Pinsky & Rinzel 1994: G_C 2.1 mS/cm^2, soma share 0.5; input
  and synapses on the dendrite), --gap-junctions (inhibitory neurons within 150 units, 0.05 mS/cm^2 each, from the
  other cell's last-tick voltage: a 1 ms lag), --myelination (per-connection speed x up to 10, grown by sender
  firing), --energy-budget (ATP per image: 3.84e8 per spike, 1.64e5 per vesicle, Attwell & Laughlin 2001; above it
  the homeostatic target rate drops), --turnover (each epoch the least-supported share of each hidden layer die and
  are reborn beside the best-supported neuron), --max-synapses (wiring budget: strongest outgoing kept), recurrence via
  --lateral. All on, 1 epoch MNIST: 62%.
- Batch 3 (tissue): --centre-surround (difference-of-Gaussians retina, sigma 1 / 2 px), --diffusion (12^3 growth-factor
  grid: needy, active neurons release; explicit diffusion + decay; active neurons climb the gradient), --blood-vessels
  (supply ~ Gaussian distance to vessels sets each neuron's target rate), --astrocytes (4^3 glial domains damp
  over-active domains), --sleep (learned synapses scaled down after each epoch; Tononi & Cirelli 2006). Continuous
  learning = --batch 1 (too slow to test with ion channels). All on, 1 epoch: 75%.

### 2026-11-04: feature tests, batch 1 (ion channels, push 4, MNIST seed 1, 9 epochs; baseline 87.8 / frozen 84.3)
| Feature | Held-out | vs baseline |
|---|---|---|
| interneurons (fast-spiking) | 84.8 | -3.0 |
| conductance synapses (AMPA/NMDA/GABA-A) | 87.45 | -0.35 (neutral) |
| short-term plasticity | 83.45 | -4.35 |
| release probability 0.5 | 64.95 | -22.85 (the main culprit) |
| membrane noise 2 | 84.45 | -3.35 |
| conduction speed 300 | 85.9 | -1.9 |
| all of batch 1 | 58.45 | -29.35 |
Release failures at 50% halve and randomise every input each tick; with few ticks per image the readout can't
average that out. Next: batch 2-3 features, then a sweep of release probability (0.9, 0.75) before any combination.

### 2026-11-04: feature tests, batches 2-3 (same setup; baseline 87.8)
| Feature | Held-out | vs baseline |
|---|---|---|
| conductance synapses (batch 1) | 87.45 | -0.35 |
| turnover 0.05 | 87.25 | -0.55 |
| blood vessels | 86.65 | -1.15 |
| gap junctions (+ interneurons) | 86.45 | -1.35 (interneurons alone -3.0, so gap junctions help them) |
| diffusion 0.5 | 86.4 | -1.4 |
| astrocytes | 85.55 | -2.25 |
| sleep 0.1 | 85.05 | -2.75 |
| myelination (+ speed 300) | 84.2 | -3.6 (speed 300 alone -1.9) |
| dendrites | 83.8 | -4.0 |
| recurrent 0.1 | 83.6 | -4.2 |
| centre-surround | 82.0 | -5.8 |
| energy budget | 81.95 | -5.85 |
| max 12 synapses | 77.7 | -10.1 |
| everything | 48.05 | -39.75 |
Honest reading: no feature raises accuracy on its own at 9 epochs (one seed, noise about ±0.5). The losses add up,
release failures and the synapse cap being the largest. Next: milder release failures (0.9, 0.75) and the
near-neutral group together (conductance, turnover, blood, gap junctions + interneurons, diffusion), moving vs frozen.

### 2026-11-04: batch 4 (same setup; baseline moving 87.8 / frozen 84.3)
| Run | Held-out |
|---|---|
| release probability 0.9 | 81.55 (-6.25) |
| release probability 0.75 | 74.85 (-12.95) |
| near-neutral group (conductance, turnover, blood, interneurons + gap junctions, diffusion), moving | 82.35 |
| the same group, frozen | 83.35 |
Even 10% release failures cost 6 points, so with this few ticks per image the readout needs every spike. The
near-neutral features together cost 5.5 points and remove movement's advantage (frozen wins by 1.0). Decision:
the extra physics stays as switches, off by default. The ion-channel dev-13 (push 4) remains the candidate.

### 2026-11-04: release sites (--release-sites n: n contacts per connection, binomial release, mean kept; Katz 1954)
| Run | Held-out | vs baseline 87.8 |
|---|---|---|
| p 0.5, 1 contact, mean kept | 63.05 | -24.75 (old all-or-none, mean halved: 64.95) |
| p 0.5, 5 contacts | 77.4 | -10.4 |
| p 0.5, 10 contacts | 81.65 | -6.15 |
| p 0.9, 5 contacts | 85.95 | -1.85 (one contact: 81.55) |
The loss is the randomness, not the weaker mean: keeping the mean changed nothing, and more contacts cut the loss
steadily. With 5 contacts at a realistic 90% release, failures cost under 2 points. The rest is likely the few ticks
each image is shown for; a brain views for longer and averages more spikes.

### 2026-11-04: longer viewing (--ticks; was 30 ms per image)
| Run | Held-out |
|---|---|
| 30 ms, no failures (baseline) | 87.8 |
| 30 ms, release 0.9 x 5 contacts | 85.95 |
| 60 ms, no failures | 87.35 |
| 60 ms, release 0.9 x 5 contacts | 87.8 |
| 100 ms, release 0.9 x 5 contacts | 86.7 |
At 60 ms realistic release failures cost nothing (87.8 = baseline; differences here are within one seed's noise).
Longer viewing doesn't help a network without failures, and 100 ms is no better than 60. So the brain's answer to
unreliable synapses works here too: several contacts per connection plus enough time to average. Cost: 60 ms runs
take about twice as long.

### 2026-11-04: speed analysis and the gate lookup table
Profile (one epoch, MNIST): the compiled ion-channel ticks take 97% of the time (100 s of 104 at 30 ms, 197 s of 200
at 60 ms); learning, physics, rewiring and recording are about 2%. 5.8 of 8 cores busy. Each 1 ms tick is 40 steps of
about 12 exponentials per neuron. Larger steps drift (0.05 ms: up to 6.9 ms spike shift over 1 s; 0.1 ms loses
spikes). A lookup table of the gate rates (0.1 mV, linear interpolation, as NEURON's usetable) keeps single-neuron
spike times within 0.03 ms and makes training 2.1x faster (9 epochs: 15 -> 7.3 min).
Accuracy check, 30 ms, table vs exact: seed 1 87.15 vs 87.8, seed 2 85.15 vs 86.65, seed 3 83.2 vs 83.75; mean -0.9,
lower on all three seeds, so probably a small real cost, not noise. Not adopted as the default yet. The cycle tests
(batches 9-10) run on this table, consistently (their baseline and frozen controls too). Next: a 0.01 mV table
(0.00 ms shift in the single-neuron test) against exact on the same three seeds.

### 2026-11-04: move/lock cycles (ion channels, push 4, 0.1 mV table engine, MNIST seed 1, 10 epochs)
| Run | Held-out | Control | Edge |
|---|---|---|---|
| now (move + learn together) | 85.4 | now-frozen 84.45 | +0.95 |
| once (move 3 epochs, then lock) | 85.45 | now-frozen 84.45 | +1.0 |
| cycles (1 epoch move / 1 lock, weights always learn) | 86.15 | now-frozen 84.45 | +1.7 |
| cycles-turns (weights learn only while locked) | 78.95 | turns-frozen 81.95 | -3.0 |
| cycles-shrink (turns, push halves each cycle) | 78.8 | turns-frozen 81.95 | -3.15 |
Cycles with the weights always learning are best (+0.75 over now). Taking strict turns hurts: each move phase shifts
the fields under weights that can't follow, so moving loses ground the frozen version keeps. In the brain spines
keep adapting while things move; the same holds here. One seed: needs the five-set check before it counts.
Adaptive push (--cycle-adapt, delta-bar-delta per neuron): cycles-adapt 83.75 (-2.4 vs cycles, below frozen 84.45),
turns-adapt 76.65. Pushes mostly keep their direction, so most gains climb toward the 4x cap: in effect a much
larger push, and push 4 was already the tuned best. Next: --cycle-adapt-relative keeps the mean gain at 1, so the
neurons decide who moves more, not how much moving there is in all.

### 2026-11-26: fine table check and relative adaptive push (MNIST, ion channels, push 4)
Rerun of the lost batches 11-12 (setup confirmed: the 0.1 mV table on seed 1 gave 87.15 again, identical).
| Seed | Exact | 0.1 mV table | 0.01 mV table |
|---|---|---|---|
| 1 | 87.8 | 87.15 | 86.1 |
| 2 | 86.65 | 85.15 | 85.95 |
| 3 | 83.75 | 83.2 | 83.6 |
| Mean | 86.07 | 85.17 | 85.22 |
A table 10x finer does not close the gap (-0.85 vs exact; 0.1 and 0.01 mV tie), so the table's resolution is not the
cause; the remaining gap is either seed-to-seed chaos (any change of rounding sends a spiking run down another path)
or a small systematic cost of the method. Decision: the exact rates stay the default; the 0.1 mV table becomes a
switch, --gate-table (one epoch: 110 s exact vs 50 s table), for quick exploration only. Final numbers are measured
on the exact engine.
Relative adaptive push (--cycle-adapt-relative, gains kept at mean 1, 0.1 mV table, 10 epochs, seed 1): 84.05,
-2.1 vs plain cycles (86.15) and below frozen (84.45). Letting each neuron pick its own push share hurts as much as
letting the total grow; fixed cycles (1 epoch move / 1 epoch lock, weights always learning) remain the best schedule.
