"""Benchmark SPARC against basic neural networks, under identical conditions, to track progress.

    .venv/bin/python -m sparc.benchmark                       # everything, 3 seeds, 3 epochs
    .venv/bin/python -m sparc.benchmark --models logistic,cnn --seeds 1 --epochs 1   # a quick look

Every model gets the same data and the same training budget:
  * train on the first 40,000 rows of train.csv, test on the last 2,000 (never trained on: the same
    held-out set SPARC's dashboard uses)
  * batches of 64, the same shuffled order each epoch (from the seed), the same number of epochs
  * the baselines use Adam at PyTorch's usual 0.001; SPARC uses its own dataset defaults (sparc.run)
  * seeds 1, 2, 3 by default, so results are repeatable and later versions are compared like for like
  * timed fairly: each model trains alone, with the same number of CPU threads, and only the training
    itself is timed (not testing or saving) - reported as milliseconds per training image
  * work per image is counted without the clock: multiply-adds (MACs) for the ordinary networks, and for
    SPARC synaptic operations (SynOps: each spike times the connections it travels down) plus the
    image's input weights - the way spiking-network papers compare against ordinary ones

Models:
  logistic     one dense layer, 784 -> 10 (the floor any model should beat)
  mlp-layout   an ordinary dense relu network with SPARC's exact neuron layout (25, 36, 36, 36, 25 -> 10):
               same neurons, but no space, no spikes, no physics, fully connected
  mlp-128      the textbook 784 -> 128 -> 10 network
  cnn          a small LeNet-style convolutional network (the usual strong baseline for images)
  sparc-static SPARC's spiking neurons and wiring, frozen in place, no rewiring (what do physics and
               rewiring add?)
  sparc        SPARC as it is now (the full model)

Results go to results/benchmarks/: a report (.md) and the raw numbers (.json) named
<date>_<time>_benchmark_<label>_runNN, and one row per model and seed appended to results/benchmarks/history.csv,
so every version (SPARC-dev-1, SPARC-dev-2, ...) can be compared over time.
"""

import argparse
import csv
import datetime
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import DATASETS, NORMS, load_dataset, pixels
from .recorder import write_index

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "benchmarks"
HOLDOUT = 2000
HISTORY_COLUMNS = ["date", "label", "model", "seed", "epochs", "heldout_accuracy", "heldout_loss", "params",
                   "ops_per_image", "ms_per_image", "seconds", "timing", "threads"]
BASELINE_LR = 0.001
LAYOUT = [25, 36, 36, 36, 25]  # SPARC's default layers (5x5, 6x6 x3, 5x5)
# wide-first layouts: no more neurons than SPARC's 158, but many more of them see the image; the box is narrowed so
# connections are about as long as in the default layout (mean ~300 units), and the dense twin has the same shape
WIDE = {"w3": ("10x10,6x6,4x5", "700,1000,1000", [100, 36, 20]), "w2": ("11x11,6x6", "550,1000,1000", [121, 36])}

DESCRIPTIONS = {
    # peers: the same kind and size of network, the fair competition
    "mlp-layout": "dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10)",
    "snn-standard": "standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics",
    # ablations: SPARC with parts switched off, to show what each costs or adds
    "sparc": "SPARC, full model",
    "sparc-no-move": "SPARC neurons and rewiring, but the nodes never move",
    "sparc-no-rewire": "SPARC neurons and movement, but no rewiring",
    "sparc-static": "SPARC neurons frozen in place, no rewiring",
    # experiments: SPARC-dev-2 candidates, physics that follows the learning signal
    "sparc-guided": "SPARC with guided rewiring: grow where the error says (starting at 0), prune the weakest",
    "sparc-learned": "SPARC with learned movement: the error moves the neurons (collisions and personal space stay)",
    "sparc-settle": "SPARC with a critical period: rewiring and movement fade; strong links consolidate",
    "sparc-2": "SPARC with all three: guided rewiring, learned movement, critical period",
    # SPARC-dev-3: SPARC-dev-2 plus the sweep's winners
    "sparc-3": "SPARC-dev-3: SPARC-dev-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge",
    "s6-b128": "SPARC-dev-6 learning from 128 images per step instead of 64 (fewer, bigger steps: faster)",
    "s6-w30": "SPARC-dev-6 looking at each image for 30 ms instead of 60 (half the simulated time: faster)",
    "s6-fast": "SPARC-dev-6 with both: 128 images per step and 30 ms per image",
    "s6-r150": "SPARC-dev-6 whose personal space reaches 150 instead of 300 (half the outward shove on a layer's edge)",
    "s6-r90": "SPARC-dev-6 whose personal space reaches 90 instead of 300 (only the nearest neighbours push)",
    "s6-pull": "SPARC-dev-6 keeping half of the connections' pull while the error moves the nodes (holds each layer together)",
    "s6-lateral": "SPARC-dev-6 with connections within each layer too (20% of the pairs, nearest likeliest), as in cortex",
    "s6-lat-pull": "SPARC-dev-6 with both: connections within each layer, and half of the connections' pull kept",
    "sparc-9": "SPARC-dev-9: SPARC-dev-8 with light-speed distance (no falloff), 50% starting connections, 9 epochs, cooling rate",
    "sparc-8": "SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster)",
    "sparc-7": "SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster)",
    "s7-w20": "SPARC-dev-7 looking at each image for 20 ms instead of 30",
    "s7-b256": "SPARC-dev-7 learning from 256 images per step instead of 128",
    "s7-fast": "SPARC-dev-7 with both: 20 ms per image and 256 images per step",
    "s7-b256-lr42": "SPARC-dev-7, batch 256, learning rate 0.0042 (x1.4: the usual rule for a doubled batch with Adam)",
    "s7-b256-lr6": "SPARC-dev-7, batch 256, learning rate 0.006 (x2: scaled with the batch)",
    "s7-fast-lr42": "SPARC-dev-7, 20 ms + batch 256, learning rate 0.0042",
    "s7-fast-lr6": "SPARC-dev-7, 20 ms + batch 256, learning rate 0.006",
    "sparc-6": "SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out",
    "sparc-5": "SPARC-dev-5: SPARC-dev-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine",
    "l4-cos": "SPARC-dev-4 with a cooling learning rate (cosine to zero by the last step)",
    "l4-long": "SPARC-dev-4 trained 3x longer (9 epochs) with a cooling learning rate",
    "l4-slope5": "SPARC-dev-4 with a softer surrogate gradient (slope 5 instead of 25)",
    "l4-scale15": "SPARC-dev-4 with a stronger answer readout (score = charge x 15 instead of 5)",
    "l4-act0": "SPARC-dev-4 without the keep-neurons-alive rule",
    "s5-cap": "SPARC-dev-5 whose keep-alive rule also caps every neuron at 100 Hz (no always-on neurons)",
    "s5-dense": "SPARC-dev-5 starting with 50% of possible connections instead of 20%",
    "s5-gain": "SPARC-dev-5 with weaker signals (x0.6): the first layer no longer fires near flat out",
    "s5-gain5": "SPARC-dev-5 with weaker signals (x0.5)",
    "s5-gain4": "SPARC-dev-5 with weaker signals (x0.4)",
    "s5-gain3": "SPARC-dev-5 with weaker signals (x0.3)",
    "sparc-4": "SPARC-dev-4: SPARC-dev-3 in a wide layout, 121-36 (157 neurons, fewer than 158)",
    "sparc-3-long": "SPARC-dev-3 looking at each image for 120 ms instead of 60",
    # sweep: SPARC-dev-2 plus one change each (SPARC-dev-3 candidates)
    "s2-gain": "SPARC-dev-2 with stronger signals (x2.5): neurons fire more, finer spike counts",
    "s2-voltage": "SPARC-dev-2 reading the answer from the answer neurons' charge, not spike counts",
    "s2-fast": "SPARC-dev-2 with 3x faster conduction (myelin): shorter delays",
    "s2-window": "SPARC-dev-2 looking at each image for 120 ms instead of 60",
    "s2-nodale": "SPARC-dev-2 without Dale's law (a neuron may excite and inhibit)",
    "s2-dense": "SPARC-dev-2 starting with 50% of possible connections instead of 20%",
    "s2-reach": "SPARC-dev-2 whose guided growth may make shortcuts to any later layer",
    # references: not competitors - the floor, and what more size or built-in image knowledge buys
    "logistic": "one dense layer 784 -> 10 (the floor)",
    "mlp-128": "dense relu net 784 -> 128 -> 10 (4x the size)",
    "sparc-3-w3": "SPARC-dev-3, wide first layer: 100-36-20 (156 neurons, fewer than 158)",
    "mlp-w3": "dense relu net, the same wide layout (100-36-20 -> 10)",
    "sparc-3-w2": "SPARC-dev-3, wider first layer, two layers: 121-36 (157 neurons)",
    "mlp-w2": "dense relu net, the same layout (121-36 -> 10)",
    "snn-w3": "standard spiking net in the wide layout 100-36-20 (the fair peer for SPARC-dev-3-w3)",
    "snn-w2": "standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2)",
    "cnn": "small convolutional net (built-in image knowledge: the ceiling)",
    # the wide comparison (2026-11-03): more standard models of about the same size
    "s8-static": "SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add)",
    "cnn-dw": "tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm)",
    "gru-rows": "recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom",
    "svm-linear": "linear support vector machine (one hinge-loss layer 784 -> classes)",
    "s8-d50": "SPARC-dev-8 starting with 50% of the possible connections instead of 20%",
    "s8-d100": "SPARC-dev-8 starting with every possible connection between layers",
    "s8-nofall": "SPARC-dev-8 without the distance falloff (a connection's full weight gets through, however long)",
    "s8-grow": "SPARC-dev-8 growing connections 4x as readily (growth 0.6 instead of 0.15)",
    "s8-nosettle": "SPARC-dev-8 without the critical period (rewiring and movement never fade)",
    "s8-light": "SPARC-dev-8 as the owner meant distance: no falloff, signals at light speed (every delay one tick)",
    "s11-r3": "First receptive-field test: SPARC-dev-9 with 121 fields 3 pixels wide, normal push (results saved as sparc-11)",
    "sparc-11": "SPARC-dev-11: 36 moving receptive fields 5 pixels wide, bouncing off the image's edge (= fov-combo)",
    "s11-push64": "SPARC-dev-11 with the error pushing neurons 64x as hard (fields actually move: ~7 pixels)",
    "s11-retina": "SPARC-dev-11, push 64, fields held on the image (can't leave the eye)",
    "s11-tiling": "SPARC-dev-11, push 64, fields held on the image and keeping their spacing (tiling 0.1)",
    "fov-move": "Fovea test: 36 first-layer receptive fields (6x6) that move (push 64, held on the image)",
    "fov-static": "Fovea test: the same 36 fields frozen in an even grid, no rewiring",
    **{f"fov-{m}-w{w}": f"Fovea test, fields {w} pixels wide: 36 fields, {'moving' if m == 'move' else 'frozen'}"
       for m in ("move", "static") for w in (5, 8)},
    "fov-move-bounce": "Fovea test, 36 moving fields that bounce off the image's edge instead of stopping there",
    "fov-combo": "dev-11 candidate: 36 moving fields 5 pixels wide that bounce off the image's edge",
    **{f"f{n}-{m}": f"dev-11 with {n * n} first-layer fields ({n}x{n}), "
       + {"move": "moving", "static": "frozen", "dense": "each seeing every pixel (reference)"}[m]
       for n in (8, 9) for m in ("move", "static", "dense")},
    "s11-lw": "SPARC-dev-11 with each neuron learning its own field width (from 5 pixels)",
    "f9-lw": "81 moving fields (dev-11 rules) with each neuron learning its own field width",
    "s11-lw-static": "36 frozen fields with each neuron learning its own field width (no movement)",
    "f9-lw-static": "81 frozen fields with each neuron learning its own field width (no movement)",
    "f9-local": "81 moving fields with learned widths, second layer hearing only nearby first-layer neurons (8 px)",
    "f9-local-static": "the same with every neuron frozen in place (local wiring fixed by the starting grid)",
    "f9-fixed": "f9-local with layer 1 -> 2 weights not learned: moving neurons is the only way that wiring changes",
    "f9-fixed-static": "the same, every neuron frozen: layer 1 -> 2 wiring can't change at all",
    "f9-hybrid": "f9-local with layer 1 -> 2 weights learning at a tenth of the normal rate (movement leads)",
    "f9-hybrid-static": "the same hybrid with every neuron frozen",
    "sparc-12": "SPARC-dev-12: movement dictates learning (weights learn only into the answer neurons) (= s12-cand)",
    "s12-cand": "dev-12 candidate: f9-fixed with fixed input weights too - only the readout, biases and thresholds learn by weight; movement, field size and rewiring do the rest",
    "s12-cand-static": "the dev-12 candidate frozen in place",
    "sparc-13": "SPARC-dev-13: no backpropagation; movement and local rules do the learning (= s12-local)",
    "s13-ion": "dev-13 with ion-channel neurons, push 4, 10 epochs: moving and learning together",
    "s13-ion-static": "dev-13 with ion-channel neurons, 10 epochs, frozen (nothing moves)",
    "s14-cycles": "dev-14 candidate: ion-channel dev-13, move 1 epoch then lock 1 epoch, weights always learn",
    "s12-local": "dev-12 with local learning (no backpropagation: sender x receiver need, growth-factor field, bias homeostasis, NMDA-like gate, sliding baseline) and shortcut connections from layer 1 to the answers",
    "s12-local-static": "the same, frozen in place",
    "fov-dense": "Fovea reference: SPARC-dev-9 with a 6x6 first layer that sees every pixel",
    "s9-static": "SPARC-dev-9 neurons and wiring, frozen in place, no rewiring (what movement and rewiring add)",
    "s11-static": "SPARC-dev-11 frozen in place, no rewiring: receptive fields stay where they start",
    "s9-w20": "SPARC-dev-9 looking at each image for 20 ms instead of 30 (a third less simulation)",
    "s9-w25": "SPARC-dev-9 looking at each image for 25 ms instead of 30",
    "s8-light-long": "SPARC-dev-8 with light-speed distance, trained 9 epochs with a cooling learning rate",
    "s8-light-d50-long": "SPARC-dev-8 with light-speed distance, 50% starting connections, 9 epochs, cooling rate",
    "s8-long": "SPARC-dev-8 trained 3x longer (9 epochs) with a cooling learning rate",
    "knn": "5 nearest neighbours by pixel distance (no learning: remembers every training image)",
    "forest": "random forest: 100 decision trees, each from a random sample of images (scikit-learn)",
    "boosted": "gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed)",
}
WIRING = ["s8-d50", "s8-d100", "s8-nofall", "s8-grow", "s8-nosettle", "s8-long", "s8-light", "s8-light-long", "s8-light-d50-long"]  # SPARC-dev-8, one wiring rule loosened each
LEARNING = ["l4-cos", "l4-long", "l4-slope5", "l4-scale15", "l4-act0"]  # how SPARC-dev-4 learns: one change each
SPEED = ["s6-b128", "s6-w30", "s6-fast"]  # SPARC-dev-6 made faster: one change each, then both together
SPEED7 = ["s7-w20", "s7-b256", "s7-fast", "s7-b256-lr42", "s7-b256-lr6", "s7-fast-lr42", "s7-fast-lr6"]  # SPARC-dev-7 made faster still: one change each, then both
EDGES = ["s6-r150", "s6-r90", "s6-pull", "s6-lateral", "s6-lat-pull"]  # SPARC-dev-6 without the outward shove on each layer's edge neurons
BOTTLENECKS = ["s5-cap", "s5-dense", "s5-gain", "s5-gain5", "s5-gain4", "s5-gain3"]  # SPARC-dev-5 plus one fix each, from the probe of its runs
TIERS = {
    "Peers": ["mlp-layout", "snn-standard"],
    "Ablations": ["sparc", "sparc-no-move", "sparc-no-rewire", "sparc-static"],
    "Candidates": ["sparc-9", "sparc-8", "sparc-7", "sparc-6", "sparc-5", "sparc-4", "sparc-3", "sparc-3-long", "sparc-2"],
    "Experiments": ["sparc-guided", "sparc-learned", "sparc-settle"],
    "Layouts": ["sparc-3-w3", "snn-w3", "mlp-w3", "sparc-3-w2", "snn-w2", "mlp-w2"],
    "Sweep": ["s2-gain", "s2-voltage", "s2-fast", "s2-window", "s2-nodale", "s2-dense", "s2-reach"],
    "Learning": ["sparc-4", *LEARNING],
    "Bottlenecks": ["sparc-5", *BOTTLENECKS],
    "Speed": ["sparc-6", *SPEED],
    "Edges": ["sparc-6", *EDGES],
    "Speed 7": ["sparc-7", *SPEED7],
    "References": ["logistic", "mlp-128", "cnn"],
    "Wiring": ["sparc-8", *WIRING],
    "Wide comparison": ["sparc-8", "sparc-7", "sparc-6", "snn-w2", "s8-static", "logistic", "svm-linear", "knn",
                        "forest", "boosted", "mlp-w2", "mlp-128", "cnn", "cnn-dw", "gru-rows"],
}
TIER_OF = {m: tier for tier, ms in reversed(TIERS.items()) for m in ms}  # a model listed twice keeps its first tier
BASELINES = ("logistic", "mlp-layout", "mlp-128", "cnn", "mlp-w3", "mlp-w2", "cnn-dw", "gru-rows", "svm-linear", "knn", "forest", "boosted")
SPARC_MODELS = ("snn-standard", "sparc", "sparc-no-move", "sparc-no-rewire", "sparc-static",
                "sparc-guided", "sparc-learned", "sparc-settle", "sparc-2",
                "sparc-3", "sparc-3-long", "s2-gain", "s2-voltage", "s2-fast", "s2-window", "s2-nodale", "s2-dense", "s2-reach",
                "sparc-3-w3", "sparc-3-w2", "snn-w3", "snn-w2", "sparc-4", "sparc-5", "sparc-6", "sparc-7", "sparc-8", "sparc-9", "s9-w20", "s9-w25", "s8-static", "sparc-11", "s11-r3", "s11-push64", "s11-retina", "s11-tiling", "fov-move", "fov-static", "fov-dense", "fov-move-w5", "fov-static-w5", "fov-move-w8", "fov-static-w8", "fov-move-bounce", "fov-combo", "f8-move", "f8-static", "f8-dense", "f9-move", "f9-static", "f9-dense", "s11-lw", "f9-lw", "s11-lw-static", "f9-lw-static", "f9-local", "f9-local-static", "f9-fixed", "f9-fixed-static", "f9-hybrid", "f9-hybrid-static", "sparc-12", "s12-cand", "s12-cand-static", "sparc-13", "s12-local", "s12-local-static", "s13-ion", "s13-ion-static", "s14-cycles", "s9-static", "s11-static", *WIRING, *LEARNING, *BOTTLENECKS, *SPEED, *EDGES, *SPEED7)
# how each spiking model is run (sparc.run --dataset plus these)
# the standard spiking net: textbook neurons, every connection, no space or physics
SNN = ["--neuron", "spiking", "--density", "1", "--falloff", "0", "--motion", "random", "--speed", "0",
        "--growth", "0", "--no-prune"]
S8 = ["--rewire", "guided", "--move", "learned", "--settle", "--conduction-speed", "300", "--readout", "voltage",
      "--layers", WIDE["w2"][0], "--bounds", WIDE["w2"][1], "--slope", "5", "--gain", "0.4", "--batch", "256", "--ticks", "30",
      "--lr", "0.006"]  # SPARC-dev-8
SPARC_FLAGS = {
    "sparc": [],
    "sparc-no-move": ["--motion", "random", "--speed", "0"],
    "sparc-no-rewire": ["--growth", "0", "--no-prune"],
    "sparc-static": ["--motion", "random", "--speed", "0", "--growth", "0", "--no-prune"],
    "sparc-guided": ["--rewire", "guided"],
    "sparc-learned": ["--move", "learned"],
    "sparc-settle": ["--settle"],
    "sparc-2": ["--rewire", "guided", "--move", "learned", "--settle"],
    "sparc-3": ["--rewire", "guided", "--move", "learned", "--settle", "--conduction-speed", "300", "--readout", "voltage"],
    "sparc-3-long": ["--rewire", "guided", "--move", "learned", "--settle", "--conduction-speed", "300",
                     "--readout", "voltage", "--ticks", "120"],
    **{k: ["--rewire", "guided", "--move", "learned", "--settle", *extra] for k, extra in {
        "s2-gain": ["--gain", "2.5"], "s2-voltage": ["--readout", "voltage"], "s2-fast": ["--conduction-speed", "300"],
        "s2-window": ["--ticks", "120"], "s2-nodale": ["--no-dale"], "s2-dense": ["--density", "0.5"],
        "s2-reach": ["--layer-reach", "9"]}.items()},
    "sparc-4": ["--rewire", "guided", "--move", "learned", "--settle", "--conduction-speed", "300", "--readout",
                "voltage", "--layers", WIDE["w2"][0], "--bounds", WIDE["w2"][1]],
    **{f"sparc-3-{k}": ["--rewire", "guided", "--move", "learned", "--settle", "--conduction-speed", "300",
                         "--readout", "voltage", "--layers", layers, "--bounds", box] for k, (layers, box, _) in WIDE.items()},
    **{k: ["--rewire", "guided", "--move", "learned", "--settle", "--conduction-speed", "300", "--readout", "voltage",
           "--layers", WIDE["w2"][0], "--bounds", WIDE["w2"][1], *extra] for k, extra in {"l4-cos": ["--lr-decay", "cosine"], "l4-long": ["--lr-decay", "cosine", "--epochs", "9"], "l4-slope5": ["--slope", "5"], "sparc-5": ["--slope", "5"], "sparc-6": ["--slope", "5", "--gain", "0.4"],
        "sparc-7": ["--slope", "5", "--gain", "0.4", "--batch", "128", "--ticks", "30"],
        "sparc-8": ["--slope", "5", "--gain", "0.4", "--batch", "256", "--ticks", "30", "--lr", "0.006"],
        "s7-w20": ["--slope", "5", "--gain", "0.4", "--batch", "128", "--ticks", "20"],
        "s7-b256": ["--slope", "5", "--gain", "0.4", "--batch", "256", "--ticks", "30"],
        "s7-fast": ["--slope", "5", "--gain", "0.4", "--batch", "256", "--ticks", "20"],
        **{f"s7-{name}-lr{tag}": ["--slope", "5", "--gain", "0.4", "--batch", "256", "--ticks", ticks, "--lr", lr]
           for name, ticks in (("b256", "30"), ("fast", "20")) for tag, lr in (("42", "0.0042"), ("6", "0.006"))},
        "s6-b128": ["--slope", "5", "--gain", "0.4", "--batch", "128"],
        "s6-w30": ["--slope", "5", "--gain", "0.4", "--ticks", "30"],
        "s6-fast": ["--slope", "5", "--gain", "0.4", "--batch", "128", "--ticks", "30"],
        "s6-r150": ["--slope", "5", "--gain", "0.4", "--repulsion-range", "150"],
        "s6-r90": ["--slope", "5", "--gain", "0.4", "--repulsion-range", "90"],
        "s6-pull": ["--slope", "5", "--gain", "0.4", "--pull-share", "0.5"],
        "s6-lateral": ["--slope", "5", "--gain", "0.4", "--lateral", "0.2"],
        "s6-lat-pull": ["--slope", "5", "--gain", "0.4", "--lateral", "0.2", "--pull-share", "0.5"], "l4-scale15": ["--readout-scale", "15"], "l4-act0": ["--activity", "0"],
        "s5-cap": ["--slope", "5", "--max-rate", "100"], "s5-dense": ["--slope", "5", "--density", "0.5"],
        "s5-gain": ["--slope", "5", "--gain", "0.6"], "s5-gain5": ["--slope", "5", "--gain", "0.5"],
        "s5-gain4": ["--slope", "5", "--gain", "0.4"], "s5-gain3": ["--slope", "5", "--gain", "0.3"]}.items()},
    "s8-static": ["--rewire", "guided", "--settle", "--conduction-speed", "300", "--readout", "voltage", "--layers",
                  WIDE["w2"][0], "--bounds", WIDE["w2"][1], "--slope", "5", "--gain", "0.4", "--batch", "256", "--ticks",
                  "30", "--lr", "0.006", "--motion", "random", "--speed", "0", "--growth", "0", "--no-prune"],
    # frozen versions of dev-9 and dev-11 (2026-11-03: does movement earn its keep?)
    **{k: ["--rewire", "guided", "--conduction-speed", "1e9", "--falloff", "0", "--density", "0.5", "--readout", "voltage",
           "--layers", WIDE["w2"][0], "--bounds", WIDE["w2"][1], "--slope", "5", "--gain", "0.4", "--batch", "256",
           "--ticks", "30", "--lr", "0.006", "--epochs", "9", "--lr-decay", "cosine", "--motion", "random", "--speed", "0",
           "--growth", "0", "--no-prune", *extra] for k, extra in {"s9-static": [], "s11-static": ["--receptive", "3"]}.items()},
    # SPARC-dev-8 with one wiring rule loosened each (2026-11-03: are the rules holding connections back?)
    **{k: [*(f for f in S8 if f != "--settle" or k != "s8-nosettle"), *extra] for k, extra in {
        "s8-d50": ["--density", "0.5"], "s8-d100": ["--density", "1"], "s8-nofall": ["--falloff", "0"],
        "s8-grow": ["--growth", "0.6"], "s8-nosettle": [],
        "s8-light": ["--falloff", "0", "--conduction-speed", "1e9"],
        "sparc-9": ["--falloff", "0", "--conduction-speed", "1e9", "--density", "0.5", "--epochs", "9", "--lr-decay", "cosine"],
        "s11-r3": ["--falloff", "0", "--conduction-speed", "1e9", "--density", "0.5", "--epochs", "9", "--lr-decay",
                   "cosine", "--receptive", "3"],
        "s11-push64": ["--falloff", "0", "--conduction-speed", "1e9", "--density", "0.5", "--epochs", "9", "--lr-decay",
                       "cosine", "--receptive", "3", "--push", "64"],
        "s11-retina": ["--falloff", "0", "--conduction-speed", "1e9", "--density", "0.5", "--epochs", "9", "--lr-decay",
                       "cosine", "--receptive", "3", "--push", "64", "--retina"],
        "s11-tiling": ["--falloff", "0", "--conduction-speed", "1e9", "--density", "0.5", "--epochs", "9", "--lr-decay",
                       "cosine", "--receptive", "3", "--push", "64", "--retina", "--tiling", "0.1"],
        **{f"s9-w{t}": ["--falloff", "0", "--conduction-speed", "1e9", "--density", "0.5", "--epochs", "9", "--lr-decay",
                        "cosine", "--ticks", str(t)] for t in (20, 25)},
        "s8-light-long": ["--falloff", "0", "--conduction-speed", "1e9", "--epochs", "9", "--lr-decay", "cosine"],
        "s8-light-d50-long": ["--falloff", "0", "--conduction-speed", "1e9", "--density", "0.5", "--epochs", "9",
                              "--lr-decay", "cosine"], "s8-long": ["--epochs", "9", "--lr-decay", "cosine"]}.items()},
    "snn-standard": SNN,
    **{f"snn-{k}": [*SNN, "--layers", layers, "--bounds", box] for k, (layers, box, _) in WIDE.items()},
}

# fovea test (2026-11-03): fewer fields than the image needs (36, a 6 x 6 first layer), so where they sit must matter
SPARC_FLAGS.update({k: [*SPARC_FLAGS[v], "--layers", "6x6,6x6"] for k, v in
                    {"fov-move": "s11-retina", "fov-static": "s11-static", "fov-dense": "sparc-9"}.items()})
SPARC_FLAGS.update({f"fov-{m}-w{w}": [*SPARC_FLAGS[f"fov-{m}"], "--receptive", str(w)]
                    for m in ("move", "static") for w in (5, 8)})  # wider fields: each sees more of the image
SPARC_FLAGS["fov-move-bounce"] = [*SPARC_FLAGS["fov-move"], "--retina-bounce"]  # owner: walls the nodes bounce off
SPARC_FLAGS["fov-combo"] = [*SPARC_FLAGS["fov-move-w5"], "--retina-bounce"]  # 5 px fields + bounce
SPARC_FLAGS["sparc-11"] = SPARC_FLAGS["fov-combo"]  # SPARC-dev-11 (owner, 2026-11-03: "Yes, with bounce")
# more fields (2026-11-03): does accuracy come back while movement still beats frozen?
SPARC_FLAGS.update({f"f{n}-{m}": [*SPARC_FLAGS[base], "--layers", f"{n}x{n},6x6"] for n in (8, 9)
                    for m, base in (("move", "sparc-11"), ("static", "fov-static-w5"), ("dense", "sparc-9"))})
# learned field widths (2026-11-03): each neuron sets its own view, small at the fovea or wide like the periphery
SPARC_FLAGS.update({"s11-lw": [*SPARC_FLAGS["sparc-11"], "--learn-width"], "f9-lw": [*SPARC_FLAGS["f9-move"], "--learn-width"]})
SPARC_FLAGS.update({"s11-lw-static": [*SPARC_FLAGS["fov-static-w5"], "--learn-width"],
                    "f9-lw-static": [*SPARC_FLAGS["f9-static"], "--learn-width"]})  # does movement still pay?
# local wiring (2026-11-03): position decides who talks to whom between the first two layers
SPARC_FLAGS.update({"f9-local": [*SPARC_FLAGS["f9-lw"], "--local-wiring", "8"],
                    "f9-local-static": [*SPARC_FLAGS["f9-lw-static"], "--local-wiring", "8"]})
SPARC_FLAGS.update({k: [*SPARC_FLAGS[v], "--fixed-wiring"] for k, v in
                    (("f9-fixed", "f9-local"), ("f9-fixed-static", "f9-local-static"))})  # position as the only learner
SPARC_FLAGS.update({k: [*SPARC_FLAGS[v], "--wiring-rate", "0.1"] for k, v in
                    (("f9-hybrid", "f9-local"), ("f9-hybrid-static", "f9-local-static"))})  # weights learn slowly
SPARC_FLAGS.update({k: [*SPARC_FLAGS[v], "--fixed-input"] for k, v in
                    (("s12-cand", "f9-fixed"), ("s12-cand-static", "f9-fixed-static"))})  # movement dictates learning
SPARC_FLAGS["sparc-12"] = SPARC_FLAGS["s12-cand"]  # SPARC-dev-12 (owner, 2026-11-03)
SPARC_FLAGS.update({k: [*SPARC_FLAGS[v], "--local-learning", "--shortcut"] for k, v in
                    (("s12-local", "s12-cand"), ("s12-local-static", "s12-cand-static"))})  # no backpropagation
SPARC_FLAGS["sparc-13"] = SPARC_FLAGS["s12-local"]  # SPARC-dev-13 (owner, 2026-11-04: "Yes, both")
ION = ["--ion-channels", "--push", "4", "--epochs", "10"]  # ion-channel neurons, push 4, 10 epochs (exact rates)
SPARC_FLAGS.update({"s13-ion": [*SPARC_FLAGS["s12-local"], *ION],  # move and learn together
                    "s13-ion-static": [*SPARC_FLAGS["s12-local-static"], *ION],  # frozen control
                    "s14-cycles": [*SPARC_FLAGS["s12-local"], *ION, "--cycles", "1"]})  # move 1 epoch / lock 1 epoch

class RowGRU(nn.Module):
    """A GRU that reads the 28 x 28 image one row (28 pixels) per step and answers from its last state."""

    def __init__(self, classes: int, hidden: int = 96):
        super().__init__()
        self.gru = nn.GRU(28, hidden, batch_first=True)
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):
        _, h = self.gru(x.view(-1, 28, 28))
        return self.head(h[-1])


def baseline(name: str, classes: int = 10) -> nn.Module:
    if name in ("logistic", "svm-linear"):
        return nn.Linear(784, classes)
    if name == "mlp-layout" or name in ("mlp-w3", "mlp-w2"):
        sizes = [784, *(LAYOUT if name == "mlp-layout" else WIDE[name[4:]][2])]
        layers = []
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        return nn.Sequential(*layers, nn.Linear(sizes[-1], classes))
    if name == "mlp-128":
        return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, classes))
    if name == "cnn":
        return nn.Sequential(
            nn.Unflatten(1, (1, 28, 28)),
            nn.Conv2d(1, 8, 5), nn.ReLU(), nn.MaxPool2d(2),  # 28 -> 24 -> 12
            nn.Conv2d(8, 16, 5), nn.ReLU(), nn.MaxPool2d(2),  # 12 -> 8 -> 4
            nn.Flatten(), nn.Linear(16 * 4 * 4, 64), nn.ReLU(), nn.Linear(64, classes),
        )
    if name == "cnn-dw":
        def separable(a, b):  # one filter per channel, then a 1 x 1 mix
            return [nn.Conv2d(a, a, 3, padding=1, groups=a), nn.Conv2d(a, b, 1), nn.BatchNorm2d(b), nn.ReLU()]
        return nn.Sequential(
            nn.Unflatten(1, (1, 28, 28)),
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),  # 28 -> 14
            *separable(16, 32), nn.MaxPool2d(2),  # 14 -> 7
            *separable(32, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, classes),
        )
    if name == "gru-rows":
        return RowGRU(classes)
    raise ValueError(name)


def count_macs(model: nn.Module) -> int:
    """Multiply-adds for one image: every dense layer's in x out, every convolution's outputs x kernel size."""
    macs = 0

    def hook(module, inputs, output):
        nonlocal macs
        if isinstance(module, nn.Linear):
            macs += module.in_features * module.out_features
        elif isinstance(module, nn.Conv2d):
            k = module.kernel_size[0] * module.kernel_size[1] * module.in_channels // module.groups
            macs += output[0].numel() * k

    for m in model.modules():
        if isinstance(m, nn.GRU):  # 28 steps, three gates, each from the row and from the state
            macs += 28 * 3 * (m.input_size + m.hidden_size) * m.hidden_size
    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
    with torch.no_grad():
        model(torch.zeros(1, 784))
    for h in handles:
        h.remove()
    return macs


def count_units(model: nn.Module) -> int:
    """Neurons: every value a dense layer or convolution puts out for one image (pooling and activations add none),
    and a recurrent net's state units."""
    units = 0

    def hook(module, inputs, output):
        nonlocal units
        units += output[0].numel()

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
    with torch.no_grad():
        model(torch.zeros(1, 784))
    for h in handles:
        h.remove()
    return units + sum(m.hidden_size for m in model.modules() if isinstance(m, nn.GRU))


def train_baseline(name, seed, epochs, batch, images, labels, norm="centre", lr_decay="none"):
    """Train one baseline exactly like sparc.run --dataset feeds SPARC; held-out accuracy after each epoch."""
    if name == "knn":
        return nearest_neighbours(images, labels, norm)
    if name in ("forest", "boosted"):
        return trees(name, seed, images, labels, norm)
    torch.manual_seed(seed)
    loss_fn = nn.functional.multi_margin_loss if name == "svm-linear" else nn.functional.cross_entropy
    model = baseline(name, int(labels.max()) + 1)
    ops = count_macs(model)
    opt = torch.optim.Adam(model.parameters(), lr=BASELINE_LR)
    pool = len(images) - HOLDOUT
    total, step = epochs * -(-pool // batch), 0
    x_all = torch.from_numpy(pixels(images, pool, norm))
    y_all = torch.tensor(labels.astype(np.int64))
    x_val, y_val = x_all[pool:], y_all[pool:]
    shuffle = np.random.default_rng(seed + 7)  # the same order sparc.run uses for this seed
    per_epoch = []
    train_seconds, seen = 0.0, 0
    for _ in range(epochs):
        order = torch.as_tensor(shuffle.permutation(pool))
        model.train()
        start = time.perf_counter()  # only the training is timed, not the testing below
        for b in range(0, pool, batch):
            rows = order[b:b + batch]
            if lr_decay == "cosine":  # the same schedule sparc.run --lr-decay cosine uses
                opt.param_groups[0]["lr"] = BASELINE_LR * 0.5 * (1 + math.cos(math.pi * step / total))
            step += 1
            opt.zero_grad()
            loss_fn(model(x_all[rows]), y_all[rows]).backward()
            opt.step()
            seen += len(rows)
        train_seconds += time.perf_counter() - start
        model.eval()
        with torch.no_grad():
            start = time.perf_counter()
            logits = model(x_val)
            predict = time.perf_counter() - start
        per_epoch.append(round((logits.argmax(1) == y_val).float().mean().item(), 5))
    return {
        "accuracy": per_epoch[-1], "per_epoch": per_epoch,
        "loss": round(nn.functional.cross_entropy(logits, y_val).item(), 5),
        "params": sum(p.numel() for p in model.parameters()),
        "ops": ops, "ms_per_image": round(train_seconds / seen * 1000, 4), "seconds": round(train_seconds, 1),
        "predict_ms_per_image": round(predict / len(x_val) * 1000, 4), "neurons": count_units(model),
    }


_BOOSTED = {}  # gradient boosting here uses every image and every pixel, so the seed changes nothing: one fit per data set


def trees(name, seed, images, labels, norm="centre"):
    """Decision-tree ensembles from scikit-learn, on the same split and inputs as every model. Learned values = tree
    nodes (each a feature and a threshold, or a leaf's answer); work per image = the comparisons down every tree."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    if name == "boosted" and (len(images), int(labels.sum()), norm) in _BOOSTED:
        return dict(_BOOSTED[(len(images), int(labels.sum()), norm)])
    pool = len(images) - HOLDOUT
    x = pixels(images, pool, norm)
    y = labels.astype(np.int64)
    if name == "forest":
        model = RandomForestClassifier(n_estimators=100, n_jobs=torch.get_num_threads(), random_state=seed)
    else:
        model = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=seed)
    start = time.perf_counter()
    model.fit(x[:pool], y[:pool])
    seconds = time.perf_counter() - start
    start = time.perf_counter()
    probs = model.predict_proba(x[pool:])
    predict = time.perf_counter() - start
    y_val = y[pool:]
    accuracy = round(float((model.classes_[probs.argmax(1)] == y_val).mean()), 5)
    full = np.full((len(y_val), int(labels.max()) + 1), 1e-7)
    full[:, model.classes_] += probs
    loss = round(float(-np.log(full[np.arange(len(y_val)), y_val] / full.sum(1)).mean()), 5)
    if name == "forest":
        nodes = sum(t.tree_.node_count for t in model.estimators_)
        depth = sum(t.tree_.max_depth for t in model.estimators_)
    else:
        grown = [t for stage in model._predictors for t in stage]
        nodes = sum(len(t.nodes) for t in grown)
        depth = sum(int(t.nodes["depth"].max()) for t in grown)
    result = {
        "accuracy": accuracy, "per_epoch": [accuracy], "loss": loss, "params": int(nodes), "ops": int(depth),
        "ms_per_image": round(seconds / pool * 1000, 4), "seconds": round(seconds, 1),
        "predict_ms_per_image": round(predict / len(y_val) * 1000, 4),
    }
    if name == "boosted":
        _BOOSTED[(len(images), int(labels.sum()), norm)] = dict(result)
    return result


def nearest_neighbours(images, labels, norm="centre", k=5):
    """k nearest neighbours: nothing is learned, every training image is kept; each held-out image takes the most
    common answer among the k closest training images (pixel distance). Same split and inputs as every model."""
    pool = len(images) - HOLDOUT
    x_all = torch.from_numpy(pixels(images, pool, norm))
    y_all = torch.tensor(labels.astype(np.int64))
    train, y_train, x_val, y_val = x_all[:pool], y_all[:pool], x_all[pool:], y_all[pool:]
    classes = int(labels.max()) + 1
    start = time.perf_counter()
    votes = []
    for i in range(0, len(x_val), 250):
        near = torch.cdist(x_val[i:i + 250], train).topk(k, largest=False).indices
        votes.append(nn.functional.one_hot(y_train[near], classes).sum(1).float())
    predict = time.perf_counter() - start
    scores = torch.cat(votes)
    accuracy = round((scores.argmax(1) == y_val).float().mean().item(), 5)
    probs = (scores + 1e-3) / (scores + 1e-3).sum(1, keepdim=True)
    return {
        "accuracy": accuracy, "per_epoch": [accuracy], "loss": round(nn.functional.nll_loss(probs.log(), y_val).item(), 5),
        "params": pool * 784, "ops": pool * 784, "ms_per_image": 0.0, "seconds": 0.0,
        "predict_ms_per_image": round(predict / len(x_val) * 1000, 4),
    }


def on_battery() -> bool:
    """True when this Mac runs on battery (pmset says so); anywhere else, False."""
    try:
        return "Battery Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except OSError:
        return False


def start_sparc(name, seed, epochs, batch, threads, data="mnist", norm="centre", lr_decay="none", save=None,
                polite=False):
    """Launch one SPARC run in the background (sparc.run --dataset); read it back with finish_sparc."""
    run_name = f"bench-{name}-s{seed}" if data == "mnist" else f"bench-{data}-{name}-s{seed}"
    if lr_decay != "none":
        run_name = run_name.replace("bench-", f"bench-{lr_decay}-", 1)
    if norm != "centre":  # the default; other input modes get their own run folders
        run_name = run_name.replace("bench-", f"bench-{norm}norm-", 1)
    args = [sys.executable, "-m", "sparc.run", "--dataset", "--epochs", str(epochs), "--batch", str(batch),
            "--holdout", str(HOLDOUT), "--seed", str(seed), "--name", run_name, "--data", data, "--norm", norm, "--lr-decay", lr_decay]
    args += SPARC_FLAGS[name]
    if save:  # keep the trained model and its settings (checkpoints/<label>/<model>_<data>_seed<n>.pt)
        args += ["--save-model", str(ROOT / "checkpoints" / save / f"{name}_{data}_seed{seed}.pt")]
    if polite:  # low priority: gives way to whatever you're using the computer for
        args = ["nice", "-n", "10", *args]
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    proc = subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return {"name": name, "seed": seed, "run": run_name, "proc": proc, "start": time.perf_counter()}


def finish_sparc(job, keep):
    out, _ = job["proc"].communicate()
    if job["proc"].returncode != 0:
        raise RuntimeError(f"{job['run']} failed:\n{out}")
    seconds = time.perf_counter() - job["start"]
    run_dir = ROOT / "runs" / job["run"]
    m = json.loads((run_dir / "manifest.json").read_text())
    t = m["training"]
    v = t["validation"]
    epoch = t["dataset"]["epoch"]
    # held-out accuracy at the end of each epoch: the latest test at or before the frame where it ends
    per_epoch = []
    for e in range(1, t["dataset"]["epochs"] + 1):
        end = next(f for f, value in enumerate(epoch) if value >= e - 1e-9)
        per_epoch.append([a for f, a in zip(v["frames"], v["accuracy"]) if f <= end][-1])
    nodes = m["nodes"]
    first = m["layers"][0]["rows"] * m["layers"][0]["cols"]
    # learned numbers: connection weights (at the end), biases, thresholds, the image's input weights
    params = m["edge_counts"][-1] + 2 * nodes + 784 * first
    # work per image at the end of training: synaptic operations on the held-out images, plus the image's
    # input weights (784 x first layer multiply-adds, done once per image)
    ops = round(v["synops_per_image"][-1] + 784 * first)
    if not keep:
        shutil.rmtree(run_dir)
        write_index(run_dir.parent)
    return {
        "accuracy": v["accuracy"][-1], "per_epoch": per_epoch, "loss": v["loss"][-1],
        "params": params, "ops": ops, "ms_per_image": round(t["train_seconds"] / t["train_images"] * 1000, 4),
        "seconds": round(t["train_seconds"], 1), "wall_seconds": round(seconds, 1),
        "predict_ms_per_image": v.get("ms_per_image", [None])[-1], "neurons": nodes, "ticks": t.get("ticks"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SPARC against basic neural networks")
    parser.add_argument("--models", default=",".join(DESCRIPTIONS), help="comma-separated, from: " + ", ".join(DESCRIPTIONS))
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--data", choices=list(DATASETS), default="mnist", help="which images every model learns")
    parser.add_argument("--norm", choices=list(NORMS), default="centre", help="input scaling for every model")
    parser.add_argument("--lr-decay", choices=["none", "cosine"], default="none",
                        help="learning-rate schedule for every model (SPARC and the baselines alike)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--label", default="SPARC-dev-1", help="the SPARC version being benchmarked (saved with the results)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads every model gets (the same for all)")
    parser.add_argument("--workers", type=int, default=1,
                        help="SPARC runs at a time, each on one core at low priority (accuracy is identical; training "
                             "times are no longer fair, so speed comparisons use 1); back to 1 on battery")
    parser.add_argument("--parallel", action="store_true",
                        help="run the SPARC models side by side: much faster, but their times are no longer fair")
    parser.add_argument("--keep-runs", action="store_true", help="keep the SPARC runs in runs/ to watch in the viewer")
    parser.add_argument("--reuse", help="an earlier benchmark's .json: models it measured under the same conditions "
                                        "(seeds, epochs, batch, threads, each alone) are taken from it, not rerun")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in DESCRIPTIONS:
            raise SystemExit(f"unknown model {m!r}; choose from {', '.join(DESCRIPTIONS)}")
    seeds = [int(s) for s in args.seeds.split(",")]

    images, labels = load_dataset(args.data)
    torch.set_num_threads(args.threads)
    started = datetime.datetime.now()
    results = {m: {} for m in models}
    if args.reuse:
        old = json.loads(Path(args.reuse).read_text())
        same = (old["epochs"] == args.epochs and old["batch"] == args.batch and old["seeds"] == seeds
                and old.get("data", "mnist") == args.data and old.get("norm", "none") == args.norm and old.get("lr_decay", "none") == args.lr_decay and old.get("threads") == args.threads and old.get("timing") == ("side by side (not fair)" if args.parallel else "each model alone"))
        if not same:
            raise SystemExit("--reuse: that benchmark ran under different conditions")
        for m in models:
            if m in old["results"]:
                results[m] = {int(s): {**r, "reused": True} for s, r in old["results"][m].items()}
                print(f"{m:15s} reused from {Path(args.reuse).name}", flush=True)
    todo = lambda m: not results[m]
    sparc_runs = [(m, s) for m in models if m in SPARC_MODELS and todo(m) for s in seeds]
    # fair timing: one model at a time. --parallel starts every SPARC run at once instead (fast, unfair times)
    jobs = [start_sparc(m, s, args.epochs, args.batch, args.threads, args.data, args.norm, args.lr_decay, save=args.label.lower().replace(" ", "-")) for m, s in sparc_runs] if args.parallel else []
    for m in models:
        if m in BASELINES and todo(m):
            for s in seeds:
                results[m][s] = train_baseline(m, s, args.epochs, args.batch, images, labels, args.norm, args.lr_decay)
                print(f"{m:12s} seed {s}: held-out {results[m][s]['accuracy']:.1%} ({results[m][s]['seconds']}s)", flush=True)
    workers = args.workers
    if workers > 1 and on_battery():
        print("on battery: one run at a time", flush=True)
        workers = 1
    save = args.label.lower().replace(" ", "-")
    if args.parallel:
        for m, s in sparc_runs:
            results[m][s] = r = finish_sparc(jobs.pop(0), args.keep_runs)
            print(f"{m:12s} seed {s}: held-out {r['accuracy']:.1%} ({r['seconds']}s training)", flush=True)
    else:  # one at a time (fair timing), or `workers` at a time, each on one core at low priority
        waiting, running = list(sparc_runs), []
        while waiting or running:
            while waiting and len(running) < workers:
                m, s = waiting.pop(0)
                running.append((m, s, start_sparc(m, s, args.epochs, args.batch, 1 if workers > 1 else args.threads,
                                                  args.data, args.norm, args.lr_decay, save=save, polite=workers > 1)))
            done = [item for item in running if item[2]["proc"].poll() is not None] if workers > 1 else running[:1]
            if not done:
                time.sleep(1)
                continue
            for item in done:
                running.remove(item)
                m, s, job = item
                results[m][s] = r = finish_sparc(job, args.keep_runs)
                print(f"{m:12s} seed {s}: held-out {r['accuracy']:.1%} ({r['seconds']}s training)", flush=True)
    args.parallel = args.parallel or workers > 1  # the saved results say the times aren't fair

    write_results(results, models, seeds, args, started)


def write_results(results, models, seeds, args, started):
    OUT.mkdir(exist_ok=True)
    stamp = started.strftime("%Y-%m-%d_%H%M")
    label = args.label.lower().replace(" ", "-")
    n = 1
    while (OUT / f"{stamp}_benchmark_{label}_run{n:02d}.md").exists():
        n += 1
    base = OUT / f"{stamp}_benchmark_{label}_run{n:02d}"

    summary = {}
    for m in models:
        accs = [results[m][s]["accuracy"] for s in seeds]
        summary[m] = {
            "mean": statistics.mean(accs), "sd": statistics.stdev(accs) if len(accs) > 1 else 0.0,
            "per_seed": accs, "loss": statistics.mean(results[m][s]["loss"] for s in seeds),
            "params": round(statistics.mean(results[m][s]["params"] for s in seeds)),
            "ops": round(statistics.mean(results[m][s]["ops"] for s in seeds)),
            "ms_per_image": statistics.mean(results[m][s]["ms_per_image"] for s in seeds),
            "seconds": statistics.mean(results[m][s]["seconds"] for s in seeds),
            # models that learn in one go (nearest neighbours, trees) have one score: it stands for every epoch
            "per_epoch": [statistics.mean(results[m][s]["per_epoch"][min(e, len(results[m][s]["per_epoch"]) - 1)] for s in seeds)
                          for e in range(args.epochs)],
        }
    for s in summary.values():  # efficiency: accuracy points per 1,000 learned numbers and per million operations
        s["acc_per_k_params"] = s["mean"] * 100 / (s["params"] / 1000)
        s["acc_per_m_ops"] = s["mean"] * 100 / (s["ops"] / 1e6)
    base.with_suffix(".json").write_text(json.dumps({
        "label": args.label, "data": args.data, "norm": args.norm, "lr_decay": args.lr_decay, "date": started.isoformat(timespec="minutes"), "epochs": args.epochs,
        "batch": args.batch, "seeds": seeds, "holdout": HOLDOUT, "baseline_lr": BASELINE_LR,
        "threads": args.threads, "timing": "side by side (not fair)" if args.parallel else "each model alone",
        "tiers": {tier: [m for m in ms if m in models] for tier, ms in TIERS.items()},
        "results": {m: {str(s): r for s, r in results[m].items()} for m in models}, "summary": summary,
    }, indent=1))

    pct = lambda v: f"{v * 100:.1f}%"
    lines = [
        f"# Benchmark: {args.label} vs basic networks ({started:%Y-%m-%d %H:%M})", "",
        f"Same data for every model: trained on 40,000 MNIST images, tested on {HOLDOUT:,} held-out images it never "
        f"trained on. Batches of {args.batch}, {args.epochs} epochs, seeds {', '.join(map(str, seeds))}. Baselines: "
        f"Adam {BASELINE_LR}. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).",
        f"Timing: {'side by side, so times are NOT comparable' if args.parallel else 'each model alone'}, {args.threads} CPU "
        f"threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input "
        f"weights (SPARC).",
        "", "| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image "
        "| ms / training image | Acc. per 1k learned | Acc. per 1M ops |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in sorted(models, key=lambda k: -summary[k]["mean"]):
        s = summary[m]
        lines.append(f"| {args.label if m == 'sparc' else m} | {DESCRIPTIONS[m]} | **{pct(s['mean'])}** ± {s['sd'] * 100:.1f} | "
                     f"{' / '.join(pct(a) for a in s['per_seed'])} | {s['loss']:.3f} | {s['params']:,} | {s['ops']:,} | "
                     f"{s['ms_per_image']:.3f} | {s['acc_per_k_params']:.2f} | {s['acc_per_m_ops']:,.0f} |")
    lines += ["", "Held-out accuracy after each epoch (mean over seeds):", "",
              "| Model | " + " | ".join(f"Epoch {e + 1}" for e in range(args.epochs)) + " |",
              "|---|" + "---|" * args.epochs]
    for m in sorted(models, key=lambda k: -summary[k]["mean"]):
        lines.append(f"| {args.label if m == 'sparc' else m} | " + " | ".join(pct(a) for a in summary[m]["per_epoch"]) + " |")
    base.with_suffix(".md").write_text("\n".join(lines) + "\n")

    history = OUT / "history.csv"
    rows = list(csv.DictReader(history.open())) if history.exists() else []  # older rows keep blanks for new columns
    for m in models:
        for s in seeds:
            r = results[m][s]
            if r.get("reused"):
                continue  # already in the history from the run that measured it
            rows.append({"date": started.isoformat(timespec="minutes"), "label": args.label, "model": m, "seed": s,
                         "epochs": args.epochs, "heldout_accuracy": r["accuracy"], "heldout_loss": r["loss"],
                         "params": r["params"], "ops_per_image": r["ops"], "ms_per_image": r["ms_per_image"],
                         "seconds": r["seconds"], "timing": "side by side" if args.parallel else "alone",
                         "threads": args.threads})
    with history.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nreport: {base.with_suffix('.md')}")
    print("\n".join(lines[6:8 + len(models)]))


if __name__ == "__main__":
    main()
