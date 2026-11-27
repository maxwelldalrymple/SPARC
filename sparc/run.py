"""Build a network, move it for a number of frames, and record the run for the viewer.

    .venv/bin/python -m sparc.run --frames 600                      (real physics: momentum + collisions)
    .venv/bin/python -m sparc.run --motion resultant --frames 600 --name resultant
    .venv/bin/python -m sparc.run --motion random --frames 600 --name random-drift
    .venv/bin/python -m sparc.run --dataset --epochs 3 --name mnist        (learn the whole training set)
"""

import argparse
import copy
import math
import secrets
import time
from pathlib import Path

import numpy as np
import torch

from .data import DATASETS, NORMS, load_dataset, load_official, num_classes, pixels
from .model import FALLOFF_SCALE, LOSSES, OPTIMIZERS, SignalModel, Trainer
from .realistic import V_PEAK, V_RESET, V_REST, RealisticModel
from .realistic import WINDOW as REALISTIC_WINDOW
from .spiking import TICKS as SPIKE_TICKS
from . import realistic, spiking
from .spiking import SpikingModel
from .motion import RandomDrift
from .network import LayerSpec, SpaceSpec, build_network, default_layers
from .dynamics import DEFAULT_DRAG, DEFAULT_REPULSION, DEFAULT_RESTITUTION, MAX_RADIUS, REPULSION_RANGE, DynamicsMotion
from .physics import MIN_MASS, OUTPUT_MASS, ResultantMotion
from .plasticity import GROWTH_RATE, StructuralPlasticity, activity, settle_scale
from .recorder import RunRecorder


MODEL = "SPARC-dev-1"  # Spatial Physics-driven Adaptive-spiking Rewiring Circuit, the current model version


def parse_layers(text: str) -> list[LayerSpec]:
    """'5x5,6x6,6x6,5x5' -> layers; first and last are exposed, the rest hidden.
    Prefix e (exposed) or h (hidden) to choose each one: 'e5x5,e4x4,h6x6,e5x5'."""
    parts = [p.strip() for p in text.split(",")]
    last = len(parts) - 1
    layers = []
    for i, part in enumerate(parts):
        kind = {"e": "exposed", "h": "hidden"}.get(part[0].lower())
        rows, cols = (part[1:] if kind else part).lower().split("x")
        kind = kind or ("exposed" if i in (0, last) else "hidden")
        layers.append(LayerSpec(int(rows), int(cols), kind))
    return layers


def parse_xyz(text: str) -> tuple[float, float, float]:
    """'1000' or '1000,800,1000' -> (x, y, z)."""
    values = [float(v) for v in text.split(",")]
    return tuple(values * 3) if len(values) == 1 else tuple(values)


QUICK_CHECK = 500  # held-out images used by the checks between epoch ends
# tissue (2026-11-04): diffusing growth factor, blood supply, astrocytes
GRID = 12  # growth-factor grid cells per side of the box
ADAPT_UP, ADAPT_DOWN, ADAPT_MIN, ADAPT_MAX = 1.05, 0.7, 0.05, 4.0  # --cycle-adapt: per-step push-size change, bounds
DIFFUSION_SUBSTEPS = 4  # diffusion updates per training step
FIELD_DECAY = 0.02  # share of the growth factor broken down per update
VESSEL_REACH = 250.0  # space units: how far a vessel feeds (Gaussian)
ASTRO_DOMAINS = 4  # astrocyte domains per side of the box (each a glial cell territory)

def save_model(path: str, net, model, args, held_out=None) -> None:
    """The trained network's whole internal state (its tensors, cloned) plus every setting it ran with."""
    state = {k: v.detach().clone() for k, v in vars(net).items() if isinstance(v, torch.Tensor)}
    if isinstance(getattr(net, "pinned", None), torch.Tensor):
        state["pinned"] = net.pinned.detach().clone()
    if model is not None:
        for k in ("w_in", "threshold", "sign"):
            if isinstance(getattr(model, k, None), torch.Tensor):
                state[f"model.{k}"] = getattr(model, k).detach().clone()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"settings": vars(args), "state": state, "held_out_accuracy": held_out,
                "saved": time.strftime("%Y-%m-%d %H:%M:%S")}, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a moving 3D network")
    parser.add_argument("--motion", choices=["dynamics", "resultant", "random"], default="dynamics",
                        help="dynamics: momentum, drag and exact collisions; resultant: move by force/mass "
                             "each frame, no momentum; random: drift")
    parser.add_argument("--restitution", type=float, default=DEFAULT_RESTITUTION,
                        help="dynamics: bounciness e, 0 (no bounce) to 1 (perfectly elastic)")
    parser.add_argument("--drag", type=float, default=DEFAULT_DRAG, help="dynamics: velocity lost per frame")
    parser.add_argument("--no-collisions", action="store_true", help="dynamics: nodes pass through each other")
    parser.add_argument("--lateral", type=float, default=0.0,
                        help="also connect neurons within each layer: about this share of the pairs, nearest likeliest "
                             "(0 = none, the default)")
    parser.add_argument("--pull-share", type=float, default=0.0,
                        help="learned movement: share of the connection pulls kept (0 = off, the default; they hold a "
                             "layer together, without them its edge nodes drift outward)")
    parser.add_argument("--repulsion-range", type=float, default=REPULSION_RANGE,
                        help="dynamics: distance personal space reaches (shorter = no net outward push on a grid's edge)")
    parser.add_argument("--repulsion", type=float, default=DEFAULT_REPULSION,
                        help="dynamics: personal space - how hard every pair of nodes pushes apart (0 = off)")
    parser.add_argument("--push", type=float, default=1.0,
                        help="learned movement: how hard the error pushes nodes, times the starting weight pulls (1 = "
                             "as strong as them, the default)")
    parser.add_argument("--push-smooth", type=float, default=0.0,
                        help="learned movement follows a running average of the signal (this much of the old kept each "
                             "step, e.g. 0.9), as growth cones average a noisy gradient before turning; 0 = off")
    parser.add_argument("--move-layers", help="learned movement only for these layers, e.g. 0 or 0,1 (default: all)")
    parser.add_argument("--move-until", type=float, default=1.0,
                        help="learned movement only during this first share of training (neurons migrate early, then "
                             "settle, as in development); 1 = all of it")
    parser.add_argument("--cycles", type=float, default=0.0,
                        help="learned movement in cycles: move for this many epochs, then hold still (locked) for as "
                             "many, and repeat (development's move-then-settle, done again and again); 0 = off")
    parser.add_argument("--cycle-shrink", type=float, default=1.0,
                        help="with --cycles: each move phase's push is this share of the last one's (0.5 = halves)")
    parser.add_argument("--cycle-adapt", action="store_true",
                        help="each neuron sets its own push size: it grows while the neuron's successive pushes agree "
                             "(a steady gradient, like a growth cone on a clear trail) and shrinks when they reverse, "
                             "carried across cycles (delta-bar-delta, Jacobs 1988); replaces --cycle-shrink")
    parser.add_argument("--cycle-adapt-relative", action="store_true",
                        help="with --cycle-adapt: the push sizes are shares (their mean kept at 1), so neurons decide "
                             "who moves more, not how much moving there is in all")
    parser.add_argument("--cycle-freeze-weights", action="store_true",
                        help="with --cycles: the weights don't learn during move phases, so moving and learning take "
                             "turns (each has a still target while it adjusts)")
    parser.add_argument("--push-fades", action="store_true",
                        help="learned movement: scale the push once at the start instead of every step, so it fades as "
                             "the learning signal shrinks and neurons settle")
    parser.add_argument("--retina", action="store_true",
                        help="receptive fields stay on the image: first-layer neurons can't move past its edge (as "
                             "real receptive fields can't leave the eye)")
    parser.add_argument("--local-wiring", type=float, default=0.0,
                        help="second-layer neurons hear first-layer neurons near them (Gaussian in y and z, this many "
                             "image pixels wide); 0 = by distance only through the starting wiring (the default)")
    parser.add_argument("--fixed-wiring", action="store_true",
                        help="with --local-wiring: layer 1 -> 2 weights aren't learned (all the same strength, times "
                             "the distance reach), so moving neurons is the only way that wiring can change")
    parser.add_argument("--ion-channels", action="store_true",
                        help="Hodgkin-Huxley-type neurons (sodium, potassium, slow potassium, leak; Pospischil et al. "
                             "2008) instead of integrate-and-fire; needs --local-learning; about 40x the compute")
    parser.add_argument("--interneurons", action="store_true",
                        help="ion channels: inhibitory neurons are fast-spiking interneurons (FS channel set)")
    parser.add_argument("--conductance-synapses", action="store_true",
                        help="ion channels: AMPA, NMDA (magnesium-blocked) and GABA-A conductances instead of current")
    parser.add_argument("--stp", action="store_true",
                        help="ion channels: short-term plasticity (excitatory synapses tire, inhibitory ones build up)")
    parser.add_argument("--release-p", type=float, default=1.0,
                        help="ion channels: each synaptic release succeeds with this probability (real synapses ~0.1-0.9)")
    parser.add_argument("--gate-table", action="store_true",
                        help="ion channels: tabulated gate rates (0.1 mV, interpolated); 2.1x faster, about 0.9 points lower")
    parser.add_argument("--release-sites", type=int, default=0,
                        help="with --release-p: each connection is this many contacts releasing independently, the "
                             "mean kept (cortex: about 4-10 contacts per connection); 0 = one all-or-none release")
    parser.add_argument("--noise", type=float, default=0.0,
                        help="ion channels: membrane noise, mV per sqrt(ms) (channel and background-synapse noise)")
    parser.add_argument("--dendrites", action="store_true",
                        help="ion channels: two compartments (Pinsky-Rinzel): input and synapses land on a dendrite")
    parser.add_argument("--gap-junctions", action="store_true",
                        help="ion channels: nearby inhibitory neurons are electrically coupled")
    parser.add_argument("--myelination", action="store_true",
                        help="connections that carry spikes grow myelin and conduct faster (up to 10x)")
    parser.add_argument("--energy-budget", type=float, default=0.0,
                        help="ATP per image the network may spend; above it every neuron aims to fire less (0 = none)")
    parser.add_argument("--turnover", type=float, default=0.0,
                        help="neuron death and birth: each epoch this share of hidden neurons with the least trophic "
                             "support die and are reborn beside the best-supported ones (0 = none)")
    parser.add_argument("--max-synapses", type=int, default=0,
                        help="wiring budget: each neuron keeps at most this many outgoing connections, the strongest "
                             "(0 = no budget)")
    parser.add_argument("--centre-surround", action="store_true",
                        help="retina: the image passes through centre-surround (difference of Gaussians) cells first")
    parser.add_argument("--diffusion", type=float, default=0.0,
                        help="a diffusing growth-factor field: needy neurons release it, it spreads and decays through "
                             "a 3D grid, active neurons climb it (this strength x the learned push; 0 = off)")
    parser.add_argument("--blood-vessels", type=int, default=0,
                        help="this many vessels feed the tissue: neurons far from them aim to fire less (0 = uniform)")
    parser.add_argument("--astrocytes", action="store_true",
                        help="glial domains tile the space; a domain firing above target damps its neurons")
    parser.add_argument("--sleep", type=float, default=0.0,
                        help="after each epoch, sleep scales learned synapses down by this share (synaptic homeostasis; "
                             "e.g. 0.1; 0 = no sleep)")
    parser.add_argument("--shortcut", action="store_true",
                        help="the answer neurons also hear every first-layer neuron directly (shortcut connections)")
    parser.add_argument("--local-learning", action="store_true",
                        help="no backpropagation: each connection learns from its own two ends (sender activity x "
                             "receiver need), needy neurons release growth factor that the others climb toward, "
                             "thresholds by homeostasis")
    parser.add_argument("--fixed-input", action="store_true",
                        help="with --receptive: pixel -> first-layer weights aren't learned (random, fixed); moving and "
                             "resizing fields is the only way what a neuron sees can change")
    parser.add_argument("--wiring-rate", type=float, default=1.0,
                        help="with --local-wiring: layer 1 -> 2 weights learn at this share of the normal rate (the "
                             "hybrid: movement leads, weights fine-tune); 1 = normal")
    parser.add_argument("--learn-width", action="store_true",
                        help="with --receptive: each first-layer neuron learns its own field width (from --receptive "
                             "pixels, between 1 pixel and the whole image)")
    parser.add_argument("--retina-bounce", action="store_true",
                        help="with --retina: a neuron reaching the image's edge bounces off it like the box walls "
                             "(speed reversed, times their restitution) instead of stopping dead")
    parser.add_argument("--tiling", type=float, default=0.0,
                        help="first layer keeps its spacing as it moves, like retinal mosaics (0 = off): a neuron crowded "
                             "by its neighbours is pushed back apart, this many times as hard as the error pushes it")
    parser.add_argument("--receptive", type=float, default=0.0,
                        help="receptive fields (SPARC-dev-11): each first-layer neuron sees only the pixels near it, this "
                             "many pixels wide (Gaussian), the image lying on the left wall; 0 = every pixel (the default)")
    parser.add_argument("--density", type=float, default=0.2,
                        help="starting wiring: fraction of possible connections, nearer ones likelier (1 = fully connected)")
    parser.add_argument("--growth", type=float, default=GROWTH_RATE,
                        help="rewiring: how readily firing neurons grow new connections (0 = never)")
    parser.add_argument("--no-prune", action="store_true", help="rewiring: never remove unused connections")
    # SPARC-dev-2 experiments: physics that follows the learning signal
    parser.add_argument("--rewire", choices=["usage", "guided"], default="usage",
                        help="usage: grow at random from firing neurons, prune little-used links (SPARC-dev-1); guided: grow "
                             "where the error says a link would help (starting at weight 0), prune the weakest")
    parser.add_argument("--move", choices=["weights", "learned"], default="weights",
                        help="weights: nodes pulled by their connection weights (SPARC-dev-1); learned: the error moves the "
                             "nodes (through distance-dependent signal strength); collisions and personal space stay")
    parser.add_argument("--readout", choices=["spikes", "voltage"], default="spikes",
                        help="lifelike: read the answer from spike counts (most spikes wins) or the answer neurons' charge")
    parser.add_argument("--gain", type=float, default=1.0, help="lifelike: scale every signal (higher = more firing)")
    parser.add_argument("--conduction-speed", type=float, default=100.0,
                        help="lifelike: spike travel speed, space units per ms (faster = shorter delays, like myelin)")
    parser.add_argument("--layer-reach", type=int, default=1,
                        help="guided rewiring: how many layers ahead a new connection may reach (shortcuts)")
    parser.add_argument("--settle", action="store_true",
                        help="critical period: rewiring and movement start strong and fade; strong links consolidate")
    parser.add_argument("--mode", choices=["mass", "unit"], default="mass",
                        help="resultant motion: force / mass (default), or a fixed unit per frame ignoring mass")
    parser.add_argument("--unit", type=float, default=1.0,
                        help="space units moved per frame (mass mode: by the average node at the start)")
    parser.add_argument("--outputs", type=int,
                        help="pinned answer row at the right wall, one per class (default: the data set's classes); "
                             "0 for none")
    parser.add_argument("--data", choices=list(DATASETS), default="mnist",
                        help="which images: " + "; ".join(f"{k} = {v}" for k, v in DATASETS.items()))
    parser.add_argument("--norm", choices=list(NORMS), default="centre",
                        help="input scaling: " + "; ".join(f"{k} = {v}" for k, v in NORMS.items()))
    parser.add_argument("--dataset", action="store_true",
                        help="learn the whole training set in shuffled batches instead of one image")
    parser.add_argument("--epochs", type=int, default=3, help="dataset: passes over the training images")
    parser.add_argument("--batch", type=int, default=64, help="dataset: images per learning step")
    parser.add_argument("--record-every", type=int,
                        help="save a frame every this many learning steps (default: 1 for one image; "
                             "dataset: about 600 frames for the whole run)")
    parser.add_argument("--optimizer", choices=OPTIMIZERS,
                        help="sgd: plain gradient descent; momentum: SGD with momentum 0.9; adam: Adam "
                             "(default: sgd for one image, adam for the whole data set)")
    parser.add_argument("--final", action="store_true",
                        help="dataset: the final benchmark - learn from the data set's official training split, stop "
                             "when the validation images stop improving, score the best version on the official test set")
    parser.add_argument("--patience", type=int, default=3,
                        help="final: stop after this many epochs without a better validation score (--epochs is the cap)")
    parser.add_argument("--plateau", type=int, default=2,
                        help="final: halve the learning rate after this many epochs without a better validation score")
    parser.add_argument("--holdout", type=int, default=2000,
                        help="the last this many training images are never trained on: the held-out test set")
    parser.add_argument("--eval-every", type=int, default=25,
                        help="test on the held-out images every this many frames, and at the end of every epoch "
                             "(0 = never)")
    parser.add_argument("--image", type=int, default=0,
                        help="MNIST training image shown on the left wall (row number in train.csv); -1 for none")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--name", help="run folder name (default: the motion name)")
    parser.add_argument("--save-model", help="write the trained model (every weight, position, threshold, connection) "
                                             "and the full settings to this .pt file, so a version can be compared or restored later")
    parser.add_argument("--layers", help="e.g. 5x5,6x6,6x6,6x6,5x5 (default)")
    parser.add_argument("--speed", type=float, default=4.0, help="random motion: drift speed")
    parser.add_argument("--bounds", default="1000", help="size of the space: one value or x,y,z")
    parser.add_argument("--padding", default="200",
                        help="gap between the walls and the outermost nodes: one value or x,y,z")
    parser.add_argument("--seed", type=int,
                        help="random seed for the starting weights, biases and physics; default: a fresh random "
                             "start every run (the seed used is saved in the run, so it can be repeated)")
    parser.add_argument("--no-train", action="store_true",
                        help="don't learn: weights and biases stay at their random start")
    parser.add_argument("--lr", type=float,
                        help="learning rate (default: 0.05 for sgd and momentum, 0.003 for adam)")
    parser.add_argument("--lr-decay", choices=["none", "cosine"], default="none",
                        help="cosine: the learning rate cools smoothly to zero by the last step, so training settles")
    parser.add_argument("--slope", type=float, default=spiking.SLOPE,
                        help="surrogate gradient sharpness (lower = the gradient reaches neurons further from threshold)")
    parser.add_argument("--readout-scale", type=float, default=realistic.VOLTAGE_SCALE,
                        help="voltage readout: answer score = average charge x this (higher = more confident answers)")
    parser.add_argument("--loss", choices=LOSSES, default="ce",
                        help="ce: cross-entropy on the answer neurons' spike counts; count: squared error to "
                             "a target count (right 8 spikes, wrong 1)")
    parser.add_argument("--activity", type=float,
                        help="spiking neurons: weight of the keep-alive rule that nudges every neuron to fire "
                             "at least 5 Hz (default: 0.1 for the whole data set, 0 for one image)")
    parser.add_argument("--max-rate", type=float,
                        help="spiking neurons: the keep-alive rule also caps every neuron's average rate at this many Hz")
    parser.add_argument("--neuron", choices=["realistic", "spiking", "smooth"], default="realistic",
                        help="realistic: lifelike neurons (mV, after-dip, refractory, synaptic currents, "
                             "adaptation, distance delays, Dale's law); spiking: the simple threshold neuron; "
                             "smooth: the ordinary relu network")
    parser.add_argument("--no-dale", action="store_true", help="realistic: let each neuron excite and inhibit")
    parser.add_argument("--ticks", type=int,
                        help="ticks per forward pass (default: 60 ms realistic, 30 spiking, layers + 2 smooth)")
    parser.add_argument("--falloff", type=float, default=FALLOFF_SCALE,
                        help="distance at which a signal is halved; 0 = distance doesn't weaken signals")
    args = parser.parse_args()
    if args.optimizer is None:  # on the whole data set plain SGD barely learns; Adam does (2026-11-02 test)
        args.optimizer = "adam" if args.dataset else "sgd"
    if args.lr is None:  # Adam 0.01 knocked the answer row silent on some starts; 0.003 didn't (2026-11-02)
        args.lr = 0.003 if args.optimizer == "adam" else 0.05
    spiking.SLOPE = args.slope  # read by the surrogate's backward pass (lifelike neurons use the same one)
    realistic.VOLTAGE_SCALE = args.readout_scale
    if args.activity is None:
        args.activity = 0.1 if args.dataset else 0.0
    if args.seed is None:
        args.seed = secrets.randbelow(2**31)

    name = args.name or {"dynamics": "dynamics", "resultant": "resultant", "random": "random-drift"}[args.motion]
    layers = parse_layers(args.layers) if args.layers else default_layers()
    space = SpaceSpec(bounds=parse_xyz(args.bounds), padding=parse_xyz(args.padding))
    if args.outputs is None:
        args.outputs = num_classes(args.data)
    net = build_network(layers, space, seed=args.seed, outputs=args.outputs,  # fresh random weights and biases
                        density=args.density if args.density < 1 else None, lateral=args.lateral or None)
    if args.shortcut:  # the answer neurons also hear the first layer directly (shortcut connections, as in cortex)
        first = torch.nonzero(net.node_layer == 0).flatten()
        answers = torch.nonzero(net.pinned).flatten()
        a, b = torch.meshgrid(first, answers, indexing="ij")
        gen = torch.Generator().manual_seed(args.seed + 7)
        bound = 1 / math.sqrt(len(first) + int((net.node_layer == net.node_layer[answers[0]] - 1).sum()))
        net.add_edges(a.flatten(), b.flatten(), (torch.rand(a.numel(), generator=gen) * 2 - 1) * bound)
    if args.motion == "dynamics":
        motion = DynamicsMotion(net, unit=args.unit, restitution=args.restitution, drag=args.drag,
                                collisions=not args.no_collisions, seed=args.seed, repulsion=args.repulsion,
                                repulsion_range=args.repulsion_range)
    elif args.motion == "resultant":
        motion = ResultantMotion(net, unit=args.unit, mode=args.mode)
    else:
        motion = RandomDrift(net, speed=args.speed, seed=args.seed)
    recorder = RunRecorder(f"runs/{name}", net)
    recorder.meta["seed"] = args.seed
    # which model this run is: SPARC-dev-1 is the lifelike, moving, rewiring network; other settings are variants
    full = args.neuron == "realistic" and args.motion == "dynamics" and not args.no_train and (args.growth > 0 or not args.no_prune)
    experiment = (args.rewire != "usage" or args.move != "weights" or args.settle or args.readout != "spikes"
                  or args.gain != 1.0 or args.conduction_speed != 100.0 or args.layer_reach != 1)
    sparc2 = args.rewire == "guided" and args.move == "learned" and args.settle
    core3 = sparc2 and args.conduction_speed == 300 and args.readout == "voltage"
    wide = (args.layers or "").replace(" ", "") == "11x11,6x6"  # the wide 121-36 layout
    sparc3 = core3 and args.gain == 1.0
    sparc4 = sparc3 and wide  # SPARC-dev-3 in the wide layout
    sparc5 = sparc4 and args.slope == 5  # SPARC-dev-4 with the softer surrogate gradient
    sparc6 = core3 and wide and args.slope == 5 and args.gain == 0.4  # SPARC-dev-5 with weaker signals
    sparc7 = sparc6 and args.batch == 128 and args.ticks == 30  # SPARC-dev-6, 128 images per step, 30 ms per image
    sparc8 = sparc6 and args.batch == 256 and args.ticks == 30 and args.lr == 0.006  # SPARC-dev-7, 256 per step, rate x2
    # SPARC-dev-8 with distance as light-speed delay only (no falloff), half the possible starting connections, and
    # 9 epochs with a cooling learning rate (owner, 2026-11-03: "All three changes")
    core9 = (sparc2 and args.readout == "voltage" and args.slope == 5 and args.gain == 0.4 and args.batch == 256
             and args.ticks == 30 and args.lr == 0.006 and not args.falloff and args.conduction_speed >= 1e8
             and args.density == 0.5 and ((args.epochs == 9 and args.lr_decay == "cosine") or args.final))
    sparc9 = core9 and wide and args.receptive == 0
    # SPARC-dev-11 (owner, 2026-11-03): 36 first-layer neurons with receptive fields 5 pixels wide that the error moves
    # (push 64), held on the image by an edge they bounce off like the box walls: the first version whose movement
    # beats the same network frozen
    sparc11 = (core9 and (args.layers or "").replace(" ", "") == "6x6,6x6" and args.receptive == 5 and args.push == 64
               and args.retina and args.retina_bounce and args.tiling == 0 and not args.learn_width
               and not args.local_wiring and not args.fixed_wiring
               and args.wiring_rate == 1.0 and not args.fixed_input
               and not args.local_learning and not args.shortcut and not args.push_fades
               and args.move_until == 1.0 and args.move_layers is None
               and args.push_smooth == 0)
    # SPARC-dev-9 trained until it stops improving (--final) is SPARC-dev-10 (owner, 2026-11-03: back to dev names)
    # SPARC-dev-12 (owner, 2026-11-03: "I want the movement to dictate the learning"): 81 receptive fields with learned
    # widths, layer 1 -> 2 wiring set only by distance (local, 8 px, not learned), input weights not learned: weights
    # learn only into the answer neurons, so moving, resizing and rewiring do the rest
    sparc12 = (core9 and (args.layers or "").replace(" ", "") == "9x9,6x6" and args.receptive == 5 and args.push == 64
               and args.retina and args.retina_bounce and args.tiling == 0 and args.learn_width
               and args.local_wiring == 8 and args.fixed_wiring and args.fixed_input and args.wiring_rate == 1.0
               and not args.local_learning)
    # SPARC-dev-13 (owner, 2026-11-04): dev-12 with no backpropagation at all - local learning (sender x receiver need,
    # growth-factor field, bias homeostasis, NMDA-like gate, sliding baseline) and shortcuts from layer 1 to the answers
    core12 = (core9 and (args.layers or "").replace(" ", "") == "9x9,6x6" and args.receptive == 5 and args.push == 64
              and args.retina and args.retina_bounce and args.tiling == 0 and args.learn_width
              and args.local_wiring == 8 and args.fixed_wiring and args.fixed_input and args.wiring_rate == 1.0)
    sparc13 = (core12 and args.local_learning and args.shortcut and not args.push_fades and args.move_until == 1.0
               and args.move_layers is None and args.push_smooth == 0 and not args.ion_channels)
    # anything built on dev-12's layout with local learning is a dev-13 (a variant unless exactly dev-13)
    version = "SPARC-dev-13" if sparc13 or (core12 and args.local_learning) else "SPARC-dev-12" if sparc12 else "SPARC-dev-11" if sparc11 else ("SPARC-dev-10" if args.final else "SPARC-dev-9") if sparc9 else "SPARC-dev-8" if sparc8 else "SPARC-dev-7" if sparc7 else "SPARC-dev-6" if sparc6 else "SPARC-dev-5" if sparc5 else "SPARC-dev-4" if sparc4 else "SPARC-dev-3" if sparc3 else "SPARC-dev-2" if sparc2 else MODEL
    exact = sparc13 or sparc12 or sparc11 or sparc9 or sparc3 or sparc6 or sparc7 or sparc8 or (sparc2 and args.conduction_speed == 100.0 and args.readout == "spikes" and args.gain == 1.0)
    recorder.meta["model"] = (version if exact or not experiment else f"{version} variant") if full else f"{MODEL} variant"
    recorder.meta["experiment"] = {"rewire": args.rewire, "move": args.move, "settle": args.settle,
                                   "readout": args.readout, "gain": args.gain, "conduction_speed": args.conduction_speed,
                                   "layer_reach": args.layer_reach}
    trainer = images = labels = None
    test_images = test_labels = None
    if args.image >= 0 or args.dataset:
        if args.final:  # official split: training + validation as the pool + held-out rows, the test set apart
            tx, ty, vx, vy, test_images, test_labels = load_official(args.data)
            images, labels = np.concatenate([tx, vx]), np.concatenate([ty, vy])
            args.holdout = len(vx)
        else:
            images, labels = load_dataset(args.data)
        if not args.no_train:
            if args.neuron == "realistic":
                model = RealisticModel(net, window=args.ticks or REALISTIC_WINDOW, gain=args.gain, readout=args.readout,
                                       conduction_speed=args.conduction_speed, receptive=args.receptive,
                                       learn_width=args.learn_width, local_wiring=args.local_wiring,
                                       fixed_wiring=args.fixed_wiring, wiring_rate=args.wiring_rate,
                                       fixed_input=args.fixed_input, local_learning=args.local_learning,
                                       ion_channels=args.ion_channels,
                                       channel_options={"interneurons": args.interneurons,
                                                        "conductance": args.conductance_synapses, "stp": args.stp,
                                                        "release_p": args.release_p, "release_sites": args.release_sites, "gate_table": args.gate_table, "noise": args.noise,
                                                        "dendrites": args.dendrites,
                                                        "gap_junctions": args.gap_junctions,
                                                        "myelination": args.myelination,
                                                        "energy_budget": args.energy_budget,
                                                        "centre_surround": args.centre_surround},
                                       falloff_scale=args.falloff or None, seed=args.seed, dale=not args.no_dale)
            elif args.neuron == "spiking":
                model = SpikingModel(net, ticks=args.ticks or SPIKE_TICKS, falloff_scale=args.falloff or None,
                                     seed=args.seed)
            else:
                model = SignalModel(net, ticks=args.ticks, falloff_scale=args.falloff or None, seed=args.seed)
            trainer = Trainer(model, learning_rate=args.lr, optimizer=args.optimizer, loss=args.loss,
                              activity=args.activity,
                              max_rate=args.max_rate / 1000 if args.max_rate else None)

    # which images each learning step uses: shuffled batches of the training images (dataset), or the one image
    holdout = min(args.holdout, len(images) - 1) if images is not None else 0
    pool = len(images) - holdout if images is not None else 0
    if args.dataset:
        steps_per_epoch = -(-pool // args.batch)
        total_steps = args.epochs * steps_per_epoch
        record_every = args.record_every or max(1, total_steps // 600)
        shuffle = np.random.default_rng(args.seed + 7)

        def batches():
            for epoch in range(args.epochs):
                order = shuffle.permutation(pool)
                for b in range(steps_per_epoch):
                    yield epoch + b / steps_per_epoch, order[b * args.batch:(b + 1) * args.batch]
    else:
        steps_per_epoch = 1
        record_every = args.record_every or 1
        total_steps = (args.frames - 1) * record_every

        def batches():
            for step in range(total_steps):
                yield float(step), np.array([args.image])
        if images is not None:
            recorder.set_input_image(images[args.image], labels[args.image], args.image)

    flat = test_flat = None
    if images is not None and test_images is not None:
        flat, test_flat = pixels(images, pool, args.norm, also=test_images)
    elif images is not None:
        flat = pixels(images, pool, args.norm)

    def tensors(rows):
        x = torch.from_numpy(flat[rows])
        return x, torch.tensor(labels[rows].astype(np.int64))

    # rewiring: firing neurons grow connections, unused ones are pruned (needs neuron activity)
    rewiring = None
    if trainer and (args.growth > 0 or not args.no_prune):
        rewiring = StructuralPlasticity(net, seed=args.seed, growth_rate=args.growth, prune=not args.no_prune,
                                        rule=args.rewire, settle=args.settle, layer_reach=args.layer_reach)
    grown, pruned = [0], [0]
    # learned movement / settling act on the physics each step (dynamics only)
    if trainer and args.move == "learned":
        trainer.model.learn_positions = True
    base_force = getattr(motion, "force_scale", None)
    push_size = None  # learned movement: the error's push is scaled to the size of the starting weight pulls
    push_mean = None  # --push-fades: the signal's size at the first step
    adapt_gain, adapt_last = None, None  # --cycle-adapt: each neuron's push size and its last push direction
    push_avg = None  # --push-smooth: the running average of the learning signal

    def cycle_phase():
        """Which phase of --cycles this step is in: 0 move, 1 lock, 2 move, ..."""
        return int(steps / max(steps_per_epoch, 1) / args.cycles)

    def steer_motion():
        nonlocal push_size, push_mean
        if args.motion != "dynamics" or not trainer:
            return
        scale = settle_scale(steps / max(total_steps, 1)) if args.settle else 1.0
        motion.force_scale = base_force * scale
        if args.move == "learned" and getattr(trainer, "position_grad", None) is not None:
            g = trainer.position_grad.double().numpy()
            if args.push_smooth > 0:  # growth cones average the gradient over time before they turn
                nonlocal push_avg
                push_avg = g if push_avg is None or push_avg.shape != g.shape else \
                    args.push_smooth * push_avg + (1 - args.push_smooth) * g
                g = push_avg
            if push_size is None:
                motion.pull_scale = 1.0
                push_size = float(np.linalg.norm(motion._forces(), axis=1).mean())
                motion.pull_scale = args.pull_share  # 0 (the default): only the error and personal space move nodes
            mean = float(np.linalg.norm(g, axis=1).mean()) or 1.0
            if args.push_fades:  # scaled once, at the start: the push shrinks as the signal does (chemotaxis slows
                # (as the gradient flattens), so neurons settle once there is nothing left to gain
                if push_mean is None:
                    push_mean = mean
                mean = push_mean
            motion.external = -g / mean * push_size * args.push  # downhill on the loss (x --push the old pulls)
            if args.move_layers is not None:  # only these layers are pushed by the learning signal
                keep = np.isin(net.node_layer.numpy(), [int(v) for v in args.move_layers.split(",")])
                motion.external[~keep] = 0.0
            if args.move_until < 1 and steps / max(total_steps, 1) >= args.move_until:  # migration is over: they settle
                motion.external = np.zeros_like(motion.external)
            if args.cycles > 0:  # move, lock, move again: even phases move (smaller each cycle), odd phases hold still
                phase = cycle_phase()
                if phase % 2:
                    motion.external = np.zeros_like(motion.external)
                elif args.cycle_adapt:
                    nonlocal adapt_gain, adapt_last
                    if adapt_gain is None or adapt_gain.shape[0] != g.shape[0]:
                        adapt_gain, adapt_last = np.ones(g.shape[0]), np.zeros_like(g)
                    agree = (g * adapt_last).sum(axis=1)
                    adapt_gain = np.clip(np.where(agree > 0, adapt_gain * ADAPT_UP,
                                                  np.where(agree < 0, adapt_gain * ADAPT_DOWN, adapt_gain)),
                                         ADAPT_MIN, ADAPT_MAX)
                    if args.cycle_adapt_relative:
                        adapt_gain = adapt_gain / adapt_gain.mean()
                    adapt_last = g
                    motion.external = motion.external * adapt_gain[:, None]
                else:
                    motion.external = motion.external * args.cycle_shrink ** (phase // 2)
            if args.tiling > 0:
                first = trainer.model.first.numpy()
                push = float(np.linalg.norm(motion.external[first], axis=1).mean())
                motion.external[first, 1:] += args.tiling * push * (crowding(motion.pos[first]) - tiling_start) / 0.25

    first_yz = net.positions[net.node_layer == 0][:, 1:].double().numpy()
    tile_spacing = float(np.sort(np.linalg.norm(first_yz[:, None] - first_yz[None], axis=2), axis=1)[:, 1].mean())

    retina_first = torch.nonzero(net.node_layer == 0).flatten().numpy()
    retina_lo = np.array(net.space.padding[1:], dtype=float)  # the image spans the padded area, like the layers
    retina_hi = np.array(net.space.bounds[1:], dtype=float) - retina_lo

    def keep_on_retina():
        """First-layer neurons stop at the image's edge (y and z): a neuron that would leave it is held there, its
        outward speed dropped (--retina-bounce: it bounces back off the edge instead, like the box walls)."""
        yz = motion.pos[retina_first, 1:]
        held = np.clip(yz, retina_lo, retina_hi)
        stopped = held != yz
        if stopped.any():
            vel = motion.vel[retina_first, 1:]
            if args.retina_bounce:  # mirrored back inside, moving away from the edge
                held = np.where(stopped, 2 * held - yz, held).clip(retina_lo, retina_hi)
                vel[stopped] *= -motion.restitution
            else:
                vel[stopped] = 0.0
            motion.vel[retina_first, 1:] = vel
            motion.pos[retina_first, 1:] = held
            net.positions = torch.from_numpy(motion.pos.astype(np.float32))
            motion.net.positions = net.positions

    support = np.zeros(net.num_nodes)  # --turnover: each neuron's trophic support
    vessel_gen = np.random.default_rng(args.seed + 11)
    vessels = vessel_gen.uniform(0, 1, (args.blood_vessels, 3)) * np.array(net.space.bounds)
    field = np.zeros((GRID, GRID, GRID))  # --diffusion: growth-factor concentration
    cell = np.array(net.space.bounds, dtype=float) / GRID

    def tissue_step():
        """Blood supply, astrocytes and the diffusing growth factor, once per step (after learning)."""
        m = trainer.model
        pos = motion.pos if args.motion == "dynamics" else net.positions.detach().numpy()
        scale = np.ones(net.num_nodes)
        if args.blood_vessels:  # supply falls off with distance to the nearest vessels (Gaussian, VESSEL_REACH)
            d2 = ((pos[:, None, :] - vessels[None]) ** 2).sum(axis=2)
            supply = np.exp(-d2 / (2 * VESSEL_REACH ** 2)).sum(axis=1)
            scale *= 0.5 + supply / max(supply.mean(), 1e-9) * 0.5
        if args.astrocytes and getattr(m, "_count", None) is not None:  # each domain damps its neurons when too active
            rate = m._count.mean(axis=0) / m.ticks
            dom = np.floor(pos / (np.array(net.space.bounds) / ASTRO_DOMAINS)).astype(int).clip(0, ASTRO_DOMAINS - 1)
            key = dom[:, 0] * ASTRO_DOMAINS ** 2 + dom[:, 1] * ASTRO_DOMAINS + dom[:, 2]
            hidden = ~net.pinned.numpy()
            for d in np.unique(key[hidden]):
                inside = hidden & (key == d)
                over = rate[inside].mean() / getattr(m, "target_rate", realistic.TARGET_RATE)
                if over > 1:
                    scale[inside] /= over
        m.target_scale = torch.from_numpy(scale).float()
        if args.diffusion and getattr(trainer, "node_error", None) is not None and args.motion == "dynamics":
            idx = np.floor(pos / cell).astype(int).clip(0, GRID - 1)
            release = (trainer.node_error.numpy() * activity(m).detach().numpy())
            release[net.pinned.numpy()] = 0.0
            np.add.at(field, (idx[:, 0], idx[:, 1], idx[:, 2]), release)
            for _ in range(DIFFUSION_SUBSTEPS):  # explicit diffusion (stable: D dt / dx^2 = 0.1 < 1/6) and decay
                lap = (np.roll(field, 1, 0) + np.roll(field, -1, 0) + np.roll(field, 1, 1) + np.roll(field, -1, 1)
                       + np.roll(field, 1, 2) + np.roll(field, -1, 2) - 6 * field)
                field[:] = field + 0.1 * lap - FIELD_DECAY * field
            grad = np.stack(np.gradient(field), axis=-1)[idx[:, 0], idx[:, 1], idx[:, 2]]
            norm = np.linalg.norm(grad, axis=1).mean() or 1.0
            act = activity(m).detach().numpy()[:, None]
            push = grad / norm * act / max(act.mean(), 1e-9) * (push_size or 1.0) * args.diffusion
            push[net.pinned.numpy()] = 0.0
            base = motion.external if getattr(motion, "external", None) is not None else 0.0
            motion.external = base + push

    def keep_budget():
        """Wiring budget: each neuron keeps only its --max-synapses strongest outgoing connections."""
        with torch.no_grad():
            strength = trainer.model.effective_weights().abs().numpy()
        src = net.edge_src.numpy()
        keep = np.ones(len(src), dtype=bool)
        order = np.lexsort((-strength, src))  # by sender, strongest first
        rank = np.empty(len(src), dtype=np.int64)
        starts = np.searchsorted(src[order], src[order], side="left")
        rank[order] = np.arange(len(src)) - starts
        keep[rank >= args.max_synapses] = False
        if not keep.all():
            net.remove_edges(torch.from_numpy(keep))

    def turnover():
        """Neuron death and birth: in each hidden layer the --turnover share with the least trophic support die and
        are reborn beside the best-supported neuron of their layer (fresh bias, field and outgoing weights)."""
        gen = np.random.default_rng(args.seed + steps)
        layer = net.node_layer.numpy()
        for l in range(int(layer.max())):
            cells = np.flatnonzero((layer == l) & ~net.pinned.numpy())
            die = max(1, int(round(args.turnover * len(cells))))
            order = cells[np.argsort(support[cells])]
            best = order[-1]
            for k in order[:die]:
                motion.pos[k] = motion.pos[best] + gen.normal(0, 30.0, 3)
                motion.pos[k] = np.clip(motion.pos[k], 0, motion.bounds)
                motion.vel[k] = 0.0
                support[k] = support[best] * 0.5
                net.biases = net.biases.detach().clone()
                net.biases[k] = 0.0
                if hasattr(trainer.model, "log_width") and l == 0:
                    trainer.model.log_width = trainer.model.log_width.detach().clone()
                    trainer.model.log_width[int(np.flatnonzero(cells == k)[0])] = 0.0
                out = net.edge_src == k
                w = net.weights.detach().clone()
                w[out] = torch.from_numpy(gen.uniform(-0.05, 0.05, int(out.sum()))).float()
                net.weights = w
        net.positions = torch.from_numpy(motion.pos.astype(np.float32))

    def crowding(pos):
        """(n, 2): each first-layer neuron's push away from its neighbours along y and z, stronger the closer they are
        (exp(-distance / the starting spacing)). Tiling pushes by how much this differs from the starting grid, so an
        even mosaic feels nothing and a crowded neuron is pushed back apart (the grid's edges aren't pushed outward)."""
        yz = pos[:, 1:]
        diff = yz[:, None, :] - yz[None, :, :]
        d = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(d, np.inf)
        d = np.maximum(d, 1e-6)  # two neurons held at the same spot on the edge: no direction, no push
        return (diff / d[..., None] * np.exp(-d / tile_spacing)[..., None]).sum(axis=1)

    tiling_start = crowding(net.positions[net.node_layer == 0].double().numpy())

    if args.motion == "dynamics":
        recorder.meta["physics"] = {
            "mode": "dynamics", "unit": motion.unit, "restitution": motion.restitution, "drag": motion.drag,
            "collisions": motion.collisions, "force_scale": motion.force_scale, "max_speed": motion.max_speed,
            "repulsion": motion.repulsion, "repulsion_range": motion.repulsion_range,
            "max_radius": MAX_RADIUS, "mass_ref": motion.mass_ref, "min_mass": MIN_MASS, "output_mass": OUTPUT_MASS,
        }
    elif args.motion == "resultant":
        recorder.meta["physics"] = {"mode": motion.mode, "unit": motion.unit, "scale": motion.scale,
                                    "max_step": motion.max_step, "min_mass": MIN_MASS}

    # per saved frame: averages over the learning steps since the previous frame (loss, accuracy and
    # confidence over every image in those batches), and the first image's own answer (probs)
    losses, accuracies, confidences, probs, grad_norms, weight_norms, epochs = [], [], [], [], [], [], []
    val_frames, val_losses, val_accs, val_synops, val_images, val_confusion = [], [], [], [], [], []
    val_ms = []  # prediction time per held-out image (forward passes only)

    def spike_extras(m):
        """The firing of the batch's first image, tick by tick, for the viewer."""
        extras = {
            "spikes": m.last_spikes[:, 0].numpy().astype(np.uint8),
            "charge": (m.last_charge[:, 0].clamp(0, 1) * 255).round().numpy().astype(np.uint8),
            "threshold": m.threshold.numpy().astype(np.float32),
        }
        if isinstance(m, RealisticModel):  # membrane voltage in whole mV
            extras["voltage"] = m.last_voltage[:, 0].round().clamp(-128, 127).numpy().astype(np.int8)
        return extras

    window = []  # (loss, accuracy, confidence, gradient size) of each step since the last saved frame

    def learn(rows, update: bool):
        """One gradient-descent step on these images (or just the forward pass, for the first frame)."""
        x, y = tensors(rows)
        if update:
            trainer.step(x, y)
            p = trainer.probs
        else:
            with torch.no_grad():
                p = torch.softmax(trainer.model.forward(x), dim=1)
        # the chart's loss is always cross-entropy, whichever loss the network learns from
        loss = -p[torch.arange(len(y)), y].clamp_min(1e-12).log().mean().item()
        right = (p.argmax(dim=1) == y).float().mean().item()
        sure = p[torch.arange(len(y)), y].mean().item()
        window.append((loss, right, sure, trainer.grad_norm if update else None))
        return p

    def save_metrics(p, epoch):
        mean = lambda k: sum(w[k] for w in window) / len(window)
        grads = [w[3] for w in window if w[3] is not None]
        losses.append(round(mean(0), 6))
        accuracies.append(round(mean(1), 5))
        confidences.append(round(mean(2), 5))
        grad_norms.append(round(sum(grads) / len(grads), 6) if grads else None)
        weight_norms.append(round(float(trainer.model.net.weights.norm()), 5))
        probs.append([round(v, 5) for v in p[0].tolist()])
        epochs.append(round(epoch, 4))
        window.clear()

    # the held-out images (the last rows of the training set, never trained on) for the validation charts
    val_x = val_y = None
    if trainer and args.eval_every > 0 and holdout > 0:
        val_x, val_y = tensors(np.arange(pool, pool + holdout))

    def evaluate(frame: int, full: bool = True):
        """Loss and accuracy on the held-out images; a forward pass only, nothing learns from it. Checks between
        epoch ends look at the first QUICK_CHECK images only (a noisier chart point, much cheaper); the start,
        every epoch end and the finish use all of them, so the reported results always come from the full set."""
        m = trainer.model
        xs, ys = (val_x, val_y) if full else (val_x[:QUICK_CHECK], val_y[:QUICK_CHECK])
        m.trace = False  # nobody shows the held-out passes
        # synaptic operations (SynOps): every spike, times the connections it travels down - the work a
        # spiking network does per image, counted the way neuromorphic papers count it
        out_degree = torch.bincount(m.net.edge_src, minlength=m.net.num_nodes).float()
        chunks, synops, predict = [], 0.0, 0.0
        with torch.no_grad():
            for i in range(0, len(xs), 500):
                start = time.perf_counter()
                chunks.append(m.forward(xs[i:i + 500]))
                predict += time.perf_counter() - start
                if getattr(m, "last_spikes", None) is not None:
                    synops += float((m.last_spikes.sum(dim=0) * out_degree).sum())
        logits = torch.cat(chunks)
        val_ms.append(round(predict / len(xs) * 1000, 4))
        val_synops.append(round(synops / len(xs), 1))
        val_frames.append(frame)
        val_images.append(len(xs))
        val_losses.append(round(torch.nn.functional.cross_entropy(logits, ys).item(), 6))
        val_accs.append(round((logits.argmax(dim=1) == ys).float().mean().item(), 5))
        # confusion matrix: row = the right answer, column = the network's answer, counts of held-out images
        k = logits.shape[1]
        val_confusion.append(torch.bincount(ys * k + logits.argmax(dim=1), minlength=k * k).view(k, k).tolist())

    def final_test(m, val_acc, best_epoch, epochs_done):
        """The best version (by validation accuracy) scored once on the official test images."""
        m.trace = False
        xs, ys = torch.from_numpy(test_flat), torch.tensor(test_labels.astype(np.int64))
        chunks, predict = [], 0.0
        with torch.no_grad():
            for i in range(0, len(xs), 500):
                start = time.perf_counter()
                chunks.append(m.forward(xs[i:i + 500]))
                predict += time.perf_counter() - start
        logits = torch.cat(chunks)
        return {"test_accuracy": round((logits.argmax(1) == ys).float().mean().item(), 5),
                "test_loss": round(torch.nn.functional.cross_entropy(logits, ys).item(), 6), "test_images": len(ys),
                "val_accuracy": val_acc, "best_epoch": best_epoch, "epochs": epochs_done,
                "predict_ms_per_image": round(predict / len(ys) * 1000, 5)}

    # collisions between saved frames, re-timed in saved frames (absolute time, time within the frame)
    pending = []

    def collect_collisions(step_in_frame: int):
        for ev in getattr(motion, "events", None) or []:
            elapsed = (step_in_frame + ev[1]) / record_every
            pending.append((recorder.frames - 1 + elapsed, elapsed, *ev[2:]))

    def save_frame(rows, p, epoch):
        if args.dataset:
            recorder.add_frame_image(images[rows[0]], labels[rows[0]], rows[0])
        if trainer:
            save_metrics(p, epoch)
        extras = spike_extras(trainer.model) if trainer and hasattr(trainer.model, "last_spikes") else None
        # one step per frame: the motion's own collision list; otherwise the ones gathered since the last frame
        collisions = getattr(motion, "events", None) if record_every == 1 else list(pending)
        recorder.record(getattr(motion, "resultant", None), collisions, extras)
        pending.clear()

    start = time.perf_counter()
    stream = batches()
    if args.dataset:
        epoch, rows = next(stream)
    else:
        epoch, rows = 0.0, np.array([max(args.image, 0)])
    p = learn(rows, update=False) if trainer else None
    save_frame(rows, p, epoch)
    if val_x is not None:
        evaluate(0)
    grown_now = pruned_now = 0
    steps = 0
    train_seconds = 0.0
    train_images = 0
    reuse = args.dataset  # dataset: the batch peeked for frame 0 is also the first one learned
    best_acc, best_epoch, best_model, stall, stopped, epochs_done = -1.0, 0, None, 0, False, 0
    while steps < total_steps and not stopped:
        if reuse:
            reuse = False
        else:
            epoch, rows = next(stream)
        step_start = time.perf_counter()
        if trainer and args.lr_decay == "cosine":
            trainer.lr = args.lr * 0.5 * (1 + math.cos(math.pi * steps / max(total_steps, 1)))
        # the viewer's per-ms traces only on steps that become a saved frame (the same test as below)
        saved = (steps + 1) % record_every == 0 or steps + 1 == total_steps or (
            args.dataset and (steps + 1) % steps_per_epoch == 0)
        if trainer and args.cycles > 0 and args.cycle_freeze_weights:  # move phases: the weights wait their turn
            if cycle_phase() % 2 == 0:
                trainer.lr = 0.0
            elif args.lr_decay != "cosine":
                trainer.lr = args.lr
        if trainer:
            trainer.model.trace = saved
            p = learn(rows, update=True)  # learn with the current positions, then move
        if rewiring:
            rewiring.step(activity(trainer.model), error=getattr(trainer, "node_error", None),
                          progress=steps / max(total_steps, 1))
            grown_now += rewiring.grown
            pruned_now += rewiring.pruned
        if args.max_synapses and trainer:
            keep_budget()
        if args.turnover and trainer and getattr(trainer, "node_error", None) is not None:
            support_now = trainer.node_error.numpy() * activity(trainer.model).detach().numpy()
            support[:] = 0.98 * support + 0.02 * support_now  # trophic support: running average of need x activity
        steer_motion()
        if trainer and (args.blood_vessels or args.astrocytes or args.diffusion):
            tissue_step()
        motion.step()
        if args.retina and args.motion == "dynamics":
            keep_on_retina()
        train_seconds += time.perf_counter() - step_start  # learning + rewiring + physics, not saving or testing
        train_images += len(rows)
        steps += 1
        if record_every > 1:
            collect_collisions((steps - 1) % record_every)
        epoch_end = args.dataset and steps % steps_per_epoch == 0
        if epoch_end and args.turnover and trainer and args.motion == "dynamics":
            turnover()
        if epoch_end and args.sleep and trainer:  # sleep: learned synapses scaled down (Tononi & Cirelli 2006)
            net.weights = net.weights.detach() * (1.0 - args.sleep)
        if steps % record_every == 0 or steps == total_steps or epoch_end:  # each epoch's end is always a frame
            grown.append(grown_now)
            pruned.append(pruned_now)
            grown_now = pruned_now = 0
            # save before evaluating: the saved firing is this step's pass on the training batch
            save_frame(rows, p, epoch + 1 / steps_per_epoch if args.dataset else steps)
            frame = recorder.frames - 1
            if val_x is not None and (steps == total_steps or epoch_end):
                evaluate(frame)
            elif val_x is not None and frame % args.eval_every == 0:
                evaluate(frame, full=False)
            if args.final and epoch_end:  # keep the best version; slow down, then stop, once it stops improving
                epochs_done += 1
                if val_accs[-1] > best_acc:
                    best_acc, best_epoch, stall = val_accs[-1], epochs_done, 0
                    best_model = copy.deepcopy(trainer.model)
                else:
                    stall += 1
                    if stall % args.plateau == 0:
                        trainer.lr *= 0.5
                    stopped = stall >= args.patience
    if trainer and isinstance(trainer.model, RealisticModel):
        recorder.meta["neurons"] = {
            "model": "adaptive integrate-and-fire", "window_ms": trainer.model.ticks,
            "inhibitory": (trainer.model.sign < 0).nonzero().flatten().tolist(),
            "v_rest": V_REST, "v_reset": V_RESET, "v_peak": V_PEAK,
        }
    if rewiring:
        recorder.meta["rewiring"] = {"density": args.density, "growth_rate": args.growth, "prune": not args.no_prune,
                                     "grown": grown, "pruned": pruned}
    if trainer:
        recorder.meta["training"] = {
            "neuron": args.neuron, "learning_rate": args.lr, "optimizer": args.optimizer,
            "loss_kind": args.loss, "activity": args.activity, "max_rate": args.max_rate,
            "lr_decay": args.lr_decay, "slope": args.slope, "readout_scale": args.readout_scale,
            "ticks": trainer.model.ticks, "falloff_scale": trainer.model.falloff_scale,
            "label": None if args.dataset else int(labels[args.image]),
            "data": args.data, "norm": args.norm,
            "dataset": None if not args.dataset else {
                "images": pool, "batch": args.batch, "epochs": args.epochs, "steps_per_epoch": steps_per_epoch,
                "record_every": record_every, "epoch": epochs},
            "loss": losses, "accuracy": accuracies, "confidence": confidences, "probs": probs,
            "grad_norm": grad_norms, "weight_norm": weight_norms,
            "train_seconds": round(train_seconds, 2), "train_images": train_images,
            "final": final_test(best_model, best_acc, best_epoch, epochs_done) if args.final else None,
            "validation": None if val_x is None else {
                "size": holdout, "images": val_images, "frames": val_frames, "loss": val_losses, "accuracy": val_accs,
                "synops_per_image": val_synops, "confusion": val_confusion, "ms_per_image": val_ms},
        }
    recorder.close()
    if args.save_model:
        save_model(args.save_model, net, trainer.model if trainer else None, args,
                   val_accs[-1] if trainer and val_accs else None)
    print(
        f"{net.num_nodes} nodes, {net.num_edges} connections, {recorder.frames} frames ({steps} learning steps) "
        f"-> runs/{name} in {time.perf_counter() - start:.2f}s"
    )
    print(f"seed {args.seed}")
    if args.motion == "dynamics":
        print(f"{motion.total_collisions} collisions, {motion.total_new_connections} new connections")
    if rewiring:
        print(f"rewiring: {rewiring.total_grown} grown, {rewiring.total_pruned} pruned, {net.num_edges} connections now")
    if trainer:
        print(f"training loss {losses[0]:.3f} -> {losses[-1]:.3f}, accuracy {accuracies[0]:.0%} -> {accuracies[-1]:.0%}")
        if val_accs:
            print(f"held-out ({holdout} images) accuracy {val_accs[0]:.0%} -> {val_accs[-1]:.0%}, "
                  f"loss {val_losses[0]:.3f} -> {val_losses[-1]:.3f}")
        if getattr(trainer.model, "learn_width", False):
            w = (args.receptive * torch.exp(trainer.model.log_width)).numpy()
            print(f"field widths (pixels): median {np.median(w):.1f}, range {w.min():.1f} - {w.max():.1f}")

if __name__ == "__main__":
    main()
