"""Lifelike neurons: an adaptive leaky integrate-and-fire (ALIF) model with real-neuron behaviour.

One tick = 1 ms. Each neuron, each tick:
  * Conduction delay: a spike reaches each target 1 + round(distance / CONDUCTION_SPEED) ms after it
    was fired (capped at MAX_DELAY), so far-away neurons hear it later. Delays follow the current
    positions, so the physics changes the timing as well as the strength.
  * Synaptic current: arriving spikes add weight x falloff(distance) x SYN_GAIN to a current that
    fades by SYN_DECAY each ms (time constant TAU_SYN).
  * Membrane: V leaks toward rest (V_REST, time constant TAU_MEM) and is pushed by the synaptic
    current plus a constant drive (its bias, and for the first layer the image):
        V <- V_REST + MEM_DECAY * (V - V_REST) + I_syn + drive
  * Threshold: each neuron's own learned threshold plus its adaptation a. Every spike raises a by
    ADAPT_STEP mV, and a decays back with time constant TAU_ADAPT, so steady input fires fast at
    first and then slows (spike-frequency adaptation).
  * Action potential: at V >= threshold the neuron fires (all or none; shown as V_PEAK), then V drops to
    V_RESET, below rest (the after-hyperpolarisation, "after-dip").
  * Refractory: for REFRACTORY ms after a spike the neuron is held at V_RESET and can't fire
    (absolute refractory period); the after-dip and raised threshold make it harder to fire for a
    while after that (relative refractory period).
  * Dale's law: each neuron is excitatory or inhibitory for life (about 80 / 20, like the cortex),
    and all its outgoing connections share that sign: effective weight = sign(source) x abs(weight).
    Output neurons are excitatory. The image's input weights (pixels aren't neurons) are unsigned.

The answer: the output neuron that fires most during the WINDOW ms wins (cross-entropy on counts).
Learning: surrogate gradient (fast sigmoid of (V - threshold) in units of the 15 mV threshold gap);
reset and refractory bookkeeping are kept out of the gradient, as in snnTorch. Learned: weights, biases,
input weights and each neuron's base threshold.
"""

import math
import os

import numpy as np
import torch

from .model import FALLOFF_SCALE, falloff
from .network import MNIST_PIXELS, Network, _axis_positions, init_bounds
from .spiking import spike_fn

WINDOW = 60  # ms (ticks) per look at the image
V_REST = -70.0
V_RESET = -75.0  # after-hyperpolarisation
V_PEAK = 30.0  # shown on the tick a neuron fires
THRESHOLD = -55.0  # starting base threshold
THRESHOLD_RANGE = (-65.0, -40.0)  # learned thresholds stay in a believable range
TAU_MEM = 20.0
TAU_SYN = 5.0
TAU_ADAPT = 100.0
ADAPT_STEP = 2.0  # mV the threshold rises per spike
REFRACTORY = 2  # ms
CONDUCTION_SPEED = 100.0  # space units per ms
MAX_DELAY = 20  # ms
SYN_GAIN = 15.0  # mV of synaptic current per unit of effective weight per spike (calibrated: 10-50 Hz)
DRIVE_GAIN = 150.0  # steady mV above rest per unit of constant drive (bias, image), before leak
INHIBITORY_FRACTION = 0.2
TARGET_RATE = 0.02  # local learning's homeostasis: spikes per ms each neuron settles toward (20 Hz)
SILENT = 1000.0  # local learning: the answer neurons' threshold (never reached: they integrate, never fire)
MYELIN_RATE = 0.05  # myelin added per step per spike/ms of the sender (activity-dependent myelination)
MYELIN_MAX = 10.0  # fully myelinated: 10x the bare speed
ATP_SPIKE = 3.84e8  # ATP per action potential (Attwell & Laughlin 2001)
ATP_SYNAPSE = 1.64e5  # ATP per vesicle released: receptor currents + recycling (Attwell & Laughlin 2001)
HOMEOSTASIS = 0.5  # bias change per step per spike/ms off target (a unit of bias is about 60 mV of drive at gain 0.4)
VOLTAGE_SCALE = 5.0  # voltage readout: average charge (0 = rest, 1 = threshold) x this = the answer's score

MEM_DECAY = math.exp(-1 / TAU_MEM)
SYN_DECAY = math.exp(-1 / TAU_SYN)
ADAPT_DECAY = math.exp(-1 / TAU_ADAPT)
GAP = THRESHOLD - V_REST  # 15 mV: the surrogate gradient's unit


def centre_surround(x: torch.Tensor) -> torch.Tensor:
    """Retinal ganglion cells: each pixel becomes centre minus surround, a difference of Gaussians (sigma 1 and 2
    pixels, equal volume), so edges and spots stand out and flat areas fade (Rodieck 1965; Enroth-Cugell & Robson
    1966)."""
    side = int(round(math.sqrt(x.shape[1])))
    r = torch.arange(-4, 5, dtype=torch.float32)
    d2 = r[:, None] ** 2 + r[None, :] ** 2
    kernel = torch.exp(-d2 / 2) / (2 * math.pi) - torch.exp(-d2 / 8) / (8 * math.pi)
    img = x.reshape(-1, 1, side, side).float()
    out = torch.nn.functional.conv2d(img, kernel[None, None], padding=4)
    return (out.reshape(x.shape[0], -1) * 4.0).to(x.dtype)  # x4: the same overall contrast as the raw image


def conduction_delays(net: Network, speed: float = CONDUCTION_SPEED) -> torch.Tensor:
    """(E,) ms for a spike to travel each connection: 1 + round(distance / speed), at most MAX_DELAY."""
    length = (net.positions[net.edge_dst] - net.positions[net.edge_src]).norm(dim=1).detach()
    return (1 + torch.round(length / speed)).long().clamp(1, MAX_DELAY)



def tick(v, i_syn, incoming, adapt, refractory, drive, threshold, reset_v, peak_v, refractory_full, outputs,
          read_voltage: bool, trace: bool = True):
    """One ms for every neuron: synaptic current, leak, refractory hold, spike, after-dip, threshold adaptation.
    Returns the new state, the spikes, what the viewer shows (charge, voltage: the batch's first image only, the
    one the viewer plays; None when trace is off, which saves time on steps nobody records) and the answer
    neurons' charge."""
    i_syn = SYN_DECAY * i_syn + incoming
    resting = refractory > 0
    v_next = V_REST + MEM_DECAY * (v - V_REST) + i_syn + drive
    v = torch.where(resting, reset_v, v_next)
    level = threshold + adapt
    # voltage readout: how close each answer neuron is to firing, every tick (in the gradient)
    out_charge = (v[:, outputs] - V_REST) / GAP if read_voltage else None
    s = spike_fn((v - level) / GAP) * (~resting).to(v.dtype)
    fired = s.detach() > 0
    charge = shown = None
    if trace:
        charge = ((v[:1] - V_REST) / (level[:1] - V_REST)).clamp(0, 1).detach()
        shown = torch.where(fired[:1], peak_v[:1], v[:1]).detach()
    # after a spike: after-dip, refractory period, threshold adapts (all outside the gradient)
    v = torch.where(fired, reset_v, v)
    refractory = torch.where(fired, refractory_full, (refractory - 1).clamp_min(0))
    adapt = ADAPT_DECAY * adapt + ADAPT_STEP * s.detach()
    return v, i_syn, adapt, refractory, s, charge, shown, out_charge

class RealisticModel:
    # (ticks, batch, N) spikes of the latest look. The compiled engine keeps them as (batch, ticks, N); turning them
    # round cost a measurable share of every learning step, and most steps only need the firing rate, so it's done
    # only when someone reads this
    @property
    def last_spikes(self):
        if getattr(self, "_last_spikes", None) is None and getattr(self, "_spikes_btn", None) is not None:
            self._last_spikes = torch.from_numpy(np.ascontiguousarray(self._spikes_btn.transpose(1, 0, 2)))
        return getattr(self, "_last_spikes", None)

    @last_spikes.setter
    def last_spikes(self, value):
        self._last_spikes = value
        self._spikes_btn = None

    def firing_rate(self) -> torch.Tensor:
        """(N,) spikes per tick in the latest look, averaged over every image (the counts are whole numbers, so this
        is exactly the mean over last_spikes, without turning them round)."""
        if getattr(self, "_spikes_btn", None) is not None:
            b, t, _ = self._spikes_btn.shape
            return torch.from_numpy(self._count.sum(axis=0)) / (b * t)  # the engine's spike counts
        return self.last_spikes.float().mean(dim=(0, 1))

    def __init__(self, net: Network, input_size: int = MNIST_PIXELS, window: int = WINDOW,
                 falloff_scale: float | None = FALLOFF_SCALE, seed: int = 0, dale: bool = True,
                 gain: float = 1.0, readout: str = "spikes", conduction_speed: float = CONDUCTION_SPEED,
                 receptive: float = 0.0, learn_width: bool = False, local_wiring: float = 0.0,
                 fixed_wiring: bool = False, wiring_rate: float = 1.0, fixed_input: bool = False,
                 local_learning: bool = False, ion_channels: bool = False, channel_options: dict | None = None):
        self.net = net
        # experiments: gain scales every signal (synaptic and drive: higher firing rates); readout "voltage" reads the
        # answer from how charged each answer neuron gets on average instead of its spike count; conduction_speed sets
        # how fast spikes travel (myelination: faster means shorter delays)
        self.gain = gain
        self.readout = readout
        self.conduction_speed = conduction_speed
        self.edgewise = False  # route spikes connection by connection (the original, slower way; tests compare)
        self.fast = True  # run the whole look compiled (fastspike); False: the PyTorch tick loop below (tests compare)
        self.ticks = window
        self.falloff_scale = falloff_scale
        self.first = torch.nonzero(net.node_layer == 0).flatten()
        self.outputs = torch.nonzero(net.pinned).flatten()
        if len(self.outputs) == 0:
            self.outputs = torch.nonzero(net.node_layer == net.node_layer.max()).flatten()
        gen = torch.Generator().manual_seed(seed + 2)
        bound = init_bounds(torch.tensor(input_size))
        self.w_in = (torch.rand(input_size, len(self.first), generator=gen) * 2 - 1) * bound
        # receptive fields (SPARC-dev-11, owner: "what do neurons do in real life"): the image lies on the left wall like
        # a retina and each first-layer neuron sees only the pixels near it (Gaussian, `receptive` pixels wide), so
        # where a neuron moves decides what it looks at, and the error can steer it there. 0: every pixel, everywhere
        self.receptive = receptive
        # learned widths: each neuron grows or narrows its own field (as real ones vary: small at the fovea, wide in
        # the periphery), from `receptive` pixels to between 1 pixel and the whole image
        self.learn_width = learn_width and receptive > 0
        self.log_width = torch.zeros(len(self.first))
        # local wiring (2026-11-03): a second-layer neuron hears first-layer neurons near it (Gaussian in y and z,
        # `local_wiring` pixels wide, like V1 -> V2), so where neurons sit decides who talks to whom
        self.local_wiring = local_wiring
        # fixed wiring (2026-11-03): layer 1 -> 2 connections aren't learned - every one has the same strength (the
        # starting average) times the distance reach above, so the only way that wiring can change is by moving
        self.fixed_wiring = fixed_wiring and local_wiring > 0
        # slow wiring (2026-11-03, the hybrid): layer 1 -> 2 weights learn at this share of the normal rate, so moving
        # leads the rewiring and the weights fine-tune (as gross wiring follows where cells grow, synapses adjust on top)
        self.wiring_rate = wiring_rate if local_wiring > 0 and not self.fixed_wiring else 1.0
        self._before = None
        # fixed input (SPARC-dev-12, owner: "I want the movement to dictate the learning"): the pixel -> first-layer
        # weights keep their random starting values; what a neuron sees changes only by moving or resizing its field
        self.fixed_input = fixed_input and receptive > 0
        # local learning with a chemical field (2026-11-03, owner: "add them"): no backpropagation. The answer neurons
        # get a teaching signal (fire more / less); every other neuron's need is passed back one synapse at a time
        # (like the growth factors targets release for their inputs). Each connection learns only from its own two
        # ends: sender activity x receiver need. Needy neurons release growth factor that spreads through space; neurons
        # active with them climb toward them, and receptive fields drift toward the pixels that fed them.
        # Biases keep firing near a target rate (homeostasis: intrinsic excitability); thresholds stay as they start.
        self.local_learning = local_learning
        self.node_need = None
        # ion channels (2026-11-04): Hodgkin-Huxley-type neurons (sodium, potassium, slow potassium, leak: sparc.ionchannels)
        # instead of integrate-and-fire; needs local learning (the channel engine has no backward pass)
        self.ion_channels = ion_channels
        # batch-1 physiology for ion-channel neurons (2026-11-04): interneurons, conductance synapses (AMPA, NMDA,
        # GABA-A), short-term plasticity (stp), release_p (vesicle release probability), noise (mV per sqrt ms)
        self.channel_options = dict(channel_options or {})
        if ion_channels:
            from . import ionchannels
            ionchannels.seed_noise(seed)
        if ion_channels and not local_learning:
            raise ValueError("ion channels need local learning (no backpropagation through the channel engine)")
        start = (net.node_layer[net.edge_src] == 0) & (net.node_layer[net.edge_dst] == 1)
        self.fixed_strength = float(net.weights[start].abs().mean()) if start.any() else 0.0
        if receptive > 0:
            side = int(round(math.sqrt(input_size)))
            (_, by, bz), (_, py, pz) = net.space.bounds, net.space.padding
            ys, zs = _axis_positions(side, by, py), _axis_positions(side, bz, pz)
            gy, gz = torch.meshgrid(ys.flip(0), zs, indexing="ij")  # image row 0 is the top
            self.pixel_yz = torch.stack([gy.flatten(), gz.flatten()], dim=1).float()
            self.field_width = receptive * float(ys[1] - ys[0] if side > 1 else 1.0)  # pixels -> space units
            seen = self.fields().detach().sum(dim=0)  # pixels each neuron effectively sees: start weights to match
            self.w_in = (torch.rand(input_size, len(self.first), generator=gen) * 2 - 1) / seen.sqrt()
        self.threshold = torch.full((net.num_nodes,), THRESHOLD)
        if self.local_learning:
            self.threshold[self.outputs] = SILENT  # answer neurons integrate, never fire
        # Dale's law: +1 excitatory, -1 inhibitory, fixed for life (outputs excitatory)
        self.sign = torch.ones(net.num_nodes)
        if dale:
            inhibitory = torch.rand(net.num_nodes, generator=gen) < INHIBITORY_FRACTION
            self.sign[inhibitory & ~net.pinned] = -1.0
        self.dale = dale
        self.trace = True  # keep what the viewer shows (charge, voltage); run.py turns it off on unrecorded steps
        self.last_spikes = None  # (ticks, batch, N)
        self._spikes_btn = None  # the compiled engine's own (batch, ticks, N) record, turned only when read
        self.last_charge = None  # (ticks, 1, N) first image only: (V - rest) / (threshold - rest), 0..1
        self.last_voltage = None  # (ticks, 1, N) first image only: mV, V_PEAK on spike ticks

    def fields(self) -> torch.Tensor:
        """(pixels, first-layer neurons): how strongly each neuron sees each pixel, from where it is now."""
        yz = self.net.positions[self.first][:, 1:]
        if not getattr(self, "learn_positions", False):
            yz = yz.detach()
        d2 = ((self.pixel_yz[:, None, :] - yz[None, :, :]) ** 2).sum(dim=2)
        width = self.field_width * torch.exp(self.log_width) if self.learn_width else self.field_width
        return torch.exp(-d2 / (2 * width ** 2))

    def effective_weights(self) -> torch.Tensor:
        net = self.net
        length = (net.positions[net.edge_dst] - net.positions[net.edge_src]).norm(dim=1)
        if not getattr(self, "learn_positions", False):  # learned movement: the error reaches the positions
            length = length.detach()
        w = net.weights.abs() * self.sign[net.edge_src] if self.dale else net.weights
        w = w * falloff(length, self.falloff_scale)
        if self.wiring_rate != 1.0:  # each step's change to these weights is scaled back after the update
            self._before = net.weights.detach().clone()
        if self.local_wiring > 0:
            self.local_edges = (net.node_layer[net.edge_src] == 0) & (net.node_layer[net.edge_dst] == 1)  # rewiring
            yz = net.positions[:, 1:]
            if not getattr(self, "learn_positions", False):
                yz = yz.detach()
            d2 = ((yz[net.edge_dst] - yz[net.edge_src]) ** 2).sum(dim=1)
            pixel = self.field_width / self.receptive if self.receptive > 0 else 1.0
            reach = torch.exp(-d2 / (2 * (self.local_wiring * pixel) ** 2))
            if self.fixed_wiring:
                fixed = self.fixed_strength * (self.sign[net.edge_src] if self.dale else 1.0)
                w = torch.where(self.local_edges, fixed * reach, w)
            else:
                w = w * torch.where(self.local_edges, reach, torch.ones_like(reach))
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, input_size) pixels 0..1. Returns spike counts per output (batch, outputs)."""
        net = self.net
        batch, n = x.shape[0], net.num_nodes
        dtype = x.dtype
        drive = torch.zeros(batch, n, dtype=dtype)
        w_in = self.w_in * self.fields() if self.receptive > 0 else self.w_in
        if self.channel_options.get("centre_surround", False):
            x = centre_surround(x)
        drive[:, self.first] = x @ w_in.to(dtype)
        drive = (drive + net.biases.to(dtype)) * DRIVE_GAIN * self.gain * (1 - MEM_DECAY)  # mV per ms
        eff = (self.effective_weights() * SYN_GAIN * self.gain).to(dtype)
        delay = conduction_delays(net, self.conduction_speed)
        if self.channel_options.get("myelination", False):  # well-used connections conduct faster
            speed = self.conduction_speed * self._myelin()
            length = (net.positions[net.edge_dst] - net.positions[net.edge_src]).norm(dim=1).detach()
            delay = (1 + torch.round(length / speed)).long().clamp(1, MAX_DELAY)
        threshold = self.threshold.to(dtype)
        src, dst = net.edge_src, net.edge_dst
        if self.ion_channels:
            return self._channel_forward(drive, eff, delay, src, dst)
        if self.fast and not self.edgewise:
            return self._fast_forward(drive, eff, threshold, delay, src, dst)
        # Spikes reach each target (its connection's delay) ms later. Connections with the same delay are gathered
        # into one N x N matrix, so the current arriving each tick is a few matrix multiplies (fast both ways);
        # edgewise (for tests) routes every connection one by one instead, the original way
        groups = []
        if not self.edgewise:
            for d in delay.unique().tolist():
                m = delay == d
                groups.append((d, torch.zeros(n, n, dtype=dtype).index_put((src[m], dst[m]), eff[m], accumulate=True)))
        reset_v = torch.full((batch, n), V_RESET, dtype=dtype)  # made once, not every tick
        peak_v = torch.full((batch, n), V_PEAK, dtype=dtype)
        refractory_full = torch.full((batch, n), REFRACTORY, dtype=torch.long)

        v = torch.full((batch, n), V_REST, dtype=dtype)
        i_syn = torch.zeros(batch, n, dtype=dtype)
        adapt = torch.zeros(batch, n, dtype=dtype)
        refractory = torch.zeros(batch, n, dtype=torch.long)
        history = [torch.zeros(batch, n, dtype=dtype) for _ in range(MAX_DELAY + 1)]  # history[-d] = d ms ago
        spikes, charge, voltage = [], [], []
        out_charge = []
        for _ in range(self.ticks):
            # spikes arriving now, each from (its connection's delay) ms ago
            if self.edgewise:
                past = torch.stack(history[-MAX_DELAY:])  # (MAX_DELAY, batch, n); index MAX_DELAY - d = d ms ago
                arriving = past[MAX_DELAY - delay, :, src].transpose(0, 1)  # (batch, E)
                incoming = torch.zeros_like(i_syn).index_add(1, dst, arriving * eff)
            else:
                incoming = torch.zeros_like(i_syn)
                for d, w in groups:
                    incoming = incoming + history[-d] @ w
            v, i_syn, adapt, refractory, s, c, shown, oc = tick(
                v, i_syn, incoming, adapt, refractory, drive, threshold, reset_v, peak_v, refractory_full,
                self.outputs, self.readout == "voltage", self.trace)
            if oc is not None:
                out_charge.append(oc)
            if self.trace:
                charge.append(c)
                voltage.append(shown)
            history.append(s)
            history.pop(0)
            spikes.append(s)
        spikes = torch.stack(spikes)
        self.rates = spikes.mean(dim=0)  # (batch, N) spikes per tick, still in the gradient (for the activity rule)
        self.last_spikes = spikes.detach()
        self.last_charge = torch.stack(charge) if self.trace else None
        self.last_voltage = torch.stack(voltage) if self.trace else None
        if self.readout == "voltage":
            return VOLTAGE_SCALE * torch.stack(out_charge).mean(dim=0)
        return spikes.sum(dim=0)[:, self.outputs]

    def _gap_junctions(self):
        """(ptr, neighbours, g) for gap junctions between inhibitory neurons closer than GAP_REACH (both ways), from
        where they are now; nothing unless channel_options["gap_junctions"]."""
        from . import ionchannels
        n = self.net.num_nodes
        if not self.channel_options.get("gap_junctions", False):
            return np.zeros(n + 1, dtype=np.int64), np.zeros(0, dtype=np.int64), 0.0
        cells = np.flatnonzero(((self.sign < 0) & ~self.net.pinned).numpy())
        pos = self.net.positions.detach().numpy()[cells]
        d = np.linalg.norm(pos[:, None] - pos[None], axis=2)
        nbrs = [[] for _ in range(n)]
        for a, b in zip(*np.nonzero((d < ionchannels.GAP_REACH) & (d > 0))):
            nbrs[cells[a]].append(cells[b])
        ptr = np.zeros(n + 1, dtype=np.int64)
        ptr[1:] = np.cumsum([len(x) for x in nbrs])
        flat = np.array([j for x in nbrs for j in x], dtype=np.int64)
        return ptr, flat, ionchannels.G_GAP

    def _channel_forward(self, drive, eff, delay, src, dst):
        """One look with ion-channel neurons (sparc.ionchannels), no gradient: local learning reads the counts and
        voltages it leaves."""
        from . import ionchannels
        from .fastspike import by_source
        n = self.net.num_nodes
        is_out = np.full(n, -1, dtype=np.int64)
        is_out[self.outputs.numpy()] = np.arange(len(self.outputs))
        d = np.ascontiguousarray(drive.detach().double().numpy())
        delay = delay.numpy().astype(np.int64)
        ptr, o_dst, o_delay, o_eff, _ = by_source(src.numpy().astype(np.int64), dst.numpy().astype(np.int64), delay,
                                                  eff.detach().double().numpy(), n)
        spikes, xs, out, count, charge, shown = ionchannels.forward_hh(
            d, ptr, o_dst, o_delay, o_eff, int(delay.max()) if len(delay) else 0, is_out, len(self.outputs), self.ticks,
            VOLTAGE_SCALE, MEM_DECAY, SYN_DECAY, V_REST, GAP, THRESHOLD, ionchannels.INPUT_GAIN,
            (self.sign < 0).numpy(), self.channel_options.get("interneurons", False),
            self.channel_options.get("conductance", False), self.channel_options.get("stp", False),
            float(self.channel_options.get("release_p", 1.0)), int(self.channel_options.get("release_sites", 0)),
            float(self.channel_options.get("noise", 0.0)),
            self.channel_options.get("dendrites", False), *self._gap_junctions(),
            bool(self.channel_options.get("gate_table", False)))
        self._count, self._xs, self._spikes_btn, self._last_spikes = count, xs, spikes, None
        self.rates = torch.from_numpy(count / self.ticks).float()
        self.last_charge = torch.from_numpy(charge).float()[:, None] if self.trace else None
        self.last_voltage = torch.from_numpy(shown).float()[:, None] if self.trace else None
        return torch.from_numpy(out).float()

    def _fast_forward(self, drive, eff, threshold, delay, src, dst):
        """The same look, compiled (fastspike.FastLook): one routine for every tick forward and one back."""
        from . import spiking
        from .fastspike import FastLook
        n = self.net.num_nodes
        is_out = np.full(n, -1, dtype=np.int64)
        is_out[self.outputs.numpy()] = np.arange(len(self.outputs))
        out, rates = FastLook.apply(drive, eff, threshold, src.numpy().astype(np.int64), dst.numpy().astype(np.int64),
                                    delay.numpy().astype(np.int64), is_out, len(self.outputs), self.ticks,
                                    self.readout == "voltage", float(spiking.SLOPE))
        spikes, count, charge, shown = FastLook.last
        self._xs = FastLook.xs
        self._count = count
        self.rates = rates  # (batch, N) spikes per tick, in the gradient (for the activity rule)
        self._spikes_btn = spikes
        self._last_spikes = None
        self.last_charge = torch.from_numpy(charge)[:, None] if self.trace else None
        self.last_voltage = torch.from_numpy(shown)[:, None] if self.trace else None
        return out

    def local_loss(self, x: torch.Tensor, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """A stand-in loss whose gradient is the local rule: for every connection -(sender rate x receiver need), for
        every position and field width the pull of the growth-factor field. Rates and needs carry no gradient, so no
        error travels through the network: each update uses only what its own two ends know."""
        net = self.net
        n_out = len(self.outputs)
        rates = torch.from_numpy(self._count).float() / self.ticks  # (batch, N) spikes per ms, no gradient
        teach = torch.nn.functional.one_hot(labels, n_out).float() - torch.softmax(logits.detach().float(), dim=1)
        eff = self.effective_weights()  # gradient into the readout weights and (through distance) the positions
        need = torch.zeros_like(rates)
        need[:, self.outputs] = teach
        src, dst = net.edge_src, net.edge_dst
        layer = net.node_layer
        top = int(layer.max())
        # depolarisation gate (like NMDA receptors): a neuron's synapses only change while it sits near its firing point,
        # not while silent far below it; each neuron knows its own voltage, so this stays local
        from . import spiking
        gate = torch.from_numpy((1.0 / (1.0 + spiking.SLOPE * np.abs(self._xs)) ** 2).mean(axis=1)).float()
        with torch.no_grad():  # the need passed back, one synapse at a time (retrograde growth factor)
            e = eff.detach()
            for l in range(top - 1, -1, -1):
                pick = (layer[src] == l) & (layer[dst] > l)  # from every layer above (shortcuts too)
                back = torch.zeros_like(need).index_add_(1, src[pick], need[:, dst[pick]] * e[pick])
                here = layer == l
                need[:, here] = back[:, here] * gate[:, here]
                # sliding baseline (as in the BCM rule): homeostasis sets each neuron's average level, so learning
                # follows only its deviations from it; without this the fields drift toward wherever input is
                # biggest (the image's busy centre) and the network decays
                need[:, here] -= need[:, here].mean(dim=0, keepdim=True)
        z = torch.zeros_like(rates).index_add(1, dst, rates[:, src] * eff)  # each receiver's input from senders
        w_in = self.w_in * self.fields() if self.receptive > 0 else self.w_in
        z_first = x.float() @ w_in.float()  # first layer: input from its receptive field (fields move and resize)
        self.node_need = need.abs().mean(dim=0)  # guided growth reads where the need is
        return -((need * z).sum(dim=1).mean() + (need[:, self.first] * z_first).sum(dim=1).mean())

    def parameters(self):
        if self.local_learning:  # biases fixed, thresholds by homeostasis (after_step), the rest by the local rule
            return [self.net.weights, self.log_width] if self.learn_width else [self.net.weights]
        params = [self.net.weights, self.net.biases, self.threshold] if self.fixed_input else \
            [self.net.weights, self.net.biases, self.w_in, self.threshold]
        return [*params, self.log_width] if self.learn_width else params

    def _myelin(self) -> torch.Tensor:
        """(E,) each connection's myelin: its conduction speed x this, 1 (bare) .. MYELIN_MAX, by connection id."""
        from .plasticity import ByUid
        if not hasattr(self, "myelin"):
            self.myelin = ByUid(1.0, np.float64)
        return torch.from_numpy(self.myelin[self.net.uids().numpy()]).float()

    def energy_per_image(self) -> float:
        """ATP per image (Attwell & Laughlin 2001 scale): ATP_SPIKE per spike plus ATP_SYNAPSE per synaptic event."""
        if getattr(self, "_count", None) is None:
            return 0.0
        fan_out = np.bincount(self.net.edge_src.numpy(), minlength=self.net.num_nodes)
        spikes = self._count.mean(axis=0)
        return float(ATP_SPIKE * spikes.sum() + ATP_SYNAPSE * (spikes * fan_out).sum())

    def after_step(self):
        if self.channel_options.get("myelination", False) and getattr(self, "_count", None) is not None:
            rate = self._count.mean(axis=0) / self.ticks  # oligodendrocytes wrap the axons that fire
            uids = self.net.uids().numpy()
            grown = self.myelin[uids] + MYELIN_RATE * rate[self.net.edge_src.numpy()]
            self.myelin[uids] = np.minimum(grown, MYELIN_MAX)
        budget = self.channel_options.get("energy_budget", 0.0)
        if budget and self.local_learning:  # over the energy budget: every neuron aims to fire less
            self.target_rate = TARGET_RATE * min(1.0, budget / max(self.energy_per_image(), 1.0))
        if self.local_learning and getattr(self, "_count", None) is not None:  # homeostasis: about 20 spikes a second
            # through each neuron's resting drive (its bias: intrinsic excitability), which has no floor to hit
            rate = torch.from_numpy(self._count.mean(axis=0)).float() / self.ticks
            target = getattr(self, "target_rate", TARGET_RATE) * getattr(self, "target_scale", 1.0)  # energy, blood
            step = HOMEOSTASIS * (target - rate)
            step[self.outputs] = 0.0
            self.net.biases = self.net.biases.detach() + step
        self.threshold = self.threshold.detach().clamp(*THRESHOLD_RANGE)
        if self.local_learning:  # the answer neurons only integrate (never fire), so more input always means a
            self.threshold[self.outputs] = SILENT  # higher answer: what the local rule assumes
        net = self.net
        if self._before is not None and len(self._before) == len(net.weights):
            local = (net.node_layer[net.edge_src] == 0) & (net.node_layer[net.edge_dst] == 1)
            w = net.weights.detach()
            net.weights = torch.where(local, self._before + self.wiring_rate * (w - self._before), w)
        self._before = None
        if self.learn_width:  # between 1 pixel and the whole image
            side = math.sqrt(len(self.pixel_yz))
            self.log_width = self.log_width.detach().clamp(math.log(1 / self.receptive), math.log(side / self.receptive))
