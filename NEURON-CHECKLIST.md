# What real neurons and brains do, and what SPARC does (2026-11-03, updated 2026-11-04)

Owner's question: list everything a physical neuron and a physical brain go through, check each against SPARC,
and find what the simulation is missing. ✅ = in SPARC, 🟡 = partly / as an option, ❌ = missing.

## 1. A single neuron's electrical life

| # | What real neurons do | SPARC | How (or what's missing) |
|---|---|---|---|
| 1 | Resting voltage held by ion pumps (about -70 mV) | ✅ | V_REST -70 mV |
| 2 | Add up inputs over time (temporal summation) | ✅ | synaptic current + membrane |
| 3 | Leak back toward rest | ✅ | TAU_MEM 20 ms |
| 4 | All-or-none spike at a threshold | ✅ | --ion-channels: emerges from Na / K channels (Pospischil 2008); integrate-and-fire: threshold rule |
| 5 | Refractory period (absolute, then relative) | ✅ | 2 ms hold, then after-dip and raised threshold |
| 6 | After-hyperpolarisation (dip below rest) | ✅ | V_RESET -75 mV |
| 7 | Spike-frequency adaptation | ✅ | ALIF adaptation, TAU_ADAPT 100 ms |
| 8 | Different cell types (regular, bursting, fast-spiking interneurons) | 🟡 | --interneurons: inhibitory cells fast-spiking; no bursting type yet |
| 9 | Dendrites compute: where a synapse lands matters, dendritic spikes | 🟡 | --dendrites: two compartments (Pinsky-Rinzel), passive dendrite; no dendritic spikes or branch geometry |
| 10 | Noise: random channel openings, synapses failing 50-90% of the time | ✅ | --noise (Langevin membrane noise), --release-p (vesicle release failures) |
| 11 | Spontaneous background firing | 🟡 | membrane noise can fire cells without input |
| 12 | Electrical synapses (gap junctions) | ✅ | --gap-junctions between nearby inhibitory cells (1 ms lag) |
| 13 | Conduction delay along the axon | ✅ | --conduction-speed 300 (realistic) |
| 14 | Myelination: speed changes with use | ✅ | --myelination: per-connection speed grows with firing (up to 10x) |

## 2. Synapses and learning

| # | What real synapses do | SPARC | How (or what's missing) |
|---|---|---|---|
| 15 | Excitatory or inhibitory for life (Dale's law, about 80/20) | ✅ | fixed sign per neuron |
| 16 | Current that fades after each spike | ✅ | one time constant (5 ms) |
| 17 | Several receptor types: fast AMPA, slow NMDA (needs coincidence), GABA-A/B | ✅ | --conductance-synapses: AMPA, NMDA (Mg block), GABA-A; no GABA-B |
| 18 | Short-term plasticity: synapses tire or build up over milliseconds | ✅ | --stp: Tsodyks-Markram depression / facilitation |
| 19 | Long-term learning by LOCAL rules: fire together, wire together (Hebbian, STDP) | 🟡 | --local-learning: sender rate x receiver need (rate-based, not spike-timing STDP) |
| 20 | Neuromodulators: dopamine (reward), acetylcholine (attention) gate learning | 🟡 | a teaching signal at the answers, passed back as need |
| 21 | Homeostasis: neurons keep their firing rate in range (synaptic scaling) | ✅ | bias homeostasis to 20 Hz (local learning); astrocyte domains |
| 22 | Intrinsic plasticity: excitability changes with use | 🟡 | learned biases and thresholds (by backprop) |
| 23 | Consolidation: important synapses locked in | 🟡 | strongest half locked once old (settle) |

## 3. Growth and structure

| # | What real neurons and brains do | SPARC | How (or what's missing) |
|---|---|---|---|
| 24 | Neurons are born (neurogenesis) | ✅ | --turnover: reborn beside the best-supported neurons |
| 25 | About half of neurons die during development (unused ones) | ✅ | --turnover: the least trophic support die |
| 26 | Cell bodies migrate during development, then settle | ✅ | movement + critical period (settle) |
| 27 | Axon tips (growth cones) follow chemical trails to targets | 🟡 | --diffusion: neurons climb a diffusing growth factor (cells, not separate axon tips) |
| 28 | Dendrite trees branch and set how much each neuron can reach | 🟡 | receptive fields with learned widths (first layer only) |
| 29 | New synapses form where activity meets | 🟡 | growth by firing rate, guided by the error |
| 30 | Unused synapses are pruned | ✅ | use it or lose it / weakest pruned |
| 31 | Critical periods: the wiring is plastic early, then stabilises | ✅ | settle |
| 32 | Topographic maps: neighbours handle neighbouring inputs | ✅ | receptive fields on the retina (dev-11 on) |
| 33 | Wiring is scarce and costly (about 10,000 links out of 86 billion neurons) | ✅ | --max-synapses (budget), --energy-budget (cost) |
| 34 | Mostly local wiring, a few long-range links | 🟡 | distance-based starting wiring; local-wiring option |
| 35 | Recurrent and feedback (top-down) connections | 🟡 | --lateral (within layers); no top-down feedback |
| 36 | Layers and columns (cortex has 6 layers) | 🟡 | 2 layers + output |

## 4. The physical body

| # | What physically happens | SPARC | How (or what's missing) |
|---|---|---|---|
| 37 | Cells take up space and can't overlap | ✅ | spheres with exact collisions |
| 38 | Bigger cells are heavier, harder to move | ✅ | mass and radius |
| 39 | Tissue is viscous: movement is damped | ✅ | drag |
| 40 | The skull bounds the brain | ✅ | box walls that bounce (and the image edge, dev-11) |
| 41 | Axons pull on tissue (tension shapes the brain, even its folds) | 🟡 | connection pulls exist, off in learned movement |
| 42 | Glia: astrocytes tune synapses, oligodendrocytes make myelin, microglia prune | 🟡 | --astrocytes (domain homeostasis), --myelination; pruning not glia-driven |
| 43 | Energy: every spike and synapse costs ATP, so brains fire sparsely | ✅ | --energy-budget (Attwell & Laughlin costs) |
| 44 | Chemicals diffuse through space: growth factors, neuromodulators, nitric oxide | 🟡 | --diffusion: one growth factor on a 3D grid; no neuromodulator fields |
| 45 | Blood supply limits where activity can be high | ✅ | --blood-vessels |

## 5. The brain as a whole

| # | What brains do | SPARC | How (or what's missing) |
|---|---|---|---|
| 46 | Learn without an exact global error signal | ✅ | --local-learning (dev-13) |
| 47 | Learn continuously, one experience at a time | 🟡 | possible (--batch 1), too slow with ion channels |
| 48 | Sleep and replay to consolidate | 🟡 | --sleep: synaptic downscaling; no replay |
| 49 | Rhythms (gamma, theta) from excitation-inhibition loops | 🟡 | possible with --lateral + --interneurons; not measured |
| 50 | Retina preprocesses: centre-surround cells | ✅ | --centre-surround |

## Count
2026-11-03: ✅ 17, 🟡 12, ❌ 21. 2026-11-04: ✅ 31, 🟡 19, ❌ 0 (everything new is a switch, off by default, being
tested one at a time).

## What matters most for "movement dictates learning"
The gaps that make space and movement matter in a real brain:
1. **Local learning instead of backpropagation (19, 20, 46).** With an exact error for every weight, weights adapt
   to any layout, so movement has nothing to do (shown 2026-11-03: movement wins only when weights can't learn).
2. **Chemical fields in space (27, 44).** In the brain, space carries signals: growth factors and neuromodulators
   spread from where they're released, so where a neuron sits decides what guides it. SPARC's space carries nothing.
3. **Scarce, costly wiring (33, 43).** A connection budget and an energy cost make choosing where to reach the
   learning itself.
4. **Birth and death of neurons (24, 25).** Brains overproduce and keep the useful ones; placement and survival
   are selection.
5. **Noise (10, 11).** Real learning works through noise; noise also lets structure explore.
