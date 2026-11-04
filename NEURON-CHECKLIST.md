# What real neurons and brains do, and what SPARC does (2026-11-03)

Owner's question: list everything a physical neuron and a physical brain go through, check each against SPARC,
and find what the simulation is missing. ✅ = in SPARC, 🟡 = partly / as an option, ❌ = missing.

## 1. A single neuron's electrical life

| # | What real neurons do | SPARC | How (or what's missing) |
|---|---|---|---|
| 1 | Resting voltage held by ion pumps (about -70 mV) | ✅ | V_REST -70 mV |
| 2 | Add up inputs over time (temporal summation) | ✅ | synaptic current + membrane |
| 3 | Leak back toward rest | ✅ | TAU_MEM 20 ms |
| 4 | All-or-none spike at a threshold | ✅ | per-neuron learned threshold |
| 5 | Refractory period (absolute, then relative) | ✅ | 2 ms hold, then after-dip and raised threshold |
| 6 | After-hyperpolarisation (dip below rest) | ✅ | V_RESET -75 mV |
| 7 | Spike-frequency adaptation | ✅ | ALIF adaptation, TAU_ADAPT 100 ms |
| 8 | Different cell types (regular, bursting, fast-spiking interneurons) | ❌ | one neuron type for all |
| 9 | Dendrites compute: where a synapse lands matters, dendritic spikes | ❌ | point neurons: every input lands at the cell body |
| 10 | Noise: random channel openings, synapses failing 50-90% of the time | ❌ | fully deterministic |
| 11 | Spontaneous background firing | ❌ | silent without input |
| 12 | Electrical synapses (gap junctions) | ❌ | chemical synapses only |
| 13 | Conduction delay along the axon | 🟡 | built in, but set to light speed in dev-9 onward (no effect) |
| 14 | Myelination: speed changes with use | ❌ | one speed for all |

## 2. Synapses and learning

| # | What real synapses do | SPARC | How (or what's missing) |
|---|---|---|---|
| 15 | Excitatory or inhibitory for life (Dale's law, about 80/20) | ✅ | fixed sign per neuron |
| 16 | Current that fades after each spike | ✅ | one time constant (5 ms) |
| 17 | Several receptor types: fast AMPA, slow NMDA (needs coincidence), GABA-A/B | ❌ | one generic synapse |
| 18 | Short-term plasticity: synapses tire or build up over milliseconds | ❌ | |
| 19 | Long-term learning by LOCAL rules: fire together, wire together (Hebbian, STDP) | ❌ | backpropagation (an exact global error) instead |
| 20 | Neuromodulators: dopamine (reward), acetylcholine (attention) gate learning | ❌ | |
| 21 | Homeostasis: neurons keep their firing rate in range (synaptic scaling) | 🟡 | activity penalty option; thresholds learned by backprop |
| 22 | Intrinsic plasticity: excitability changes with use | 🟡 | learned biases and thresholds (by backprop) |
| 23 | Consolidation: important synapses locked in | 🟡 | strongest half locked once old (settle) |

## 3. Growth and structure

| # | What real neurons and brains do | SPARC | How (or what's missing) |
|---|---|---|---|
| 24 | Neurons are born (neurogenesis) | ❌ | fixed neuron count |
| 25 | About half of neurons die during development (unused ones) | ❌ | none die |
| 26 | Cell bodies migrate during development, then settle | ✅ | movement + critical period (settle) |
| 27 | Axon tips (growth cones) follow chemical trails to targets | ❌ | no chemicals in the space; growth follows the error instead |
| 28 | Dendrite trees branch and set how much each neuron can reach | 🟡 | receptive fields with learned widths (first layer only) |
| 29 | New synapses form where activity meets | 🟡 | growth by firing rate, guided by the error |
| 30 | Unused synapses are pruned | ✅ | use it or lose it / weakest pruned |
| 31 | Critical periods: the wiring is plastic early, then stabilises | ✅ | settle |
| 32 | Topographic maps: neighbours handle neighbouring inputs | ✅ | receptive fields on the retina (dev-11 on) |
| 33 | Wiring is scarce and costly (about 10,000 links out of 86 billion neurons) | ❌ | no budget: any neuron can reach almost any other |
| 34 | Mostly local wiring, a few long-range links | 🟡 | distance-based starting wiring; local-wiring option |
| 35 | Recurrent and feedback (top-down) connections | 🟡 | lateral option (off); no feedback |
| 36 | Layers and columns (cortex has 6 layers) | 🟡 | 2 layers + output |

## 4. The physical body

| # | What physically happens | SPARC | How (or what's missing) |
|---|---|---|---|
| 37 | Cells take up space and can't overlap | ✅ | spheres with exact collisions |
| 38 | Bigger cells are heavier, harder to move | ✅ | mass and radius |
| 39 | Tissue is viscous: movement is damped | ✅ | drag |
| 40 | The skull bounds the brain | ✅ | box walls that bounce (and the image edge, dev-11) |
| 41 | Axons pull on tissue (tension shapes the brain, even its folds) | 🟡 | connection pulls exist, off in learned movement |
| 42 | Glia: astrocytes tune synapses, oligodendrocytes make myelin, microglia prune | ❌ | |
| 43 | Energy: every spike and synapse costs ATP, so brains fire sparsely | ❌ | no energy budget (only the activity-penalty option) |
| 44 | Chemicals diffuse through space: growth factors, neuromodulators, nitric oxide | ❌ | no chemical fields: space carries no signals |
| 45 | Blood supply limits where activity can be high | ❌ | |

## 5. The brain as a whole

| # | What brains do | SPARC | How (or what's missing) |
|---|---|---|---|
| 46 | Learn without an exact global error signal | ❌ | backpropagation |
| 47 | Learn continuously, one experience at a time | ❌ | batches and epochs |
| 48 | Sleep and replay to consolidate | ❌ | |
| 49 | Rhythms (gamma, theta) from excitation-inhibition loops | ❌ | needs recurrence |
| 50 | Retina preprocesses: centre-surround cells | ❌ | fields are plain blobs |

## Count
✅ 17, 🟡 12, ❌ 21 of 50.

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
