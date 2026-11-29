# SPARC

**S**patial **P**hysics-driven **A**daptive-spiking **R**ewiring **C**ircuit: a spiking neural network whose
neurons are physical objects in 3D space. They have positions, mass and momentum. They are pushed by the
learning signal, collide and bounce, grow new connections to neighbours and prune unused ones, all while the
network learns to classify images.

The question SPARC asks: **can a network get better by moving its neurons, not just by changing its weights?**
Every version is measured against *the same network frozen in place*, so the benefit of movement is always
visible, including when there is none.

To watch a run in 3D, neuron by neuron and spike by spike, use the companion viewer
**[NEXUS-3D(https://github.com/maxwelldalrymple/nexus-3d)** (its own repo).

## At a glance

| | |
|---|---|
| Latest confirmed version | **SPARC-dev-13**: no backpropagation anywhere; movement and local learning rules do the learning |
| dev-13 five-set result | 66.68% average over MNIST, Fashion-MNIST, KMNIST, OrganAMNIST, CIFAR-10 (gray) vs 62.92% frozen: **+3.76**, moving better on 24 of 25 seed pairs |
| Biggest movement effect | **SPARC-dev-12**: +10.1 points over frozen, moving better on 25 of 25 seed pairs |
| Best single result | dev-13 with Hodgkin-Huxley ion-channel neurons: 87.8% MNIST vs 84.3% frozen (1 seed) |
| In progress | dev-14 candidate: move/lock cycles (86.15% vs 84.45% frozen, 1 seed); the five-set confirmation is pending |
| Against standard models | dev-10 places 8th of 12 on the official test splits of 12 data sets (76.2% average); boosted trees, forests and a small CNN lead |
| Code | Python 3.13, numpy, PyTorch (CPU), numba; about 200 tests |

## How it works

```
image pixels ──▶ receptive fields on a "retina" ──▶ spiking neurons in a 3D box ──▶ one answer neuron per class
                     (fields move to where                  │
                      the information is)                   │  each training step
                                                            ├─ forward: spikes travel neuron to neuron, tick by tick
                                                            │  (1 ms ticks, delay = distance at a set conduction speed)
                                                            ├─ learning: local rules (dev-13) or surrogate-gradient
                                                            │  backprop through the ticks (dev-1 to dev-12)
                                                            ├─ physics: each neuron is pushed by its error signal and
                                                            │  pulled by its connections; momentum, drag, collisions
                                                            ├─ rewiring: grow links toward useful neighbours, prune
                                                            │  weak ones, keep personal space
                                                            └─ record a frame for the viewer (runs/<name>/)
```

- **Neurons.** Three kinds:
  - *Lifelike* adaptive leaky integrate-and-fire, the default.
  - *Simple* threshold spiking.
  - *Ion-channel neurons* (`--ion-channels`): Hodgkin-Huxley-type Na, K and M currents (Pospischil 2008). Their
    options include synaptic release failures with release sites, short-term plasticity, membrane noise, two
    dendritic compartments, gap junctions, and fast-spiking interneurons. `docs/NEURON-CHECKLIST.md` compares
    the model with what real neurons do.
- **Space and physics.**
  - A neuron's mass is |bias|. Collisions are exact, with restitution and drag.
  - Distance sets the signal delay (light-speed conduction in dev-9 and later), not its strength.
  - Movement is *learned*: each neuron is pushed by its share of the error (`--move learned --push N`).
- **Rewiring.** Guided growth and pruning of connections; the starting wiring is 50% dense.
- **Learning.**
  - Up to dev-12: surrogate-gradient backpropagation through time, with Adam and cosine decay.
  - From dev-13: local learning only, a growth-factor field with a sliding BCM-like baseline. No gradients
    flow between layers.
- **Engines.** The compiled numba engines run the tick loop and compute spikes only from neurons that fired.
  The ion-channel engine integrates at 0.025 ms. An optional gate-rate lookup table (`--gate-table`) is 2.1x
  faster but costs about 0.9 points, so it's for exploration only.

## Install

```bash
git clone https://github.com/maxwelldalrymple/SPARC.git && cd SPARC
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests          # about 30 s
```

Tested on macOS (Apple silicon) with Python 3.13; CPU only. The PDF reports print HTML with a local Chrome or
Chromium.

## Data

SPARC trains on 28 x 28 grayscale images. One command downloads every data set and converts the parquet
mirrors:

```bash
.venv/bin/python -m sparc.prepare_data            # everything (about 1.1 GB to download; EMNIST alone is 560 MB)
.venv/bin/python -m sparc.prepare_data fashion kmnist cifar10 organamnist   # or only some
.venv/bin/python -m sparc.prepare_data --list     # what's there and where it comes from
```

Files go to `datasets/<name>/` inside the repo, or to `SPARC_DATA` if set (a `Data_sets/` folder next to the
repo also works). Files that are already there are skipped, and downloads are size-checked. The first
training run then caches each set in `data/`. Both folders are git-ignored. The default `--data mnist` is
Kaggle's *digit-recognizer* set, which needs a Kaggle account: with the `kaggle` tool set up, the script
fetches it too. Otherwise it explains the two-minute manual step.

| `--data` | Set | Source | Files expected in `datasets/` |
|---|---|---|---|
| `mnist` | MNIST digits (Kaggle digit-recognizer) | Kaggle "digit-recognizer" | `train.csv.zip`, `test.csv.zip` at the top level |
| (official) | MNIST official split, for the final benchmark | CVDF mirror of the original files | `mnist_official/*-ubyte.gz` |
| `fashion` | Fashion-MNIST | Zalando's S3 bucket (idx files) | `fashion/{train,t10k}-{images-idx3,labels-idx1}-ubyte.gz` |
| `kmnist` | Kuzushiji-MNIST | Hugging Face `tanganke/kmnist` | `kmnist/kmnist_train.npz`, `kmnist_test.npz` (converted from the parquet files) |
| `organamnist` | MedMNIST OrganA (CT, 11 organs) | Zenodo record 10519652 | `organamnist/organamnist.npz` |
| `cifar10` | CIFAR-10, gray, shrunk to 28 x 28 | Hugging Face `uoft-cs/cifar10` | `cifar10/cifar10_gray28_train.npz`, `cifar10_test.npz` |
| `emnist` | EMNIST letters | NIST `gzip.zip` | `emnist/gzip.zip` |
| `svhn` | SVHN house numbers, gray 28 x 28 | Hugging Face mirror | `svhn/svhn_gray28_train.npz`, `svhn_test.npz` |
| `octmnist`, `bloodmnist`, `dermamnist`, `organcmnist`, `pneumoniamnist` | MedMNIST | Zenodo (MedMNIST v2) | `<name>/<name>.npz` |

Each set uses the same fixed draw of 42,000 labelled images (seed 0): 40,000 to learn and 2,000 held out.
Smaller MedMNIST sets use everything they have. The final benchmark uses the official train/validation/test
splits instead. The parquet mirrors (KMNIST, CIFAR-10, SVHN) are converted by `sparc.prepare_data`. Each image goes
to grayscale with Pillow's `L` (ITU-R 601-2 luma), then to 28 x 28 with bilinear resizing when it isn't that
size already. This is exactly how the files behind every published result were made: rebuilt from the same
parquet files, all six outputs are identical, byte for byte.

## Usage

```bash
# record a run: a fresh random network learns one digit while it moves (open it in NEXUS-3D)
.venv/bin/python -m sparc.run --frames 600 --image 8 --name lifelike
# learn a whole data set (3 passes) and record it
.venv/bin/python -m sparc.run --dataset --epochs 3 --data fashion --name fashion

# a named model version from the benchmark registry (sparc/benchmark.py SPARC_FLAGS), e.g. dev-13:
F=$(.venv/bin/python -c "import sparc.benchmark as b; print(' '.join(b.SPARC_FLAGS['sparc-13']))")
.venv/bin/python -m sparc.run --dataset $F --data mnist --seed 1 --name dev13       # zsh: use ${=F}
# ... with ion-channel neurons, as in the latest experiments
.venv/bin/python -m sparc.run --dataset $F --data mnist --ion-channels --push 4 --seed 1 --name dev13-ion

# benchmark models against each other (report + raw numbers in results/benchmarks/)
.venv/bin/python -m sparc.benchmark --models sparc-13,s12-local-static,logistic,cnn --seeds 1,2,3 --data mnist --epochs 9 --lr-decay cosine --label my-check
.venv/bin/python -m sparc.benchmark_suite "my-check" results/benchmarks/*my-check*.json  # one report over several sets
.venv/bin/python -m sparc.benchmark_pdf          # newest benchmark as a PDF with charts

# the final benchmark (official splits, early stopping) and the wide comparison
.venv/bin/python -m sparc.final      # then: python -m sparc.final_report
.venv/bin/python -m sparc.wide_report

# where the time goes, and one node's physics checked by hand
.venv/bin/python -m sparc.profile_train
.venv/bin/python -m sparc.explain --run resultant --node H2 --frame 10
```

`python -m sparc.run --help` lists every switch. Each new idea is a switch that's off by default, so every
earlier version can still be run exactly.

## Repository layout

```
README.md            this file
LICENSE              MIT
SKILLS.md            how to add to the build (change protocol, recipes, checks); also .claude/skills/
requirements.txt
sparc/               the package
  run.py             build a network, train it, move it, record it (all command-line switches live here)
  network.py         neurons, positions and connections in 3D
  model.py           the spiking forward pass and learning (surrogate gradients / local rules)
  spiking.py, realistic.py, ionchannels.py   neuron models (simple, lifelike, Hodgkin-Huxley type)
  fastspike.py       compiled (numba) tick engine
  physics.py, dynamics.py, motion.py         forces, collisions, momentum, drag, learned movement
  plasticity.py      growth, pruning and personal space
  data.py            data sets (loading, the fixed 42,000-image draw, official splits)
  prepare_data.py    downloads every data set and converts the parquet mirrors
  recorder.py        writes runs/<name>/ for NEXUS-3D
  benchmark.py, benchmark_suite.py, benchmark_pdf.py, final.py, final_report.py, wide_report.py
                     benchmarks, model registry (SPARC_FLAGS) and reports
  reference.py, explain.py, profile_train.py   checks and profiling
tests/               pytest suite
docs/
  DESIGN.md          the lab notebook: every decision and experiment, dated, with numbers (start here for depth)
  BUILD-PLAN.md      the original milestones
  NEURON-CHECKLIST.md  real neurons vs SPARC, feature by feature
results/
  benchmarks/        every benchmark report (.md, .pdf, .json) and history.csv (one row per model, set, seed)
  final/             raw results of the final benchmark (12 models x 12 sets)
datasets/, data/, runs/, checkpoints/      downloads, caches, recorded runs, trained models (git-ignored)
```

## Versions

Every confirmed version is a git tag (`git tag -n1`): `sparc-6` … `sparc-9-lean`, `sparc-dev-10` …
`sparc-dev-13`. Its exact flags are `SPARC_FLAGS["sparc-N"]` in `sparc/benchmark.py`. To get one back:
`git checkout sparc-dev-12`.

## Results

Everything below comes from `docs/DESIGN.md`, the reports in `results/benchmarks/` and `results/final/`.
Accuracies are percentages. Read "How to read these results" first: single-seed numbers are indications, not
findings.

All numbers below are copied from the lab notebook (`docs/DESIGN.md`), the benchmark reports (`results/benchmarks/`), the per-run log `results/benchmarks/history.csv` and the final-benchmark raw files (`results/final/`). Accuracy is in percent. Where a table says "computed from history.csv", the value is the plain mean over the seeds listed in that file (2 decimals); the notebook's own averages were taken over per-set values already rounded to one decimal, so they can differ from these in the second decimal (see "Ambiguities" at the end).

#### How to read these results

- **Seeds.** Every row says how many seeds it used. **Single-seed results** (all the ion-channel work, the move/lock cycles, the field-push sweep, the local-learning debugging) are marked **1 seed** and should be treated as indications, not findings; the notebook's own estimate of single-seed noise for the ion-channel runs is about ±0.5 points.
- **Held-out vs test.** Up to SPARC-dev-9 every data set uses the same fixed draw of 42,000 labelled images (seed 0): 40,000 to learn, 2,000 held out (fewer for small MedMNIST sets in the wide comparison). The final benchmark (SPARC-dev-10) uses the official train/validation/test splits instead, so its numbers are not directly comparable with the earlier tables.
- **Input.** From 2026-11-02 (SPARC-dev-4 "centre") on, every model sees pixels centred on the training mean (`--norm centre`); earlier five-set tables used raw 0..1 pixels unless stated.
- **"Frozen"** = the same network with its neurons fixed in place and no rewiring: the control that shows what movement and rewiring add. **"Edge"** = moving minus frozen.
- **The five sets:** MNIST, Fashion-MNIST, KMNIST, OrganAMNIST ("Organs" / "Organ A", 11 classes) and CIFAR-10 converted to grayscale 28 x 28.
- **"Dense 121-36"** = an ordinary relu network with exactly SPARC's neuron layout (121 then 36 hidden neurons): the fair non-spiking peer. **"Standard spiking net 121-36"** = textbook spiking neurons in the same layout, every connection, no space or physics: the fair spiking peer.

---

### 1. Version history

| Version | What changed (one line) | Headline accuracy | Setup | Moving vs frozen |
|---|---|---|---|---|
| SPARC-dev-1 | Lifelike (ALIF) spiking neurons in 3D, collision physics, growth and pruning | 77.3 (MNIST) | 3 epochs, 3 seeds, layout 25-36-36-36-25 | frozen 88.4: edge -11.1 (no movement 83.4, no rewiring 87.2) |
| SPARC-dev-2 | Physics follows the learning signal: guided rewiring + learned movement + settle (critical period) | 87.8 ±1.7 (MNIST) | 3 epochs, 3 seeds | dev-1 frozen 88.4: edge -0.6 |
| SPARC-dev-3 | dev-2 + conduction x3 (myelin) + voltage readout | 89.6 ±0.9 (seeds 88.6 / 89.8 / 90.2); re-read as 90.8 after an evaluation fix | 3 epochs, 3 seeds, MNIST | not measured separately |
| SPARC-dev-4 | dev-3 in the wide 121-36 layout (box 550 x 1000 x 1000) | 94.5 MNIST; five-set average 69.0 (raw), 77.0 (centred input) | 3 epochs, 3 seeds, 5 sets | not measured |
| SPARC-dev-5 | dev-4 + softer surrogate gradient (`--slope 5`) | five-set average 77.8 (3 epochs); 81.7 (9 epochs + cosine) | 3 seeds (3-epoch fixes run and 9-epoch run); 5 seeds in the gain sweep | not measured |
| SPARC-dev-6 | dev-5 with every signal at 0.4x (`--gain 0.4`) | five-set average 79.5 (95.7 / 86.1 / 91.9 / 88.7 / 35.1) | 3 epochs, 5 seeds | not measured |
| SPARC-dev-7 | dev-6 with batch 128 and 30 ms per image | five-set average 79.7 (95.4 / 86.9 / 91.7 / 88.1 / 36.6); 2.6x faster | 3 epochs, 5 seeds | not measured |
| SPARC-dev-8 | dev-7 with batch 256 at learning rate 0.006 | five-set average 79.5 (95.3 / 86.9 / 91.5 / 87.2 / 36.6); 12-set wide average 76.5 | 3 epochs, 5 seeds (five sets); 3 seeds (12 sets) | 12 sets: frozen 76.6, edge -0.08 (worse on 1 set, level on 11) |
| SPARC-dev-9 | dev-8 + distance = light-speed delay only (no strength falloff) + 50% starting wiring + 9 epochs with cosine decay | five-set average 83.2 (96.9 / 88.6 / 94.2 / 94.3 / 41.8); engine 3: 83.25 (96.8 / 88.6 / 94.1 / 94.6 / 42.1) | 9 epochs, 5 seeds | frozen 83.02: edge +0.22 |
| SPARC-dev-10 | dev-9 trained until it stops improving (early stopping); final benchmark on official test splits | 12-set test average 76.2 (8th of 12 models) | up to 25 epochs, 3 seeds, 12 sets | frozen 76.4: edge -0.16, level on all 12 sets |
| SPARC-dev-11 | 36 first-layer receptive fields 5 px wide on a retina, pushed 64x by the error, bouncing off the image edge | five-set average 77.98 (95.8 / 86.5 / 90.3 / 81.6 / 35.7) | 9 epochs, 5 seeds | frozen 77.52: edge +0.46 |
| SPARC-dev-12 | "Movement dictates learning": 81 fields with learned widths, layer 1 -> 2 wiring by distance only, input weights fixed; only weights into the answer neurons learn | five-set average 57.82 (73.9 / 73.4 / 61.5 / 54.3 / 26.0) | 9 epochs, 5 seeds | frozen 47.70: edge +10.1, moving better on all 25 seed pairs |
| SPARC-dev-13 | dev-12 with local learning (no backpropagation anywhere) and a sliding (BCM-like) baseline for each neuron's need | five-set average 66.68 (85.8 / 79.8 / 74.7 / 64.7 / 28.4) | 9 epochs, 5 seeds | frozen 62.92: edge +3.76, moving better on 24 of 25 seed pairs |
| dev-13 + ion channels (candidate) | Hodgkin-Huxley-type cortical neurons (Na, K, M-current), input gain 8, push 4 | 87.8 (MNIST) | 9 epochs, **1 seed** | frozen 84.3: edge +3.5 |
| dev-14 candidate | Move/lock cycles: 1 epoch moving, 1 epoch locked, weights always learning | 86.15 (MNIST) | 10 epochs, **1 seed**, 0.1 mV gate-table engine | frozen 84.45: edge +1.7. Not yet confirmed on five sets |

Git tags kept for comparison: sparc-6, sparc-7, sparc-8, sparc-8-engine2, sparc-9, sparc-9-engine3, sparc-9-lean, sparc-dev-10 .. sparc-dev-13.

---

### 2. Five-set results per version

#### 2.1 SPARC-dev-2 to dev-4, raw pixels (3 epochs, 3 seeds)
Report: 2026-11-02_0709 benchmark-suite sparc-4.

| Model | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| SPARC-dev-4 | 94.5 ±0.1 | 82.1 ±2.4 | 89.3 ±0.2 | 60.3 ±7.0 | 18.7 ±1.3 | 69.0 |
| SPARC-dev-3 | 90.8 ±0.4 | 78.7 ±2.3 | 80.8 ±1.1 | 50.8 ±6.2 | 12.1 ±2.3 | 62.6 |
| SPARC-dev-2 | 86.8 ±3.7 | 72.4 ±1.5 | 73.4 ±1.6 | 33.8 ±9.5 | 12.9 ±1.4 | 55.9 |
| Standard spiking net 121-36 | 93.8 ±0.2 | 78.0 ±1.4 | 88.9 ±0.5 | 24.6 ±11.8 | 9.9 ±0.0 | 59.1 |
| Standard spiking net (old layout) | 90.1 ±0.7 | 74.7 ±3.2 | 77.8 ±0.3 | 39.5 ±3.6 | 9.9 ±0.0 | 58.4 |
| Dense 121-36 | 95.7 ±0.3 | 86.3 ±0.1 | 92.6 ±0.5 | 77.7 ±1.4 | 32.8 ±0.3 | 77.0 |
| Dense, SPARC's old layout | 92.0 ±0.9 | 83.5 ±1.1 | 87.2 ±0.9 | 66.6 ±1.4 | 27.6 ±1.1 | 71.4 |
| Logistic regression | 91.4 ±0.2 | 84.5 ±0.2 | 81.5 ±0.4 | 67.2 ±0.0 | 25.8 ±1.3 | 70.1 |
| Dense 784-128-10 | 95.7 ±0.2 | 86.3 ±0.4 | 92.4 ±0.4 | 77.3 ±0.8 | 32.1 ±1.0 | 76.8 |
| Small CNN | 97.8 ±0.4 | 85.0 ±1.0 | 95.2 ±0.6 | 81.6 ±1.4 | 42.8 ±1.3 | 80.5 |

Conclusion: the wide layout helps on all five (+6.4 on average), so it is not tuned to digits. On the bright sets every spiking model fell below logistic regression, which led to the input-normalisation tests (section 4.6).

#### 2.2 SPARC-dev-4 by input mode (3 epochs, 3 seeds)

| SPARC-dev-4 input | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| raw 0..1 | 94.5 | 82.1 | 89.3 | 60.3 ±7 | 18.7 | 69.0 |
| pixel norm (centre + scale) | 93.0 | 82.3 | 87.7 | 78.1 ±1 | 27.7 | 73.8 |
| centre only (adopted default) | 94.9 | 84.6 | 90.2 | 83.9 | 31.7 | 77.0 |

Peers with centred input: Dense 121-36 96.4 / 87.4 / 93.6 / 89.8 / 41.5 (81.7); standard spiking net 121-36 94.3 / 83.3 / 89.0 / 81.8 / 13.6 (72.4); small CNN 98.2 / 85.1 / 95.8 / 84.0 / 46.0 (81.8); logistic 91.3 / 84.6 / 81.6 / 70.2 / 30.3 (71.6); dense in the old SPARC layout 94.0 / 85.9 / 89.2 / 80.0 / 35.4 (76.9); dense 784-128-10 96.5 / 87.2 / 93.8 / 90.0 / 42.1 (81.9). With centred input SPARC-dev-3 scored 90.7 / 80.8 / 80.9 / 69.2 / 27.2 (69.7) and SPARC-dev-2 88.2 / 76.7 / 77.1 / 60.2 / 19.9 (64.4).

#### 2.3 SPARC-dev-5, every model 9 epochs + cosine decay (3 seeds)

| Model | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| SPARC-dev-5 | 96.2 | 88.3 | 93.1 | 93.4 | 37.8 | 81.7 |
| SPARC-dev-4 | 96.1 | 88.1 | 92.6 | 92.4 | 37.3 | 81.3 |
| Standard spiking net 121-36 | 96.4 | 87.5 | 93.3 | 92.5 | 22.8 ±4.5 | 78.5 |
| Dense 121-36 | 96.9 | 88.6 | 95.0 | 93.7 | 44.3 | 83.7 |
| Dense 784-128-10 | 97.1 | 88.4 | 95.0 | 93.2 | 44.0 | 83.6 |
| Logistic regression | 91.3 | 85.0 | 82.0 | 71.2 | 30.9 | 72.1 |
| Small CNN | 98.6 | 87.4 | 97.1 | 89.8 | 49.8 | 84.5 |

SPARC-dev-5 beat the small CNN on Organs (93.4 vs 89.8) and Fashion (88.3 vs 87.4). The reference training stayed at 3 epochs afterwards.

#### 2.4 SPARC-dev-5 to dev-8 at 3 epochs (centred input)

| Version | MNIST | Fashion | KMNIST | Organs | CIFAR | Average | Seeds | Training time (MNIST) |
|---|---|---|---|---|---|---|---|---|
| SPARC-dev-5 | 95.1 | 85.0 | 90.3 | 86.5 | 32.0 | 77.8 | 5 (3 in the fixes run: 95.1 / 85.2 / 90.3 / 86.5 / 31.9) | - |
| SPARC-dev-6 | 95.7 | 86.1 | 91.9 | 88.7 | 35.1 | 79.5 | 5 | 55 s |
| SPARC-dev-7 | 95.4 | 86.9 | 91.7 | 88.1 | 36.6 | 79.7 | 5 | 21 s (11.1-11.6 s with the compiled engine) |
| SPARC-dev-7, compiled engine | 95.4 | 86.6 | 91.8 | 87.9 | 36.5 | 79.6 | 5 | 11.3 s (notebook) / 11.6 s (report) |
| SPARC-dev-8 | 95.3 | 86.9 | 91.5 | 87.2 | 36.6 | 79.5 | 5 | 8.6 s |
| SPARC-dev-8, engine 2 | 95.3 | 86.6 | 91.8 | 87.3 | 35.9 | 79.4 | 5 | 5.85 s |
| Dense 121-36 | 96.3 | 87.4 | 93.5 | 89.9 | 41.7 | 81.8 | 5 | 1.4 s |

#### 2.5 SPARC-dev-9 and later at 9 epochs + cosine (5 seeds each)

| Model | MNIST | Fashion | KMNIST | Organs | CIFAR | Average |
|---|---|---|---|---|---|---|
| SPARC-dev-9 (engine 2) | 96.9 | 88.6 | 94.2 | 94.3 | 41.8 | 83.2 |
| SPARC-dev-9 (engine 3) | 96.8 | 88.6 | 94.1 | 94.6 | 42.1 | 83.25 |
| SPARC-dev-9 frozen (computed from history.csv) | 96.89 | 88.32 | 93.79 | 94.52 | 41.65 | 83.03 (notebook: 83.02) |
| Dense 121-36, 9 epochs | 96.8 | 88.7 | 94.9 | 93.6 | 44.3 | 83.67 |
| SPARC-dev-11 | 95.8 | 86.5 | 90.3 | 81.6 | 35.7 | 77.98 |
| SPARC-dev-11 frozen (5 px fields, computed from history.csv) | 95.35 | 86.48 | 89.07 | 80.81 | 35.91 | 77.52 |
| SPARC-dev-12 | 73.9 | 73.4 | 61.5 | 54.3 | 26.0 | 57.82 |
| SPARC-dev-12 frozen | 59.5 | 66.4 | 46.6 | 44.4 | 21.6 | 47.70 |
| SPARC-dev-13 | 85.8 | 79.8 | 74.7 | 64.7 | 28.4 | 66.68 |
| SPARC-dev-13 frozen | 84.4 | 79.1 | 69.2 | 58.3 | 23.6 | 62.92 |

SPARC-dev-12 and dev-13 deliberately give up accuracy so that position and movement carry the learning: dev-12 learns weights only into the answer neurons; dev-13 uses no backpropagation at all. dev-13 is +8.9 over dev-12.

#### 2.6 Moving vs frozen across versions

| Version | Moving | Frozen | Edge | Data / seeds |
|---|---|---|---|---|
| dev-1 | 77.3 | 88.4 | -11.1 | MNIST, 3 seeds |
| dev-2 | 87.8 | 88.4 (dev-1 frozen) | -0.6 | MNIST, 3 seeds |
| dev-8 | 76.5 | 76.6 | -0.08 | 12 sets, 3 seeds |
| dev-8 (five sets, computed from history.csv) | 79.41 | 79.54 | -0.13 | 5 sets, 3 seeds |
| dev-9 | 83.24 | 83.02 | +0.22 | 5 sets, 5 seeds |
| dev-10 | 76.2 | 76.4 | -0.16 | 12 sets (official test), 3 seeds |
| first receptive-field test (3 px, 121 fields) | 80.86 | 81.18 | -0.3 | 5 sets, 5 seeds |
| dev-11 | 77.98 | 77.52 | +0.46 | 5 sets, 5 seeds |
| dev-12 | 57.82 | 47.70 | +10.1 | 5 sets, 5 seeds |
| dev-13 | 66.68 | 62.92 | +3.76 | 5 sets, 5 seeds |
| dev-13 + ion channels, push 4 | 87.8 | 84.3 | +3.5 | MNIST, 1 seed |
| dev-14 candidate (cycles) | 86.15 | 84.45 | +1.7 | MNIST, 1 seed, gate-table engine |

---

### 3. Comparisons with standard models

#### 3.1 Wide comparison: 15 models x 12 data sets (SPARC-dev-8 era)
Held-out images (last 2,000 of each set), 3 epochs, 3 seeds per model and set (gradient boosting is deterministic: one fit serves every seed). Small sets use all they have: Blood 17,092, Skin 10,015, Organs C 23,583, Pneumonia 5,856 (3,856 to learn from). Report: 2026-11-03_1515 wide-comparison 15-models-12-sets.

| Model | MNIST | Fashion | KMNIST | Letters | SVHN | CIFAR-10 | Organs A | Organs C | Retina | Blood | Skin | Pneumonia | Average | Avg place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gradient-boosted trees | 97.2 | 89.8 | 94.8 | 85.5 | 71.1 | 46.6 | 97.0 | 92.1 | 75.9 | 87.6 | 70.3 | 92.3 | 83.4 | 2.0 |
| Random forest | 96.4 | 87.6 | 93.7 | 85.4 | 69.9 | 41.4 | 95.2 | 89.3 | 73.0 | 82.8 | 70.0 | 92.1 | 81.4 | 3.8 |
| Small CNN (LeNet) | 98.2 | 85.1 | 95.8 | 88.0 | 81.9 | 46.0 | 84.0 | 81.0 | 76.3 | 76.4 | 67.2 | 91.3 | 80.9 | 4.7 |
| Dense 121-36 (SPARC's shape) | 96.4 | 87.4 | 93.6 | 84.7 | 72.6 | 41.3 | 89.8 | 81.8 | 70.2 | 76.1 | 69.0 | 92.7 | 79.6 | 4.2 |
| Dense 784-128 | 96.5 | 87.2 | 93.8 | 84.7 | 72.3 | 42.1 | 90.0 | 81.5 | 69.2 | 76.2 | 69.0 | 92.6 | 79.6 | 4.2 |
| GRU reading rows | 95.5 | 84.7 | 93.4 | 84.2 | 72.8 | 38.8 | 81.8 | 79.6 | 73.0 | 70.9 | 67.1 | 90.4 | 77.7 | 8.2 |
| SPARC-dev-6 | 95.4 | 86.1 | 91.8 | 77.2 | 66.2 | 35.2 | 89.1 | 80.6 | 68.6 | 76.1 | 66.9 | 92.2 | 77.1 | 8.0 |
| SPARC-dev-7 | 95.6 | 86.4 | 91.8 | 77.5 | 66.2 | 36.9 | 88.3 | 78.6 | 68.2 | 74.9 | 67.3 | 92.2 | 77.0 | 7.9 |
| SPARC-dev-8 frozen | 95.2 | 87.1 | 91.1 | 77.0 | 65.1 | 37.1 | 87.2 | 79.0 | 68.1 | 74.0 | 66.9 | 91.7 | 76.6 | 9.3 |
| SPARC-dev-8 | 95.3 | 86.6 | 91.6 | 77.7 | 64.1 | 36.2 | 87.4 | 79.4 | 68.0 | 73.7 | 66.8 | 91.6 | 76.5 | 9.5 |
| Tiny depthwise CNN | 94.9 | 82.4 | 87.2 | 75.8 | 47.3 | 45.2 | 83.8 | 81.6 | 77.5 | 75.4 | 68.2 | 87.8 | 75.6 | 9.2 |
| 5 nearest neighbours | 96.7 | 84.4 | 96.0 | 83.3 | 49.5 | 29.5 | 94.5 | 77.5 | 60.2 | 71.9 | 67.0 | 91.4 | 75.2 | 8.9 |
| Standard spiking net 121-36 | 94.3 | 83.3 | 89.0 | 76.1 | 18.8 | 13.6 | 81.8 | 76.4 | 60.0 | 73.2 | 67.5 | 91.6 | 68.8 | 12.0 |
| Logistic regression | 91.3 | 84.6 | 81.6 | 70.6 | 22.8 | 30.3 | 70.2 | 69.5 | 58.2 | 65.9 | 58.7 | 88.5 | 66.0 | 13.6 |
| Linear SVM | 90.8 | 84.4 | 80.7 | 67.8 | 22.1 | 29.4 | 69.0 | 68.2 | 58.1 | 66.1 | 57.1 | 89.7 | 65.3 | 14.3 |

Retina = OCTMNIST, Blood = BloodMNIST, Skin = DermaMNIST, Organs C = OrganCMNIST, Letters = EMNIST letters.

Summary from the report: SPARC-dev-8 is 10th of 15. vs dev-7 -0.47 (level on 12); vs dev-6 -0.59 (worse on 3, level on 9); vs the standard spiking net +7.74 (better on 6, level on 6); vs frozen -0.08 (worse on 1, level on 11); vs dense 121-36 -3.10 (worse on 7, level on 5). Best spiking model: SPARC-dev-6.

Speed and size (MNIST, seed 1, each model alone, 4 threads; SPARC's compiled ticks use the 6 performance cores):

| Model | Training (s) | ms per training image | ms per prediction | Looks per image | Training ms per look | Neurons | Learned values | Work per image |
|---|---|---|---|---|---|---|---|---|
| SPARC-dev-8 | 4.8 | 0.040 | 0.012 | 30 | 0.0013 | 167 | 96,312 | 97,369 |
| SPARC-dev-7 | 6.4 | 0.053 | 0.011 | 30 | 0.0018 | 167 | 96,303 | 97,033 |
| SPARC-dev-6 | 12.3 | 0.103 | 0.020 | 60 | 0.0017 | 167 | 96,302 | 98,829 |
| SPARC-dev-8 frozen | 3.9 | 0.032 | 0.011 | 30 | 0.0011 | 167 | 96,276 | 97,209 |
| Standard spiking net 121-36 | 9.7 | 0.081 | 0.025 | 30 | 0.0027 | 167 | 99,914 | 136,447 |
| Dense 121-36 | 1.4 | 0.012 | 0.0003 | 1 | 0.012 | 167 | 99,747 | 99,580 |
| Dense 784-128 | 1.3 | 0.011 | 0.0003 | 1 | 0.011 | 138 | 101,770 | 101,632 |
| Logistic regression | 0.5 | 0.0042 | 0.0002 | 1 | 0.0042 | 10 | 7,850 | 7,840 |
| Linear SVM | 0.4 | 0.0034 | 0.0003 | 1 | 0.0034 | 10 | 7,850 | 7,840 |
| Small CNN (LeNet) | 17.7 | 0.147 | 0.018 | 1 | 0.147 | 5,706 | 20,522 | 337,024 |
| Tiny depthwise CNN | 270.0 | 2.25 | 0.043 | 1 | 2.25 | 26,666 | 4,170 | 356,576 |
| GRU reading rows | 10.2 | 0.085 | 0.016 | 1 | 0.085 | 106 | 37,258 | 1,000,896 |
| 5 nearest neighbours | 0.0 | 0.0000 | 0.093 | 1 | 0.0000 | - | 31,360,000 | 31,360,000 |
| Random forest | 3.6 | 0.091 | 0.013 | 1 | 0.091 | - | 722,190 | 3,184 |
| Gradient-boosted trees | 70.4 | 1.76 | 0.044 | 1 | 1.76 | - | 61,000 | 10,323 |

Work per image = multiply-adds for ordinary nets; synaptic operations plus the image's input weights for spiking nets; comparisons for trees; distance sums for nearest neighbours. "Looks per image": a spiking net runs its whole network once per 1 ms tick.

#### 3.2 Final benchmark: SPARC-dev-10 vs baselines, official test splits (12 models x 12 data sets)
Every model that learns in epochs: validation checked after every epoch, learning rate halved after 2 epochs without improvement, stopped after 3 (at most 25 epochs), best version scored once on the official test set. Neural nets: Adam 0.001, batch 64; SPARC-dev-10: batch 256, rate 0.006. Seeds: 3 per model and set, except CNN and GRU (2) and gradient boosting / nearest neighbours (1, deterministic). Report: 2026-11-03_2012 final-benchmark sparc-dev-10; raw files in `results/final/`.

| Model | MNIST | Fashion | KMNIST | Letters | SVHN | CIFAR-10 | Organs A | Organs C | Retina | Blood | Skin | Pneumonia | Average | Avg place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Small CNN (LeNet) | 99.1 | 89.3 | 94.0 | 93.4 | 87.1 | 57.8 | 81.4 | 82.8 | 66.9 | 84.3 | 66.9 | 85.5 | 82.4 | 2.8 |
| GRU reading rows | 98.6 | 89.7 | 92.1 | 93.0 | 86.6 | 50.3 | 75.3 | 78.7 | 63.5 | 78.6 | 67.0 | 87.1 | 80.0 | 2.9 |
| Gradient-boosted trees | 97.7 | 89.4 | 87.6 | 84.7 | 70.2 | 45.1 | 82.1 | 84.6 | 56.8 | 85.6 | 69.2 | 83.3 | 78.0 | 4.8 |
| Dense 121-36 (SPARC's shape) | 97.7 | 88.9 | 89.2 | 90.1 | 83.0 | 45.0 | 71.4 | 74.6 | 61.5 | 78.5 | 69.6 | 86.5 | 78.0 | 4.2 |
| Dense 784-128 | 97.9 | 89.1 | 89.0 | 89.4 | 83.6 | 44.6 | 71.8 | 74.8 | 60.4 | 78.5 | 69.1 | 86.4 | 77.9 | 4.6 |
| Random forest | 96.9 | 87.5 | 85.5 | 88.4 | 69.9 | 41.2 | 79.2 | 82.9 | 58.1 | 81.1 | 69.7 | 84.2 | 77.1 | 5.9 |
| SPARC-dev-10 frozen | 97.5 | 88.3 | 87.0 | 86.6 | 80.3 | 40.8 | 72.1 | 73.4 | 60.4 | 77.0 | 68.3 | 85.0 | 76.4 | 6.6 |
| SPARC-dev-10 | 97.6 | 87.8 | 86.9 | 86.3 | 80.2 | 40.8 | 71.4 | 73.9 | 59.4 | 76.8 | 68.5 | 85.3 | 76.2 | 7.2 |
| Standard spiking net 121-36 | 96.8 | 86.9 | 86.0 | 87.3 | 65.0 | 25.4 | 71.9 | 73.8 | 53.2 | 76.2 | 67.4 | 85.8 | 73.0 | 8.3 |
| 5 nearest neighbours | 96.8 | 85.4 | 91.0 | 86.5 | 50.4 | 30.7 | 51.1 | 54.4 | 43.5 | 70.0 | 66.8 | 82.2 | 67.4 | 9.8 |
| Logistic regression | 92.4 | 84.3 | 70.1 | 72.4 | 23.5 | 30.3 | 62.8 | 67.2 | 36.9 | 68.5 | 67.1 | 86.5 | 63.5 | 9.8 |
| Linear SVM | 92.2 | 84.1 | 69.3 | 69.5 | 21.7 | 29.1 | 60.2 | 65.5 | 37.0 | 67.5 | 66.9 | 85.8 | 62.4 | 11.0 |

Head-to-head (from the report; "level" = inside the seed-to-seed noise):

| SPARC-dev-10 against | Average difference | Clearly better | Clearly worse | Level |
|---|---|---|---|---|
| Dense 121-36 | -1.76 | 0 | 5 | 7 |
| Standard spiking net 121-36 | +3.26 | 2 | 1 | 9 |
| SPARC-dev-10 frozen | -0.16 | 0 | 0 | 12 |
| Small CNN | -6.13 | 0 | 6 | 6 |
| Gradient-boosted trees | -1.80 | 2 | 6 | 4 |

Speed and size (MNIST, seed 1, each model alone, trained until it stopped improving):

| Model | Epochs | Training (s) | ms per training image | Looks per image | ms per look | ms per prediction | Neurons | Learned values | Work per image |
|---|---|---|---|---|---|---|---|---|---|
| SPARC-dev-10 | 18 | 54.5 | 0.055 | 30 | 0.0018 | 0.011 | 167 | 97,624 | 99,886 |
| SPARC-dev-10 frozen | 12 | 19.5 | 0.030 | 30 | 0.0010 | 0.010 | 167 | 97,535 | 99,102 |
| Standard spiking net 121-36 | 20 | 85.2 | 0.077 | 30 | 0.0026 | 0.027 | 167 | 99,914 | 139,436 |
| Dense 121-36 | 10 | 5.4 | 0.0098 | 1 | 0.0098 | 0.0003 | 167 | 99,747 | 99,580 |
| Dense 784-128 | 11 | 4.9 | 0.0080 | 1 | 0.0080 | 0.0002 | 138 | 101,770 | 101,632 |
| Small CNN (LeNet) | 16 | 101.0 | 0.115 | 1 | 0.115 | 0.015 | 5,706 | 20,522 | 337,024 |
| GRU reading rows | 16 | 70.1 | 0.080 | 1 | 0.080 | 0.014 | 106 | 37,258 | 1,000,896 |
| Logistic regression | 10 | 2.0 | 0.0037 | 1 | 0.0037 | 0.0002 | 10 | 7,850 | 7,840 |
| Linear SVM | 9 | 1.5 | 0.0030 | 1 | 0.0030 | 0.0002 | 10 | 7,850 | 7,840 |
| Gradient-boosted trees | 100 (rounds) | 81.5 | 1.48 | 1 | 1.48 | 0.062 | - | 61,000 | 10,453 |
| Random forest | 100 (trees) | 4.9 | 0.088 | 1 | 0.088 | 0.0060 | - | 932,442 | 3,385 |
| 5 nearest neighbours | 0 | 0.0 | 0.0000 | 1 | 0.0000 | 0.106 | - | 43,120,000 | 43,120,000 |

Conclusion: SPARC-dev-10 is 8th of 12 (76.2), 1.8 points under the dense net of its shape and 3.3 above the standard spiking net; with its neurons frozen it scores the same (76.4), so at this point movement and rewiring added nothing measurable. That result is what motivated dev-11 to dev-13.

#### 3.3 Earlier MNIST-only baselines (3 epochs, 3 seeds, 40,000 / 2,000 split)

| Model | Held-out |
|---|---|
| Small CNN | 97.8 |
| Dense 784-128-10 | 95.7 |
| Dense with SPARC's old layout | 92.0 |
| Logistic regression | 91.4 |
| Standard spiking net (old layout) | 90.8 |
| SPARC-dev-1 frozen | 88.4 |
| SPARC-dev-1, no rewiring | 87.2 |
| SPARC-dev-1, no movement | 83.4 |
| SPARC-dev-1 (full) | 77.3 |

---

### 4. Experiments and ablations, by topic

#### 4.1 Early training setup (MNIST)

| Experiment | Setup | Result | Conclusion |
|---|---|---|---|
| Learning one digit (smooth relu net, physics on) | 600 frames, one image | loss 2.41 -> 0.02 | machinery works |
| Lifelike ALIF neurons, one digit | one image | loss 3.3 -> 0.001; ~20 ms per learning step (3x simple spiking) | default neuron |
| Optimisers, whole data set | 1 epoch | plain SGD 0.05: 14%; momentum 0.9: chance; Adam 0.01: 63% | Adam chosen |
| First 3-epoch run, Adam 0.01 | 1 seed | held-out 11% -> 21%, flat after ~150 steps | answer row went silent |
| Learning rate and keep-alive rule | 4 starts x 400 steps, mean held-out | Adam 0.01 33%; + keep-alive 0.1 37%; Adam 0.003 52%; Adam 0.001 41%; count loss + Adam 0.003 52%; Adam 0.003 + keep-alive 0.1 57% (worst start 22% -> 44%, ~1% dead) | defaults: Adam 0.003 + keep-alive 0.1 |
| Same seed with new defaults | 3 epochs, 1 seed | held-out 11% -> 68% (peak 71%), training 67% | - |

#### 4.2 Physics and motion

| Experiment | Setup | Result | Conclusion |
|---|---|---|---|
| Personal space (pairwise repulsion) | same start, digit 0 vs digit 5, 400 frames | layouts ~53 units apart per node, spread ~300 (before: always collapsed to one ball) | adopted |
| SPARC-dev-1 ablations | MNIST, 3 epochs, 3 seeds | full 77.3; no movement 83.4; no rewiring 87.2; frozen 88.4 | movement -6.0, rewiring -9.9 vs full |
| Learned movement alone (`--move learned`) | MNIST, 1 epoch, 2 seeds | 60.7 (-14.5 vs dev-1 75.2) | unstable alone |
| Settle (critical period + consolidation) alone | MNIST, 1 epoch, 2 seeds | 72.9 (-2.2) | - |
| All three dev-2 changes | MNIST, 1 epoch, 2 seeds | 82.1 (+6.9); standard spiking net 86.7, dense same layout 87.8 | confirmed at 3 epochs x 3 seeds: 87.8 ±1.7 |
| Personal space range 150 | dev-6, 5 sets, 3 epochs, 5 seeds | 95.5 / 86.3 / 91.9 / 88.4 / 35.9, avg 79.6 (dev-6 79.5) | no gain beyond noise |
| Personal space range 90 | same | 95.8 / 86.4 / 91.9 / 88.8 / 35.2, avg 79.6 | no gain |
| Half the connection pull kept | same | 95.5 / 86.2 / 92.1 / 88.3 / 35.8, avg 79.6 | no gain |
| Within-layer connections (`--lateral 0.2`) | same | 95.5 / 86.4 / 91.1 / 88.0 / 34.4, avg 79.1 | small cost (KMNIST -0.8, CIFAR -0.7) |
| Within-layer + pull | same | 95.5 / 86.2 / 91.1 / 87.7 / 34.2, avg 78.9 | cost |
| 4 runs at a time vs 1 | MNIST seeds 1-4 | identical accuracy | side-by-side runs are safe for accuracy |

Edge-neuron conclusion: the outward drift of edge neurons is not what holds accuracy back. Nothing adopted.

#### 4.3 Distance, delays, layout and signal strength

| Experiment | Setup | Result | Conclusion |
|---|---|---|---|
| dev-3 sweep: conduction x3 | MNIST, 1 epoch, 2 seeds, each = dev-2 (82.1) + one change | 84.8 (+2.7) | adopted |
| 120 ms window | same | 84.5 (+2.4) | no further gain at 3 epochs (89.4) |
| Voltage readout | same | 83.3 (+1.2) | adopted |
| No Dale's law | same | 82.0 | no cost |
| Cross-layer growth | same | 82.1 | identical (no far shortcut ever wins) |
| Denser start | same | 73.4 | unstable |
| Firing x2.5 | same | 61.8 | far too much |
| Layout 25-36-36-36-25 | MNIST, 3 seeds | 90.8 (dense twin 92.0) | - |
| Layout 100-36-20 | same | 93.0 (dense twin 95.0; standard spiking net 93.2) | tie with spiking peer |
| Layout 121-36 | same | 94.5 ±0.1 (dense twin 95.7; standard spiking net 93.8, SPARC higher on every seed: 94.5-94.7 vs 93.5-94.0) | the layout was the ceiling; became dev-4 |
| Firing cap 100 Hz | dev-5, 5 sets, 3 epochs, 3 seeds | 94.9 / 85.5 / 91.1 / 85.3 / 31.5, avg 77.7 (dev-5 77.8) | no gain |
| 50% starting connections | same | 94.9 / 85.1 / 91.0 / 86.3 / 31.8, avg 77.8 | no gain |
| Signals x0.6 | same | 95.3 / 86.1 / 91.3 / 88.4 / 34.5, avg 79.1 | better on all 5 |
| Gain sweep 0.6 / 0.5 / 0.4 / 0.3 | 5 sets, 3 epochs, 5 seeds | avg 79.2 / 79.4 / 79.5 / 79.5 (gain 1: 77.8); gain 0.4 = 95.7 / 86.1 / 91.9 / 88.7 / 35.1; gain 0.3 = 95.8 / 86.4 / 91.4 / 88.3 / 35.5 | flat plateau 0.3-0.5; 0.4 became dev-6 |
| Light-speed delays, no falloff (`s8-light`) | dev-8, 5 sets, 3 epochs, 5 seeds | 79.94 (dev-8 79.39) | adopted in dev-9 |
| No falloff only | same | 79.83 | - |
| 50% wiring | same | 79.77 | adopted in dev-9 |
| Full wiring | same | 79.72 (training 2x slower) | - |
| No critical period | same | 79.34 | no effect |
| Growth x4 | same | 79.33 | no effect |
| 9 epochs + cosine | same | 81.62 (clearly better on all 5) | adopted in dev-9 |
| Light + 9 epochs | 5 sets, 5 seeds | 96.5 / 88.4 / 93.5 / 93.5 / 39.3, avg 82.26 | - |
| Light + 50% wiring + 9 epochs | same | 96.9 / 88.6 / 94.2 / 94.3 / 41.8, avg 83.16 (dense 121-36 at 9 epochs: 83.67) | became dev-9 |

Wiring churn measured on an MNIST dev-8 run: first -> middle layer 978 of 4,356 possible connections at the start, 975 at the end; middle -> answers 100 of 360 -> 117; 112 grown, 79 pruned over the run (+3%). SPARC-dev-5 probe (CIFAR and KMNIST, 3 epochs, seed 1): 11 of 36 middle neurons fire on every CIFAR image (up to 208 Hz; KMNIST: 4); the first layer fires at about 93 Hz; about 1,100 of 4,716 possible connections (24%).

#### 4.4 Rewiring

| Experiment | Setup | Result | Conclusion |
|---|---|---|---|
| Guided rewiring (`--rewire guided`) | MNIST, 1 epoch, 2 seeds | 80.3 (+5.1 vs dev-1 75.2, above frozen 78.3) | adopted |
| Guided rewiring | MNIST, 3 epochs, 3 seeds | 87.2 (dev-1 77.3) | - |
| Rewiring cost in dev-1 | MNIST, 3 epochs, 3 seeds | removing rewiring: 77.3 -> 87.2 | rewiring was the larger cost (-9.9) |
| Movement + rewiring in dev-8 / dev-10 | 12 sets, 3 seeds | frozen equal (76.6 vs 76.5; 76.4 vs 76.2) | no measurable accuracy gain at those versions |

#### 4.5 Receptive fields and retina (dev-11 line; 5 sets, 9 epochs, 5 seeds unless noted)

| Experiment | MNIST | Fashion | KMNIST | Organs | CIFAR | Average | Conclusion |
|---|---|---|---|---|---|---|---|
| dev-9 reference (121 whole-image neurons) | 96.8 | 88.6 | 94.1 | 94.6 | 42.1 | 83.24 | - |
| 121 fields, 3 px (`--receptive 3`) | 96.61* | 87.57* | 92.11* | 86.79* | 41.21* | 80.86 | fields cost 2.4; Organs 94.6 -> 86.8 |
| same, frozen | 96.49* | 87.58* | 92.57* | 87.73* | 41.46* | 81.18 | movement -0.3 |
| + push 64 | 96.9 | 87.4 | 92.4 | 86.6 | 39.5 | 80.56 | vs frozen: MNIST better on 4/5 seeds, Organs worse on every seed, CIFAR worse on 4/5 |
| + push 64 + retina | 96.68* | 87.56* | 92.51* | 88.05* | 40.63* | 81.08 | level with frozen (MNIST +0.2, Fashion 0, KMNIST -0.1, Organs +0.3, CIFAR -0.9) |
| + tiling 0.1 | 95.93* | 86.35* | 91.02* | 86.03* | 38.94* | 79.64 | worse on every set (-1 to -2) |
| 36 fields, 3 px, moving (fovea) | 94.85* | 85.31* | 87.16* | 78.01* | 32.89* | 75.64 | first time moving beats frozen |
| 36 fields, 3 px, frozen | 93.51* | 84.87* | 85.52* | 78.22* | 31.94* | 74.80 | per-seed: MNIST +1.3 (5/5), Fashion +0.4 (4/5), KMNIST +1.7 (5/5), Organs -0.2, CIFAR +1.0 (3/5) |
| 36 neurons, whole image | 95.29* | 87.75* | 90.63* | 87.44* | 36.65* | 79.54 | fields cost ~4 points |
| 36 fields, 3 px, bouncing edge | 95.1 | 85.4 | 87.3 | 78.4 | 33.5 | 75.94 | +0.3 vs dead stop, +1.14 vs frozen |
| 36 fields, 5 px, moving / frozen | 95.80* / 95.35* | 86.35* / 86.48* | 90.43* / 89.07* | 82.53* / 80.81* | 35.57* / 35.91* | 78.14 / 77.52 | +0.62 |
| 36 fields, 8 px, moving / frozen | 95.66* / 95.56* | 87.23* / 86.92* | 91.06* / 90.70* | 85.25* / 85.15* | 36.30* / 37.28* | 79.10 / 79.14 | 0: gain fades as fields widen |
| dev-11 = 36 fields, 5 px + bounce | 95.8 | 86.5 | 90.3 | 81.6 | 35.7 | 77.98 | bounce gain gone at 5 px (-0.16 vs dead stop) |
| 64 fields: moving / frozen / whole image | 96.63* / 96.48* / 96.22* | 87.49* / 87.57* / 87.91* | 92.52* / 91.62* / 92.57* | 85.99* / 86.45* / 91.79* | 39.24* / 38.46* / 39.45* | 80.36 / 80.14 / 81.60 | +0.22; KMNIST +0.9 (5/5 seeds) |
| 81 fields: moving / frozen / whole image | 97.06* / 96.62* / 96.67* | 87.95* / 87.83* / 88.57* | 93.20* / 92.87* / 93.18* | 88.84* / 88.82* / 92.97* | 40.67* / 40.93* / 40.89* | 81.54 / 81.40 / 82.48 | +0.14; MNIST moving 97.1 beats dev-9 96.8 |
| 36 fields + learned widths | 95.59* | 87.40* | 91.22* | 85.74* | 36.41* | 79.26 | +1.28 vs dev-11; Organs +4.1 |
| 36 fields + learned widths, frozen | 95.70* | 87.28* | 90.62* | 84.76* | 37.09* | 79.10 | movement +0.16 |
| 81 fields + learned widths | 96.70* | 88.24* | 93.41* | 90.83* | 41.03* | 82.02 | +0.48 vs fixed widths |
| 81 fields + learned widths, frozen | 96.86* | 88.09* | 93.94* | 90.29* | 41.76* | 82.20 | best weight-trained field model; movement -0.18 |
| + local wiring layers 1-2 (8 px), moving / frozen | 96.49* / 96.61* | 87.66* / 87.85* | 93.02* / 93.05* | 89.69* / 89.89* | 39.88* / 40.77* | 81.36 / 81.62 | costs ~0.6; movement -0.26 |
| + fixed wiring (layer 1 -> 2 not learned), moving / frozen | 95.6 / 95.1 | 86.8 / 86.5 | 91.7 / 91.2 | 84.7 / 83.5 | 37.7 / 34.5 | 79.30 / 78.16 | +1.14; moving better on 21 of 25 seed pairs |
| + hybrid (layer 1 -> 2 at 0.1x rate), moving / frozen | 96.23* / 96.00* | 87.42* / 87.68* | 92.15* / 92.24* | 87.81* / 87.17* | 38.72* / 38.83* | 80.46 / 80.38 | +0.08, level |

\* per-set values computed from history.csv (seed means); averages are the notebook's. Learned widths grew from 5 px to a median of ~7-8 px (range 5-10) on seed 1.

Push size, MNIST seed 1 (**1 seed**), 9 epochs: push 1x 96.05, 4x 96.40, 16x 96.55, 64x 97.00 (fields moved 6.7 px; at 1x only 0.8 px), 256x 96.95 (jitters). Push 64 alone left 16 of 121 first-layer neurons off the image; the retina constraint brought that to 0. Tiling at full strength oscillated; 0.1 was stable.

Conclusion of the line: movement pays only when something scarce depends on position and nothing else can adapt. Every bit of weight learning given back buys accuracy and takes movement's job. This led to dev-12.

#### 4.6 Learning rules and training

| Experiment | Setup | Organs | CIFAR | Conclusion |
|---|---|---|---|---|
| dev-4 (none) | 3 epochs, 3 seeds | 83.9 | 31.7 | - |
| cosine learning-rate decay | same | 87.8 | 35.4 | fixes late bounce |
| 9 epochs + cosine | same | 92.4 | 37.3 | dev-4 was under-trained |
| softer surrogate (`--slope 5`) | same | 86.5 | 31.9 | adopted as dev-5 |
| stronger readout (`--readout-scale 15`) | same | 82.7 | 27.6 | hurts |
| no activity rule | same | 83.8 | 32.6 | neutral |

Training-length check: the standard spiking net catches up on the digit sets with 9 epochs; SPARC-dev-5's edge over it at 9 epochs is CIFAR (+15.0), Organs (+0.9) and Fashion (+0.8).

#### 4.7 Local learning (no backpropagation; dev-12 settings)

| Experiment | Setup | Moving | Frozen | Conclusion |
|---|---|---|---|---|
| dev-12 with backprop into the answers | MNIST seed 1, 9 epochs | 76.2 | 61.7 | reference |
| Local learning, first version | MNIST seed 1, 9 epochs | 36.5 | 35.8 | learns, plateaus by epoch 2 |
| Readout fix (answer neurons integrate without firing) | MNIST, 1 epoch | 23% -> 40% | - | - |
| Linear probe on layer rates | MNIST seed 1 | layer 2: 30.7%; layer 1: 73.4%; pixels 89.3% | - | fixed distance-only wiring blurs information |
| + shortcut (answers also hear layer 1) | MNIST seed 1, 9 epochs | - | 80.7 | - |
| + depolarisation (NMDA-like) gate, need passed through shortcuts | same | - | 84.1 | layer-1 position signal 0.47 -> 0.88 aligned with exact gradient |
| push 64 / 8 / 2 | same | 66.2 / 82.2 / 83.2 | 84.1 | movement loses; runs peak ~77% then decline |
| push 0 (physics only) | same | 80.9 | 84.1 | harmless |
| `--tiling 0.1` | same | 67% (spread kept at 8.3 px) | - | crowding is not the cause |
| fixed widths | same | 64% | - | widths not the cause |
| only layer 2 moves (`--move-layers 1`) | same | 84.25 | 84.1 | level |
| only layer 1 moves (`--move-layers 0`) | same | peak 76%, decays to 61% | - | layer-1 movement is the cause |
| push smoothing 0.9 / 0.99 | same | 60.8 / 57.4 | - | a steady bias, not noise |
| backprop + shortcut + moving fields | same | 88.9 | - | shortcut is not the cause |
| sliding baseline for the need (BCM-like) | same | 86.15 | 83.9 | +2.25, no decay; always on afterwards |
| = SPARC-dev-13, five sets | 5 sets, 9 epochs, 5 seeds | 66.68 | 62.92 | +3.76, better on 24 of 25 seed pairs |

All rows except the last are **1 seed** (MNIST seed 1).

#### 4.8 Ion-channel neurons (Hodgkin-Huxley type; MNIST seed 1, **1 seed**)

Single neuron: rests at -70.4 mV; threshold 2-3 uA/cm^2; spikes peak at +48 mV; 28 / 84 / 151 / 212 Hz at 3 / 5 / 8 / 12 uA/cm^2; inter-spike gap stretches x2.2 over a second at 3 uA/cm^2.

| Run | Epochs | Moving | Frozen | Note |
|---|---|---|---|---|
| dev-13 + ion channels | 1 | 63 | - | 121 s per epoch, ~40x integrate-and-fire |
| dev-13 + ion channels, input gain 0.5 | 9 | 74.15 | 81.85 | integrate-and-fire dev-13: 86.15 / 83.9 |
| gate from tick-average subthreshold voltage | 9 | 72.35 | 81.45 | no better; kept as the more faithful gate |
| input gain 8 | 9 | 83.3 | 84.3 | frozen matches integrate-and-fire |
| gain 8, push 16 | 9 | 84.55 | 84.3 | - |
| gain 8, push 4 (candidate baseline) | 9 | 87.8 | 84.3 | +3.5; above integrate-and-fire dev-13 |

Input-gain calibration (homeostasis only, then a linear readout on layer 1): gain 0.5 silent after 60 steps (10%); gain 2: 68.9%; gain 8: 72.0% (integrate-and-fire 73.4%).

#### 4.9 Ion-channel feature tests (push 4, MNIST seed 1, 9 epochs, **1 seed**; baseline 87.8, frozen 84.3)

| Feature | Held-out | vs baseline |
|---|---|---|
| conductance synapses (AMPA / NMDA / GABA-A) | 87.45 | -0.35 |
| turnover 0.05 | 87.25 | -0.55 |
| blood vessels | 86.65 | -1.15 |
| gap junctions (+ interneurons) | 86.45 | -1.35 |
| diffusion 0.5 | 86.4 | -1.4 |
| conduction speed 300 | 85.9 | -1.9 |
| astrocytes | 85.55 | -2.25 |
| sleep 0.1 | 85.05 | -2.75 |
| interneurons (fast-spiking) | 84.8 | -3.0 |
| membrane noise 2 | 84.45 | -3.35 |
| myelination (+ speed 300) | 84.2 | -3.6 |
| dendrites (two compartments) | 83.8 | -4.0 |
| recurrent 0.1 | 83.6 | -4.2 |
| short-term plasticity | 83.45 | -4.35 |
| centre-surround retina | 82.0 | -5.8 |
| energy budget | 81.95 | -5.85 |
| release probability 0.9 | 81.55 | -6.25 |
| max 12 synapses | 77.7 | -10.1 |
| release probability 0.75 | 74.85 | -12.95 |
| release probability 0.5 | 64.95 | -22.85 |
| all of batch 1 | 58.45 | -29.35 |
| everything | 48.05 | -39.75 |
| near-neutral group (conductance, turnover, blood, interneurons + gap junctions, diffusion), moving | 82.35 | -5.45 |
| the same group, frozen | 83.35 | frozen wins by 1.0 |

1-epoch smoke tests with everything on: batch 1 features 56%; batch 2 features 62%; batch 3 features 75%.

Conclusion: no feature raises accuracy on its own at 9 epochs; the losses add up. All stay as switches, off by default.

#### 4.10 Release sites and viewing time (same setup, **1 seed**)

| Run | Held-out | vs baseline 87.8 |
|---|---|---|
| p 0.5, 1 contact, mean kept | 63.05 | -24.75 |
| p 0.5, 5 contacts | 77.4 | -10.4 |
| p 0.5, 10 contacts | 81.65 | -6.15 |
| p 0.9, 5 contacts | 85.95 | -1.85 |
| 60 ms, no failures | 87.35 | -0.45 (computed) |
| 60 ms, p 0.9 x 5 contacts | 87.8 | 0 |
| 100 ms, p 0.9 x 5 contacts | 86.7 | -1.1 (computed) |

Conclusion: the loss is the randomness, not the weaker mean. Several contacts per connection plus 60 ms of viewing make realistic release failures cost nothing. 60 ms runs take about twice as long.

#### 4.11 Speed, profiling and engines

| Change | Setup | Effect on time | Effect on accuracy |
|---|---|---|---|
| Spikes routed by matrix multiplies (grouped by delay) | dev-3, batch 64 | 136 -> 31 ms per batch (standard spiking net 57 -> 5 ms); epoch ~70 s -> 44 s -> 30 s -> 24 s with later cuts | identical |
| `torch.compile` | dev-3 tick / whole loop | 33 vs 31 ms (no gain) / 57 ms (slower) | identical; not used |
| Batch 128 | dev-6, 5 sets, 5 seeds | 55 s -> 37 s (1.5x) | avg 79.5 -> 79.2 |
| 30 ms per image | same | 55 s -> 34 s (1.6x) | avg 80.0 |
| Both (= dev-7) | same | 55 s -> 21 s (2.6x) | avg 79.7 |
| Compiled numba engine | dev-7, 5 seeds | learning step 21.7 -> 7.4 ms; 3 epochs 21.8 -> 11.1 s | old / new: MNIST 95.43 / 95.38, Fashion 86.88 / 86.57, KMNIST 91.71 / 91.80, Organs 88.09 / 87.89, CIFAR 36.58 / 36.46 |
| 20 ms per image | dev-7 compiled, 5 sets, 5 seeds | 11.3 -> 9.2 s (1.2x) | avg 79.3 (dev-7 79.6) |
| Batch 256, same rate | same | 8.6 s (1.3x) | avg 78.5 (Organs -3.2) |
| 20 ms + batch 256 | same | 6.7 s (1.7x) | avg 77.9 |
| Batch 256, rate 0.0042 | same | - | avg 79.0 |
| Batch 256, rate 0.006 (= dev-8) | same | 8.6 s (1.3x) | avg 79.5 |
| 20 ms + batch 256 + rate 0.006 | same | 6.7 s (1.7x) | avg 79.3 |
| Engine 2 (spike-driven, by source) | dev-8 | forward 3.9 -> 2.5 ms, backward 6.7 -> 4.1 ms; MNIST 3 epochs 7.7 -> 5.85 s (1.3x) | avg 79.5 -> 79.4 |
| Engine 3 (batch side by side in backward) | dev-9 | backward 6.9 -> 3.5 ms; step 13.4 -> 10.0 ms; MNIST 9 epochs 23.5 -> 18.3 s | avg 83.25 (engine 2 83.16) |
| Bookkeeping cut | dev-9 | MNIST 9 epochs 18.3 -> 16.4 s; step ~10.3 -> ~9.4 ms; rewiring 0.72 -> 0.26 ms | identical seed for seed |
| 25 ms per image | dev-9, 5 sets, 5 seeds | 16.3 -> 15.0 s | 96.9 / 88.8 / 94.1 / 94.2 / 41.5, avg 83.11 |
| 20 ms per image | same | 16.3 -> 14.3 s | 97.0 / 88.2 / 93.9 / 94.4 / 41.9, avg 83.10 (Fashion clearly worse); 30 ms kept |

Profile of a dev-8 learning step (256 images): compiled forward 4.6 ms, backward 6.6 ms, rest of forward/backward 2.4 ms, Adam 0.8 ms, physics 1.2 ms, rewiring 0.6 ms; 14.6 ms in all. dev-9 step: ~16 ms vs the dense net's ~3.3 ms. dev-9 vs dense, MNIST 9 epochs: 23.5 s vs 4.6 s (later 16.3-16.4 s, 3.6x); prediction 0.0146 vs 0.0003 ms per image.

#### 4.12 Gate lookup table (ion-channel engine, MNIST, 30 ms)

Profile: the compiled ion-channel ticks take 97% of the time (100 s of 104 at 30 ms; 197 s of 200 at 60 ms). Larger integration steps drift (0.05 ms: up to 6.9 ms spike shift over 1 s; 0.1 ms loses spikes). A 0.1 mV table keeps single-neuron spike times within 0.03 ms and trains 2.1x faster (9 epochs: 15 -> 7.3 min; one epoch 110 s exact vs 50 s table).

| Seed | Exact | 0.1 mV table | 0.01 mV table |
|---|---|---|---|
| 1 | 87.8 | 87.15 | 86.1 |
| 2 | 86.65 | 85.15 | 85.95 |
| 3 | 83.75 | 83.2 | 83.6 |
| Mean | 86.07 | 85.17 | 85.22 |

3 seeds, 9 epochs. Conclusion: a 10x finer table does not close the gap (-0.85 vs exact), so resolution is not the cause. Exact rates stay the default; `--gate-table` is for quick exploration only.

#### 4.13 Move/lock cycles and adaptive push (dev-14 candidate; ion channels, push 4, 0.1 mV table, MNIST seed 1, 10 epochs, **1 seed**)

| Run | Held-out | Control | Edge |
|---|---|---|---|
| now (move + learn together) | 85.4 | now-frozen 84.45 | +0.95 |
| once (move 3 epochs, then lock) | 85.45 | now-frozen 84.45 | +1.0 |
| cycles (1 epoch move / 1 lock, weights always learn) | 86.15 | now-frozen 84.45 | +1.7 |
| cycles-turns (weights learn only while locked) | 78.95 | turns-frozen 81.95 | -3.0 |
| cycles-shrink (turns, push halves each cycle) | 78.8 | turns-frozen 81.95 | -3.15 |
| cycles-adapt (delta-bar-delta per neuron) | 83.75 | now-frozen 84.45 | -0.7 (-2.4 vs cycles) |
| turns-adapt | 76.65 | turns-frozen 81.95 | -5.3 |
| cycles-adapt-relative (gains kept at mean 1) | 84.05 | now-frozen 84.45 | -0.4 (-2.1 vs cycles) |

Conclusion: fixed cycles with weights always learning are the best schedule so far (+0.75 over "now"). Strict turns hurt, and letting the push adapt (in total or per neuron) hurts. One seed only: needs the five-set check before it counts. (The "Edge" values for the adapt rows are differences against the listed control, computed here; the notebook states only the differences against plain cycles.)

---

### 5. Single-seed vs multi-seed summary

| Result group | Seeds |
|---|---|
| dev-1 to dev-3 MNIST benchmarks | 3 (1-epoch sweeps: 2) |
| dev-4, dev-5 five-set suites (raw, norm, centre, learning, 9-epoch, fixes) | 3 |
| Gain sweep, dev-6, dev-7, dev-8, engine checks, edge-neuron tests, wiring / light / combo tests, dev-9 tick tests | 5 |
| Wide comparison (15 x 12) | 3 (gradient boosting: 1 deterministic fit) |
| Final benchmark (12 x 12) | 3 (CNN and GRU: 2; boosting and kNN: 1) |
| All dev-11 receptive-field / fovea / width / wiring tests, dev-12, dev-13 | 5 |
| Field push sweep, all local-learning debugging | 1 (MNIST seed 1) |
| Ion-channel calibration, feature batches 1-4, release sites, viewing time, move/lock cycles, adaptive push | 1 (MNIST seed 1) |
| Gate-table check | 3 |
| Timing / speed numbers | 1 run each (MNIST seed 1, each model alone unless stated) |

---

### 6. Notes on the numbers (where sources differ)

- **dev-3 headline:** 89.6 ±0.9 at the time; later re-read as 90.8 after an evaluation fix (the old per-epoch figure could come from a check before the epoch's end). Both appear in the notebook.
- **dev-9 average:** 83.2 (engine 2, per-set 96.9 / 88.6 / 94.2 / 94.3 / 41.8), 83.16 (the same run, two decimals), 83.25 (engine 3) and 83.24 (used as "dev-9" in every later comparison). history.csv gives 83.25 for engine 3.
- **Rounding of averages:** the notebook averages per-set values already rounded to one decimal, so means computed from history.csv differ slightly: dev-12 57.82 vs 57.84; dev-13 66.68 vs 66.65; dev-11 77.98 vs 77.95; first-field-test frozen 81.18 vs 81.17; dev-9 frozen 83.02 vs 83.03.
- **Timing differences between notebook and reports:** dev-7 (compiled) 11.3 s in the notebook vs 11.6 s in its suite report; batch 256 at rate 0.006 8.6 s (1.3x) in the notebook vs 9.4 s (1.2x) in the rate report (the notebook says it took times "from the fair timing run"); dev-6 "both" 2.6x in the notebook vs 2.7x / 20.8 s in the report; dev-6 55 s vs 55.3 s. dev-8 training time is 8.6 s, 5.85 s (engine 2) or 4.8 s (wide comparison), from different engines and timing setups.
- **dev-5/6 speed:** the notebook says "about 0.7 ms per image" before the compiled engine; the wide comparison later lists dev-6 at 0.103 ms per training image. Different engines; the 0.7 figure is not directly comparable.
- **dev-11 frozen control:** the +0.46 edge compares dev-11 (5 px + bouncing edge) with frozen 5 px fields without a bounce (77.52); the notebook does not list a separate frozen-with-bounce run.
- **Naming:** the first receptive-field test (121 fields, 3 px) was later renamed s11-r3, but its saved results still say "sparc-11". The final benchmark's report is "final-benchmark_sparc-dev-10" (20:12). In the timing file, the frozen model is labelled "SPARC-dev-1 variant".
- **Baselines inside the ion-channel work:** feature tests use the exact engine (baseline 87.8, frozen 84.3), while the move/lock cycles use the 0.1 mV table (their "now" run is 85.4, frozen 84.45). The two groups are not directly comparable.
- **Five-set "Organs" vs "Organ A":** the same data set (OrganAMNIST); the 12-set tables also have "Organs C" (OrganCMNIST).
- **dev-14 five-set check:** not done yet (a first attempt was stopped early), so dev-14 is not a confirmed version.
- **Held-out vs official test:** the wide comparison (held-out, 3 epochs) and the final benchmark (official test splits, early stopping) give very different numbers for the same data sets (for example Organs A 87.4 vs 71.4 for SPARC). They should not be mixed in one table.

## Contributing

Read [SKILLS.md](SKILLS.md) first. The short version:
- Make one change at a time, behind a switch that's off by default.
- Keep the old version restorable.
- Measure against the previous model *and* the frozen control: screen on MNIST seed 1, confirm on five sets
  x 5 seeds.
- Log every result in `docs/DESIGN.md`, failures included.

## References

- Pospischil et al. (2008), *Minimal Hodgkin-Huxley type models for different classes of cortical and thalamic
  neurons*, Biol. Cybern.: the ion-channel neurons.
- Katz (1954) and later quantal-release work: release sites and failures.
- Pinsky and Rinzel (1994): two-compartment neurons (`--dendrites`).
- Bienenstock, Cooper and Munro (1982): the sliding threshold behind the local learning baseline.
- Neftci, Mostafa and Zenke (2019), *Surrogate gradient learning in spiking neural networks*.

## License

MIT. See [LICENSE](LICENSE). The data sets keep their own licenses (MedMNIST: CC BY 4.0; CIFAR-10, MNIST, Fashion-MNIST, KMNIST, EMNIST, SVHN: see their sources).
