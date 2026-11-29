---
name: sparc-contribute
description: How to change or extend SPARC (spiking neurons that move in 3D): the one-change-at-a-time protocol, moving-vs-frozen controls, five-set confirmation, where code goes, benchmark recipes and pull-request checks. Use before any change to sparc/, tests/ or the benchmarks.
---

# SKILLS: adding to the SPARC build

This file is the playbook for anyone changing SPARC, people and AI coding agents alike. A copy that Claude Code
loads automatically lives in `.claude/skills/sparc-contribute/SKILL.md`. Keep the two the same.

SPARC is an experiment, and its value is in the measurements. Every rule below exists so that results stay
comparable from one version to the next, and no earlier model is ever lost.

## The change protocol (non-negotiable)

1. **One change at a time.** A change is one idea behind one switch. Add it as a new `sparc.run` flag that is
   off by default, so the previous model still runs exactly as before.
2. **Keep the old version restorable.** Commit before and after. Every confirmed model version gets a git tag,
   `sparc-dev-N`, with a one-line message saying what it is. Benchmark runs save the trained models with their
   settings (`--save-model`, under `checkpoints/<label>/`).
3. **Measure against the previous model and against the same network frozen.**
   - *Moving vs frozen* is SPARC's core claim: movement must earn its keep.
   - The frozen control has the same network, but nothing moves (`--motion random --speed 0 --growth 0 --no-prune`).
   - Add both as named entries in `SPARC_FLAGS` in `sparc/benchmark.py`, for example `s14-cycles` and
     `s13-ion-static`.
4. **Screen cheaply, confirm properly.**
   - *Screen:* MNIST, seed 1. This is a quick yes/no.
   - *Confirm:* all five sets (MNIST, Fashion-MNIST, KMNIST, OrganAMNIST, CIFAR-10 gray 28 x 28) x 5 seeds.
   - Judge each data set separately, not only on the average. Report how many seed pairs moving wins.
   - A single seed never counts as a result.
5. **Never trade accuracy silently.** A speed-up that costs accuracy, like the gate lookup table (2.1x faster,
   about 0.9 points lower), ships as an opt-in switch with its cost written next to it.
6. **Log everything, including failures.** Each experiment gets a dated entry in `docs/DESIGN.md`. The entry
   gives the setup (data, seeds, epochs, flags), a table of numbers and the conclusion. Negative results stay.
   They're why the current design is what it is.
7. **Versioning.**
   - A new `sparc-dev-N` is declared only after the five-set confirmation.
   - Its flag set is registered as `SPARC_FLAGS["sparc-N"]`, its description goes in `DESCRIPTIONS`, and the
     version history in the README is updated.

## Where things go

| You are adding | Put it in |
|---|---|
| a neuron model or a feature of one | `sparc/ionchannels.py` (Hodgkin-Huxley style, numba) or `sparc/spiking.py` / `sparc/realistic.py` |
| physics (forces, collisions, drag) | `sparc/physics.py`, `sparc/dynamics.py`, `sparc/motion.py` |
| rewiring or plasticity rules | `sparc/network.py`, `sparc/plasticity.py` |
| learning or loss | `sparc/model.py`, `sparc/run.py` (training loop) |
| a new command-line switch | `sparc/run.py` (`argparse`, default = old behaviour) |
| a data set | `sparc/data.py` (`DATASETS`, a loader, 28 x 28 grayscale, a fixed 42,000-image draw) |
| a benchmark model or variant | `sparc/benchmark.py` (`SPARC_FLAGS`, `DESCRIPTIONS`) |
| something recorded for the viewer | `sparc/recorder.py` (an optional file plus a manifest key; old runs must still load) |
| tests | `tests/test_<area>.py` |
| the experiment write-up | `docs/DESIGN.md` (dated entry) and the README results |

## Recipes

**Add and screen a new idea**
```bash
# 1. implement behind a flag, default off; add a test
.venv/bin/python -m pytest -q tests/test_<area>.py            # targeted tests first
# 2. screen: MNIST seed 1 against the current model and its frozen control (benchmark.py entries)
.venv/bin/python -m sparc.benchmark --models <new>,<current>,<current>-static --seeds 1 --data mnist --lr-decay cosine --label screen-<idea>
```

**Confirm on five sets** (long: hours per model on CPU; run it in a terminal multiplexer)
```bash
for d in mnist fashion kmnist organamnist cifar10; do
  .venv/bin/python -m sparc.benchmark --models <new>,<current>,<current>-static --seeds 1,2,3,4,5 \
    --data $d --lr-decay cosine --label <new>-check-$d
done
.venv/bin/python -m sparc.benchmark_suite "<new>" results/benchmarks/*<new>-check-*.json   # one report over the sets
```

**Watch it learn.** Record with `sparc.run --name <run>`, then open it in the Axon Atlas, a
separate repo that serves this checkout's `runs/`.

## Code style

- Plain Python with numpy, torch and numba. Hot loops are numba `njit(cache=True)`. Keep the exact path as the
  default and any approximation behind a flag.
- Comments say *why* and give units (ms, mV, space units).
- No new dependencies without a reason in the pull request. Add any new one to `requirements.txt`.

## Before you open a pull request

- `.venv/bin/python -m pytest -q tests` passes. The full suite takes about 30 s.
- The old model's numbers reproduce. Run the current model on MNIST seed 1 and compare with the README.
- `docs/DESIGN.md` has the entry, and the README results include your numbers (with seeds and epochs).
- One change per pull request.
