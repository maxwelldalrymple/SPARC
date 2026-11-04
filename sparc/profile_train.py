"""Where a training run's time goes, part by part: every stage of a learning step timed on its own.

    python -m sparc.profile_train [--epochs 1] [--data mnist] [sparc.run flags ...]   (default: SPARC-dev-9)

Each stage is timed with wall-clock time (how long it took) and CPU time (how much processor work it used): CPU time
divided by wall time says how many cores the stage really kept busy (about 1 = one core, below 1 = waiting, above 1 =
several threads). "Self" is the stage's own time, without the stages called inside it. Nothing about the model
changes; this only wraps functions with stopwatches.
"""

import sys
import time
from collections import defaultdict

SPARC_8 = ["--rewire", "guided", "--move", "learned", "--settle", "--conduction-speed", "300", "--readout", "voltage",
           "--layers", "11x11,6x6", "--bounds", "550,1000,1000", "--slope", "5", "--gain", "0.4", "--batch", "256",
           "--ticks", "30", "--lr", "0.006"]
SPARC_9 = [*SPARC_8, "--falloff", "0", "--conduction-speed", "1e9", "--density", "0.5", "--lr-decay", "cosine"]

stats = defaultdict(lambda: [0, 0.0, 0.0, 0.0])  # label -> calls, wall, cpu, self wall
stack = []  # (label, start wall, start cpu, wall spent in stages inside it)


def timed(label, fn):
    def wrapper(*args, **kwargs):
        stack.append([label, time.perf_counter(), time.process_time(), 0.0])
        try:
            return fn(*args, **kwargs)
        finally:
            _, w0, c0, inner = stack.pop()
            wall, cpu = time.perf_counter() - w0, time.process_time() - c0
            s = stats[label]
            s[0] += 1
            s[1] += wall
            s[2] += cpu
            s[3] += wall - inner
            if stack:
                stack[-1][3] += wall
    wrapper.__wrapped__ = fn
    return wrapper


def wrap(owner, name, label):
    setattr(owner, name, timed(label, getattr(owner, name)))


def main() -> None:
    import torch

    from . import dynamics, fastspike, ionchannels, model, plasticity, realistic, recorder, run
    stages = [
        (model.Trainer, "step", "learning step (all of it)"),
        (realistic.RealisticModel, "forward", "  forward: whole"),
        (realistic.RealisticModel, "effective_weights", "    connection strengths (distance falloff)"),
        (realistic, "conduction_delays", "    conduction delays"),
        (fastspike, "_forward", "    compiled ticks forward"),
        (realistic.RealisticModel, "_channel_forward", "    ion-channel forward (all of it)"),
        (fastspike, "by_source", "      sort connections by sender"),
        (ionchannels, "forward_hh", "      compiled ion-channel ticks"),
        (realistic.RealisticModel, "local_loss", "  local learning signal"),
        (model, "task_loss", "  loss"),
        (model, "activity_penalty", "  keep-alive rule"),
        (torch.Tensor, "backward", "  backward: whole"),
        (fastspike, "_backward", "    compiled ticks backward"),
        (model.Trainer, "_delta", "  optimizer (Adam) updates"),
        (realistic.RealisticModel, "after_step", "  threshold clamp"),
        (plasticity.StructuralPlasticity, "step", "rewiring"),
        (dynamics.DynamicsMotion, "step", "physics step"),
        (dynamics.DynamicsMotion, "_forces", "  forces"),
        (dynamics, "pull_forces", "    connection pulls"),
        (dynamics, "repulsion_forces", "    personal space"),
        (dynamics, "_repulsion", "      compiled push"),
        (dynamics.DynamicsMotion, "radius", "      node sizes"),
        (recorder.RunRecorder, "record", "recording a frame"),
        (recorder.RunRecorder, "add_frame_image", "recording the frame's image"),
    ]
    for owner, name, label in stages:
        wrap(owner, name, label)
    argv = sys.argv[1:]
    extra = argv if any(a.startswith("--rewire") or a == "--layers" for a in argv) else [*SPARC_9, *argv]
    if "--epochs" not in extra:
        extra = ["--epochs", "1", *extra]
    sys.argv = ["sparc.run", "--dataset", "--holdout", "2000", "--seed", "1", "--name", "profile-train", *extra]
    t0, c0 = time.perf_counter(), time.process_time()
    run.main()
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    steps = stats["learning step (all of it)"][0] or 1

    print(f"\n{steps} learning steps; whole run {wall:.1f} s wall, {cpu:.1f} s CPU ({cpu / wall:.1f} cores busy on average)")
    print(f"{'stage':46s} {'calls':>6s} {'total s':>8s} {'ms/step':>8s} {'self ms/step':>12s} {'cores':>6s}")
    for _, _, label in stages:
        n, w, c, self_w = stats[label]
        if n:
            print(f"{label:46s} {n:6d} {w:8.2f} {w / steps * 1000:8.2f} {self_w / steps * 1000:12.2f} {c / w if w else 0:6.1f}")
    top = sum(stats[l][1] for l in ("learning step (all of it)", "rewiring", "physics step", "recording a frame",
                                    "recording the frame's image"))
    print(f"{'everything else (data, held-out checks, saving, setup)':46s} {'':6s} {wall - top:8.2f}")


if __name__ == "__main__":
    main()
