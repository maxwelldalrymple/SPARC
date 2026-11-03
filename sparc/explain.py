"""Show the resultant vector calculation for one node of a recorded run, connection by connection,
so it can be checked by hand against what the viewer draws.

    .venv/bin/python -m sparc.explain --run resultant --node H2 --frame 10
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import reference


def fmt(v):
    return "(" + ", ".join(f"{x:9.4f}" for x in v) + ")"


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain one node's resultant vector")
    parser.add_argument("--run", default="resultant", help="run folder in runs/")
    parser.add_argument("--node", required=True, help="node name, e.g. H2")
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()

    d = Path("runs") / args.run
    m = json.loads((d / "manifest.json").read_text())
    n, e, frames = m["nodes"], m["edges"], m["frames"]
    if args.node not in m["node_ids"]:
        raise SystemExit(f"No node {args.node} in run {args.run}")
    if not 0 <= args.frame < frames:
        raise SystemExit(f"Frame must be 0..{frames - 1}")
    node = m["node_ids"].index(args.node)
    f = args.frame

    positions = np.fromfile(d / "positions.bin", dtype="<f4").reshape(frames, n, 3).astype(np.float64)
    edges = [tuple(x) for x in np.fromfile(d / "edges.bin", dtype="<u4").reshape(e, 2).tolist()]
    weight_frames = m["weight_frames"]
    snapshot = max(i for i, start in enumerate(weight_frames) if start <= f)
    counts = m.get("weight_counts") or [e] * len(weight_frames)
    offset = sum(counts[:snapshot])
    weights = np.fromfile(d / "weights.bin", dtype="<f4")[offset:offset + counts[snapshot]].astype(np.float64).tolist()
    edges = edges[: counts[snapshot]]  # connections that exist at this frame
    pos = positions[f].tolist()

    print(f"Node {args.node}, frame {f}, position {fmt(pos[node])}")
    print("Each connection pulls with strength abs(weight) along the unit vector toward the other node.\n")
    print(f"{'other':>6} {'weight':>9} {'distance':>9}   {'unit vector toward other':^33}   {'pull = abs(w) x unit':^33}")
    pulls = reference.node_pulls(node, pos, edges, weights)
    for other, w, pull in pulls:
        dist = math.dist(pos[node], pos[other])
        unit = [p / abs(w) for p in pull] if w else [0.0, 0.0, 0.0]
        print(f"{m['node_ids'][other]:>6} {w:9.4f} {dist:9.2f}   {fmt(unit)}   {fmt(pull)}")

    total = reference.resultant(node, pos, edges, weights)
    length = math.sqrt(sum(x * x for x in total))
    print(f"\n{len(pulls)} connections. Sum of pulls (resultant): {fmt(total)}  length {length:.4f}")

    if m.get("resultants"):
        saved = np.fromfile(d / "resultants.bin", dtype="<f4").reshape(frames, n, 3)[f, node]
        diff = float(np.abs(saved - np.array(total)).max())
        print(f"Recorded in the run (what the viewer draws):  {fmt(saved)}  difference {diff:.2e}")

    physics = m.get("physics")
    bias_snapshot = max(i for i, start in enumerate(m["bias_frames"]) if start <= f)
    bias = float(np.fromfile(d / "biases.bin", dtype="<f4").reshape(-1, n)[bias_snapshot, node])
    scale = m.get("bias_scale", [1.0] * n)[node]  # relative mass = abs(bias) / starting bias range
    is_output = m["layers"][m["node_layer"][node]]["kind"] == "output"
    if is_output:
        print("This is an output node: pinned, mass 1, it never moves.")
    elif physics and physics["mode"] == "mass" and length > 0:
        mass = max(abs(bias) / scale, physics["min_mass"])
        expected = [x / mass * physics["scale"] for x in total]
        step = math.sqrt(sum(x * x for x in expected))
        capped = step > physics["max_step"]
        if capped:
            expected = [x * physics["max_step"] / step for x in expected]
        print(f"Mass = abs(bias) / layer range = abs({bias:.4f}) / {scale:.4f} = {mass:.4f}   "
              f"(scale {physics['scale']:.4f} set at the start)")
        print(f"Expected move = resultant / mass x scale:     {fmt(expected)}"
              + (f"  capped from {step:.2f} to {physics['max_step']:.2f}" if capped else ""))
    elif physics and physics["mode"] == "dynamics":
        mass = max(abs(bias) / scale, physics["min_mass"])
        accel = [x / mass * physics["force_scale"] for x in total]
        print(f"Mass = abs(bias) / layer range = abs({bias:.4f}) / {scale:.4f} = {mass:.4f}. Acceleration = resultant / mass x force_scale "
              f"({physics['force_scale']:.4f}): {fmt(accel)}")
        print("Dynamics: velocity += acceleration, then drag, then exact collisions, so the move also "
              "carries momentum from earlier frames.")
    elif length > 0:
        direction = [x / length for x in total]
        print(f"Direction (resultant / length), 1 unit:       {fmt(direction)}")
    if f + 1 < frames:
        move = (positions[f + 1, node] - positions[f, node]).tolist()
        label = f"Actual move to frame {f + 1}:".ljust(46)
        print(f"{label}{fmt(move)}  length {math.dist(move, [0, 0, 0]):.4f}")


if __name__ == "__main__":
    main()
