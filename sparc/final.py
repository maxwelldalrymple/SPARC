"""The final benchmark (owner, 2026-11-03): SPARC-dev-10 against the standard models, every model trained until it stops
improving, scored on each data set's official test images.

    python -m sparc.final run [--workers 7] [--until 17:45]     every job, then the timing pass, then the report
    python -m sparc.final job MODEL DATA SEED                     one job (what `run` starts, one core each)
    python -m sparc.final timing                                  each model alone on MNIST, seed 1 (fair times)
    python -m sparc.final report                                  the PDF and markdown from what has finished

Training, the same rule for every model that learns in epochs: learn from the official training split, check the
validation images after every epoch, halve the learning rate after 2 epochs without a better score, stop after 3
(at most 25 epochs), and score the best version once on the test images. Trees and nearest neighbours learn in one
go (gradient boosting stops on its own validation share). Results: results/final/<data>/<model>_seed<n>.json.
"""

import argparse
import copy
import json
import math
import os
import shutil
import statistics as st
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "final"
SETS = ["emnist", "svhn", "octmnist", "mnist", "fashion", "kmnist", "cifar10", "organamnist", "organcmnist",
        "bloodmnist", "dermamnist", "pneumoniamnist"]  # largest first
SHORT = {"mnist": "MNIST", "fashion": "Fashion", "kmnist": "KMNIST", "emnist": "Letters", "svhn": "SVHN",
         "cifar10": "CIFAR-10", "organamnist": "Organs A", "organcmnist": "Organs C", "octmnist": "Retina",
         "bloodmnist": "Blood", "dermamnist": "Skin", "pneumoniamnist": "Pneumonia"}
# (id, name, family, seeds); spiking ones run through sparc.run --final
MODELS = [
    ("sparc-10", "SPARC-dev-10", "SPARC", 3),
    ("sparc-10-frozen", "SPARC-dev-10 frozen (no movement, no rewiring)", "Spiking", 3),
    ("snn-w2", "Standard spiking net, 121-36", "Spiking", 3),
    ("mlp-w2", "Dense, 121-36 (SPARC's shape)", "Neural", 3),
    ("mlp-128", "Dense, 784-128", "Neural", 3),
    ("cnn", "Small CNN (LeNet)", "Neural", 2),
    ("gru-rows", "GRU reading rows", "Neural", 2),
    ("logistic", "Logistic regression", "Neural", 3),
    ("svm-linear", "Linear SVM", "Neural", 3),
    ("boosted", "Gradient-boosted trees", "Classic", 1),
    ("forest", "Random forest", "Classic", 3),
    ("knn", "5 nearest neighbours", "Classic", 1),
]
NAME = {m: n for m, n, _, _ in MODELS}
FAMILY = {m: f for m, _, f, _ in MODELS}
SEEDS = {m: s for m, _, _, s in MODELS}
SPIKING = ("sparc-10", "sparc-10-frozen", "snn-w2")
CAP, PATIENCE, PLATEAU = 25, 3, 2
COST = {"sparc-10": 6, "sparc-10-frozen": 5, "snn-w2": 6, "cnn": 8, "gru-rows": 5, "boosted": 6, "mlp-w2": 1,
        "mlp-128": 1, "logistic": 0.5, "svm-linear": 0.5, "forest": 1, "knn": 1}  # rough relative time, for ordering
SIZE = {"emnist": 120, "svhn": 68, "octmnist": 97, "mnist": 55, "fashion": 55, "kmnist": 55, "cifar10": 45,
        "organamnist": 35, "organcmnist": 13, "bloodmnist": 12, "dermamnist": 7, "pneumoniamnist": 5}


def sparc_flags(model):
    from .benchmark import SPARC_FLAGS
    if model == "sparc-10":
        return [*SPARC_FLAGS["sparc-9"], "--epochs", str(CAP), "--lr-decay", "none"]
    if model == "sparc-10-frozen":
        f = SPARC_FLAGS["sparc-9"]
        keep = [a for i, a in enumerate(f) if not (a == "--move" or (i and f[i - 1] == "--move"))]
        return [*keep, "--motion", "random", "--speed", "0", "--growth", "0", "--no-prune", "--epochs", str(CAP),
                "--lr-decay", "none"]
    return ["--batch", "64", *SPARC_FLAGS[model], "--epochs", str(CAP), "--lr-decay", "none"]


# ---------- one job ----------

def job_spiking(model, data, seed):
    name = f"final-{data}-{model}-s{seed}"
    args = [sys.executable, "-m", "sparc.run", "--dataset", "--final", "--data", data, "--seed", str(seed),
            "--name", name, *sparc_flags(model), "--patience", str(PATIENCE), "--plateau", str(PLATEAU)]
    t0 = time.perf_counter()
    out = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stdout[-2000:] + out.stderr[-2000:])
    run_dir = ROOT / "runs" / name
    m = json.loads((run_dir / "manifest.json").read_text())
    t, v, f = m["training"], m["training"]["validation"], m["training"]["final"]
    first = m["layers"][0]["rows"] * m["layers"][0]["cols"]
    shutil.rmtree(run_dir)
    return {"accuracy": f["test_accuracy"], "loss": f["test_loss"], "val_accuracy": f["val_accuracy"],
            "epochs": f["epochs"], "best_epoch": f["best_epoch"], "seconds": t["train_seconds"],
            "ms_per_image": t["train_seconds"] / t["train_images"] * 1000, "predict_ms_per_image": f["predict_ms_per_image"],
            "params": m["edge_counts"][-1] + 2 * m["nodes"] + 784 * first, "ops": round(v["synops_per_image"][-1] + 784 * first),
            "neurons": m["nodes"], "ticks": t["ticks"], "model_name": m["model"], "wall": time.perf_counter() - t0}


def job_neural(model, data, seed, tx, ty, vx, vy, sx, sy):
    import torch
    from torch import nn
    from .benchmark import BASELINE_LR, baseline, count_macs, count_units
    torch.manual_seed(seed)
    classes = int(max(ty.max(), sy.max())) + 1
    net = baseline(model, classes)
    loss_fn = nn.functional.multi_margin_loss if model == "svm-linear" else nn.functional.cross_entropy
    opt = torch.optim.Adam(net.parameters(), lr=BASELINE_LR)
    X, Y = torch.from_numpy(tx), torch.from_numpy(ty.astype(np.int64))
    VX, VY = torch.from_numpy(vx), torch.from_numpy(vy.astype(np.int64))
    shuffle = np.random.default_rng(seed + 7)
    best, best_state, best_epoch, stall, seconds, seen, epochs = -1.0, None, 0, 0, 0.0, 0, 0
    for epoch in range(CAP):
        net.train()
        order = torch.as_tensor(shuffle.permutation(len(X)))
        start = time.perf_counter()
        for b in range(0, len(X), 64):
            rows = order[b:b + 64]
            opt.zero_grad()
            loss_fn(net(X[rows]), Y[rows]).backward()
            opt.step()
            seen += len(rows)
        seconds += time.perf_counter() - start
        epochs += 1
        net.eval()
        with torch.no_grad():
            acc = (torch.cat([net(VX[i:i + 2000]) for i in range(0, len(VX), 2000)]).argmax(1) == VY).float().mean().item()
        if acc > best:
            best, best_state, best_epoch, stall = acc, copy.deepcopy(net.state_dict()), epochs, 0
        else:
            stall += 1
            if stall % PLATEAU == 0:
                for g in opt.param_groups:
                    g["lr"] *= 0.5
            if stall >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    SX, SY = torch.from_numpy(sx), torch.from_numpy(sy.astype(np.int64))
    with torch.no_grad():
        start = time.perf_counter()
        logits = torch.cat([net(SX[i:i + 2000]) for i in range(0, len(SX), 2000)])
        predict = time.perf_counter() - start
    return {"accuracy": (logits.argmax(1) == SY).float().mean().item(),
            "loss": nn.functional.cross_entropy(logits, SY).item(), "val_accuracy": best, "epochs": epochs,
            "best_epoch": best_epoch, "seconds": seconds, "ms_per_image": seconds / seen * 1000,
            "predict_ms_per_image": predict / len(SX) * 1000, "params": sum(p.numel() for p in net.parameters()),
            "ops": count_macs(net), "neurons": count_units(net), "ticks": 1}


def job_classic(model, data, seed, tx, ty, vx, vy, sx, sy, threads):
    import torch
    from torch import nn
    if model == "knn":
        X, Y = torch.from_numpy(tx), torch.from_numpy(ty.astype(np.int64))
        classes = int(max(ty.max(), sy.max())) + 1
        start = time.perf_counter()
        votes = []
        for i in range(0, len(sx), 250):
            near = torch.cdist(torch.from_numpy(sx[i:i + 250]), X).topk(5, largest=False).indices
            votes.append(nn.functional.one_hot(Y[near], classes).sum(1).float())
        predict = time.perf_counter() - start
        scores = torch.cat(votes)
        probs = (scores + 1e-3) / (scores + 1e-3).sum(1, keepdim=True)
        sy_t = torch.from_numpy(sy.astype(np.int64))
        return {"accuracy": (scores.argmax(1) == sy_t).float().mean().item(), "loss": nn.functional.nll_loss(probs.log(), sy_t).item(),
                "val_accuracy": None, "epochs": 0, "best_epoch": 0, "seconds": 0.0, "ms_per_image": 0.0,
                "predict_ms_per_image": predict / len(sx) * 1000, "params": tx.size, "ops": tx.size, "neurons": None, "ticks": 1}
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    if model == "forest":
        clf = RandomForestClassifier(n_estimators=100, n_jobs=threads, random_state=seed)
    else:  # stops when its own validation share (10% of the training images) stops improving
        clf = HistGradientBoostingClassifier(max_iter=100, early_stopping=True, n_iter_no_change=10, random_state=seed)
    start = time.perf_counter()
    clf.fit(tx, ty)
    seconds = time.perf_counter() - start
    start = time.perf_counter()
    probs = clf.predict_proba(sx)
    predict = time.perf_counter() - start
    full = np.full((len(sy), int(max(ty.max(), sy.max())) + 1), 1e-7)
    full[:, clf.classes_] += probs
    if model == "forest":
        nodes = sum(t.tree_.node_count for t in clf.estimators_)
        depth = sum(t.tree_.max_depth for t in clf.estimators_)
        rounds = 100
    else:
        grown = [t for stage in clf._predictors for t in stage]
        nodes = sum(len(t.nodes) for t in grown)
        depth = sum(int(t.nodes["depth"].max()) for t in grown)
        rounds = clf.n_iter_
    return {"accuracy": float((clf.classes_[probs.argmax(1)] == sy).mean()),
            "loss": float(-np.log(full[np.arange(len(sy)), sy] / full.sum(1)).mean()), "val_accuracy": None,
            "epochs": rounds, "best_epoch": rounds, "seconds": seconds, "ms_per_image": seconds / len(tx) * 1000,
            "predict_ms_per_image": predict / len(sx) * 1000, "params": int(nodes), "ops": int(depth), "neurons": None, "ticks": 1}


def run_job(model, data, seed, threads=1):
    import torch
    torch.set_num_threads(threads)
    if model in SPIKING:
        return job_spiking(model, data, seed)
    from .data import load_official, pixels
    tx, ty, vx, vy, sx, sy = load_official(data)
    # every model sees the same inputs: pixels centred on the training images' mean (as SPARC sees them)
    flat, rest = pixels(tx, len(tx), "centre", also=np.concatenate([vx, sx]))
    v, s = rest[:len(vx)], rest[len(vx):]
    if model in ("knn", "forest", "boosted"):
        return job_classic(model, data, seed, flat, ty, v, vy, s, sy, threads)
    return job_neural(model, data, seed, flat, ty, v, vy, s, sy)


def result_path(model, data, seed):
    return OUT / data / f"{model}_seed{seed}.json"


# ---------- all of them ----------

def jobs():
    """Seed 1 of everything first (so a whole table exists early), then seed 2, then 3; biggest first in each."""
    out = []
    for seed in (1, 2, 3):
        batch = [(m, d, seed) for m, *_ in MODELS for d in SETS if seed <= SEEDS[m]]
        out += sorted(batch, key=lambda j: -COST[j[0]] * SIZE[j[1]])
    return out


def log(msg):
    OUT.mkdir(exist_ok=True)
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(OUT / "progress.log", "a") as f:
        f.write(line + "\n")


def run_all(workers, until):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    todo = [j for j in jobs() if not result_path(*j).exists()]
    tries = {j: 0 for j in todo}
    running = []
    log(f"{len(todo)} jobs to run, {workers} at a time, no new starts after {until:%H:%M}")
    while todo or running:
        while todo and len(running) < workers and datetime.now() < until:
            j = todo.pop(0)
            tries[j] += 1
            p = subprocess.Popen([sys.executable, "-m", "sparc.final", "job", *map(str, j)], cwd=ROOT, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            running.append((j, p))
        if datetime.now() >= until and todo:
            log(f"time's up: {len(todo)} jobs not started (the report marks what's missing)")
            todo = []
        time.sleep(2)
        for j, p in list(running):
            if p.poll() is None:
                continue
            running.remove((j, p))
            out = p.stdout.read()
            if p.returncode == 0 and result_path(*j).exists():
                log(f"done {j[0]} {j[1]} seed {j[2]}: {out.strip().splitlines()[-1] if out.strip() else ''}")
            elif tries[j] < 3:
                log(f"FAILED {j} (try {tries[j]}), retrying: {out.strip()[-300:]}")
                todo.insert(0, j)
            else:
                log(f"GAVE UP on {j} after 3 tries: {out.strip()[-300:]}")


def timing():
    """Each model alone (4 threads; SPARC's compiled ticks on the performance cores), MNIST, seed 1, full training."""
    OUT.mkdir(exist_ok=True)
    path = OUT / "timing.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for m, *_ in MODELS:
        if m in done:
            continue
        r = run_job(m, "mnist", 1, threads=4)
        done[m] = r
        path.write_text(json.dumps(done, indent=1))
        log(f"timing {m}: {r['seconds']:.1f} s, {r['epochs']} epochs, test {100 * r['accuracy']:.2f}%")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("model")
    j.add_argument("data")
    j.add_argument("seed", type=int)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=7)
    r.add_argument("--until", default=None, help="HH:MM: no new jobs after this (the timing pass and report follow)")
    r.add_argument("--timing-until", default=None, help="HH:MM: skip the timing pass if it would start after this")
    sub.add_parser("timing")
    sub.add_parser("report")
    a = p.parse_args()
    if a.cmd == "job":
        res = run_job(a.model, a.data, a.seed)
        path = result_path(a.model, a.data, a.seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1))
        print(f"test {100 * res['accuracy']:.2f}%, {res['epochs']} epochs, {res['seconds']:.1f} s")
    elif a.cmd == "run":
        hhmm = lambda s: datetime.combine(datetime.now().date(), datetime.strptime(s, "%H:%M").time())
        run_all(a.workers, hhmm(a.until) if a.until else datetime.max)
        if not a.timing_until or datetime.now() < hhmm(a.timing_until):
            try:
                timing()
            except Exception as e:  # the report still gets written, from the side-by-side times
                log(f"timing pass failed: {e}")
        else:
            log("timing pass skipped (out of time): the report uses the side-by-side times")
        from .final_report import main as report
        report()
    elif a.cmd == "timing":
        timing()
    else:
        from .final_report import main as report
        report()


if __name__ == "__main__":
    main()
