"""The benchmark trains baselines on the shared split and writes a report plus a history row per seed."""

import argparse
import csv
import datetime

from sparc import benchmark
from sparc.data import load_mnist


def test_baseline_beats_chance_and_is_repeatable():
    images, labels = load_mnist("train")
    a = benchmark.train_baseline("logistic", 1, 1, 64, images, labels)
    b = benchmark.train_baseline("logistic", 1, 1, 64, images, labels)
    assert a["accuracy"] > 0.8 and a["accuracy"] == b["accuracy"]  # same seed, same result
    assert a["params"] == 784 * 10 + 10
    assert a["ops"] == 784 * 10 and a["ms_per_image"] > 0


def test_mac_count_for_a_convolution():
    from torch import nn
    conv = nn.Sequential(nn.Unflatten(1, (1, 28, 28)), nn.Conv2d(1, 8, 5))
    assert benchmark.count_macs(conv) == 8 * 24 * 24 * 25  # outputs x kernel size


def test_results_go_to_report_json_and_history(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "OUT", tmp_path)
    r = {"accuracy": 0.9, "per_epoch": [0.9], "loss": 0.3, "params": 10, "ops": 100, "ms_per_image": 0.1, "seconds": 1.0}
    args = argparse.Namespace(label="SPARC-dev-1", data="mnist", norm="centre", lr_decay="none", epochs=1, batch=64, threads=4, parallel=False)
    when = datetime.datetime(2026, 11, 2, 1, 5)
    benchmark.write_results({"logistic": {1: r, 2: r}}, ["logistic"], [1, 2], args, when)
    assert (tmp_path / "2026-11-02_0105_benchmark_sparc-dev-1_run01.md").exists()
    assert (tmp_path / "2026-11-02_0105_benchmark_sparc-dev-1_run01.json").exists()
    rows = list(csv.DictReader((tmp_path / "history.csv").open()))
    assert [row["seed"] for row in rows] == ["1", "2"] and rows[0]["label"] == "SPARC-dev-1"
