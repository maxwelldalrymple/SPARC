"""The training charts' numbers: recorded every frame, and the held-out test never trains."""

import json
import sys

import torch

from sparc import run


def test_run_records_metrics_and_held_out_images_never_train(tmp_path, monkeypatch):
    seen = []
    real_step = run.Trainer.step

    def step(self, x, labels):
        seen.append(x.shape[0])  # every training step uses only the one training image
        return real_step(self, x, labels)

    monkeypatch.setattr(run.Trainer, "step", step)
    monkeypatch.chdir(tmp_path)  # the run is written to runs/<name> under the current folder
    monkeypatch.setattr(sys, "argv", ["run", "--frames", "12", "--eval-every", "5", "--holdout", "50", "--name", "m"])
    run.main()
    t = json.loads((tmp_path / "runs" / "m" / "manifest.json").read_text())["training"]
    assert set(seen) == {1}
    assert len(t["grad_norm"]) == len(t["weight_norm"]) == len(t["loss"]) == 12
    assert t["grad_norm"][0] is None and all(g > 0 for g in t["grad_norm"][1:])
    v = t["validation"]
    assert v["size"] == 50 and v["frames"] == [0, 5, 10, 11]
    assert all(0 <= a <= 1 for a in v["accuracy"]) and all(l > 0 for l in v["loss"])


def test_dataset_run_learns_in_batches_and_never_trains_on_held_out(tmp_path, monkeypatch):
    seen = []
    real_step = run.Trainer.step

    def step(self, x, labels):
        seen.append(x.clone())
        return real_step(self, x, labels)

    monkeypatch.setattr(run.Trainer, "step", step)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run", "--dataset", "--epochs", "1", "--batch", "32", "--holdout", "100",
                                      "--record-every", "200", "--eval-every", "2", "--name", "d"])
    run.main()
    m = json.loads((tmp_path / "runs" / "d" / "manifest.json").read_text())
    t = m["training"]
    d = t["dataset"]
    assert t["optimizer"] == "adam" and t["learning_rate"] == 0.003 and t["activity"] == 0.1  # the defaults for the whole data set
    assert len(seen) == d["steps_per_epoch"] and all(len(x) <= 32 for x in seen)
    assert sum(len(x) for x in seen) == d["images"]  # one epoch = every training image exactly once
    # held-out images are the last rows and never appear in a training batch
    images, _ = run.load_dataset("mnist")
    held = torch.tensor(images[-100:].reshape(100, -1) / 255.0, dtype=torch.float32)
    trained = torch.cat(seen)
    assert not any(bool((trained == h).all(dim=1).any()) for h in held[:20])
    # one image per saved frame, metrics per saved frame
    frames = m["frames"]
    assert len(m["input_image"]["labels"]) == frames == len(t["accuracy"]) == len(t["confidence"]) == len(d["epoch"])
    assert (tmp_path / "runs" / "d" / "images.bin").stat().st_size == frames * 28 * 28
    assert d["epoch"][-1] == 1.0
