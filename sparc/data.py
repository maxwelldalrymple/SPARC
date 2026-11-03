"""MNIST digits from ../Data_sets (Kaggle digit-recognizer format).

train.csv.zip: 42,000 rows of label + 784 pixels (28 x 28, values 0-255, row by row from the top
left). test.csv.zip has pixels only, no labels. The first load parses the CSV (a few seconds) and
caches it as data/mnist_<split>.npz in this project; later loads are instant.
"""

import io
import zipfile
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
DATA_SETS = PROJECT.parent / "Data_sets"
CACHE = PROJECT / "data"
SIDE = 28  # images are SIDE x SIDE pixels


def load_mnist(split: str = "train") -> tuple[np.ndarray, np.ndarray | None]:
    """(images uint8 (count, 28, 28), labels uint8 (count,) or None for the unlabelled test split)."""
    cached = CACHE / f"mnist_{split}.npz"
    if cached.exists():
        with np.load(cached) as f:
            return f["images"], (f["labels"] if "labels" in f else None)

    with zipfile.ZipFile(DATA_SETS / f"{split}.csv.zip") as z:
        text = z.read(f"{split}.csv").decode()
    rows = np.loadtxt(io.StringIO(text), delimiter=",", skiprows=1, dtype=np.uint8)
    labelled = rows.shape[1] == SIDE * SIDE + 1
    labels = rows[:, 0] if labelled else None
    images = (rows[:, 1:] if labelled else rows).reshape(-1, SIDE, SIDE)

    CACHE.mkdir(exist_ok=True)
    if labels is None:
        np.savez_compressed(cached, images=images)
    else:
        np.savez_compressed(cached, images=images, labels=labels)
    return images, labels


# ---------- other 28 x 28 grayscale data sets, for testing that SPARC is not tuned to digits ----------
# Each gives the same number of labelled images as the MNIST set (42,000: a fixed random draw), so every
# data set trains on the same amount; the downloads live in ../Data_sets/<name>/ (sources in DESIGN.md).
DATASETS = {
    "mnist": "handwritten digits (Kaggle MNIST), 10 classes",
    "fashion": "Fashion-MNIST: photos of clothing, 10 classes",
    "kmnist": "Kuzushiji-MNIST: handwritten Japanese characters, 10 classes",
    "organamnist": "OrganAMNIST (MedMNIST): CT scans of 11 organs",
    "cifar10": "CIFAR-10 photos (planes, cars, animals), grayscale and shrunk to 28 x 28, 10 classes",
}
SAME_SIZE = 42_000


def _read_idx(path: Path) -> np.ndarray:
    """An IDX file (the original MNIST / Fashion-MNIST format), gzipped."""
    import gzip
    data = gzip.open(path).read()
    dims = data[3]
    shape = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * dims).reshape(shape)


def _read_raw(name: str) -> tuple[np.ndarray, np.ndarray]:
    d = DATA_SETS / name
    if name == "fashion":
        return _read_idx(d / "train-images-idx3-ubyte.gz"), _read_idx(d / "train-labels-idx1-ubyte.gz")
    if name in ("kmnist", "cifar10"):  # converted once from the Hugging Face parquet mirrors
        with np.load(d / ("kmnist_train.npz" if name == "kmnist" else "cifar10_gray28_train.npz")) as f:
            return f["images"], f["labels"]
    if name == "organamnist":  # its train split is smaller than 42,000, so all three splits are pooled
        with np.load(d / "organamnist.npz") as f:
            parts = ("train", "val", "test")
            return (np.concatenate([f[f"{p}_images"] for p in parts]),
                    np.concatenate([f[f"{p}_labels"] for p in parts]).reshape(-1))
    raise ValueError(f"unknown data set {name!r}; choose from {', '.join(DATASETS)}")


def load_dataset(name: str = "mnist") -> tuple[np.ndarray, np.ndarray]:
    """(images uint8 (42000, 28, 28), labels uint8 (42000,)) for any of DATASETS."""
    if name == "mnist":
        return load_mnist("train")
    cached = CACHE / f"{name}_train.npz"
    if cached.exists():
        with np.load(cached) as f:
            return f["images"], f["labels"]
    images, labels = _read_raw(name)
    keep = np.sort(np.random.default_rng(0).choice(len(images), SAME_SIZE, replace=False))
    images, labels = images[keep].astype(np.uint8), labels[keep].astype(np.uint8)
    assert images.shape[1:] == (SIDE, SIDE)
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(cached, images=images, labels=labels)
    return images, labels


NORMS = {"none": "raw brightness, 0..1 (the default until 2026-11-02)", "pixel": "each pixel centred and scaled by its spread over the training images",
         "centre": "each pixel centred on its training mean, brightness scale kept (default)"}


def pixels(images: np.ndarray, pool: int, norm: str = "centre") -> np.ndarray:
    """Flat float32 inputs (n, 784). 'pixel': subtract each pixel's training mean, divide by its training spread,
    so a bright data set no longer pushes every first-layer neuron the same way (statistics from the first pool images only)."""
    x = images.reshape(len(images), -1).astype(np.float32) / 255.0
    if norm == "pixel":
        train = x[:pool]
        x = (x - train.mean(0)) / np.maximum(train.std(0), 1 / 255)
    elif norm == "centre":
        x = x - x[:pool].mean(0)
    return x


def num_classes(name: str = "mnist") -> int:
    return int(load_dataset(name)[1].max()) + 1
