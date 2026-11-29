"""MNIST digits from datasets/ (or $SPARC_DATA) (Kaggle digit-recognizer format).

train.csv.zip: 42,000 rows of label + 784 pixels (28 x 28, values 0-255, row by row from the top
left). test.csv.zip has pixels only, no labels. The first load parses the CSV (a few seconds) and
caches it as data/mnist_<split>.npz in this project; later loads are instant.
"""

import io
import zipfile
import os
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
# raw downloads: $SPARC_DATA if set, else datasets/ inside the repo, else a Data_sets/ folder next to it
DATA_SETS = Path(os.environ["SPARC_DATA"]) if os.environ.get("SPARC_DATA") else next(
    (p for p in (PROJECT / "datasets", PROJECT.parent / "Data_sets") if p.exists()), PROJECT / "datasets")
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
# data set trains on the same amount; the downloads live in datasets/<name>/ (or $SPARC_DATA) (sources in docs/DESIGN.md).
DATASETS = {
    "mnist": "handwritten digits (Kaggle MNIST), 10 classes",
    "fashion": "Fashion-MNIST: photos of clothing, 10 classes",
    "kmnist": "Kuzushiji-MNIST: handwritten Japanese characters, 10 classes",
    "organamnist": "OrganAMNIST (MedMNIST): CT scans of 11 organs",
    "cifar10": "CIFAR-10 photos (planes, cars, animals), grayscale and shrunk to 28 x 28, 10 classes",
    # the wide comparison (2026-11-03); the small ones have fewer than 42,000 images, so they use all they have
    "emnist": "EMNIST letters: handwritten letters a-z, 26 classes",
    "svhn": "SVHN: house numbers from Street View photos, grayscale and shrunk to 28 x 28, 10 classes",
    "octmnist": "OCTMNIST (MedMNIST): retina scans, 4 conditions",
    "bloodmnist": "BloodMNIST (MedMNIST): blood cells under the microscope, grayscale, 8 types (17,092 images)",
    "dermamnist": "DermaMNIST (MedMNIST): skin lesion photos, grayscale, 7 kinds (10,015 images)",
    "organcmnist": "OrganCMNIST (MedMNIST): CT scans of 11 organs, seen from the front (23,583 images)",
    "pneumoniamnist": "PneumoniaMNIST (MedMNIST): chest X-rays, pneumonia or not (5,856 images)",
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
    if name in ("organamnist", "octmnist", "bloodmnist", "dermamnist", "organcmnist", "pneumoniamnist"):  # MedMNIST: train splits are small, so all three are pooled
        with np.load(d / f"{name}.npz") as f:
            parts = ("train", "val", "test")
            images = np.concatenate([f[f"{p}_images"] for p in parts])
            labels = np.concatenate([f[f"{p}_labels"] for p in parts]).reshape(-1)
        return (_gray(images) if images.ndim == 4 else images), labels
    if name == "svhn":  # converted once from the Hugging Face mirror (ufldl-stanford/svhn), like CIFAR-10
        with np.load(d / "svhn_gray28_train.npz") as f:
            return f["images"], f["labels"]
    if name == "emnist":  # inside NIST's gzip.zip; stored transposed, letters numbered from 1
        import zipfile
        z = zipfile.ZipFile(d / "gzip.zip")
        cache = {}
        for part in ("images-idx3", "labels-idx1"):
            path = d / f"letters-train-{part}.gz"
            if not path.exists():
                path.write_bytes(z.read(f"gzip/emnist-letters-train-{part}-ubyte.gz"))
            cache[part] = _read_idx(path)
        return cache["images-idx3"].transpose(0, 2, 1), cache["labels-idx1"] - 1
    raise ValueError(f"unknown data set {name!r}; choose from {', '.join(DATASETS)}")


def _gray(images: np.ndarray) -> np.ndarray:
    """Colour (n, h, w, 3) to brightness (n, h, w), the usual luma weights."""
    return (images[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)).round().astype(np.uint8)


def load_dataset(name: str = "mnist") -> tuple[np.ndarray, np.ndarray]:
    """(images uint8 (42000, 28, 28), labels uint8 (42000,)) for any of DATASETS (all of them if it has fewer)."""
    if name == "mnist":
        return load_mnist("train")
    cached = CACHE / f"{name}_train.npz"
    if cached.exists():
        with np.load(cached) as f:
            return f["images"], f["labels"]
    images, labels = _read_raw(name)
    keep = np.sort(np.random.default_rng(0).choice(len(images), min(SAME_SIZE, len(images)), replace=False))
    images, labels = images[keep].astype(np.uint8), labels[keep].astype(np.uint8)
    assert images.shape[1:] == (SIDE, SIDE)
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(cached, images=images, labels=labels)
    return images, labels


NORMS = {"none": "raw brightness, 0..1 (the default until 2026-11-02)", "pixel": "each pixel centred and scaled by its spread over the training images",
         "centre": "each pixel centred on its training mean, brightness scale kept (default)"}


def pixels(images: np.ndarray, pool: int, norm: str = "centre", also: np.ndarray | None = None):
    """Flat float32 inputs (n, 784). 'pixel': subtract each pixel's training mean, divide by its training spread,
    so a bright data set no longer pushes every first-layer neuron the same way (statistics from the first pool images only).
    `also`: more images (a test set) scaled with the same training statistics; then returns (x, also_x)."""
    x = images.reshape(len(images), -1).astype(np.float32) / 255.0
    a = None if also is None else also.reshape(len(also), -1).astype(np.float32) / 255.0
    if norm == "pixel":
        train = x[:pool]
        mean, spread = train.mean(0), np.maximum(train.std(0), 1 / 255)
        x = (x - mean) / spread
        a = None if a is None else (a - mean) / spread
    elif norm == "centre":
        mean = x[:pool].mean(0)
        x = x - mean
        a = None if a is None else a - mean
    return x if also is None else (x, a)


def num_classes(name: str = "mnist") -> int:
    return int(load_dataset(name)[1].max()) + 1


# ---------- the official splits, for the final benchmark (2026-11-03) ----------
# Each data set's own training and test images (MNIST: the original 60,000 / 10,000, not the Kaggle 42,000). The
# test images are only ever used for the final score. The validation images that decide when training stops are
# MedMNIST's own validation split, or for the others the last VALIDATION of a fixed shuffle (seed 0) of the training
# split. Sources: docs/DESIGN.md (MNIST: the CVDF mirror of the original files; test sets of the Hugging Face mirrors were
# converted like their training sets, bilinear shrink to 28 x 28, which reproduces the earlier copies exactly).
VALIDATION = 5_000
MEDMNIST = ("organamnist", "octmnist", "bloodmnist", "dermamnist", "organcmnist", "pneumoniamnist")


def _official_raw(name: str):
    d = DATA_SETS / name
    if name == "mnist":
        o = DATA_SETS / "mnist_official"
        return (_read_idx(o / "train-images-idx3-ubyte.gz"), _read_idx(o / "train-labels-idx1-ubyte.gz"),
                _read_idx(o / "t10k-images-idx3-ubyte.gz"), _read_idx(o / "t10k-labels-idx1-ubyte.gz"))
    if name == "fashion":
        return (_read_idx(d / "train-images-idx3-ubyte.gz"), _read_idx(d / "train-labels-idx1-ubyte.gz"),
                _read_idx(d / "t10k-images-idx3-ubyte.gz"), _read_idx(d / "t10k-labels-idx1-ubyte.gz"))
    if name in ("kmnist", "cifar10", "svhn"):
        train = {"kmnist": "kmnist_train.npz", "cifar10": "cifar10_gray28_train.npz", "svhn": "svhn_gray28_train.npz"}[name]
        with np.load(d / train) as a, np.load(d / f"{name}_test.npz") as b:
            return a["images"], a["labels"], b["images"], b["labels"]
    if name == "emnist":
        import gzip
        z = zipfile.ZipFile(d / "gzip.zip")
        read = lambda part: _read_idx_bytes(gzip.decompress(z.read(f"gzip/emnist-letters-{part}-ubyte.gz")))
        return (read("train-images-idx3").transpose(0, 2, 1), read("train-labels-idx1") - 1,
                read("test-images-idx3").transpose(0, 2, 1), read("test-labels-idx1") - 1)
    raise ValueError(name)


def _read_idx_bytes(data: bytes) -> np.ndarray:
    dims = data[3]
    shape = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * dims).reshape(shape)


def load_official(name: str):
    """(train_x, train_y, val_x, val_y, test_x, test_y): uint8 images (n, 28, 28) and labels, the official split."""
    cached = CACHE / f"{name}_official.npz"
    if cached.exists():
        with np.load(cached) as f:
            return tuple(f[k] for k in ("train_x", "train_y", "val_x", "val_y", "test_x", "test_y"))
    if name in MEDMNIST:
        with np.load(DATA_SETS / name / f"{name}.npz") as f:
            parts = [(f[f"{p}_images"], f[f"{p}_labels"].reshape(-1)) for p in ("train", "val", "test")]
        parts = [(_gray(x) if x.ndim == 4 else x, y) for x, y in parts]
        (tx, ty), (vx, vy), (sx, sy) = parts
    else:
        x, y, sx, sy = _official_raw(name)
        order = np.random.default_rng(0).permutation(len(x))
        tx, ty, vx, vy = x[order[:-VALIDATION]], y[order[:-VALIDATION]], x[order[-VALIDATION:]], y[order[-VALIDATION:]]
    out = [a.astype(np.uint8) for a in (tx, ty, vx, vy, sx, sy)]
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(cached, **dict(zip(("train_x", "train_y", "val_x", "val_y", "test_x", "test_y"), out)))
    return tuple(out)
