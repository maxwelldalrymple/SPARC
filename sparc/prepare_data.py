"""Download every data set SPARC uses and convert the parquet mirrors, so anyone can rebuild datasets/.

    python -m sparc.prepare_data                  # everything that can be fetched automatically
    python -m sparc.prepare_data fashion kmnist   # only these
    python -m sparc.prepare_data --list           # what exists, where it comes from, what's missing

Files go to $SPARC_DATA if set, else datasets/ in the repo (the same place sparc/data.py reads from). Files that
are already there are skipped. Downloads are checked against their expected sizes.

KMNIST, CIFAR-10 and SVHN come from Hugging Face parquet mirrors and are converted to .npz of uint8 images
(n, 28, 28) and labels (n,): each image is decoded with Pillow, turned grayscale (PIL "L": ITU-R 601-2 luma),
and resized to 28 x 28 with bilinear filtering when it isn't 28 x 28 already (CIFAR-10 and SVHN are 32 x 32).
This is exactly how the files behind every published result were made; on the original parquet files the output
is identical array for array.

The Kaggle "digit-recognizer" MNIST (train.csv.zip, test.csv.zip: SPARC's default --data mnist) needs a Kaggle
account: with the kaggle command-line tool set up it is downloaded too, otherwise the script says what to do.

Needs pyarrow and Pillow (pip install -r requirements.txt).
"""

import argparse
import io
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

from .data import DATA_SETS

HF = "https://huggingface.co/datasets"
CVDF = "https://storage.googleapis.com/cvdf-datasets/mnist"
FASHION = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com"
ZENODO = "https://zenodo.org/records/10519652/files"  # MedMNIST v2 (CC BY 4.0)
IDX = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]

# name -> list of (url, file name in datasets/<name>/, expected bytes or None)
DOWNLOADS = {
    "mnist_official": [(f"{CVDF}/{f}", f, None) for f in IDX],
    "fashion": [(f"{FASHION}/{f}", f, None) for f in IDX],
    "kmnist": [(f"{HF}/tanganke/kmnist/resolve/main/kmnist/{s}-00000-of-00001.parquet", f"{s}-00000-of-00001.parquet", n)
               for s, n in (("train", 26277686), ("test", 4396347))],
    "cifar10": [(f"{HF}/uoft-cs/cifar10/resolve/main/plain_text/{s}-00000-of-00001.parquet", f"{s}-00000-of-00001.parquet", n)
                for s, n in (("train", 119705255), ("test", 23940850))],
    "svhn": [(f"{HF}/ufldl-stanford/svhn/resolve/main/cropped_digits/{s}-00000-of-00001.parquet", f"{s}-00000-of-00001.parquet", n)
             for s, n in (("train", 135589380), ("test", 47003111))],
    "emnist": [("https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip", "gzip.zip", 561753746)],
    **{m: [(f"{ZENODO}/{m}.npz", f"{m}.npz", None)]
       for m in ("organamnist", "octmnist", "bloodmnist", "dermamnist", "organcmnist", "pneumoniamnist")},
}
# parquet mirrors -> the .npz files sparc/data.py reads: (source parquet, output) per split
CONVERT = {
    "kmnist": [("train-00000-of-00001.parquet", "kmnist_train.npz"), ("test-00000-of-00001.parquet", "kmnist_test.npz")],
    "cifar10": [("train-00000-of-00001.parquet", "cifar10_gray28_train.npz"), ("test-00000-of-00001.parquet", "cifar10_test.npz")],
    "svhn": [("train-00000-of-00001.parquet", "svhn_gray28_train.npz"), ("test-00000-of-00001.parquet", "svhn_test.npz")],
}
ALL = ["mnist", *DOWNLOADS]


def download(url: str, dest: Path, size: int | None) -> None:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        print(f"  have {dest.name}")
        return
    print(f"  get  {url}")
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "sparc-prepare-data"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if size is not None and part.stat().st_size != size:
        part.unlink()
        raise RuntimeError(f"{url}: expected {size} bytes, got a different size; try again")
    part.rename(dest)


def parquet_to_npz(src: Path, dst: Path) -> tuple[int, ...]:
    """Hugging Face parquet (image bytes + label) -> npz of uint8 images (n, 28, 28) and labels (the original method)."""
    import pyarrow.parquet as pq
    from PIL import Image

    rows = pq.read_table(src).to_pylist()
    img_key = next(k for k in rows[0] if isinstance(rows[0][k], dict))
    lab_key = next(k for k in rows[0] if k != img_key)
    images = []
    for r in rows:
        img = Image.open(io.BytesIO(r[img_key]["bytes"]))
        gray = img.convert("L")
        images.append(np.asarray(gray if img.size == (28, 28) else gray.resize((28, 28), Image.BILINEAR)))
    images = np.stack(images).astype(np.uint8)
    labels = np.array([r[lab_key] for r in rows], dtype=np.uint8)
    np.savez_compressed(dst, images=images, labels=labels)
    return images.shape


def kaggle_mnist(root: Path) -> None:
    if (root / "train.csv.zip").exists():
        print("  have train.csv.zip")
        return
    if shutil.which("kaggle"):
        subprocess.run(["kaggle", "competitions", "download", "-c", "digit-recognizer", "-p", str(root)], check=True)
        import zipfile
        with zipfile.ZipFile(root / "digit-recognizer.zip") as z:  # the bundle holds train.csv and test.csv
            for name in ("train.csv", "test.csv"):
                with zipfile.ZipFile(root / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as out:
                    out.writestr(name, z.read(name))
        (root / "digit-recognizer.zip").unlink()
        return
    print("  MNIST (Kaggle digit-recognizer) needs a Kaggle account: accept the competition rules at\n"
          "  https://www.kaggle.com/competitions/digit-recognizer, then either set up the kaggle tool and rerun,\n"
          f"  or download train.csv and test.csv and zip them as train.csv.zip and test.csv.zip in {root}")


def status(root: Path) -> None:
    print(f"data folder: {root}")
    have = (root / "train.csv.zip").exists()
    print(f"  {'ok     ' if have else 'missing'} mnist          Kaggle digit-recognizer (train.csv.zip, test.csv.zip)")
    for name, files in DOWNLOADS.items():
        outs = [o for _, o in CONVERT.get(name, [])] or [f for _, f, _ in files]
        ok = all((root / name / o).exists() for o in outs)
        print(f"  {'ok     ' if ok else 'missing'} {name:14} {files[0][0].split('/resolve')[0] if 'huggingface' in files[0][0] else files[0][0].rsplit('/', 1)[0]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare SPARC's data sets")
    parser.add_argument("names", nargs="*", help=f"data sets (default: all): {', '.join(ALL)}")
    parser.add_argument("--list", action="store_true", help="show what is there and where it comes from")
    args = parser.parse_args()
    root = DATA_SETS
    if args.list:
        return status(root)
    names = args.names or ALL
    unknown = sorted(set(names) - set(ALL))
    if unknown:
        sys.exit(f"unknown data set(s): {', '.join(unknown)}; choose from {', '.join(ALL)}")
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        print(name)
        if name == "mnist":
            kaggle_mnist(root)
            continue
        d = root / name
        d.mkdir(exist_ok=True)
        for url, file, size in DOWNLOADS[name]:
            download(url, d / file, size)
        for src, dst in CONVERT.get(name, []):
            if (d / dst).exists():
                print(f"  have {dst}")
            else:
                print(f"  made {dst} {parquet_to_npz(d / src, d / dst)}")


if __name__ == "__main__":
    main()
