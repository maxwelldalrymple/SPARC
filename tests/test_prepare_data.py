"""The parquet converter reproduces the published method: grayscale, 28 x 28 bilinear only when needed, uint8."""

import io

import numpy as np
import pytest

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")
Image = pytest.importorskip("PIL.Image")

from sparc.prepare_data import ALL, CONVERT, DOWNLOADS, parquet_to_npz


def png(array, mode):
    buf = io.BytesIO()
    Image.fromarray(array, mode).save(buf, format="PNG")
    return buf.getvalue()


def test_parquet_to_npz(tmp_path):
    rng = np.random.default_rng(0)
    colour = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    small = rng.integers(0, 256, (28, 28), dtype=np.uint8)
    table = pa.table({"img": [{"bytes": png(colour, "RGB"), "path": None}, {"bytes": png(small, "L"), "path": None}],
                      "label": [3, 7]})
    pq.write_table(table, tmp_path / "x.parquet")
    shape = parquet_to_npz(tmp_path / "x.parquet", tmp_path / "x.npz")
    with np.load(tmp_path / "x.npz") as f:
        images, labels = f["images"], f["labels"]
    assert shape == (2, 28, 28) and images.dtype == np.uint8 and labels.tolist() == [3, 7]
    expected = np.asarray(Image.fromarray(colour, "RGB").convert("L").resize((28, 28), Image.BILINEAR))
    assert np.array_equal(images[0], expected)
    assert np.array_equal(images[1], small)  # already 28 x 28: untouched


def test_every_set_has_a_source():
    assert set(CONVERT) <= set(DOWNLOADS) and "mnist" in ALL
    assert all(url.startswith(("https://", "http://")) for files in DOWNLOADS.values() for url, _, _ in files)
