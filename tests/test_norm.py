import numpy as np

from sparc.data import pixels


def test_pixel_norm_centres_training_images_and_keeps_raw_default():
    rng = np.random.default_rng(0)
    images = rng.integers(100, 200, size=(50, 28, 28)).astype(np.uint8)
    images[:, 0, 0] = 7  # a constant pixel must not blow up
    raw = pixels(images, 40, "none")
    assert raw.shape == (50, 784) and raw.min() >= 0 and raw.max() <= 1
    x = pixels(images, 40, "pixel")
    assert np.abs(x[:40].mean(0)).max() < 1e-4
    assert np.isfinite(x).all() and np.abs(x[:, 0]).max() < 1e-5


def test_centre_norm_only_shifts():
    images = np.random.default_rng(1).integers(0, 255, size=(30, 28, 28)).astype(np.uint8)
    raw, x = pixels(images, 20, "none"), pixels(images, 20)
    assert np.abs(x[:20].mean(0)).max() < 1e-5
    assert np.allclose(x - x[0], raw - raw[0], atol=1e-6)
