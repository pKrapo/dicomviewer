"""Test del denoiser BM3D: riduce il rumore, non inventa strutture, non cancella lesioni."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip("bm3d")  # solo nella versione Denoise
from scipy.ndimage import gaussian_filter, label  # noqa: E402  (scipy arriva con bm3d)
from dicomviewer.processing import denoiser as D  # noqa: E402

RNG = np.random.default_rng(0)


def _phantom(n=192, sigma=10.0, base=100.0):
    img = np.full((n, n), base, np.float32)
    img[:, :8] = 0  # fuori dal campo di vista
    noisy = img + RNG.normal(0, sigma, img.shape).astype(np.float32)
    noisy[:, :8] = 0
    return img, noisy


def test_estimate_sigma():
    _, noisy = _phantom(sigma=10.0)
    s = D.estimate_sigma(noisy, 1, noisy > 0)
    assert 8.5 < s < 11.5


def test_reduces_noise_and_keeps_outside_fov():
    _, noisy = _phantom()
    out = D.denoise_image(noisy, 1.0, 1, "MR")
    assert out.shape == noisy.shape and out.dtype == np.float32
    assert np.all(out[:, :8] == 0)
    assert out[:, 16:-8].std() < 0.5 * noisy[:, 16:-8].std()


def test_no_false_structures_on_flat_image():
    clean, noisy = _phantom(sigma=10.0)
    out = D.denoise_image(noisy, 1.0, 1, "MR")
    dev = np.abs(out - clean)[8:-8, 16:-8] / 10.0
    lab, _ = label(dev > 1.0)
    sizes = np.bincount(lab.ravel())[1:]
    assert (sizes >= 9).sum() == 0  # nessuna "macchia" di almeno 3x3 pixel


@pytest.mark.parametrize("amp", [40.0, -40.0])
def test_small_lesion_is_preserved(amp):
    clean, _ = _phantom(sigma=0.0)
    blob = np.zeros_like(clean)
    blob[96, 120] = 1
    blob = gaussian_filter(blob, 3.0)
    blob *= amp / blob.max()
    clean = clean + blob
    noisy = clean + RNG.normal(0, 10.0, clean.shape).astype(np.float32)
    noisy[:, :8] = 0
    out = D.denoise_image(noisy, 1.0, 1, "MR")
    base = D.denoise_image(noisy - blob, 1.0, 1, "MR")
    sup = np.abs(blob) > 0.05 * abs(amp)
    retained = float(((out - base)[sup] * blob[sup]).sum() / (blob[sup] ** 2).sum())
    assert retained > 0.8


def test_ct_strength_is_capped_and_outside_circle_untouched():
    img = np.full((128, 128), 40.0, np.float32)
    yy, xx = np.mgrid[:128, :128]
    outside = (yy - 64) ** 2 + (xx - 64) ** 2 > 60 ** 2
    noisy = img + RNG.normal(0, 30, img.shape).astype(np.float32)
    noisy[outside] = -3024
    out = D.denoise_image(noisy, 5.0, 1, "CT")
    assert np.all(out[outside] == -3024)
    assert out[~outside].std() < noisy[~outside].std()


def test_pixel_shuffle_roundtrip():
    a = RNG.normal(size=(10, 11)).astype(np.float32)
    subs, shape = D.pd_split(a, 3)
    assert np.array_equal(D.pd_merge(subs, 3, shape, a), a)


def test_filter_registered_and_cached(qapp):
    from dicomviewer.processing import load_plugins
    from dicomviewer.processing.pipeline import available_steps

    load_plugins()
    assert "bm3d" in [s.key for s in available_steps()]

    class Inst:
        def __init__(self, i):
            self.path, self.frame = f"fake{i}", 0

    class FakeSeries:
        modality = "MR"
        instances = [Inst(i) for i in range(3)]

        def __len__(self):
            return 3

        def pixels(self, i):
            return _phantom(n=96)[1]

    f = D.BM3DDenoiser("test", 1.0)
    s = FakeSeries()
    a = f.apply(s.pixels(1), s, 1)
    b = f.apply(s.pixels(1), s, 1)
    assert a is b  # seconda volta dalla cache
