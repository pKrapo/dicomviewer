"""Test della rimozione dell'artefatto di Gibbs."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip("bm3d")  # solo nella versione Denoise
from dicomviewer.processing.gibbs import (  # noqa: E402
    GibbsFilter, acquired_band, remove_gibbs, unring_1d)


def _step_1d(n=64, big=1024):
    x = np.zeros(big)
    x[300:700] = 1
    F = np.fft.fft(x)
    k = (np.fft.fftfreq(n) * n).astype(int) % big
    return np.real(np.fft.ifft(F[k])) * n / big


def _zero_filled_phantom(keep=64, n=256, sigma=0.0, seed=0):
    yy, xx = np.mgrid[:n, :n]
    x = np.zeros((n, n))
    x[(yy - 128) ** 2 / 90 ** 2 + (xx - 128) ** 2 / 70 ** 2 <= 1] = 1.0
    x[(yy - 110) ** 2 + (xx - 120) ** 2 <= 20 ** 2] = 0.4
    x[(yy - 160) ** 2 + (xx - 140) ** 2 <= 4 ** 2] += 0.1   # lesione piccola
    F = np.fft.fftshift(np.fft.fft2(x))
    m = np.zeros_like(F)
    c = n // 2
    m[c - keep // 2:c + keep // 2, c - keep // 2:c + keep // 2] = 1
    if sigma:
        F = F + np.fft.fftshift(np.fft.fft2(np.random.default_rng(seed).normal(0, sigma, (n, n))))
    t = np.real(np.fft.ifft2(np.fft.ifftshift(F * m)))
    return x, t + 1.0  # +1: valori positivi come una RM


def test_1d_overshoot_removed():
    r = _step_1d()
    u = unring_1d(r[None])[0]
    assert r.max() - 1 > 0.04
    assert u.max() - 1 < 0.01 and u.min() > -0.01


def test_band_detected_on_zero_filled_image():
    _, t = _zero_filled_phantom(keep=64)
    h, w = acquired_band(t)
    assert 60 <= h <= 72 and 60 <= w <= 72


def test_ringing_reduced_edges_kept():
    from scipy.ndimage import binary_dilation, sobel

    x, t = _zero_filled_phantom(keep=64, sigma=0.01)
    g = remove_gibbs(t.astype(np.float32)) - 1.0
    t = t - 1.0
    edges = np.hypot(sobel(x, 0), sobel(x, 1)) > 0.02
    band = binary_dilation(edges, iterations=10) & ~binary_dilation(edges, iterations=3)
    ring_t = np.sqrt(((t - x)[band] ** 2).mean())
    ring_g = np.sqrt(((g - x)[band] ** 2).mean())
    sharp = np.hypot(sobel(g, 0), sobel(g, 1))[edges].mean() / np.hypot(sobel(t, 0), sobel(t, 1))[edges].mean()
    assert ring_g < 0.75 * ring_t
    assert sharp > 0.65


def test_no_new_structures_on_flat_noise():
    from scipy.ndimage import label

    rng = np.random.default_rng(1)
    y = (10 + rng.normal(0, 1, (128, 128))).astype(np.float32)
    g = remove_gibbs(y, band=(128, 128))
    lab, _ = label(np.abs(g - 10) > 1.0)
    lab0, _ = label(np.abs(y - 10) > 1.0)
    big = lambda lb: (np.bincount(lb.ravel())[1:] >= 9).sum()  # noqa: E731
    assert big(lab) <= big(lab0)
    assert abs(g.mean() - y.mean()) < 0.05


def test_only_mr_and_fov_kept():
    f = GibbsFilter("t")

    class CT:
        modality = "CT"

    class MR:
        modality = "MR"

    _, t = _zero_filled_phantom()
    img = t.astype(np.float32)
    img[:, :6] = 0
    assert f.filter_image(img, CT(), 2) is img
    out = f.filter_image(img, MR(), 2)
    assert out.shape == img.shape and np.all(out[:, :6] == 0)
