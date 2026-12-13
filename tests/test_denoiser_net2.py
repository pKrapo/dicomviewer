"""Test della rete v2 (ONNX): riduce il rumore, non inventa strutture, incertezza, overlay."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip("onnxruntime")
pytest.importorskip("bm3d")
from scipy.ndimage import gaussian_filter, label  # noqa: E402
from dicomviewer.processing import denoiser_net2 as N  # noqa: E402

RNG = np.random.default_rng(0)


def _ct(n=160, sigma=40.0):
    img = np.full((n, n), 40.0, np.float32)
    img[:, :8] = -3024  # fuori dal cerchio di ricostruzione
    noisy = img + gaussian_filter(RNG.normal(0, 1, img.shape), 0.6).astype(np.float32) * sigma / 0.42
    noisy[:, :8] = -3024
    return img, noisy.astype(np.float32)


def test_models_present():
    assert N.AVAILABLE["CT"] and N.AVAILABLE["MR"]


@pytest.mark.parametrize("mod", ["CT", "MR"])
def test_reduces_noise_keeps_outside(mod):
    if mod == "CT":
        _, noisy = _ct()
        out, unc = N.net2_denoise(np.stack([noisy] * 3), "CT")
        assert np.all(out[:, :8] == -3024)
    else:
        noisy = (100 + RNG.normal(0, 10, (160, 160))).astype(np.float32)
        noisy[:, :8] = 0
        out, unc = N.net2_denoise(np.stack([noisy] * 3), "MR", 1)
        assert np.all(out[:, :8] == 0)
    assert out.shape == noisy.shape and out.dtype == np.float32
    assert out[:, 16:-8].std() < 0.7 * noisy[:, 16:-8].std()
    assert unc.shape == noisy.shape and np.all(unc >= 0)


def test_no_false_spots_on_flat_ct():
    """Fantoccio uniforme: la rete non deve creare macchie che il rumore non aveva."""
    _, noisy = _ct(sigma=40.0)
    out, _ = N.net2_denoise(np.stack([noisy] * 3), "CT")
    count = []
    for x in (noisy, out):
        lab, _ = label(np.abs(x[:, 12:] - 40) > 40)
        count.append(int((np.bincount(lab.ravel())[1:] >= 9).sum()))
    assert count[1] <= count[0]


def test_keeps_small_lesion_ct():
    img, noisy = _ct(sigma=30.0)
    g = np.zeros_like(img); g[80, 80] = 1; g = gaussian_filter(g, 2.5); g *= 120 / g.max()
    a, _ = N.net2_denoise(np.stack([noisy] * 3), "CT")
    b, _ = N.net2_denoise(np.stack([noisy + g] * 3), "CT")
    sup = g > 0.05 * g.max()
    ret = float(((b - a)[sup] * g[sup]).sum() / (g[sup] ** 2).sum())
    assert ret > 0.7


def test_overlay_map():
    unc = np.ones((50, 50), np.float32); unc[20:30, 20:30] = 5
    m = N.overlay_from_uncertainty(unc, np.ones_like(unc, bool), "MR")
    assert m[25, 25] == 1 and m[0, 0] == 0


def test_neighbor_step():
    class S:
        slice_thickness = 0.625

        def slice_positions(self):
            return np.arange(10) * 0.3125

    assert N.neighbor_step(S()) == 2


def test_filter_only_ct_mr_and_overlay():
    f = N.Net2Denoiser("t", overlay=True)

    class Inst:
        path, frame = "x", 0

    class S:
        modality = "OT"
        instances = [Inst()]
        slice_thickness = 0

        def pixels(self, i):
            return np.zeros((32, 32), np.float32)

        def slice_positions(self):
            return None

        def __len__(self):
            return 1

    s = S()
    assert f._compute(s, 0) is not None and f.overlay(s, 0) is None
