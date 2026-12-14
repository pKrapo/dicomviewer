"""Test della rete di nitidezza: contorni più netti, nessuna macchia o struttura nuova."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip("onnxruntime")
from scipy.ndimage import gaussian_filter, label  # noqa: E402
from dicomviewer.processing import sharpen_net as S  # noqa: E402


def _edge_width(p, lo, hi):
    return int(np.sum((p > lo + 0.1 * (hi - lo)) & (p < lo + 0.9 * (hi - lo))))


def test_model_present():
    assert S.AVAILABLE


@pytest.mark.parametrize("mod,lo,hi", [("CT", 40.0, 300.0), ("MR", 100.0, 600.0)])
def test_sharper_edges_without_big_halo(mod, lo, hi):
    img = np.full((128, 128), lo, np.float32)
    img[:, 64:] = hi
    blurred = gaussian_filter(img, 1.3)
    out = S.sharpen(blurred, mod)
    p = out[64]
    assert _edge_width(p, lo, hi) < _edge_width(blurred[64], lo, hi)
    overshoot = max(p[64:].max() - hi, lo - p[:64].min()) / (hi - lo)
    assert overshoot < 0.10


@pytest.mark.parametrize("mod", ["CT", "MR"])
def test_uniform_image_unchanged(mod):
    img = np.full((96, 96), 40.0 if mod == "CT" else 200.0, np.float32)
    img[:, :4] = -3024 if mod == "CT" else 0
    out = S.sharpen(img, mod)
    assert np.all(out[:, :4] == img[:, :4])          # fuori dal campo di vista invariato
    assert np.abs(out[8:-8, 12:-8] - img[8:-8, 12:-8]).max() < 1e-3 * abs(img[50, 50]) + 1e-3


def test_no_new_spots_on_smooth_noise():
    """Rumore residuo dopo un denoiser: nessuna macchia nuova oltre quelle del filtro lineare."""
    rng = np.random.default_rng(0)
    img = 40 + gaussian_filter(rng.normal(0, 1, (160, 160)), 1.2).astype(np.float32) * 25
    out = S.sharpen(img.astype(np.float32), "CT")
    sd = (img - img.mean()).std()
    spots = [label(np.abs(a - a.mean())[8:-8, 8:-8] > 4 * sd)[1] for a in (img, out)]
    assert spots[1] <= spots[0] + 2
    assert (out - out.mean()).std() < 1.3 * sd


def test_keeps_small_lesion():
    img = np.full((128, 128), 40.0, np.float32)
    g = np.zeros_like(img); g[64, 64] = 1
    g = gaussian_filter(g, 2.0); g *= 30 / g.max()
    blurred = gaussian_filter(img + g, 1.0)
    out = S.sharpen(blurred, "CT")
    c_in = blurred[62:67, 62:67].mean() - 40
    c_out = out[62:67, 62:67].mean() - 40
    assert c_out >= 0.95 * c_in                        # il contrasto non cala
    ring = out[54:75, 54:75].copy(); ring[4:-4, 4:-4] = np.nan
    assert np.nanmin(ring) > 40 - 0.15 * 30            # niente anello scuro falso
