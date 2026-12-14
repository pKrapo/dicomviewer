"""Test della nitidezza dei bordi: bordo più ripido, niente macchie né rumore amplificato."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip("bm3d")
from scipy.ndimage import gaussian_filter, label  # noqa: E402
from dicomviewer.processing.sharpen import sharpen_edges  # noqa: E402

RNG = np.random.default_rng(0)


def _edge(noise=2.0):
    img = np.full((128, 128), 100.0, np.float32)
    img[:, 64:] = 200.0
    img = gaussian_filter(img, 1.5) + RNG.normal(0, noise, img.shape).astype(np.float32)
    img[:, :4] = 0  # fuori dal campo di vista
    return img.astype(np.float32)


def test_edge_steeper_flat_untouched():
    img = _edge()
    out = sharpen_edges(img, 0.3)
    assert np.abs(np.diff(out[40:90, 60:68], axis=1)).max() > np.abs(np.diff(img[40:90, 60:68], axis=1)).max()
    flat = (slice(10, 118), slice(10, 50))
    assert out[flat].std() < 1.1 * img[flat].std()
    assert np.all(out[:, :4] == 0)


def test_no_spots_on_flat_image():
    img = (100 + RNG.normal(0, 3, (128, 128))).astype(np.float32)
    out = sharpen_edges(img, 1.0)
    lab, _ = label(np.abs(out - 100) > 3)
    lab0, _ = label(np.abs(img - 100) > 3)
    assert (np.bincount(lab.ravel())[1:] >= 9).sum() <= (np.bincount(lab0.ravel())[1:] >= 9).sum()


def test_registered_mr_only():
    from dicomviewer.processing.pipeline import get_step

    s = get_step("nitidezza_bordi")
    assert s is not None and s.modalities == ("MR",) and s.strength.default == 0.3
