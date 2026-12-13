"""Test della rete sperimentale (ONNX): forma, rumore ridotto, solo RM."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip("onnxruntime")
from dicomviewer.processing import denoiser_net as N  # noqa: E402


def _noisy(n=192, sigma=10.0):
    rng = np.random.default_rng(1)
    img = np.full((n, n), 100.0, np.float32) + rng.normal(0, sigma, (n, n)).astype(np.float32)
    img[:, :8] = 0
    return img


def test_model_present():
    assert N.AVAILABLE


def test_reduces_noise_and_keeps_outside_fov():
    img = _noisy()
    out = N.net_denoise(img, 2)
    assert out.shape == img.shape and out.dtype == np.float32
    assert np.all(out[:, :8] == 0)
    assert out[:, 16:-8].std() < img[:, 16:-8].std()


def test_only_mr():
    f = N.NetDenoiser("t")

    class S:
        modality = "CT"

    img = _noisy()
    assert f.filter_image(img, S(), 2) is img
