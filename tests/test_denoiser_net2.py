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


def test_steps_registered_with_modality_defaults():
    from dicomviewer.processing.pipeline import get_step

    s = get_step("rete_v2")
    assert s is not None and get_step("rete_v2_incertezza") is not None
    assert s.strength.default_for("CT") == 1.0 and s.strength.default_for("MR") == 0.6


class _S:
    def __init__(self, modality):
        self.modality = modality


def test_step_only_ct_mr_and_overlay():
    img = np.zeros((32, 32), np.float32)
    assert N.run_step(img, _S("OT"), 1, 1.0, True) is img
    _, noisy = _ct()
    out = N.run_step(noisy, _S("CT"), 3, 1.0, True)
    ov = N.overlay_for(out)
    assert ov is not None and ov.shape == out.shape and 0 <= ov.min() and ov.max() <= 1
    assert N.overlay_for(noisy) is None


def test_strength_blends_with_original():
    noisy = (100 + RNG.normal(0, 10, (128, 128))).astype(np.float32)
    full, _ = N.net2_denoise(np.stack([noisy] * 3), "MR", 1, 1.0)
    half, _ = N.net2_denoise(np.stack([noisy] * 3), "MR", 1, 0.5)
    assert np.allclose(half, noisy + 0.5 * (full - noisy), atol=1e-3)


def test_adaptive_full_on_flat_and_gentle_on_edges():
    """Forza adattiva (RM): nelle zone piatte come la forza piena, sui bordi più vicina all'originale."""
    clean = np.full((160, 160), 100.0, np.float32)
    clean[:, 80:] = 300.0  # bordo netto
    noisy = (clean + RNG.normal(0, 10, clean.shape)).astype(np.float32)
    x3 = np.stack([noisy] * 3)
    full, _ = N.net2_denoise(x3, "MR", 1, 0.9)
    ad, _ = N.net2_denoise(x3, "MR", 1, 0.9, adaptive=True)
    flat = (slice(20, 140), slice(10, 60))
    assert ad[flat].std() < 1.15 * full[flat].std()          # zone piatte: pulita come la forza piena
    edge = (slice(20, 140), slice(77, 83))
    assert np.abs(ad[edge] - noisy[edge]).mean() < np.abs(full[edge] - noisy[edge]).mean()
    lab, _ = label(np.abs(ad[flat] - 100) > 10)                # nessuna macchia nuova
    assert np.bincount(lab.ravel())[1:].max(initial=0) < 9


def test_adaptive_step_registered_mr_and_ct():
    from dicomviewer.processing.pipeline import get_step
    s = get_step("rete_v2_dettaglio")
    assert set(s.modalities) == {"MR", "CT"} and s.strength.default == 0.9


def test_adaptive_ct_keeps_edges():
    """TC "preserva il dettaglio": zone piatte pulite come la forza piena, bordi più vicini all'originale."""
    yy, xx = np.mgrid[:160, :160]
    clean = np.where(xx < 80, 40.0, 300.0).astype(np.float32)      # tessuto molle | osso
    noisy = (clean + RNG.normal(0, 30, clean.shape)).astype(np.float32)
    x3 = np.stack([noisy] * 3)
    full, _ = N.net2_denoise(x3, "CT", 1, 1.0)
    ad, _ = N.net2_denoise(x3, "CT", 1, 1.0, adaptive=True)
    flat = (slice(20, 140), slice(10, 60))
    assert ad[flat].std() < 1.15 * full[flat].std() and ad[flat].std() < 0.8 * noisy[flat].std()
    edge = (slice(20, 140), slice(77, 83))
    assert np.abs(ad[edge] - noisy[edge]).mean() < np.abs(full[edge] - noisy[edge]).mean()


@pytest.mark.parametrize("adaptive", [False, True])
def test_no_gray_halo_on_black_background(adaptive):
    """Fondo quasi nero (Philips con soppressione del grasso): la rete non deve accendere un alone grigio."""
    yy, xx = np.mgrid[:192, :192]
    body = ((yy - 96) / 60.0) ** 2 + ((xx - 96) / 75.0) ** 2 < 1
    img = np.where(body, 800 + RNG.normal(0, 40, body.shape), np.abs(RNG.normal(0, 4, body.shape))).astype(np.float32)
    out, _ = N.net2_denoise(np.stack([img] * 3), "MR", 1, 0.9, adaptive=adaptive)
    far = ((yy - 96) / 80.0) ** 2 + ((xx - 96) / 95.0) ** 2 > 1
    assert out[far].mean() < img[far].mean() + 0.005 * 800
    rim = (((yy - 96) / 64.0) ** 2 + ((xx - 96) / 79.0) ** 2 > 1) & ~far  # aria a ridosso della cute
    assert out[rim].mean() < img[rim].mean() + 0.02 * 800
