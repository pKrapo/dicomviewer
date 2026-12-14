"""Test della correzione del movimento (tutti i distretti): nessun effetto dove non deve agire,
nessuna macchia nuova, piccole lesioni conservate."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip("onnxruntime")
pytest.importorskip("scipy")
from scipy.ndimage import gaussian_filter, label  # noqa: E402
from dicomviewer.processing import motion_net as M  # noqa: E402


def _phantom(seed=0, n=256):
    """Ginocchio stilizzato: ellisse con 'osso', 'cartilagine' e rumore."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n] / n
    img = np.zeros((n, n), np.float32)
    img[((yy - .5) / .42) ** 2 + ((xx - .5) / .35) ** 2 < 1] = 300
    img[((yy - .45) / .2) ** 2 + ((xx - .5) / .15) ** 2 < 1] = 180
    img[np.abs(((yy - .45) / .2) ** 2 + ((xx - .5) / .15) ** 2 - 1) < .08] = 450
    img = gaussian_filter(img, 1.0) + rng.normal(0, 8, (n, n))
    return np.abs(img).astype(np.float32)


class FakeSeries(SimpleNamespace):
    def __len__(self):
        return len(self.imgs)

    def pixels(self, i):
        return self.imgs[i]


def _series(desc="PD FS SAG KNEE", modality="MR", uid="1"):
    return FakeSeries(series_uid=uid, modality=modality, description=desc, study_description="",
                      instances=[], imgs=[_phantom(i) for i in range(5)], _body_part="")


def test_models_present():
    assert M.AVAILABLE


def test_not_mr_unchanged(monkeypatch):
    s = _series("KNEE", "CT", uid="tc")
    monkeypatch.setattr(M, "series_score", lambda series: 0.9)
    img = s.imgs[2]
    assert np.array_equal(M.run_step(img, s, 1, 1.0), img)


@pytest.mark.parametrize("desc", ["T2 SAG LSPINE", "AX T2 PROSTATE", "FLAIR BRAIN"])
def test_other_districts_corrected_when_detected(monkeypatch, desc):
    s = _series(desc, uid="d" + desc)
    monkeypatch.setattr(M, "series_score", lambda series: 0.9)
    img = s.imgs[2]
    out = M.run_step(img, s, 1, 1.0)
    assert out.shape == img.shape and np.isfinite(out).all() and not np.array_equal(out, img)


def test_no_motion_detected_unchanged(monkeypatch):
    s = _series(uid="ferma")
    monkeypatch.setattr(M, "series_score", lambda series: 0.1)
    img = s.imgs[2]
    assert np.array_equal(M.run_step(img, s, 1, 1.0), img)


def test_correction_runs_when_detected(monkeypatch):
    s = _series(uid="mossa")
    monkeypatch.setattr(M, "series_score", lambda series: 0.9)
    img = s.imgs[2]
    out = M.run_step(img, s, 1, 1.0)
    assert out.shape == img.shape and np.isfinite(out).all()


def test_detector_scores_in_range():
    s = _series(uid="punteggio")
    v = M.series_score(s)
    assert 0.0 <= v <= 1.0
    assert M.series_score(s) == v                    # calcolato una volta per serie


def test_no_new_spots_and_small_change_on_clean_image():
    img = _phantom(3)
    out = M.correct(img)
    m = gaussian_filter(img, 2) > 60
    d = np.abs(out - img) / np.percentile(img, 99.5)
    lab, n = label((d > 0.12) & m)
    spots = sum((lab == k).sum() >= 6 for k in range(1, n + 1))
    assert spots == 0
    assert np.mean(d[m]) < 0.03


def test_keeps_small_lesion():
    img = _phantom(4)
    g = np.zeros_like(img); g[110, 150] = 1
    g = gaussian_filter(g, 2.0); g *= 120 / g.max()
    a, b = M.correct(img + g), M.correct(img)
    c_in = g[106:115, 146:155].sum()
    c_out = (a - b)[106:115, 146:155].sum()
    assert c_out >= 0.85 * c_in


def test_large_image_resized_back():
    img = np.kron(_phantom(5, 256), np.ones((3, 3), np.float32))   # 768 px come le ricostruzioni 0,25 mm
    out = M.correct(img)
    assert out.shape == img.shape and np.isfinite(out).all()
