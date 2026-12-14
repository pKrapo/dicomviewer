"""Catena di elaborazioni e pannello "Elaborazioni"."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dicomviewer.processing import load_plugins  # noqa: E402
from dicomviewer.processing import pipeline as P  # noqa: E402

load_plugins()


class _Inst:
    def __init__(self, i):
        self.path, self.frame = f"fake{i}", 0


class FakeSeries:
    def __init__(self, modality="MR", n=3):
        self.modality = modality
        self.instances = [_Inst(i) for i in range(n)]
        self.calls = 0

    def __len__(self):
        return len(self.instances)

    def pixels(self, i):
        self.calls += 1
        rng = np.random.default_rng(i)
        img = np.full((64, 64), 100.0, np.float32) + rng.normal(0, 10, (64, 64)).astype(np.float32)
        img[:, :4] = 0
        return img


@pytest.fixture
def steps(monkeypatch):
    """Elaborazioni finte e veloci, per provare la catena senza bm3d/onnx."""
    from dicomviewer.processing import cache as C
    C._BG.submit(lambda: None).result()  # aspetta i calcoli anticipati dei test precedenti
    with P._FILTERS_LOCK:
        P._FILTERS.clear()  # niente cache condivisa tra un test e l'altro (stessi percorsi finti)
    reg = {}
    monkeypatch.setattr(P, "_STEPS", reg)
    P.register_step(P.ProcessingStep("art", "Artefatto", category=P.CAT_ARTIFACTS, order=10,
                                     modalities=("MR",), short="Art",
                                     run=lambda img, s, st, v: img + 1))
    P.register_step(P.ProcessingStep("den_a", "Denoiser A", category=P.CAT_NOISE, order=50,
                                     group="rumore", short="A",
                                     strength=P.Strength(0.1, 1.0, 0.5, 0.1, caps={"CT": 0.6}),
                                     run=lambda img, s, st, v: img * (1 + v)))
    P.register_step(P.ProcessingStep("den_b", "Denoiser B", category=P.CAT_NOISE, order=51,
                                     group="rumore", run=lambda img, s, st, v: img * 0))
    monkeypatch.setattr(P, "available_filters", lambda: [])
    _drain_background()
    P._FILTERS.clear()
    yield reg
    _drain_background()  # le slice vicine calcolate in background usano le elaborazioni finte
    P._FILTERS.clear()


def _drain_background():
    """Aspetta la fine dei calcoli anticipati: un test non deve vedere quelli del precedente."""
    from dicomviewer.processing import cache

    cache._BG.submit(lambda: None).result()  # un solo thread: la coda finisce prima di questo


def test_order_and_exclusive_groups(steps):
    cfg = P.normalize([("den_a", 0.5), ("art", 0), ("den_b", 0)])
    assert cfg == (("art", 0.0), ("den_a", 0.5))  # artefatti prima, un solo denoiser
    assert P.describe(cfg) == "Art → A 0,5"


def test_modality_skips_and_caps(steps):
    cfg = P.normalize([("art", 0), ("den_a", 1.0)])
    ct = FakeSeries("CT")
    assert P.describe(cfg, ct) == "A 0,6"
    f = P.pipeline_filter(P.normalize([("art", 0)]))
    img = ct.pixels(0)
    assert f.apply(img, ct, 0) is img  # niente da applicare alla TC


def test_chain_result_and_cache(steps):
    s = FakeSeries("MR")
    f = P.pipeline_filter((("art", 0), ("den_a", 0.5)))
    out = f.apply(s.pixels(1), s, 1)
    assert np.allclose(out, (s.pixels(1) + 1) * 1.5)
    assert f.apply(s.pixels(1), s, 1) is out
    assert P.pipeline_filter((("den_a", 0.5), ("art", 0))) is f  # stessa combinazione


def test_prefix_result_is_reused(steps, monkeypatch):
    calls = []
    P._STEPS["art"] = P.ProcessingStep("art", "Artefatto", order=10,
                                       run=lambda img, s, st, v: (calls.append(1), img + 1)[1])
    s = FakeSeries("MR", n=1)
    first = P.pipeline_filter((("art", 0),))
    first.apply(s.pixels(0), s, 0)
    assert len(calls) == 1
    second = P.pipeline_filter((("art", 0), ("den_a", 0.5)))
    out = second.apply(s.pixels(0), s, 0)
    assert len(calls) == 1  # Gibbs (qui "art") non ricalcolato
    assert np.allclose(out, (s.pixels(0) + 1) * 1.5)


def test_real_steps_registered():
    keys = [s.key for s in P.available_steps()]
    try:
        import bm3d  # noqa: F401
    except Exception:
        assert keys == ["smoothing_demo"]  # versione base: solo il filtro dimostrativo
    else:
        assert {"gibbs", "bm3d"} <= set(keys) and "smoothing_demo" not in keys


# ---------------------------------------------------------------- interfaccia
from test_gui import win  # noqa: E402,F401  (fixture)
from test_core import studies  # noqa: E402,F401  (fixture)


def _vp_with(win, desc, modality=None):
    s = [x for x in win.series_by_key.values() if x.description == desc][0]
    if modality:
        s.modality = modality
    vp = win.viewports[0]
    vp.set_series(s)
    win.set_active(vp)
    return vp


def test_panel_applies_and_disables_by_modality(win, steps):
    panel = win.processing_panel
    panel.rebuild()
    assert win.processing_dock.isVisible()
    vp = _vp_with(win, "Torace 5mm")  # TC
    art, a, b = panel.row("art"), panel.row("den_a"), panel.row("den_b")
    assert not art.check.isEnabled()  # solo RM
    assert a.slider.maximum() == 6  # TC: forza massima 0,6
    a.check.setChecked(True)
    assert vp.processing == (("den_a", 0.5),)
    assert "IMMAGINE ELABORATA: A 0,5" == vp.processing_label()
    b.check.setChecked(True)  # stesso gruppo: A si spegne
    assert not a.check.isChecked() and vp.processing == (("den_b", 0.0),)
    # altra finestra non toccata
    assert win.viewports[1].filter is None
    panel.clear()
    assert vp.filter is None and vp.processing_label() == ""


def test_show_original_and_shortcut(win, steps):
    win.processing_panel.rebuild()
    vp = _vp_with(win, "Torace 5mm", "MR")
    vp.grab()
    raw = vp._image()
    win.processing_panel.row("art").check.setChecked(True)
    assert np.allclose(vp._image(), raw + 1)
    win.a_original.trigger()  # tasto E
    assert vp.show_original and np.array_equal(vp._image(), raw)
    assert vp.processing_label().startswith("ORIGINALE")
    assert win.processing_panel.original.isChecked()
    win.a_original.trigger()
    assert not vp.show_original
    vp.grab()  # la scritta viene disegnata senza errori


def test_apply_to_all_windows(win, steps):
    panel = win.processing_panel
    panel.rebuild()
    win.set_layout(2, 2)
    _vp_with(win, "Torace 5mm")
    panel.apply_all.setChecked(True)
    try:
        panel.row("den_a").check.setChecked(True)
        assert all(v.processing == (("den_a", 0.5),) for v in win.visible_viewports())
        panel.row("den_a").set_strength(0.3)
        panel.row("den_a").changed.emit()
        assert all(v.processing == (("den_a", 0.3),) for v in win.visible_viewports())
    finally:
        panel.apply_all.setChecked(False)
