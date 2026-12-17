"""Test dell'interfaccia (eseguiti senza schermo, piattaforma Qt 'offscreen')."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from test_core import studies  # noqa: E402,F401  (fixture)


@pytest.fixture
def win(qapp, studies, monkeypatch):
    import dicomviewer.mainwindow as mw
    from dicomviewer.loader import load_studies

    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    w = mw.MainWindow()
    w.media_timer.stop()
    w.resize(1200, 800)
    w.show()
    # copia indipendente degli studi (la rimozione li modifica)
    root = os.path.dirname(os.path.dirname(os.path.dirname(studies[0].series[0].instances[0].path)))
    w._import_done(load_studies(root), root)
    yield w
    w.close()


def wait_for(cond, timeout_ms=30000):
    import time

    from PySide6.QtWidgets import QApplication

    end = time.time() + timeout_ms / 1000
    while not cond() and time.time() < end:
        QApplication.processEvents()
        QTest.qWait(20)
    assert cond()


def items_by_text(w, text):
    out = []
    for i in range(w.tree.topLevelItemCount()):
        top = w.tree.topLevelItem(i)
        if text in top.text(0):
            out.append(top)
        for j in range(top.childCount()):
            if text in top.child(j).text(0):
                out.append(top.child(j))
    return out


def test_remove_series_with_delete_key(win):
    n0 = len(win.series_by_key)
    item = items_by_text(win, "Torace 1.25mm")[0]
    s = win.series_by_key[item.data(0, Qt.ItemDataRole.UserRole)]
    win.viewports[0].set_series(s)
    win.open_mpr(s)
    wait_for(lambda: win.current_mpr() is not None)
    assert win.tabs.count() == 2
    win.tree.clearSelection()
    item.setSelected(True)
    win.tree.setFocus()
    QTest.keyClick(win.tree, Qt.Key.Key_Delete)
    assert len(win.series_by_key) == n0 - 1
    assert not items_by_text(win, "Torace 1.25mm")
    assert win.viewports[0].series is None  # la finestra che la mostrava è stata svuotata
    assert win.tabs.count() == 1  # la scheda MPR è stata chiusa


def test_remove_whole_study(win):
    n_studies = len(win.studies)
    top = items_by_text(win, "(precedente)")[0]
    win.tree.clearSelection()
    top.setSelected(True)
    win.remove_selected()
    assert len(win.studies) == n_studies - 1
    assert not items_by_text(win, "(precedente)")


def test_series_dialog_zero_and_enter(win):
    from dicomviewer.dialogs import MPRSeriesDialog

    s = win.series_by_key[items_by_text(win, "Torace 1.25mm")[0].data(0, Qt.ItemDataRole.UserRole)]
    win.open_mpr(s)
    wait_for(lambda: win.current_mpr() is not None)
    m = win.current_mpr()
    win.create_mpr_series(m)
    dlg = m._series_dialog
    assert isinstance(dlg, MPRSeriesDialog) and dlg.isVisible()
    accepted = []
    dlg.accepted.connect(lambda: accepted.append(True))
    for spin, minimum in ((dlg.spacing, dlg.min_spacing), (dlg.thick, dlg.min_thick),
                          (dlg.pixel, dlg.min_pixel)):
        spin.setFocus()
        spin.lineEdit().selectAll()
        QTest.keyClicks(spin.lineEdit(), "0")
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert spin.value() == pytest.approx(minimum), "0 deve diventare il minimo"
        assert dlg.isVisible() and not accepted, "Invio non deve creare la serie"
    # un valore normale viene salvato con Invio e aggiorna l'anteprima
    dlg.spacing.setFocus()
    dlg.spacing.lineEdit().selectAll()
    QTest.keyClicks(dlg.spacing.lineEdit(), "7")
    QTest.keyClick(dlg.spacing, Qt.Key.Key_Enter)
    assert dlg.spacing.value() == pytest.approx(7)
    assert m.preview is not None
    assert m.preview.positions[1] - m.preview.positions[0] == pytest.approx(7)
    assert dlg.isVisible() and not accepted
    # spessore minimo = piano sottile
    dlg.thick.setValue(dlg.min_thick)
    assert dlg.plan().slab == 0.0
    dlg.reject()
    assert m.preview is None


def test_layouts_up_to_4x4(win):
    from dicomviewer.mainwindow import LAYOUTS

    assert (1, 3) in LAYOUTS and (1, 4) in LAYOUTS and (4, 4) in LAYOUTS
    assert len(LAYOUTS) == 16
    win.set_layout(4, 4)
    assert len(win.visible_viewports()) == 16
    assert all(v.isVisible() for v in win.visible_viewports())
    assert win.layout_button.text().startswith("Layout 4×4")
    win.layout_picker.chosen.emit(1, 3)
    assert (win.rows, win.cols) == (1, 3)
    assert sum(v.isVisible() for v in win.viewports) == 3


def test_click_on_window_values(win, monkeypatch):
    import dicomviewer.widgets as widgets

    vp = win.viewports[0]
    vp.set_series([s for s in win.series_by_key.values() if s.description == "Torace 5mm"][0])
    vp.grab()
    assert not vp._wl_rect.isEmpty()
    monkeypatch.setattr(widgets, "ask_window", lambda *a, **k: (-600.0, 1500.0))
    QTest.mouseClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     vp._wl_rect.center().toPoint())
    assert (vp.center, vp.width_) == (-600.0, 1500.0)


def test_click_on_zoom_value(win, monkeypatch):
    import dicomviewer.widgets as widgets

    vp = win.viewports[0]
    vp.set_series([s for s in win.series_by_key.values() if s.description == "Torace 5mm"][0])
    vp.grab()
    assert not vp._zoom_rect.isEmpty() and not vp._zoom_rect.intersects(vp._wl_rect)
    monkeypatch.setattr(widgets, "ask_zoom", lambda *a, **k: 2.5)
    QTest.mouseClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     vp._zoom_rect.center().toPoint())
    assert vp.zoom == 2.5 and vp.center != -600.0
    # "Adatta" riporta a 1x e centra
    vp.pan.setX(30)
    monkeypatch.setattr(widgets, "ask_zoom", lambda *a, **k: "fit")
    win._edit_zoom()
    assert vp.zoom == 1.0 and vp.pan.x() == 0
    vp.set_zoom(1000)
    assert vp.zoom == 40.0


def test_zoom_dialog(qapp):
    from dicomviewer.widgets import ZoomDialog

    d = ZoomDialog(1.75)
    assert d.value() == 1.75
    d.zoom.setValue(3)
    assert d.value() == 3.0
    d._fit()
    assert d.value() == "fit"


def test_toolbar_icons(win):
    from PySide6.QtWidgets import QToolBar

    from dicomviewer import icons

    for name in icons.icon_names():
        img = icons.pixmap(name, 32).toImage()
        assert any(img.pixelColor(x, y).alpha() for x in range(32) for y in range(32)), name
    tb = win.findChild(QToolBar, "main_toolbar")
    acts = [a for a in tb.actions() if a.text() and not a.isSeparator()]
    assert acts and all(not a.icon().isNull() for a in acts)


def test_splash(qapp):
    from dicomviewer.__main__ import _Splash

    sp = _Splash(qapp)
    sp.step(0.5, "prova")
    assert not sp.splash.pixmap().isNull()
    sp.splash.close()


def test_overlay_size_and_hide(win):
    from dicomviewer.viewport import OVERLAY_STYLE

    vp = win.viewports[0]
    vp.set_series(list(win.series_by_key.values())[0])
    vp.grab()
    h_small = (win.set_overlay_size(9), vp.grab(), vp._wl_rect.height())[2]
    h_big = (win.set_overlay_size(16), vp.grab(), vp._wl_rect.height())[2]
    assert OVERLAY_STYLE["size"] == 16 and h_big > h_small
    win.a_ovl.setChecked(False)
    assert not vp.show_overlay
    win.a_ovl.setChecked(True)
    win.set_overlay_size(11)


def test_series_dialog_fov(win):
    s = [x for x in win.series_by_key.values() if x.description == "Torace 1.25mm"][0]
    win.open_mpr(s)
    wait_for(lambda: win.current_mpr() is not None)
    m = win.current_mpr()
    win.create_mpr_series(m)
    dlg = m._series_dialog
    auto = dlg.plan()
    dlg.fov_custom.setChecked(True)
    dlg.range_part.setChecked(True)  # le due scelte devono restare indipendenti
    assert dlg.fov_custom.isChecked()
    dlg.fov_square.setChecked(True)
    dlg.fov_w.setValue(100)  # quadrato: anche l'altezza diventa 100
    assert dlg.fov_h.value() == 100
    p = dlg.plan()
    assert (p.width * p.pixel, p.height * p.pixel) == pytest.approx((100, 100), abs=1)
    assert m.preview.width == p.width  # l'anteprima mostra il nuovo FOV
    assert p.width < auto.width
    dlg.reject()


def test_double_click_maximizes_and_restores(win):
    win.set_layout(2, 2)
    vp = win.viewports[1]
    w0 = vp.width()
    QTest.mouseDClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                      vp.rect().center())
    QTest.qWait(50)
    assert win.maximized is vp and vp.width() > 1.6 * w0
    assert not win.viewports[0].isVisible()
    QTest.mouseDClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                      vp.rect().center())
    QTest.qWait(50)
    assert win.maximized is None and (win.rows, win.cols) == (2, 2)
    assert all(v.isVisible() for v in win.viewports[:4]) and abs(vp.width() - w0) <= 2


def test_mpr_curve_tool(win):
    s = [s for s in win.series_by_key.values() if s.description == "Torace 1.25mm"][0]
    win.open_mpr(s)
    wait_for(lambda: win.current_mpr() is not None)
    m = win.current_mpr()
    v = m.views[0]
    m.a_curve.setChecked(True)
    for dx, dy in ((-60, 20), (0, -30), (60, 20)):
        QTest.mouseClick(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         v.rect().center() + QPoint(dx, dy))
    assert len(m.curve_pts) == 3 and m.curve_k == 0
    QTest.keyClick(v, Qt.Key.Key_Return)
    assert len(m.curve_windows) == 1
    cw = m.curve_windows[0]
    assert cw.view.img is not None and cw.view.img.shape[1] > 10
    m.set_window(100, 500)
    assert (cw.view.center, cw.view.width_) == (100, 500)
    assert m._maximized is None  # in modalità curva il doppio clic non ingrandisce
    cw.close()
    m.a_curve.setChecked(False)
    assert not m.curve_pts
