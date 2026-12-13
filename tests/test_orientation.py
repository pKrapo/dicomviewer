import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF  # noqa: E402

from dicomviewer.export import apply_orientation, plan_mpr_series  # noqa: E402
from dicomviewer.mpr import AX, COR, MPRState  # noqa: E402
from dicomviewer.viewport import Viewport, _orientation_letter  # noqa: E402
from dicomviewer.volume import build_volume  # noqa: E402

from test_core import by_desc, studies  # noqa: E402,F401  (fixture)


@pytest.fixture
def vp(qapp, studies):
    v = Viewport()
    v.resize(600, 400)
    v.set_series(by_desc(studies, "Torace 5mm", 1))
    v._build_qimage()
    return v


def letters(v):
    s = v.series
    row, col = s.orientation[:3], s.orientation[3:]

    def d(dx, dy):
        cx, cy = v.screen_direction(dx, dy)
        return cx * row + cy * col

    return _orientation_letter(d(1, 0)), _orientation_letter(d(0, 1))


@pytest.mark.parametrize("rot,fh,fv", [(0, False, False), (90, False, False),
                                       (-37.5, True, False), (180, False, True),
                                       (12, True, True)])
def test_pixel_screen_roundtrip(vp, rot, fh, fv):
    vp.rotation, vp.flip_h, vp.flip_v = rot, fh, fv
    for x, y in [(0, 0), (200, 17), (255, 255)]:
        p = vp.pixel_to_screen(x, y)
        bx, by = vp.screen_to_pixel(p)
        assert (bx, by) == pytest.approx((x, y), abs=1e-6)


def test_orientation_letters(vp):
    assert letters(vp) == ("L", "P")  # assiale standard: destra schermo = sinistra paziente
    vp.rotate_by(90)
    assert letters(vp) == ("A", "L")
    vp.reset_orientation()
    vp.flip_horizontal()
    assert letters(vp) == ("R", "P")
    vp.reset_orientation()
    vp.flip_vertical()
    assert letters(vp) == ("L", "A")


def test_flip_is_relative_to_screen(vp):
    vp.rotate_by(90)
    vp.flip_horizontal()  # dopo la rotazione deve specchiare in orizzontale sullo schermo
    assert letters(vp) == ("P", "L")


def test_rotated_image_fits_window(vp):
    vp.set_rotation(45)
    poly = vp._screen_polygon(vp._qimage)
    r = poly.boundingRect()
    assert r.left() >= -1 and r.top() >= -1
    assert r.right() <= vp.width() + 1 and r.bottom() <= vp.height() + 1


def test_apply_orientation_numpy():
    a = np.arange(6, dtype=np.uint8).reshape(2, 3)
    assert np.array_equal(apply_orientation(a, 90), np.rot90(a, -1))
    assert np.array_equal(apply_orientation(a, -90), np.rot90(a, 1))
    assert np.array_equal(apply_orientation(a, 0, flip_h=True), a[:, ::-1])
    assert np.array_equal(apply_orientation(a, 0, flip_v=True), a[::-1])


def test_apply_orientation_free_angle(qapp):
    a = np.full((40, 100), 200, np.uint8)
    out = apply_orientation(a, 30)
    exp_w = 100 * math.cos(math.radians(30)) + 40 * math.sin(math.radians(30))
    assert out.shape[1] == pytest.approx(exp_w, abs=2)
    assert out[0, 0] == 0 and out[out.shape[0] // 2, out.shape[1] // 2] > 150


@pytest.fixture(scope="module")
def volume(studies):
    return build_volume(by_desc(studies, "Torace 1.25mm", 1))


def test_mpr_inplane_rotation_and_flip(volume):
    st = MPRState(volume)
    n0 = st.normal(COR).copy()
    st.rotate_inplane(COR, 30)
    assert st.inplane_rotation(COR) == pytest.approx(30)
    assert np.allclose(st.normal(COR), n0)  # il piano non cambia
    assert st.tilt(COR) == pytest.approx(0)
    st.rotate_inplane(COR, 60)
    assert st.inplane_rotation(COR) == pytest.approx(90)
    u, v = st.axes[COR]
    assert np.allclose(u, [0, 0, 1])  # destra schermo = S (testa)
    st.flip(AX, horizontal=True)
    assert np.allclose(st.axes[AX][0], [-1, 0, 0])
    # le viste restano ortogonali
    for a in range(3):
        for b in range(a + 1, 3):
            assert abs(np.dot(st.normal(a), st.normal(b))) < 1e-9


def test_series_from_rotated_view_keeps_orientation(volume):
    st = MPRState(volume)
    st.rotate_inplane(COR, 90)
    u, v = st.axes[COR]
    plan = plan_mpr_series(volume, u, v, st.center, spacing=10)
    assert np.allclose(plan.u, [0, 0, 1]) and np.allclose(plan.v, [1, 0, 0])
    # l'immagine è "girata": larghezza = estensione cranio-caudale del volume
    assert plan.width == pytest.approx(200, abs=2)
