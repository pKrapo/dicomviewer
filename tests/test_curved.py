"""MPR curva: spline e ricostruzione lungo la curva."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dicomviewer.curved import curved_reformat, depth_direction, spline  # noqa: E402
from dicomviewer.mpr import AX, COR, MPRState  # noqa: E402
from dicomviewer.volume import build_volume  # noqa: E402

from test_core import by_desc, studies  # noqa: E402,F401  (fixture)


@pytest.fixture(scope="module")
def volume(studies):
    return build_volume(by_desc(studies, "Torace 1.25mm", 1))


def test_spline_passes_through_points_and_is_uniform():
    P = np.array([[0, 0, 0], [10, 10, 0], [20, 0, 0], [30, 10, 0]], float)
    pts, tan = spline(P, 0.5)
    for q in P:
        assert np.linalg.norm(pts - q, axis=1).min() < 0.5
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert np.allclose(step, step.mean(), rtol=0.05)
    assert np.allclose(np.linalg.norm(tan, axis=1), 1)
    with pytest.raises(ValueError):
        spline(np.array([[1, 2, 3], [1, 2, 3]], float), 1.0)


def test_depth_direction_puts_head_up():
    assert depth_direction(np.array([0, 0, 1.0]))[2] < 0
    assert depth_direction(np.array([0, 0, -1.0]))[2] < 0


def test_straight_curve_equals_coronal_plane(volume):
    """Una "curva" rettilinea destra-sinistra su un'assiale ricostruisce un piano coronale."""
    st = MPRState(volume)
    c = st.center
    u = st.axes[AX][0]
    P = np.array([c - 60 * u, c + 60 * u])
    img, top = curved_reformat(volume, P, st.normal(AX), 1.0)
    assert img.shape[1] == 121 and np.isfinite(img).all()
    # confronto con il campionamento diretto del piano coronale passante per gli stessi punti
    pts, _ = spline(P, 1.0)
    d = depth_direction(st.normal(AX))
    depths = top + (np.arange(img.shape[0]) + 0.5) * 1.0
    ref = volume.sample(pts[None, :, :] + depths[:, None, None] * d)
    assert np.allclose(img, ref)
    assert img.std() > 1  # contiene anatomia, non solo fondo


def test_thickness_and_offset(volume):
    st = MPRState(volume)
    c, u = st.center, st.axes[AX][0]
    P = np.array([c - 40 * u, c, c + 40 * u])
    a, _ = curved_reformat(volume, P, st.normal(AX), 1.0)
    b, _ = curved_reformat(volume, P, st.normal(AX), 1.0, thickness=6, mode="mip")
    o, _ = curved_reformat(volume, P, st.normal(AX), 1.0, offset=20)
    assert a.shape == b.shape == o.shape
    assert (b >= a - 1e-3).all()
    assert not np.allclose(a, o)
