import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dicomviewer.geometry import nearest_slice, plane_of, reference_line  # noqa: E402
from dicomviewer.mpr import COR, SAG, AX, MPRState  # noqa: E402
from dicomviewer.volume import VolumeError, build_volume  # noqa: E402

from test_core import by_desc, studies  # noqa: E402,F401  (fixture)


def test_reference_line_axial_on_coronal(studies):
    ax = by_desc(studies, "Torace 5mm", 1)
    cor = by_desc(studies, "Coronale MPR")
    i = int(np.argmin(np.abs(ax.slice_positions() - 20.0)))  # z = +20 mm
    seg = reference_line(plane_of(ax, i), plane_of(cor, 0))
    assert seg is not None
    (x0, y0), (x1, y1) = seg
    # coronale: riga 0 = z 99, riga crescente = verso i piedi → z=20 è la riga 79
    assert y0 == pytest.approx(79, abs=0.01) and y1 == pytest.approx(79, abs=0.01)
    assert abs(x1 - x0) == pytest.approx(256, abs=0.01)  # attraversa tutta l'immagine


def test_parallel_planes_have_no_reference_line(studies):
    a = by_desc(studies, "Torace 5mm", 1)
    b = by_desc(studies, "Torace 1.25mm", 1)
    assert reference_line(plane_of(a, 0), plane_of(b, 3)) is None


def test_locator_nearest_slice(studies):
    cor = by_desc(studies, "Coronale MPR")
    idx, dist = nearest_slice(cor, np.array([0.0, 12.0, 0.0]))
    assert dist <= 3.0
    assert plane_of(cor, idx).origin[1] == pytest.approx(12.0)


@pytest.fixture(scope="module")
def volume(studies):
    return build_volume(by_desc(studies, "Torace 1.25mm", 1))


def test_volume_axial_matches_source(volume, studies):
    s = volume.series
    k = 40
    src = s.pixels(k)
    pl = plane_of(s, k)
    ys, xs = np.mgrid[0:256, 0:256]
    pts = (pl.origin + xs[..., None] * pl.row_dir + ys[..., None] * pl.col_dir)
    out = volume.sample(pts.astype(float))
    assert np.abs(out - src).max() < 1e-3


def test_mpr_coronal_matches_coronal_series(volume, studies):
    cor = by_desc(studies, "Coronale MPR")
    i = len(cor) // 2
    pl = plane_of(cor, i)
    ys, xs = np.mgrid[0:cor.rows, 0:cor.columns]
    pts = pl.origin + xs[..., None] * pl.row_dir + ys[..., None] * pl.col_dir
    mpr = volume.sample(pts.astype(float))
    ref = cor.pixels(i)
    inside = mpr > volume.min_value  # escludi fuori volume
    assert inside.mean() > 0.9
    assert np.mean(np.abs(mpr[inside] - ref[inside])) < 30  # solo rumore/interpolazione


def test_rotation_keeps_planes_orthogonal(volume):
    st = MPRState(volume)
    st.rotate(AX, math.radians(20))
    st.rotate(COR, math.radians(-15))
    n = [st.normal(k) for k in range(3)]
    for a in range(3):
        for b in range(a + 1, 3):
            assert abs(float(np.dot(n[a], n[b]))) < 1e-9
    assert st.tilt(SAG) > 10
    assert st.plane_name(COR).startswith("Paracoronale")
    st.reset()
    assert st.tilt(SAG) == pytest.approx(0)


def test_slab_mip(volume):
    st = MPRState(volume)
    u, v = st.axes[AX]
    o = st.plane_origin(AX)
    thin = volume.sample_plane(o, u, v, 64, 4.0)
    mip = volume.sample_plane(o, u, v, 64, 4.0, slab=20, mode="mip")
    assert np.all(mip >= thin - 1e-3) and mip.max() >= thin.max()


def test_volume_rejects_short_series(studies):
    s = by_desc(studies, "Torace 5mm", 1)
    import copy
    short = copy.copy(s)
    short.instances = s.instances[:2]
    with pytest.raises(VolumeError):
        build_volume(short)
