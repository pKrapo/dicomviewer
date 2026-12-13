import json
import math
import os
import sys

import numpy as np
import pydicom
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dicomviewer.export import (export_series, plan_mpr_series,  # noqa: E402
                                render_plan, write_mpr_series)
from dicomviewer.geometry import plane_of  # noqa: E402
from dicomviewer.loader import load_studies  # noqa: E402
from dicomviewer.mpr import AX, COR, MPRState  # noqa: E402
from dicomviewer.series import Plane  # noqa: E402
from dicomviewer.volume import build_volume  # noqa: E402

from test_core import by_desc, studies  # noqa: E402,F401  (fixture)


@pytest.fixture(scope="module")
def volume(studies):
    return build_volume(by_desc(studies, "Torace 1.25mm", 1))


def test_coronal_series_roundtrip(volume, tmp_path):
    st = MPRState(volume)
    u, v = st.axes[COR]
    plan = plan_mpr_series(volume, u, v, st.center, spacing=5.0, description="MPR COR 5mm")
    assert len(plan) >= 40  # tutto il volume in AP (~256 mm)
    folder = write_mpr_series(volume, plan, str(tmp_path), window=(40, 400))
    studies = load_studies(folder)
    assert len(studies) == 1 and len(studies[0].series) == 1
    s = studies[0].series[0]
    src = volume.series
    assert s.study_uid == src.study_uid  # stesso studio
    assert s.frame_of_reference_uid == src.frame_of_reference_uid  # linee di riferimento ok
    assert s.series_uid != src.series_uid
    assert s.plane == Plane.CORONAL
    assert len(s) == len(plan)
    assert s.slice_positions() is not None
    assert np.all(np.diff(s.slice_positions()) > 0)
    ds = pydicom.dcmread(s.instances[0].path)
    assert ds.Modality == "CT" and "DERIVED" in ds.ImageType
    assert ds.PatientName == "ROSSI^MARIO"
    # i pixel salvati (in HU) corrispondono al ricampionamento
    k = len(s) // 2
    expected = render_plan(volume, plan, k)
    assert np.abs(s.pixels(k) - np.round(expected)).max() <= 1.0
    # la geometria salvata corrisponde: il pixel (0,0) è nell'angolo previsto
    pl = plane_of(s, k)
    assert np.allclose(pl.origin, plan.corner(k), atol=1e-3)


def test_oblique_thick_mip_series(volume, tmp_path):
    st = MPRState(volume)
    st.rotate(AX, math.radians(30))
    u, v = st.axes[COR]
    plan = plan_mpr_series(volume, u, v, st.center, spacing=4.0, start=-20, end=20,
                           slab=8, mode="mip", description="MIP obl")
    assert len(plan) == 11
    folder = write_mpr_series(volume, plan, str(tmp_path))
    s = load_studies(folder)[0].series[0]
    assert s.plane in (Plane.CORONAL, Plane.OBLIQUE)
    ds = pydicom.dcmread(s.instances[0].path)
    assert float(ds.SliceThickness) == pytest.approx(8)
    assert "MIP" in ds.ImageType


def test_too_many_images_rejected(volume):
    st = MPRState(volume)
    u, v = st.axes[AX]
    with pytest.raises(ValueError):
        plan_mpr_series(volume, u, v, st.center, spacing=0.01)


@pytest.mark.parametrize("fmt,ext", [("PNG", ".png"), ("JPEG", ".jpg"), ("TIFF", ".tif"),
                                     ("BMP", ".bmp")])
def test_export_images(qapp, studies, tmp_path, fmt, ext):
    from PySide6.QtGui import QImage

    s = by_desc(studies, "Coronale MPR")
    folder = export_series(s, str(tmp_path), fmt, window=(40, 400))
    files = sorted(os.listdir(folder))
    assert len(files) == len(s) and all(f.endswith(ext) for f in files)
    img = QImage(os.path.join(folder, files[0]))
    assert (img.width(), img.height()) == (s.columns, s.rows)


def test_export_numpy_and_dicom(studies, tmp_path):
    s = by_desc(studies, "Torace 5mm", 1)
    folder = export_series(s, str(tmp_path), "NumPy")
    vol = np.load(os.path.join(folder, "volume.npy"))
    meta = json.load(open(os.path.join(folder, "volume.json"), encoding="utf-8"))
    assert vol.shape == (len(s), s.rows, s.columns) and meta["unit"] == "HU"
    assert np.allclose(vol[3], s.pixels(3))
    folder = export_series(s, str(tmp_path), "DICOM")
    assert len(os.listdir(folder)) == len(s)
    assert len(load_studies(folder)[0].series[0]) == len(s)


def test_custom_fov_centered_on_crosshair(volume):
    st = MPRState(volume)
    u, v = st.axes[COR]
    center = st.center + np.array([30.0, 0, 10.0])  # mirino spostato
    plan = plan_mpr_series(volume, u, v, center, spacing=10, fov=(120, 80), pixel=1.0)
    assert (plan.width, plan.height) == (120, 80)
    # il centro dell'immagine coincide con la proiezione del mirino
    mid = plan.corner(0) + (plan.width - 1) / 2 * plan.pixel * plan.u \
        + (plan.height - 1) / 2 * plan.pixel * plan.v
    assert np.dot(mid, u) == pytest.approx(np.dot(center, u))
    assert np.dot(mid, v) == pytest.approx(np.dot(center, v))
    with pytest.raises(ValueError):
        plan_mpr_series(volume, u, v, center, spacing=10, fov=(5000, 5000), pixel=0.5)
