import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dicomviewer.loader import load_studies  # noqa: E402
from dicomviewer.series import Plane  # noqa: E402
from dicomviewer.sync import SyncManager, same_plane  # noqa: E402


@pytest.fixture(scope="session")
def studies(tmp_path_factory):
    out = tmp_path_factory.mktemp("cd")
    subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "make_test_data.py"),
                           str(out)], stdout=subprocess.DEVNULL)
    return load_studies(str(out))


def by_desc(studies, desc, study_idx=None):
    for i, st in enumerate(studies):
        if study_idx is not None and i != study_idx:
            continue
        for s in st.series:
            if s.description == desc:
                return s
    raise KeyError(desc)


def test_grouping(studies):
    assert len(studies) == 2
    current = studies[1]  # ordinati per data
    assert len(current.series) == 3
    assert sum(len(s.series) for s in studies) == 4


def test_sorting_and_planes(studies):
    s5 = by_desc(studies, "Torace 5mm", 1)
    pos = s5.slice_positions()
    assert np.all(np.diff(pos) > 0)  # ordinati anche se i file sono sparsi
    assert s5.plane == Plane.AXIAL
    cor = by_desc(studies, "Coronale MPR")
    assert cor.plane == Plane.CORONAL
    assert not same_plane(s5, cor)


def test_pixels_hu_and_rle(studies):
    s5 = by_desc(studies, "Torace 5mm", 1)
    img = s5.pixels(0)
    assert img.dtype == np.float32 and img.min() < -900  # aria in HU
    cor = by_desc(studies, "Coronale MPR")  # serie compressa RLE
    assert cor.pixels(0).shape == (200, 256)


class FakeVP:
    def __init__(self, series, index=0):
        self.series, self.index, self.prev_index = series, index, index
        self.linked, self.sync_pos = True, None

    def set_index(self, i, user=False):
        self.index = i


def test_absolute_sync_same_frame_of_reference(studies):
    s5 = by_desc(studies, "Torace 5mm", 1)
    s1 = by_desc(studies, "Torace 1.25mm", 1)
    cor = by_desc(studies, "Coronale MPR")
    a, b, c = FakeVP(s5, 0), FakeVP(s1, 0), FakeVP(cor, 3)
    a.prev_index, a.index = 0, 20  # z = 0 mm
    SyncManager().propagate(a, [a, b, c])
    assert s1.slice_positions()[b.index] == pytest.approx(0.0)
    assert c.index == 3  # coronale non toccata


def test_relative_sync_prior_study(studies):
    cur = by_desc(studies, "Torace 5mm", 1)
    prior = by_desc(studies, "Torace 5mm", 0)
    a, b = FakeVP(cur, 10), FakeVP(prior, 10)
    a.prev_index, a.index = 10, 14  # +20 mm
    SyncManager().propagate(a, [a, b])
    assert b.index == 14
    a.prev_index, a.index = 14, 12  # -10 mm
    SyncManager().propagate(a, [a, b])
    assert b.index == 12


def test_processing_step_registry():
    from dicomviewer.processing import load_plugins
    from dicomviewer.processing.pipeline import available_steps

    load_plugins()
    steps = available_steps()
    assert steps

    class MR:
        modality = "MR"

    img = (np.random.rand(64, 64) * 100 + 10).astype(np.float32)
    for s in steps:
        v = s.strength.default if s.strength else 0.0
        assert s.run(img, MR(), 2, v).shape == img.shape, s.key
