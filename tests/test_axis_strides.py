"""Passo del pixel shuffle per asse: RM ricostruite con ingrandimenti diversi sui due assi."""
import os
import sys

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dicomviewer.processing.cache import acquisition_factors, choose_axis_strides  # noqa: E402
from dicomviewer.processing.denoiser import pd_merge, pd_split  # noqa: E402


def _series(tmp_path, acq, phase_dir, rows, cols):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(tmp_path / "a.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "MR"
    ds.Rows, ds.Columns = rows, cols
    ds.AcquisitionMatrix = acq
    ds.InPlanePhaseEncodingDirection = phase_dir
    ds.save_as(str(tmp_path / "a.dcm"), enforce_file_format=True)

    class Inst:
        path = str(tmp_path / "a.dcm")

    class S:
        modality = "MR"
        instances = [Inst()]
    return S()


@pytest.mark.parametrize("acq,pdir,shape,factors,strides", [
    ([0, 176, 160, 0], "ROW", (448, 448), (2.55, 2.8), (3, 3)),     # assiale T2 448 Philips
    ([0, 268, 196, 0], "ROW", (336, 336), (1.25, 1.71), (1, 2)),    # assiale T2 336 Philips
    ([300, 0, 0, 513], "COL", (1008, 1008), (1.96, 3.36), (2, 3)),  # sagittale T2 1008
])
def test_factors_follow_phase_direction(tmp_path, acq, pdir, shape, factors, strides):
    s = _series(tmp_path, acq, pdir, *shape)
    f = acquisition_factors(s, shape)
    assert f == pytest.approx(factors, abs=0.01)
    assert choose_axis_strides(s, shape) == strides


def test_reformatted_image_falls_back(tmp_path):
    s = _series(tmp_path, [0, 268, 196, 0], "ROW", 336, 336)
    assert acquisition_factors(s, (120, 336)) is None  # MPR: forma diversa dalla serie


def test_missing_matrix_falls_back_to_single_stride(tmp_path):
    s = _series(tmp_path, [0, 0, 0, 0], "ROW", 512, 512)
    assert acquisition_factors(s, (512, 512)) is None
    sy, sx = choose_axis_strides(s, (512, 512))
    assert sy == sx


def test_pixel_shuffle_roundtrip_anisotropic():
    a = np.random.default_rng(0).random((101, 98)).astype(np.float32)
    subs, shape = pd_split(a, (1, 3))
    assert len(subs) == 3 and subs[0].shape == (101, 32)
    assert np.array_equal(pd_merge(subs, (1, 3), shape, a), a)
    subs, shape = pd_split(a, 2)
    assert np.array_equal(pd_merge(subs, 2, shape, a), a)
