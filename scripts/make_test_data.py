"""Genera un finto "CD" DICOM di test con più serie.

    python scripts/make_test_data.py /percorso/uscita

Crea: uno studio TC con serie assiale 5 mm, assiale 1 mm (stesso
FrameOfReference), coronale; e uno studio precedente (altro FrameOfReference)
con una serie assiale. Una serie è compressa JPEG-lossless come nei CD reali.
"""
import os
import sys

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (CTImageStorage, ExplicitVRLittleEndian, RLELossless,
                         generate_uid)


def phantom(z: float, shape=(256, 256), shift=0.0) -> np.ndarray:
    """Fantoccio 3D analitico (in mm), valori HU."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(float)
    x = (x - w / 2) * 1.0
    y = (y - h / 2) * 1.0
    img = np.full(shape, -1000.0)
    body = (x / 110) ** 2 + (y / 85) ** 2 < 1
    img[body] = 40
    for sx in (-50, 50):  # "polmoni"
        img[((x - sx) / 35) ** 2 + (y / 50) ** 2 < 1 - (z / 120) ** 2] = -800
    r = 12 + 6 * np.sin((z + shift) / 15)  # sfera che cambia con z
    img[(x ** 2 + (y - 40) ** 2) < r ** 2] = 700
    img[((x - 0) ** 2 + (y + 20) ** 2) < 64] = 300 if int(z + shift) % 40 < 20 else 100
    img += np.random.default_rng(int(z * 10) & 0xFFFF).normal(0, 15, shape)
    return img


def write_slice(path, study, series, img_hu, pos, iop, num, desc, snum, compress=False,
                patient=("ROSSI^MARIO", "PZ001"), date="20261201"):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientName, ds.PatientID = patient
    ds.StudyInstanceUID, ds.SeriesInstanceUID = study["uid"], series
    ds.FrameOfReferenceUID = study["for"]
    ds.StudyDate, ds.StudyDescription = date, study["desc"]
    ds.Modality, ds.SeriesDescription, ds.SeriesNumber = "CT", desc, snum
    ds.InstanceNumber = num
    ds.ImagePositionPatient = [float(v) for v in pos]
    ds.ImageOrientationPatient = [float(v) for v in iop]
    ds.PixelSpacing = [1.0, 1.0]
    ds.SliceThickness = 1.0
    ds.WindowCenter, ds.WindowWidth = 40, 400
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.Rows, ds.Columns = img_hu.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    raw = np.clip(img_hu + 1024, 0, 4095).astype(np.uint16)
    ds.PixelData = raw.tobytes()
    if compress:
        ds.compress(RLELossless, raw)
    ds.save_as(path, enforce_file_format=True)


def main(out):
    os.makedirs(out, exist_ok=True)
    ax = [1, 0, 0, 0, 1, 0]
    cor = [1, 0, 0, 0, 0, -1]
    study = {"uid": generate_uid(), "for": generate_uid(), "desc": "TC TORACE"}
    prior = {"uid": generate_uid(), "for": generate_uid(), "desc": "TC TORACE (precedente)"}
    d = os.path.join(out, "DICOM", "ST000001")

    def series(name, st, desc, snum, zs, iop, maker, **kw):
        folder = os.path.join(d if st is study else os.path.join(out, "DICOM", "ST000002"), name)
        os.makedirs(folder, exist_ok=True)
        suid = generate_uid()
        order = np.random.default_rng(snum).permutation(len(zs))  # file in ordine sparso
        for k, i in enumerate(order):
            img, pos = maker(zs[i])
            write_slice(os.path.join(folder, f"IM{k:05d}"), st, suid, img, pos, iop, i + 1,
                        desc, snum, **kw)

    axial = lambda z: (phantom(z), (-128, -128, z))
    series("SE000001", study, "Torace 5mm", 2, np.arange(-100, 101, 5.0), ax, axial)
    series("SE000002", study, "Torace 1.25mm", 3, np.arange(-100, 101, 1.25), ax, axial)

    def coronal(y):
        vol_z = np.arange(-100, 100, 1.0)
        img = np.stack([phantom(z)[int(y) + 128] for z in vol_z[::-1]])
        return img, (-128, y, 99)
    series("SE000003", study, "Coronale MPR", 4, np.arange(-60, 61, 6.0), cor, coronal,
           compress=True)

    # esame precedente: posizioni z traslate di +300 (altro lettino)
    series("SE000001", prior, "Torace 5mm", 2, np.arange(200, 401, 5.0), ax,
           lambda z: (phantom(z - 300, shift=4), (-128, -128, z)),
           patient=("ROSSI^MARIO", "PZ001"), date="20250610")
    open(os.path.join(out, "AUTORUN.INF"), "w").write("[autorun]\n")
    print("Dati di test creati in", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test_cd")
