"""Creazione di nuove serie DICOM dall'MPR ed esportazione in altri formati.

Nessuna dipendenza dall'interfaccia: tutte le funzioni accettano callback
`progress(fatto, totale)` e `cancelled()` per l'esecuzione in background.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from .series import Series
from .volume import Volume

Progress = Optional[Callable[[int, int], None]]
Cancelled = Optional[Callable[[], bool]]

CT_IMAGE = "1.2.840.10008.5.1.4.1.1.2"
MR_IMAGE = "1.2.840.10008.5.1.4.1.1.4"
PET_IMAGE = "1.2.840.10008.5.1.4.1.1.128"
SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"
SOP_BY_MODALITY = {"CT": CT_IMAGE, "MR": MR_IMAGE, "PT": PET_IMAGE}

IMAGE_FORMATS = {
    "PNG": ("png", "Immagini PNG (8 bit, con la finestra scelta)"),
    "JPEG": ("jpg", "Immagini JPEG (8 bit, con la finestra scelta)"),
    "TIFF": ("tif", "Immagini TIFF (8 bit, con la finestra scelta)"),
    "BMP": ("bmp", "Immagini BMP (8 bit, con la finestra scelta)"),
    "NumPy": ("npy", "Volume NumPy .npy (valori originali, es. HU) + metadati JSON"),
}


class ExportCancelled(Exception):
    pass


def safe_name(text: str, default: str = "serie") -> str:
    text = re.sub(r"[^\w\-. ]+", "_", text or "").strip(" ._")
    return text[:60] or default


def unique_dir(base: str) -> str:
    path, i = base, 2
    while os.path.exists(path):
        path = f"{base}_{i}"
        i += 1
    os.makedirs(path)
    return path


# --------------------------------------------------------------- MPR → serie
@dataclass
class MPRSeriesPlan:
    """Geometria di una serie ricostruita: un piano (u, v) ripetuto lungo la normale."""

    u: np.ndarray
    v: np.ndarray
    positions: list[float]  # posizione di ogni immagine lungo la normale (mm)
    corner_uv: tuple[float, float]  # coordinate (u, v) del centro del primo pixel
    width: int
    height: int
    pixel: float
    slab: float = 0.0
    mode: str = "avg"
    description: str = "MPR"
    warnings: list[str] = field(default_factory=list)

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.u, self.v)
        return n / np.linalg.norm(n)

    def corner(self, k: int) -> np.ndarray:
        a, b = self.corner_uv
        return self.positions[k] * self.normal + a * self.u + b * self.v

    def __len__(self):
        return len(self.positions)


def plan_mpr_series(volume: Volume, u: np.ndarray, v: np.ndarray, center: np.ndarray,
                    spacing: float, start: Optional[float] = None, end: Optional[float] = None,
                    slab: float = 0.0, mode: str = "avg", pixel: Optional[float] = None,
                    description: str = "MPR",
                    fov: Optional[tuple[float, float]] = None) -> MPRSeriesPlan:
    """Prepara una serie MPR.

    `start`/`end` sono in mm lungo la normale rispetto a `center`; se omessi si
    copre tutto il volume. L'area dell'immagine è il rettangolo che contiene
    il volume visto lungo la normale; con `fov` = (larghezza, altezza) in mm
    l'immagine ha quella dimensione ed è centrata sul mirino.
    """
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    n = np.cross(u, v)
    n /= np.linalg.norm(n)
    pixel = float(pixel or volume.min_spacing)
    if spacing <= 0:
        raise ValueError("La distanza fra le immagini deve essere maggiore di zero.")
    corners = volume.corners()
    pa, pb, pn = corners @ u, corners @ v, corners @ n
    c0 = float(np.dot(center, n))
    lo = pn.min() if start is None else c0 + start
    hi = pn.max() if end is None else c0 + end
    if hi < lo:
        lo, hi = hi, lo
    count = int(np.floor((hi - lo) / spacing + 1e-6)) + 1
    if count > 2000:
        raise ValueError(f"Verrebbero create {count} immagini: aumenta la distanza fra le immagini.")
    # centra le posizioni nell'intervallo (simmetriche rispetto al mirino se possibile)
    span = (count - 1) * spacing
    first = lo + ((hi - lo) - span) / 2
    positions = [float(first + i * spacing) for i in range(count)]
    if fov is None:
        width = int(np.ceil((pa.max() - pa.min()) / pixel))
        height = int(np.ceil((pb.max() - pb.min()) / pixel))
        corner_uv = (float(pa.min()) + pixel / 2, float(pb.min()) + pixel / 2)
    else:
        if fov[0] <= 0 or fov[1] <= 0:
            raise ValueError("Il FOV deve essere maggiore di zero.")
        width = int(np.ceil(fov[0] / pixel - 1e-6))
        height = int(np.ceil(fov[1] / pixel - 1e-6))
        ca, cb = float(np.dot(center, u)), float(np.dot(center, v))
        corner_uv = (ca - width * pixel / 2 + pixel / 2, cb - height * pixel / 2 + pixel / 2)
    if width > 4096 or height > 4096:
        raise ValueError(f"Matrice troppo grande ({width}×{height}): aumenta la dimensione "
                         "del pixel o riduci il FOV.")
    return MPRSeriesPlan(u, v, positions, corner_uv, max(width, 1), max(height, 1), pixel,
                         slab, mode, description)


def render_plan(volume: Volume, plan: MPRSeriesPlan, k: int) -> np.ndarray:
    return volume.sample_rect(plan.corner(k), plan.u, plan.v, plan.width, plan.height,
                              plan.pixel, plan.slab, plan.mode)


def _source_header(series: Series):
    return pydicom.dcmread(series.instances[0].path, stop_before_pixels=True, force=True)


COPY_TAGS = [
    # paziente
    "PatientName", "PatientID", "PatientBirthDate", "PatientSex", "PatientAge",
    "PatientWeight", "PatientSize", "OtherPatientIDs",
    # studio
    "StudyInstanceUID", "StudyDate", "StudyTime", "StudyID", "AccessionNumber",
    "StudyDescription", "ReferringPhysicianName", "InstitutionName",
    # apparecchiatura / acquisizione
    "Manufacturer", "ManufacturerModelName", "StationName", "BodyPartExamined",
    "KVP", "ConvolutionKernel", "PatientPosition", "MagneticFieldStrength",
    "ContrastBolusAgent", "FrameOfReferenceUID", "PositionReferenceIndicator",
    "SpecificCharacterSet",
]


def _to_int16(img: np.ndarray, integral: bool) -> tuple[np.ndarray, float, float]:
    """Converte in int16 restituendo (pixel, slope, intercept)."""
    if integral:
        return np.clip(np.round(img), -32768, 32767).astype(np.int16), 1.0, 0.0
    lo, hi = float(img.min()), float(img.max())
    span = max(hi - lo, 1e-6)
    slope = span / 65000.0
    intercept = lo + 32768 * slope
    data = np.clip(np.round((img - intercept) / slope), -32768, 32767).astype(np.int16)
    return data, slope, intercept


def write_mpr_series(volume: Volume, plan: MPRSeriesPlan, out_dir: str,
                     window: Optional[tuple[float, float]] = None,
                     progress: Progress = None, cancelled: Cancelled = None) -> str:
    """Scrive la serie MPR come file DICOM in una nuova sottocartella di `out_dir`."""
    src = volume.series
    hdr = _source_header(src)
    modality = src.modality or str(hdr.get("Modality", "OT"))
    sop_class = SOP_BY_MODALITY.get(modality, SECONDARY_CAPTURE)
    series_uid = generate_uid()
    series_number = int(src.series_number or 0) + 1000
    folder = unique_dir(os.path.join(out_dir, safe_name(f"SE{series_number}_{plan.description}")))
    now = _dt.datetime.now()
    integral = volume.data.dtype == np.int16
    kind = {"mip": "MIP", "minip": "MINIP"}.get(plan.mode if plan.slab > 0 else "", "MPR")
    total = len(plan)
    for k in range(total):
        if cancelled and cancelled():
            shutil.rmtree(folder, ignore_errors=True)
            raise ExportCancelled()
        img = render_plan(volume, plan, k)
        data, slope, intercept = _to_int16(img, integral)

        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = sop_class
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        for tag in COPY_TAGS:
            if tag in hdr:
                ds.add(hdr[tag])
        ds.SOPClassUID = sop_class
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Modality = modality
        ds.SeriesInstanceUID = series_uid
        ds.SeriesNumber = series_number
        ds.SeriesDescription = plan.description[:64]
        ds.SeriesDate = ds.ContentDate = now.strftime("%Y%m%d")
        ds.SeriesTime = ds.ContentTime = now.strftime("%H%M%S")
        ds.InstanceNumber = k + 1
        ds.ImageType = ["DERIVED", "SECONDARY", "REFORMATTED", kind]
        ds.DerivationDescription = (
            f"{kind} da serie {src.series_number} ({src.description}); "
            f"spessore {plan.slab:g} mm" if plan.slab > 0 else
            f"{kind} da serie {src.series_number} ({src.description})")[:1024]
        ds.ImagePositionPatient = [round(float(x), 4) for x in plan.corner(k)]
        ds.ImageOrientationPatient = [round(float(x), 6) for x in (*plan.u, *plan.v)]
        ds.PixelSpacing = [round(plan.pixel, 6), round(plan.pixel, 6)]
        spacing = abs(plan.positions[1] - plan.positions[0]) if total > 1 else 0
        ds.SliceThickness = round(plan.slab if plan.slab > 0 else max(volume.min_spacing,
                                                                     1e-3), 4)
        if spacing:
            ds.SpacingBetweenSlices = round(spacing, 4)
        ds.SliceLocation = round(plan.positions[k], 4)
        ds.Rows, ds.Columns = data.shape
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = f"{slope:.10g}", f"{intercept:.10g}"
        if modality == "CT":
            ds.RescaleType = "HU"
        if window:
            ds.WindowCenter, ds.WindowWidth = f"{window[0]:.2f}", f"{max(window[1], 1):.2f}"
        ds.BurnedInAnnotation = "NO"
        ds.PixelData = data.tobytes()
        ds.save_as(os.path.join(folder, f"IM{k + 1:05d}.dcm"), enforce_file_format=True)
        if progress:
            progress(k + 1, total)
    return folder


# --------------------------------------------------------- export immagini
def window_to_uint8(img: np.ndarray, center: float, width: float, invert: bool = False,
                    monochrome1: bool = False) -> np.ndarray:
    if img.ndim == 3:  # RGB
        out = img.astype(np.uint8)
        return 255 - out if invert else out
    lo = center - width / 2
    out = np.clip((img - lo) * (255.0 / max(width, 1e-6)), 0, 255).astype(np.uint8)
    if monochrome1:
        out = 255 - out
    if invert:
        out = 255 - out
    return out


def save_image(arr8: np.ndarray, path: str, quality: int = 95) -> None:
    """Salva un array uint8 (H×W o H×W×3) con QImage (PNG, JPEG, TIFF, BMP)."""
    from PySide6.QtGui import QImage

    arr8 = np.ascontiguousarray(arr8)
    if arr8.ndim == 2:
        h, w = arr8.shape
        img = QImage(arr8.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        h, w, _ = arr8.shape
        img = QImage(arr8.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    if not img.save(path, None, quality):
        raise OSError(f"Impossibile salvare {path} (formato non supportato?)")


def apply_orientation(arr8: np.ndarray, rotation: float = 0.0, flip_h: bool = False,
                      flip_v: bool = False) -> np.ndarray:
    """Applica specchiatura e poi rotazione (gradi, orari) come nel visualizzatore."""
    a = arr8
    if flip_h:
        a = a[:, ::-1]
    if flip_v:
        a = a[::-1]
    r = rotation % 360.0
    k = int(round(r / 90.0))
    if abs(r - k * 90.0) < 1e-6:
        return np.ascontiguousarray(np.rot90(a, -(k % 4)))  # np.rot90 positivo = antiorario
    # angolo libero: QPainter su sfondo nero, immagine contenuta tutta
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage, QPainter, QTransform

    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    gray = a.ndim == 2
    src = (QImage(a.data, w, h, w, QImage.Format.Format_Grayscale8) if gray
           else QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888))
    t = QTransform().rotate(rotation)
    box = t.mapRect(src.rect().toRectF())
    out = QImage(int(np.ceil(box.width())), int(np.ceil(box.height())),
                 QImage.Format.Format_RGB888)
    out.fill(Qt.GlobalColor.black)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    p.translate(out.width() / 2, out.height() / 2)
    p.rotate(rotation)
    p.drawImage(QPointF(-w / 2, -h / 2), src)
    p.end()
    ptr = out.constBits()
    arr = np.frombuffer(ptr, np.uint8, out.sizeInBytes()).reshape(
        out.height(), out.bytesPerLine())[:, :out.width() * 3].reshape(out.height(), out.width(), 3)
    return np.ascontiguousarray(arr[..., 0] if gray else arr)


def aspect_resample(arr: np.ndarray, pixel_spacing: tuple[float, float]) -> np.ndarray:
    """Ridimensiona (nearest) per pixel quadrati se la spaziatura non è isotropa."""
    rs, cs = pixel_spacing
    if not rs or not cs or abs(rs - cs) / max(rs, cs) < 0.01:
        return arr
    h, w = arr.shape[:2]
    if rs > cs:
        nh = int(round(h * rs / cs))
        idx = np.minimum((np.arange(nh) * h / nh).astype(int), h - 1)
        return arr[idx]
    nw = int(round(w * cs / rs))
    idx = np.minimum((np.arange(nw) * w / nw).astype(int), w - 1)
    return arr[:, idx]


def export_series(series: Series, out_dir: str, fmt: str,
                  window: Optional[tuple[float, float]] = None, invert: bool = False,
                  progress: Progress = None, cancelled: Cancelled = None,
                  orientation: Optional[tuple[float, bool, bool]] = None) -> str:
    """Esporta una serie in `fmt` ('DICOM', 'PNG', 'JPEG', 'TIFF', 'BMP', 'NumPy').

    `orientation` = (rotazione, specchia dx/sx, specchia su/giù) per i formati immagine.
    """
    total = len(series)
    folder = unique_dir(os.path.join(
        out_dir, safe_name(f"{series.patient_name}_SE{series.series_number}_{series.description}")))

    def tick(i):
        if cancelled and cancelled():
            shutil.rmtree(folder, ignore_errors=True)
            raise ExportCancelled()
        if progress:
            progress(i, total)

    if fmt == "DICOM":
        done = set()
        for i, inst in enumerate(series.instances):
            tick(i)
            if inst.path in done:
                continue
            done.add(inst.path)
            shutil.copy2(inst.path, os.path.join(folder, f"IM{len(done):05d}.dcm"))
        tick(total)
        return folder

    if fmt == "NumPy":
        first = series.pixels(0)
        vol = np.empty((total,) + first.shape, dtype=np.float32 if first.ndim == 2 else np.uint8)
        for i in range(total):
            tick(i)
            vol[i] = series.decode(i)
        np.save(os.path.join(folder, "volume.npy"), vol)
        pos = series.slice_positions()
        meta = {
            "shape": list(vol.shape), "axes": "slice, riga, colonna",
            "pixel_spacing_mm": list(series.pixel_spacing),
            "slice_positions_mm": None if pos is None else [float(p) for p in pos],
            "image_orientation_patient": None if series.orientation is None
            else [float(x) for x in series.orientation],
            "first_image_position_patient": None if series.instances[0].position is None
            else [float(x) for x in series.instances[0].position],
            "modality": series.modality, "unit": "HU" if series.modality == "CT" else "valori",
            "series_description": series.description, "series_number": series.series_number,
        }
        with open(os.path.join(folder, "volume.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        tick(total)
        return folder

    ext = IMAGE_FORMATS[fmt][0]
    c, w = window if window else series.default_window()
    for i in range(total):
        tick(i)
        arr8 = window_to_uint8(series.pixels(i), c, w, invert,
                               series.photometric == "MONOCHROME1")
        arr8 = aspect_resample(arr8, series.pixel_spacing)
        if orientation:
            arr8 = apply_orientation(arr8, *orientation)
        save_image(arr8, os.path.join(folder, f"IM{i + 1:05d}.{ext}"))
    tick(total)
    return folder
