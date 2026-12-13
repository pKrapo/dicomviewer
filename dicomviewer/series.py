"""Modello dati: studi, serie e singole immagini DICOM.

Le immagini vengono lette in modo "lazy": durante l'importazione si leggono
solo gli header (veloce anche da CD), i pixel vengono caricati alla prima
visualizzazione e tenuti in una piccola cache LRU.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pydicom


class Plane(str, Enum):
    AXIAL = "Assiale"
    CORONAL = "Coronale"
    SAGITTAL = "Sagittale"
    OBLIQUE = "Obliquo"
    UNKNOWN = "Sconosciuto"


def _floats(value, n: int) -> Optional[np.ndarray]:
    try:
        arr = np.array([float(v) for v in value], dtype=float)
        return arr if arr.size == n else None
    except Exception:
        return None


def plane_from_orientation(iop: Optional[np.ndarray]) -> Plane:
    """Classifica il piano di acquisizione dalla normale dell'immagine."""
    if iop is None:
        return Plane.UNKNOWN
    normal = np.cross(iop[:3], iop[3:])
    n = np.abs(normal)
    if n.max() == 0:
        return Plane.UNKNOWN
    main = int(np.argmax(n))
    if n[main] < 0.8:  # più di ~37° fuori asse
        return Plane.OBLIQUE
    return {0: Plane.SAGITTAL, 1: Plane.CORONAL, 2: Plane.AXIAL}[main]


@dataclass
class Instance:
    """Una singola immagine (o un frame di un file multi-frame)."""

    path: str
    frame: int = 0  # indice frame per file multi-frame
    instance_number: int = 0
    position: Optional[np.ndarray] = None  # ImagePositionPatient
    orientation: Optional[np.ndarray] = None  # ImageOrientationPatient (6)
    slice_location: Optional[float] = None

    def normal(self) -> Optional[np.ndarray]:
        if self.orientation is None:
            return None
        n = np.cross(self.orientation[:3], self.orientation[3:])
        norm = np.linalg.norm(n)
        return n / norm if norm else None


class PixelCache:
    """Cache LRU condivisa per gli array di pixel."""

    def __init__(self, max_bytes: int = 768 * 1024 * 1024):
        self.max_bytes = max_bytes
        self._data: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        self._size = 0

    def get(self, key):
        arr = self._data.get(key)
        if arr is not None:
            self._data.move_to_end(key)
        return arr

    def purge(self, paths: set) -> None:
        """Libera la memoria delle immagini dei file indicati."""
        for key in [k for k in self._data if k[0] in paths]:
            self._size -= self._data.pop(key).nbytes

    def put(self, key, arr: np.ndarray):
        if key in self._data:
            return
        self._data[key] = arr
        self._size += arr.nbytes
        while self._size > self.max_bytes and len(self._data) > 1:
            _, old = self._data.popitem(last=False)
            self._size -= old.nbytes


PIXEL_CACHE = PixelCache()


@dataclass
class Series:
    series_uid: str
    study_uid: str
    frame_of_reference_uid: str = ""
    modality: str = ""
    description: str = ""
    series_number: int = 0
    patient_name: str = ""
    patient_id: str = ""
    study_date: str = ""
    study_description: str = ""
    rows: int = 0
    columns: int = 0
    pixel_spacing: tuple[float, float] = (1.0, 1.0)
    slice_thickness: float = 0.0
    window_center: Optional[float] = None
    window_width: Optional[float] = None
    photometric: str = "MONOCHROME2"
    instances: list[Instance] = field(default_factory=list)

    # ------------------------------------------------------------------ info
    @property
    def orientation(self) -> Optional[np.ndarray]:
        for inst in self.instances:
            if inst.orientation is not None:
                return inst.orientation
        return None

    @property
    def plane(self) -> Plane:
        return plane_from_orientation(self.orientation)

    @property
    def normal(self) -> Optional[np.ndarray]:
        for inst in self.instances:
            n = inst.normal()
            if n is not None:
                return n
        return None

    def __len__(self) -> int:
        return len(self.instances)

    def label(self) -> str:
        desc = self.description or "(senza descrizione)"
        return f"{self.series_number:>3}  {self.modality}  {desc}  [{len(self)} img, {self.plane.value}]"

    # --------------------------------------------------------------- ordering
    def sort_instances(self) -> None:
        """Ordina le immagini lungo la normale al piano (come fanno i PACS)."""
        normal = self.normal
        if normal is not None and all(i.position is not None for i in self.instances):
            self.instances.sort(key=lambda i: (float(np.dot(i.position, normal)), i.frame))
        elif all(i.slice_location is not None for i in self.instances):
            self.instances.sort(key=lambda i: (i.slice_location, i.frame))
        else:
            self.instances.sort(key=lambda i: (i.instance_number, i.frame))

    def slice_positions(self) -> Optional[np.ndarray]:
        """Posizione (mm) di ogni immagine lungo la normale, se disponibile."""
        normal = self.normal
        if normal is None or any(i.position is None for i in self.instances):
            return None
        return np.array([float(np.dot(i.position, normal)) for i in self.instances])

    # ----------------------------------------------------------------- pixels
    def pixels(self, index: int) -> np.ndarray:
        """Restituisce l'immagine `index` in unità modalità (es. HU), float32.

        Per immagini RGB restituisce un array (H, W, 3) uint8.
        """
        inst = self.instances[index]
        key = (inst.path, inst.frame)
        cached = PIXEL_CACHE.get(key)
        if cached is not None:
            return cached
        arr = self.decode(index)
        PIXEL_CACHE.put(key, arr)
        return arr

    def decode(self, index: int) -> np.ndarray:
        """Legge e decodifica l'immagine senza usare la cache."""
        inst = self.instances[index]
        ds = pydicom.dcmread(inst.path, force=True)
        arr = ds.pixel_array
        nframes = int(getattr(ds, "NumberOfFrames", 1) or 1)
        if nframes > 1:
            arr = arr[inst.frame]
        photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
        if arr.ndim == 3 and arr.shape[-1] == 3:
            if photometric.startswith("YBR"):
                from pydicom.pixels import convert_color_space

                arr = convert_color_space(arr, photometric, "RGB")
            arr = np.ascontiguousarray(arr.astype(np.uint8))
        else:
            slope = float(getattr(ds, "RescaleSlope", 1) or 1)
            intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
            arr = arr.astype(np.float32) * slope + intercept
        return arr

    def default_window(self) -> tuple[float, float]:
        """Finestra iniziale: dai tag DICOM, altrimenti dai percentili."""
        if self.window_center is not None and self.window_width and self.window_width > 1:
            return self.window_center, self.window_width
        arr = self.pixels(len(self) // 2)
        if arr.ndim == 3:
            return 127.5, 255.0
        lo, hi = np.percentile(arr, [0.5, 99.5])
        return float((lo + hi) / 2), float(max(hi - lo, 1.0))


@dataclass
class Study:
    study_uid: str
    patient_name: str = ""
    patient_id: str = ""
    study_date: str = ""
    description: str = ""
    series: list[Series] = field(default_factory=list)

    def label(self) -> str:
        date = self.study_date
        if len(date) == 8:
            date = f"{date[6:8]}/{date[4:6]}/{date[0:4]}"
        return f"{self.patient_name or 'Anonimo'}  —  {date}  {self.description}".strip()
