"""Geometria delle immagini nello spazio paziente (mm, sistema LPS DICOM).

Ogni immagine 2D è un rettangolo nello spazio: un'origine (centro del primo
pixel), due direzioni (riga e colonna) e la spaziatura dei pixel. Da qui si
ricavano le linee di riferimento (intersezione fra due piani) e il
localizzatore 3D.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ImagePlane:
    origin: np.ndarray  # centro del pixel (0, 0)
    row_dir: np.ndarray  # direzione lungo una riga (colonna crescente, asse x schermo)
    col_dir: np.ndarray  # direzione lungo una colonna (riga crescente, asse y schermo)
    col_spacing: float  # mm fra colonne adiacenti
    row_spacing: float  # mm fra righe adiacenti
    rows: int
    columns: int
    thickness: float = 0.0

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.row_dir, self.col_dir)
        return n / np.linalg.norm(n)

    def to_patient(self, x: float, y: float) -> np.ndarray:
        """Pixel (x = colonna, y = riga) → punto nello spazio paziente."""
        return (self.origin + x * self.col_spacing * self.row_dir
                + y * self.row_spacing * self.col_dir)

    def to_pixel(self, p: np.ndarray) -> tuple[float, float]:
        d = np.asarray(p, float) - self.origin
        return (float(np.dot(d, self.row_dir)) / self.col_spacing,
                float(np.dot(d, self.col_dir)) / self.row_spacing)

    def distance(self, p: np.ndarray) -> float:
        """Distanza con segno di un punto dal piano (mm)."""
        return float(np.dot(np.asarray(p, float) - self.origin, self.normal))

    def corners(self) -> list[np.ndarray]:
        # i bordi dell'immagine sono a mezzo pixel dai centri estremi
        x0, y0, x1, y1 = -0.5, -0.5, self.columns - 0.5, self.rows - 0.5
        return [self.to_patient(x0, y0), self.to_patient(x1, y0),
                self.to_patient(x1, y1), self.to_patient(x0, y1)]


def plane_of(series, index: int) -> Optional[ImagePlane]:
    """Piano dell'immagine `index` della serie, se la geometria è nota."""
    if series is None or not len(series):
        return None
    inst = series.instances[index]
    if inst.position is None or inst.orientation is None:
        return None
    row, col = inst.orientation[:3], inst.orientation[3:]
    if np.linalg.norm(np.cross(row, col)) < 1e-6:
        return None
    rs, cs = series.pixel_spacing
    return ImagePlane(np.asarray(inst.position, float), row / np.linalg.norm(row),
                      col / np.linalg.norm(col), float(cs), float(rs),
                      series.rows, series.columns, float(series.slice_thickness or 0))


def are_parallel(a: ImagePlane, b: ImagePlane, tol: float = 0.98) -> bool:
    return abs(float(np.dot(a.normal, b.normal))) >= tol


def reference_line(source: ImagePlane, target: ImagePlane
                   ) -> Optional[tuple[tuple[float, float], tuple[float, float]]]:
    """Segmento (in pixel di `target`) dove il piano `source` taglia l'immagine `target`.

    Si calcola la distanza dei 4 angoli di `target` dal piano `source`: dove
    cambia segno lungo un lato c'è un punto dell'intersezione.
    """
    if are_parallel(source, target):
        return None
    corners = target.corners()
    dist = [source.distance(c) for c in corners]
    pts = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        da, db = dist[i], dist[(i + 1) % 4]
        if da == 0:
            pts.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            pts.append(a + t * (b - a))
    if len(pts) < 2:
        return None
    # i due punti più distanti (gestisce il caso di un angolo esattamente sul piano)
    best, pair = -1.0, None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            if d > best:
                best, pair = d, (pts[i], pts[j])
    if best < 1e-6:
        return None
    return target.to_pixel(pair[0]), target.to_pixel(pair[1])


def nearest_slice(series, point: np.ndarray) -> Optional[tuple[int, float]]:
    """Indice dell'immagine più vicina a `point` e la sua distanza (mm)."""
    best = None
    for i in range(len(series)):
        pl = plane_of(series, i)
        if pl is None:
            return None
        d = abs(pl.distance(point))
        if best is None or d < best[1]:
            best = (i, d)
    return best


def same_frame(a, b) -> bool:
    """Le due serie condividono il sistema di coordinate (stesso esame)?"""
    if a.frame_of_reference_uid and b.frame_of_reference_uid:
        return a.frame_of_reference_uid == b.frame_of_reference_uid
    return a.study_uid == b.study_uid
