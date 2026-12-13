"""Volume 3D costruito da una serie e ricampionamento su piani arbitrari (MPR)."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pydicom

from .series import Series


class VolumeError(Exception):
    pass


@dataclass
class Volume:
    data: np.ndarray  # (slice, riga, colonna); int16 per TC, float32 altrimenti
    origin: np.ndarray  # centro del pixel (0,0) della prima slice
    row_dir: np.ndarray  # direzione colonne crescenti
    col_dir: np.ndarray  # direzione righe crescenti
    normal: np.ndarray  # direzione slice crescenti
    positions: np.ndarray  # posizione di ogni slice lungo `normal` (mm, crescente)
    row_spacing: float
    col_spacing: float
    series: Series
    warnings: list[str]

    @property
    def slice_spacing(self) -> float:
        return float(np.median(np.diff(self.positions))) if len(self.positions) > 1 else 1.0

    @property
    def min_spacing(self) -> float:
        return float(min(self.row_spacing, self.col_spacing, self.slice_spacing))

    @property
    def min_value(self) -> float:
        return float(self._min) if hasattr(self, "_min") else float(self.data.min())

    def corners(self) -> np.ndarray:
        k, r, c = self.data.shape
        out = []
        for kk in (0, k - 1):
            for rr in (-0.5, r - 0.5):
                for cc in (-0.5, c - 0.5):
                    out.append(self.voxel_to_patient(kk, rr, cc))
        return np.array(out)

    def voxel_to_patient(self, k: float, r: float, c: float) -> np.ndarray:
        s0 = float(np.dot(self.origin, self.normal))
        pos = float(np.interp(k, np.arange(len(self.positions)), self.positions))
        return (self.origin + c * self.col_spacing * self.row_dir
                + r * self.row_spacing * self.col_dir + (pos - s0) * self.normal)

    @property
    def center(self) -> np.ndarray:
        return self.corners().mean(axis=0)

    @property
    def diagonal(self) -> float:
        c = self.corners()
        return float(np.linalg.norm(c.max(axis=0) - c.min(axis=0)))

    # ------------------------------------------------------------ sampling
    def sample(self, points: np.ndarray) -> np.ndarray:
        """Interpolazione trilineare nei punti (..., 3) in coordinate paziente."""
        shape = points.shape[:-1]
        d = points.reshape(-1, 3) - self.origin
        c = d @ self.row_dir / self.col_spacing
        r = d @ self.col_dir / self.row_spacing
        s = points.reshape(-1, 3) @ self.normal
        K, R, C = self.data.shape
        k = np.interp(s, self.positions, np.arange(K, dtype=float), left=-1.0, right=K + 1.0)
        return trilinear(self.data, k, r, c, self.min_value).reshape(shape)

    def sample_plane(self, center: np.ndarray, u: np.ndarray, v: np.ndarray, n: int,
                     pixel: float, slab: float = 0.0, mode: str = "avg",
                     fast: bool = False) -> np.ndarray:
        """Immagine n×n del piano (u, v) centrata in `center`, pixel in mm."""
        corner = center - (n / 2 - 0.5) * pixel * (u + v)
        return self.sample_rect(corner, u, v, n, n, pixel, slab, mode, fast)

    def sample_rect(self, corner: np.ndarray, u: np.ndarray, v: np.ndarray, w: int, h: int,
                    pixel: float, slab: float = 0.0, mode: str = "avg",
                    fast: bool = False) -> np.ndarray:
        """Immagine h×w: il pixel (riga i, colonna j) è in corner + j·pixel·u + i·pixel·v.

        Con `slab` > 0 combina più piani paralleli (media, MIP o MinIP).
        `fast` riduce il numero di piani dello slab (durante il trascinamento).
        """
        cols = np.arange(w, dtype=np.float64) * pixel
        rows = np.arange(h, dtype=np.float64) * pixel
        normal = np.cross(u, v)
        if slab <= 0:
            depths = [0.0]
        else:
            step = max(self.min_spacing, 0.1) * (2.5 if fast else 1.0)
            m = int(np.clip(np.ceil(slab / step), 2, 32))
            m += 1 - m % 2  # dispari: include sempre il piano centrale
            depths = list(np.linspace(-slab / 2, slab / 2, m))

        def one(dz):
            base = corner + dz * normal
            pts = (base[None, None, :] + cols[None, :, None] * u[None, None, :]
                   + rows[:, None, None] * v[None, None, :])
            return self.sample(pts)

        if len(depths) == 1:
            return one(depths[0])
        # i piani dello slab vengono calcolati in parallelo (numpy rilascia il GIL)
        workers = min(len(depths), os.cpu_count() or 2, 8)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            imgs = list(pool.map(one, depths))
        stack = np.stack(imgs)
        if mode == "mip":
            return stack.max(axis=0)
        if mode == "minip":
            return stack.min(axis=0)
        return stack.mean(axis=0).astype(np.float32)


def trilinear(vol: np.ndarray, k, r, c, cval: float) -> np.ndarray:
    K, R, C = vol.shape
    out = np.full(k.shape, cval, dtype=np.float32)
    valid = (k >= 0) & (k <= K - 1) & (r >= -0.5) & (r <= R - 0.5) & (c >= -0.5) & (c <= C - 0.5)
    idx = np.nonzero(valid)[0]
    if idx.size == 0:
        return out
    k, r, c = k[idx], np.clip(r[idx], 0, R - 1), np.clip(c[idx], 0, C - 1)
    k0 = np.minimum(np.floor(k).astype(np.int64), max(K - 2, 0))
    r0 = np.minimum(np.floor(r).astype(np.int64), max(R - 2, 0))
    c0 = np.minimum(np.floor(c).astype(np.int64), max(C - 2, 0))
    fk = (k - k0).astype(np.float32)
    fr = (r - r0).astype(np.float32)
    fc = (c - c0).astype(np.float32)
    flat = vol.reshape(-1)
    base = (k0 * R + r0) * C + c0
    dk, dr, dc = (R * C if K > 1 else 0), (C if R > 1 else 0), (1 if C > 1 else 0)

    def g(off):
        return np.take(flat, base + off).astype(np.float32)

    c00 = g(0) * (1 - fc) + g(dc) * fc
    c01 = g(dr) * (1 - fc) + g(dr + dc) * fc
    c10 = g(dk) * (1 - fc) + g(dk + dc) * fc
    c11 = g(dk + dr) * (1 - fc) + g(dk + dr + dc) * fc
    out[idx] = (c00 * (1 - fr) + c01 * fr) * (1 - fk) + (c10 * (1 - fr) + c11 * fr) * fk
    return out


def build_volume(series: Series,
                 progress: Optional[Callable[[int, int], None]] = None,
                 cancelled: Optional[Callable[[], bool]] = None) -> Volume:
    """Carica tutte le immagini della serie in un volume 3D."""
    n = len(series)
    if n < 3:
        raise VolumeError("La serie ha troppo poche immagini per l'MPR (minimo 3).")
    if series.photometric not in ("MONOCHROME1", "MONOCHROME2"):
        raise VolumeError("L'MPR è disponibile solo per immagini in scala di grigi.")
    if any(i.position is None or i.orientation is None for i in series.instances):
        raise VolumeError("Le immagini non contengono le informazioni di posizione "
                          "(ImagePositionPatient/ImageOrientationPatient).")
    ori0 = series.instances[0].orientation
    for inst in series.instances:
        if np.abs(inst.orientation - ori0).max() > 1e-3:
            raise VolumeError("Le immagini della serie hanno orientamenti diversi "
                              "(es. serie con localizzatori o più blocchi).")
    row = ori0[:3] / np.linalg.norm(ori0[:3])
    col = ori0[3:] / np.linalg.norm(ori0[3:])
    normal = np.cross(row, col)
    normal /= np.linalg.norm(normal)
    positions = np.array([float(np.dot(i.position, normal)) for i in series.instances])
    order = np.argsort(positions, kind="stable")
    positions = positions[order]
    instances = [series.instances[i] for i in order]
    warnings: list[str] = []
    gaps = np.diff(positions)
    if np.any(gaps < 1e-3):
        raise VolumeError("Più immagini hanno la stessa posizione (serie con più fasi o echi?). "
                          "L'MPR richiede una sola immagine per posizione.")
    if gaps.max() > 1.2 * gaps.min():
        warnings.append("Spaziatura fra le slice non uniforme: viene interpolata.")
    # gantry tilt: le origini delle slice non stanno sulla normale
    first = np.asarray(instances[0].position, float)
    last = np.asarray(instances[-1].position, float)
    inplane = (last - first) - np.dot(last - first, normal) * normal
    if np.linalg.norm(inplane) > 1.0:
        warnings.append("Rilevato gantry tilt: la ricostruzione è approssimata.")

    frames: dict[str, np.ndarray] = {}
    multiframe = len({i.path for i in instances}) < len(instances)

    def load(i_inst):
        i, inst = i_inst
        if multiframe:
            if inst.path not in frames:
                ds = pydicom.dcmread(inst.path, force=True)
                arr = ds.pixel_array
                slope = float(getattr(ds, "RescaleSlope", 1) or 1)
                inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
                frames[inst.path] = arr.astype(np.float32) * slope + inter
            arr = frames[inst.path]
            return i, (arr[inst.frame] if arr.ndim == 3 else arr)
        return i, series.decode(int(order[i]))

    first_img = load((0, instances[0]))[1]
    integral = series.modality == "CT" or np.all(first_img == np.round(first_img))
    dtype = np.int16 if integral and first_img.min() >= -32768 and first_img.max() <= 32767 \
        else np.float32
    data = np.empty((n,) + first_img.shape, dtype=dtype)
    data[0] = first_img
    done = 1
    workers = 1 if multiframe else min(8, os.cpu_count() or 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, img in pool.map(load, list(enumerate(instances))[1:]):
            if cancelled and cancelled():
                raise VolumeError("Annullato")
            if img.shape != data.shape[1:]:
                raise VolumeError("Le immagini hanno dimensioni diverse.")
            data[i] = np.clip(img, -32768, 32767) if dtype == np.int16 else img
            done += 1
            if progress and (done % 10 == 0 or done == n):
                progress(done, n)
    rs, cs = series.pixel_spacing
    vol = Volume(data, first, row, col, normal, positions, float(rs), float(cs), series, warnings)
    vol._min = float(data.min())
    return vol
