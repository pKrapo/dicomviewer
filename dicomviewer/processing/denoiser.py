"""Riduzione del rumore con BM3D (sperimentale, solo visualizzazione).

Metodo validato nel progetto "Denoiser immagini RM e TC":
- il rumore delle immagini ricostruite/interpolate è correlato tra pixel vicini,
  quindi l'immagine viene scomposta in sotto-immagini prendendo un pixel ogni
  `stride` (pixel shuffle); in ognuna il rumore è quasi indipendente;
- il livello di rumore (sigma) è stimato automaticamente su ogni slice
  (metodo di Immerkaer, robusto con la mediana) sui pixel dentro il campo di vista;
- BM3D filtra ogni sotto-immagine, poi l'immagine viene ricomposta;
- i pixel fuori dal campo di vista restano intatti.

Nei test (lesioni simulate e lesioni reali segmentate) BM3D non ha creato
strutture false. In TC a forza piena cancellava però i dettagli piccoli a basso
contrasto, per questo in TC la forza è limitata.

Le slice filtrate restano in una cache e quelle vicine vengono calcolate in
anticipo in background, così lo scorrimento resta fluido.

Licenza: il pacchetto `bm3d` (Tampere University) è gratuito solo per uso non
commerciale. Software non certificato come dispositivo medico: non usare per diagnosi.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

import numpy as np

from . import ImageFilter, register_filter

try:  # numpy 2 ha tolto np.trapz, ancora usato da bm3d per il rumore colorato
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid  # type: ignore[attr-defined]
    import bm3d as _bm3d
except Exception as exc:  # pragma: no cover - dipende dall'installazione
    _bm3d = None
    _IMPORT_ERROR = str(exc)
else:
    _IMPORT_ERROR = ""

AVAILABLE = _bm3d is not None

# Fattori di forza (moltiplicano il sigma stimato). In TC oltre ~0.6 i dettagli
# piccoli a basso contrasto vengono appiattiti (test sulla TC dentale).
CT_MAX_STRENGTH = 0.6
PREFETCH = 3          # slice calcolate in anticipo prima e dopo quella visibile
CACHE_SLICES = 256

# La libreria bm3d usa già più core al suo interno ma non accetta chiamate
# contemporanee da thread diversi: le serializziamo.
_BM3D_LOCK = threading.Lock()


# ----------------------------------------------------------------- algoritmo
def pd_split(im: np.ndarray, s: int):
    h, w = (im.shape[0] // s) * s, (im.shape[1] // s) * s
    return [im[i:h:s, j:w:s] for i in range(s) for j in range(s)], (h, w)


def pd_merge(subs, s: int, shape, base: np.ndarray) -> np.ndarray:
    out = base.copy()
    k = 0
    for i in range(s):
        for j in range(s):
            out[i:shape[0]:s, j:shape[1]:s] = subs[k]
            k += 1
    return out


def _immerkaer(a: np.ndarray, valid: Optional[np.ndarray]) -> float:
    """Sigma del rumore da un filtro laplaciano 3x3, con stima robusta (MAD)."""
    if min(a.shape) < 8:
        return 0.0
    c = a[1:-1, 1:-1]
    r = (a[:-2, :-2] - 2 * a[:-2, 1:-1] + a[:-2, 2:]
         - 2 * a[1:-1, :-2] + 4 * c - 2 * a[1:-1, 2:]
         + a[2:, :-2] - 2 * a[2:, 1:-1] + a[2:, 2:])
    if valid is not None:
        v = valid
        ok = (v[:-2, :-2] & v[:-2, 2:] & v[2:, :-2] & v[2:, 2:] & v[1:-1, 1:-1])
        r = r[ok]
    r = np.asarray(r, np.float64).ravel()
    if r.size < 100:
        return 0.0
    return float(1.4826 * np.median(np.abs(r - np.median(r))) / 6.0)


def estimate_sigma(img: np.ndarray, stride: int, valid: Optional[np.ndarray] = None) -> float:
    subs, _ = pd_split(img, stride)
    vs = pd_split(valid, stride)[0] if valid is not None else [None] * len(subs)
    vals = [_immerkaer(a, v) for a, v in zip(subs, vs)]
    vals = [v for v in vals if v > 0]
    return float(np.median(vals)) if vals else 0.0


def choose_stride(series, shape) -> int:
    """Passo del pixel shuffle in base a quanto l'immagine è stata ingrandita."""
    modality = (getattr(series, "modality", "") or "").upper()
    if modality == "CT":
        return 3  # kernel duri: rumore correlato su 2-3 pixel
    acq = None
    try:
        import pydicom

        ds = pydicom.dcmread(series.instances[0].path, stop_before_pixels=True, force=True)
        acq = [int(x) for x in (getattr(ds, "AcquisitionMatrix", None) or []) if int(x) > 0]
    except Exception:
        pass
    if acq:
        ratio = max(shape) / max(acq)
        return int(np.clip(round(ratio * 1.5), 1, 3))
    return 3 if max(shape) >= 700 else 2


def denoise_image(img: np.ndarray, strength: float = 1.0, stride: int = 3,
                  modality: str = "", sigma: Optional[float] = None) -> np.ndarray:
    """Filtra un'immagine 2D in unità native (HU o intensità RM)."""
    if _bm3d is None:
        raise RuntimeError(f"pacchetto bm3d non disponibile: {_IMPORT_ERROR}")
    img = np.asarray(img, np.float32)
    if modality.upper() == "CT":
        strength = min(strength, CT_MAX_STRENGTH)
        valid = img > -1500          # fuori dal cerchio di ricostruzione: -2048/-3024
        work = np.clip(img, -1024, 3071)
    else:
        valid = img > img.min()      # fuori dal campo di vista rettangolare: minimo (0)
        work = img
    if valid.sum() < 1000 or strength <= 0:
        return img
    lo = float(work[valid].min())
    hi = float(np.percentile(work[valid], 99.5))
    scale = max(hi - lo, 1e-6)
    x = (work - lo) / scale
    s = sigma / scale if sigma else estimate_sigma(x, stride, valid)
    if not s > 0:
        return img
    subs, shape = pd_split(x, stride)
    with _BM3D_LOCK:
        outs = [np.asarray(_bm3d.bm3d(np.ascontiguousarray(a, np.float32), s * strength), np.float32)
                for a in subs]
    y = pd_merge(outs, stride, shape, x) * scale + lo
    return np.where(valid, y, img).astype(np.float32)


# ------------------------------------------------------------- filtro viewer
class CachedFilter(ImageFilter):
    """Filtro lento: tiene in cache le slice filtrate e calcola in anticipo le vicine."""

    def __init__(self, name: str):
        self.name = name
        self._cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        self._pending: dict[tuple, Future] = {}
        self._strides: dict[int, int] = {}
        self._lock = threading.Lock()

    def filter_image(self, img: np.ndarray, series, stride: int) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _key(self, series, index):
        inst = series.instances[index]
        return (inst.path, getattr(inst, "frame", 0))

    def _compute(self, series, index) -> np.ndarray:
        img = series.pixels(index)
        sid = id(series)
        if sid not in self._strides:
            self._strides[sid] = choose_stride(series, img.shape)
        return self.filter_image(img, series, self._strides[sid])

    def _store(self, key, arr):
        with self._lock:
            self._cache[key] = arr
            self._cache.move_to_end(key)
            while len(self._cache) > CACHE_SLICES:
                self._cache.popitem(last=False)
            self._pending.pop(key, None)

    def _prefetch(self, series, index):
        for d in range(1, PREFETCH + 1):
            for i in (index + d, index - d):
                if not 0 <= i < len(series):
                    continue
                key = self._key(series, i)
                with self._lock:
                    if key in self._cache or key in self._pending:
                        continue
                    fut = _BG.submit(self._compute, series, i)
                    self._pending[key] = fut
                fut.add_done_callback(lambda f, k=key: self._store(k, f.result()) if not f.exception() else None)

    def apply(self, image, series, index):
        if image.ndim != 2 or series is None:
            return image
        key = self._key(series, index)
        with self._lock:
            hit = self._cache.get(key)
            fut = self._pending.get(key)
        if hit is None:
            hit = fut.result() if fut is not None else self._compute(series, index)
            self._store(key, hit)
        self._prefetch(series, index)
        return hit


class BM3DDenoiser(CachedFilter):
    def __init__(self, name: str, strength: float):
        super().__init__(name)
        self.strength = strength

    def filter_image(self, img, series, stride):
        return denoise_image(img, self.strength, stride, getattr(series, "modality", ""))


_BG = ThreadPoolExecutor(max_workers=1)  # calcolo anticipato delle slice vicine

if _bm3d is not None:
    register_filter(BM3DDenoiser("Riduzione rumore BM3D (leggera)", 0.5))
    register_filter(BM3DDenoiser("Riduzione rumore BM3D (standard)", 1.0))
else:  # pragma: no cover
    print(f"Denoiser BM3D non disponibile: {_IMPORT_ERROR}")
