"""Cache delle slice elaborate e calcolo anticipato delle vicine in background."""
from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

import numpy as np

from . import ImageFilter

PREFETCH = 3          # slice calcolate in anticipo prima e dopo quella visibile
CACHE_SLICES = 256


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


def acquisition_factors(series, shape) -> Optional[tuple[float, float]]:
    """Ingrandimento della ricostruzione rispetto alla matrice acquisita, per asse (verticale, orizzontale).

    Molte RM (es. Philips) sono ricostruite con zero-filling a una matrice più grande, e con fattori
    diversi sui due assi: AcquisitionMatrix = (frequenza righe, frequenza colonne, fase righe, fase
    colonne); il numero di passi di fase sta sull'asse della direzione di fase (COL = verticale,
    ROW = orizzontale), quello di frequenza sull'altro asse.
    """
    try:
        import pydicom

        ds = pydicom.dcmread(series.instances[0].path, stop_before_pixels=True, force=True)
        am = [int(x) for x in (getattr(ds, "AcquisitionMatrix", None) or [])]
        phase_dir = str(getattr(ds, "InPlanePhaseEncodingDirection", "") or "").upper()
    except Exception:
        return None
    rows, cols = int(getattr(ds, "Rows", 0) or 0), int(getattr(ds, "Columns", 0) or 0)
    if len(am) != 4 or (rows, cols) != tuple(shape):  # es. ricostruzioni MPR: geometria diversa
        return None
    freq = am[0] or am[1]
    phase = am[2] or am[3]
    if freq <= 0 or phase <= 0:
        return None
    if phase_dir == "ROW":
        ay, ax = freq, phase
    elif phase_dir == "COL":
        ay, ax = phase, freq
    else:
        return None
    return shape[0] / ay, shape[1] / ax


def choose_axis_strides(series, shape) -> tuple[int, int]:
    """Passo del pixel shuffle per asse (rete RM): fattore di ingrandimento arrotondato, 1..3.

    Con un passo unico le serie interpolate in modo diverso sui due assi (es. assiale 336 da 268x196)
    perdevano risoluzione vera sull'asse meno ingrandito o tenevano rumore correlato sull'altro.
    """
    f = acquisition_factors(series, shape)
    if f is None:
        s = choose_stride(series, shape)
        return s, s
    return tuple(int(np.clip(round(v), 1, 3)) for v in f)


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



_BG = ThreadPoolExecutor(max_workers=1)  # calcolo anticipato delle slice vicine
