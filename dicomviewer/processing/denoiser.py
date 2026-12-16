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
from typing import Optional

import numpy as np

from .cache import CACHE_SLICES, PREFETCH, CachedFilter, choose_stride  # noqa: F401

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

# La libreria bm3d usa già più core al suo interno ma non accetta chiamate
# contemporanee da thread diversi: le serializziamo.
_BM3D_LOCK = threading.Lock()


# ----------------------------------------------------------------- algoritmo
def _steps(s):
    """Passo del pixel shuffle: un intero (uguale sui due assi) o (verticale, orizzontale)."""
    return (int(s[0]), int(s[1])) if isinstance(s, (tuple, list)) else (int(s), int(s))


def pd_split(im: np.ndarray, s):
    sy, sx = _steps(s)
    h, w = (im.shape[0] // sy) * sy, (im.shape[1] // sx) * sx
    return [im[i:h:sy, j:w:sx] for i in range(sy) for j in range(sx)], (h, w)


def pd_merge(subs, s, shape, base: np.ndarray) -> np.ndarray:
    sy, sx = _steps(s)
    out = base.copy()
    k = 0
    for i in range(sy):
        for j in range(sx):
            out[i:shape[0]:sy, j:shape[1]:sx] = subs[k]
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
class BM3DDenoiser(CachedFilter):
    def __init__(self, name: str, strength: float):
        super().__init__(name)
        self.strength = strength

    def filter_image(self, img, series, stride):
        return denoise_image(img, self.strength, stride, getattr(series, "modality", ""))


if _bm3d is not None:
    from .pipeline import CAT_NOISE, ProcessingStep, Strength, register_step  # noqa: E402

    register_step(ProcessingStep(
        key="bm3d", label="Riduzione rumore BM3D", short="BM3D",
        category=CAT_NOISE, order=50, group="rumore",
        strength=Strength(0.1, 1.0, 0.5, 0.1, caps={"CT": CT_MAX_STRENGTH}),
        run=lambda img, series, stride, strength: denoise_image(
            img, strength, stride, getattr(series, "modality", "")),
        tooltip="Metodo più sicuro nei test: non crea strutture false.\n"
                "0,5 = leggera, 1,0 = standard. In TC la forza è limitata a 0,6\n"
                "per non cancellare i dettagli piccoli a basso contrasto.",
    ))
else:  # pragma: no cover
    print(f"Denoiser BM3D non disponibile: {_IMPORT_ERROR}")
