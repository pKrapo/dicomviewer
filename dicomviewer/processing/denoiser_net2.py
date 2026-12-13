"""Rete neurale di riduzione del rumore v2, con mappa di incertezza (SPERIMENTALE).

Piccola U-Net (~470 mila parametri) eseguita con ONNX Runtime. Sostituisce la
rete v1 (Neighbor2Neighbor, solo RM), che sul fantoccio uniforme creava macchie false:
- TC: addestrata in modo supervisionato su coppie reali dose piena / bassa dose
  (Mayo Clinic LDCT, TCIA/IDC, licenza CC BY 4.0): impara il rumore TC vero;
- RM: addestrata su volumi pubblici (BraTS, MSD Task01) con rumore Rician noto;
- ingresso a 3 slice (z-d, z, z+d): può usare le slice vicine; se non servono o
  mancano si passa 3 volte la slice corrente;
- seconda uscita: deviazione standard stimata dell'errore in ogni pixel
  (incertezza). Il filtro "con mappa di incertezza" colora in rosso le zone in
  cui la rete è poco sicura: lì conviene guardare l'immagine originale.

Software non certificato come dispositivo medico: non usare per diagnosi.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np

from . import register_filter
from .denoiser import CachedFilter, pd_merge, pd_split

try:
    import onnxruntime as _ort
except Exception as exc:  # pragma: no cover - dipende dall'installazione
    _ort = None
    _IMPORT_ERROR = str(exc)
else:
    _IMPORT_ERROR = ""

MODELS = {"CT": "rete2_ct.onnx", "MR": "rete2_mr.onnx"}
# Uso delle slice vicine per modalità (deciso dai test: in TC non migliorano il risultato).
USE_NEIGHBORS = {"CT": False, "MR": False}
# Forza per modalità: in RM a forza piena i dettagli di 1-2 pixel si attenuano
# (conservati ~60%); a 0,6 il dettaglio è come la rete v1 ma senza macchie false.
STRENGTH = {"CT": 1.0, "MR": 0.6}


def model_path(modality: str) -> str:
    name = MODELS[modality]
    base = getattr(sys, "_MEIPASS", None)
    if base:  # app impacchettata con PyInstaller
        return os.path.join(base, "dicomviewer", "processing", "models", name)
    return os.path.join(os.path.dirname(__file__), "models", name)


AVAILABLE = {m: _ort is not None and os.path.exists(model_path(m)) for m in MODELS}
_sessions: dict = {}


def _session(modality: str):
    if modality not in _sessions:
        _sessions[modality] = _ort.InferenceSession(model_path(modality), providers=["CPUExecutionProvider"])
    return _sessions[modality]


def _run(sess, x3: np.ndarray):
    """x3: (3, H, W) normalizzato -> (pulita, deviazione standard incertezza). Media con specchiatura."""
    h, w = x3.shape[1:]
    p = np.pad(x3, ((0, 0), (0, (-h) % 4), (0, (-w) % 4)), mode="reflect")[None].astype(np.float32)
    a = sess.run(None, {"x": p})[0][0]
    b = sess.run(None, {"x": np.ascontiguousarray(p[..., ::-1])})[0][0][..., ::-1]
    mean = (a[0] + b[0])[:h, :w] / 2
    var = (np.exp(a[1]) + np.exp(b[1]))[:h, :w] / 2
    return mean, np.sqrt(var)


def net2_denoise(slices: np.ndarray, modality: str, stride: int = 1,
                 strength: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
    """slices: (3, H, W) in unità native (HU o intensità RM), slice centrale = quella da filtrare.

    Restituisce (immagine filtrata, incertezza) nelle stesse unità.
    """
    if strength is None:
        strength = STRENGTH[modality]
    slices = np.asarray(slices, np.float32)
    img = slices[1]
    sess = _session(modality)
    if modality == "CT":
        valid = img > -1500                       # fuori dal cerchio di ricostruzione
        x3 = np.clip(slices, -1024, 3071) / 1000.0
        m, u = _run(sess, x3)
        m = x3[1] + strength * (m - x3[1])
        return (np.where(valid, m * 1000.0, img).astype(np.float32),
                np.where(valid, u * 1000.0, 0).astype(np.float32))
    valid = img > img.min()                       # fuori dal campo di vista rettangolare
    if valid.sum() < 1000:
        return img, np.zeros_like(img)
    scale = float(np.percentile(img[valid], 99.5)) or 1.0
    x3 = slices / scale
    subs = [pd_split(x3[k], stride)[0] for k in range(3)]
    shape = pd_split(x3[1], stride)[1]
    ms, us = [], []
    for a, b, c in zip(*subs):
        m, u = _run(sess, np.stack([a, b, c]))
        ms.append(b + strength * (m - b)); us.append(u)
    out = pd_merge(ms, stride, shape, x3[1]) * scale
    unc = pd_merge(us, stride, shape, np.zeros_like(x3[1])) * scale
    return np.where(valid, out, img).astype(np.float32), np.where(valid, unc, 0).astype(np.float32)


def neighbor_step(series) -> int:
    """Distanza (in indici) delle slice vicine: circa uno spessore di strato, così le
    slice sovrapposte (es. 0,625 mm ogni 0,312 mm) non portano lo stesso rumore."""
    try:
        pos = series.slice_positions()
        th = float(getattr(series, "slice_thickness", 0) or 0)
        if pos is None or len(pos) < 3 or th <= 0:
            return 1
        sp = float(np.median(np.abs(np.diff(pos))))
        return int(np.clip(round(th / sp), 1, 3)) if sp > 0 else 1
    except Exception:
        return 1


# Soglie dell'overlay (multipli dell'incertezza mediana della slice). In TC l'osso ha
# sempre un'incertezza in HU più alta dei tessuti molli: soglia più alta per non
# colorare tutto l'osso.
OVERLAY_START = {"CT": 3.0, "MR": 1.8}
OVERLAY_FULL = {"CT": 5.0, "MR": 3.3}


def overlay_from_uncertainty(unc: np.ndarray, valid: np.ndarray, modality: str = "MR") -> np.ndarray:
    """Opacità 0..1 dell'overlay: zone con incertezza molto più alta di quella tipica della slice."""
    if valid.sum() < 100:
        return np.zeros_like(unc)
    ref = float(np.median(unc[valid])) or 1.0
    r = unc / ref
    a, b = OVERLAY_START.get(modality, 1.8), OVERLAY_FULL.get(modality, 3.3)
    return np.clip((r - a) / (b - a), 0, 1).astype(np.float32) * valid


class Net2Denoiser(CachedFilter):
    def __init__(self, name: str, gibbs: bool = False, overlay: bool = False,
                 modalities=("CT", "MR")):
        super().__init__(name)
        self.gibbs = gibbs
        self.show_overlay = overlay
        self.modalities = modalities
        self._unc: dict = {}

    def _modality(self, series) -> str:
        return (getattr(series, "modality", "") or "").upper()

    def _compute(self, series, index):
        img = series.pixels(index)
        mod = self._modality(series)
        if mod not in self.modalities or not AVAILABLE.get(mod) or img.ndim != 2:
            return img
        sid = id(series)
        if sid not in self._strides:
            from .denoiser import choose_stride
            self._strides[sid] = choose_stride(series, img.shape) if mod == "MR" else 1
        d = neighbor_step(series)
        idx = [index, index, index]
        if USE_NEIGHBORS.get(mod) and len(series) >= 3:
            idx = [max(index - d, 0), index, min(index + d, len(series) - 1)]
        sl = []
        for i in idx:
            a = img if i == index else series.pixels(i)
            sl.append(a if a.shape == img.shape else img)
        sl = np.stack(sl).astype(np.float32)
        if self.gibbs and mod == "MR":
            from .gibbs import remove_gibbs
            sl = np.stack([remove_gibbs(a) for a in sl])
        out, unc = net2_denoise(sl, mod, self._strides[sid])
        if self.show_overlay:
            valid = img > -500 if mod == "CT" else img > img.min()  # TC: solo il corpo
            with self._lock:
                self._unc[self._key(series, index)] = (overlay_from_uncertainty(unc, valid, mod) * 255).astype(np.uint8)
                while len(self._unc) > 128:
                    self._unc.pop(next(iter(self._unc)))
        return out

    def overlay(self, series, index) -> Optional[np.ndarray]:
        """Mappa 0..1 da disegnare sopra l'immagine (solo per il filtro con incertezza)."""
        if not self.show_overlay or series is None:
            return None
        key = self._key(series, index)
        with self._lock:
            m = self._unc.get(key)
        if m is None:  # uscita dalla cache delle mappe: ricalcolo
            self._store(key, self._compute(series, index))
            with self._lock:
                m = self._unc.get(key)
        return None if m is None else m.astype(np.float32) / 255.0


if any(AVAILABLE.values()):
    register_filter(Net2Denoiser("Rete neurale v2 (sperimentale)"))
    register_filter(Net2Denoiser("Rete neurale v2 + mappa di incertezza", overlay=True))
    if AVAILABLE.get("MR"):
        register_filter(Net2Denoiser("Gibbs + rete neurale v2 (solo RM)", gibbs=True, modalities=("MR",)))
else:  # pragma: no cover
    print(f"Rete v2 non disponibile: {_IMPORT_ERROR or 'modelli mancanti'}")
