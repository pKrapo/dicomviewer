"""Rete dei contorni anatomici e nitidezza, da usare dopo la riduzione del rumore (SPERIMENTALE).

Progettata per non poter inventare strutture:
1. la rete disegna solo una MAPPA DEI CONTORNI (0..1): dove c'è un bordo anatomico vero,
   cioè più forte del rumore, e dove invece c'è solo rumore o tessuto uniforme;
2. la nitidezza è un filtro lineare (differenze di gaussiane, sigma 0,8 / 1,6 / 3,2 px)
   applicato solo dove la mappa è alta:  uscita = x + forza * mappa * dettaglio(x);
3. il risultato è limitato ai valori minimo e massimo dei pixel vicini (5x5) dell'immagine
   di ingresso: nessun valore più chiaro o più scuro dei vicini, quindi niente aloni e
   niente macchie nuove.

Addestrata su 1.435 serie pubbliche TC e RM di 47 distretti (Imaging Data Commons,
licenze CC BY, e ginocchia KMAR-50K, CC BY 4.0): obiettivo = contorni dell'immagine
originale; ingresso = la stessa immagine con rumore + rete v2 o BM3D, oppure sfocata,
oppure non filtrata.
Test (pazienti mai visti): sul fantoccio uniforme nessuna macchia nuova (il filtro di
nitidezza lineare a pari nitidezza ne crea 4-7 volte di più), bordi più netti,
lesioni piccole conservate.

Software non certificato come dispositivo medico: non usare per diagnosi.
"""
from __future__ import annotations

import os
import sys

import numpy as np

try:
    import onnxruntime as _ort
except Exception as exc:  # pragma: no cover - dipende dall'installazione
    _ort = None
    _IMPORT_ERROR = str(exc)
else:
    _IMPORT_ERROR = ""

MODEL = "nitidezza.onnx"
MODALITIES = ("CT", "MR")


def model_path() -> str:
    base = getattr(sys, "_MEIPASS", None)
    if base:  # app impacchettata con PyInstaller
        return os.path.join(base, "dicomviewer", "processing", "models", MODEL)
    return os.path.join(os.path.dirname(__file__), "models", MODEL)


AVAILABLE = _ort is not None and os.path.exists(model_path())
_session = None


def _sess():
    global _session
    if _session is None:
        _session = _ort.InferenceSession(model_path(), providers=["CPUExecutionProvider"])
    return _session


def _run(x: np.ndarray, ct: bool, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """x normalizzato -> (immagine più nitida, mappa dei contorni 0..1)."""
    h, w = x.shape
    p = np.pad(x, ((0, (-h) % 4), (0, (-w) % 4)), mode="reflect")[None, None].astype(np.float32)
    feed = {"x": p, "m": np.array([1.0 if ct else 0.0], np.float32),
            "s": np.array([strength], np.float32)}
    out, edges = _sess().run(None, feed)
    return out[0, 0, :h, :w], edges[0, 0, :h, :w]


def edge_map(img: np.ndarray, modality: str) -> np.ndarray:
    """Mappa dei contorni anatomici (0..1) per un'immagine in unità native."""
    img = np.asarray(img, np.float32)
    if modality == "CT":
        return _run(np.clip(img, -1024, 3071) / 1000.0, True, 1.0)[1]
    valid = img > img.min()
    scale = float(np.percentile(img[valid], 99.5)) if valid.sum() >= 1000 else 1.0
    return _run(img / (scale or 1.0), False, 1.0)[1]


def sharpen(img: np.ndarray, modality: str, strength: float = 1.0) -> np.ndarray:
    """img 2D in unità native (HU o intensità RM). Restituisce l'immagine resa più nitida."""
    img = np.asarray(img, np.float32)
    if modality == "CT":
        valid = img > -1500                       # fuori dal cerchio di ricostruzione
        x = np.clip(img, -1024, 3071) / 1000.0
        out = _run(x, True, strength)[0] * 1000.0
        return np.where(valid, out, img).astype(np.float32)
    valid = img > img.min()                       # fuori dal campo di vista rettangolare
    if valid.sum() < 1000:
        return img
    scale = float(np.percentile(img[valid], 99.5)) or 1.0
    x = img / scale
    out = _run(x, False, strength)[0] * scale
    return np.where(valid, out, img).astype(np.float32)


def run_step(img, series, stride, strength):
    mod = (getattr(series, "modality", "") or "").upper()
    if mod not in MODALITIES or not AVAILABLE or img.ndim != 2:
        return img
    return sharpen(img, mod, strength)


if AVAILABLE:
    from .pipeline import CAT_SHARP, ProcessingStep, Strength, register_step  # noqa: E402

    register_step(ProcessingStep(
        key="nitidezza", label="Rete di nitidezza (contorni)", short="Nitidezza",
        category=CAT_SHARP, order=80, group="nitidezza", modalities=MODALITIES, experimental=True,
        strength=Strength(0.2, 2.0, 1.0, 0.1, label="Intensità"),
        tooltip=("Rende più netti i contorni delle strutture, pensata per l'immagine già\n"
                 "ripulita dal rumore (BM3D o rete v2). La rete riconosce i contorni anatomici\n"
                 "e rende nitido solo lì: nelle zone uniformi non amplifica il rumore e non\n"
                 "supera mai i valori dei pixel vicini (niente aloni né macchie nuove).\n"
                 "Intensità: 1 = consigliata, fino a 2 per un effetto più marcato. Sperimentale."),
        run=run_step,
    ))
else:  # pragma: no cover
    print(f"Rete di nitidezza non disponibile: {_IMPORT_ERROR or 'modello mancante'}")
