"""Correzione degli artefatti da movimento nelle RM di tutti i distretti (SPERIMENTALE).

Due reti:

1. RILEVATORE: guarda alcune fette della serie e stima se c'è movimento.
   La correzione parte solo se la mediana supera la soglia (0,70); altrimenti
   l'immagine resta identica all'originale.
2. CORREZIONE: U-Net che toglie fantasmi e strisce da movimento.

Dati di addestramento (tutti pubblici e anonimi):
- movimento REALE: KMAR-50K (ginocchio, 1.339 coppie mossa / ripetizione ferma, CC BY 4.0)
  e MR-ART (cervello, OpenNeuro ds004173, scansioni ferme e mosse dello stesso soggetto),
  riallineate fetta per fetta con registrazione deformabile;
- movimento SIMULATO nel k-space su RM ferme di molti distretti (Imaging Data Commons:
  seno, prostata e pelvi, addome, testa-collo, cervello, arti, rachide, torace, spalla).

Test su pazienti mai visti:
- ginocchio (260 esami): rilevatore AUC 0,88, soglia 0,70 -> 64% dei mossi corretti,
  9% dei fermi toccati; nessuna struttura inventata, lesioni piccole al 99% del contrasto;
- cervello (68 volumi): rilevatore separa tutti i mossi dai fermi; SSIM 0,79 -> 0,87;
- altri distretti (movimento simulato): lesioni piccole conservate al 99%, immagini
  ferme cambiate < 1,5%. Su torace e pelvi, se il rilevatore scatta per errore, la rete
  può scurire un po' le zone scure al bordo del corpo o le strisce di fantasma.
- il movimento grave viene solo attenuato, non eliminato.

Software non certificato come dispositivo medico: non usare per diagnosi.
"""
from __future__ import annotations

import os
import sys
import threading

import numpy as np

try:
    import onnxruntime as _ort
    from scipy.ndimage import zoom as _zoom
except Exception as exc:  # pragma: no cover - dipende dall'installazione
    _ort = None
    _IMPORT_ERROR = str(exc)
else:
    _IMPORT_ERROR = ""

MODEL_CORR = "movimento.onnx"
MODEL_DET = "movimento_rilevatore.onnx"
THRESHOLD = 0.70
DET_SIZE = 256
WORK_SIZE = 320          # le reti sono addestrate su immagini di circa 320 pixel


def model_path(name: str) -> str:
    base = getattr(sys, "_MEIPASS", None)
    if base:  # app impacchettata con PyInstaller
        return os.path.join(base, "dicomviewer", "processing", "models", name)
    return os.path.join(os.path.dirname(__file__), "models", name)


AVAILABLE = _ort is not None and all(os.path.exists(model_path(m)) for m in (MODEL_CORR, MODEL_DET))
_sessions: dict = {}
_lock = threading.Lock()
_series_scores: dict = {}


def _sess(name):
    with _lock:
        if name not in _sessions:
            _sessions[name] = _ort.InferenceSession(model_path(name), providers=["CPUExecutionProvider"])
        return _sessions[name]


def _normalize(img: np.ndarray) -> tuple[np.ndarray, float]:
    img = np.asarray(img, np.float32)
    scale = float(np.percentile(img, 99.5)) or 1.0
    return img / scale, scale


def _to_det(x: np.ndarray) -> np.ndarray:
    f = DET_SIZE / max(x.shape)
    y = _zoom(x, f, order=1) if abs(f - 1) > 1e-3 else x
    y = y[:DET_SIZE, :DET_SIZE]
    out = np.zeros((DET_SIZE, DET_SIZE), np.float32)
    h, w = y.shape
    out[(DET_SIZE - h) // 2:(DET_SIZE - h) // 2 + h, (DET_SIZE - w) // 2:(DET_SIZE - w) // 2 + w] = y
    return out


def motion_score(img: np.ndarray) -> float:
    """Probabilità (0..1) che la fetta contenga artefatti da movimento."""
    x, _ = _normalize(img)
    batch = np.stack([_to_det(x), _to_det(np.ascontiguousarray(x.T))])[:, None].astype(np.float32)
    logit = _sess(MODEL_DET).run(None, {"x": batch})[0]
    return float((1 / (1 + np.exp(-logit))).max())


def correct(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Applica la rete di correzione a una fetta (unità native), senza rilevatore."""
    img = np.asarray(img, np.float32)
    x, scale = _normalize(img)
    f = max(1, round(max(x.shape) / WORK_SIZE))
    xs = _zoom(x, 1 / f, order=1) if f > 1 else x
    h, w = xs.shape
    p = np.pad(xs, ((0, (-h) % 16), (0, (-w) % 16)), mode="reflect")[None, None].astype(np.float32)
    ys = _sess(MODEL_CORR).run(None, {"x": p})[0][0, 0, :h, :w]
    res = ys - xs                                   # quello che la rete toglie / aggiunge
    if f > 1:
        res = _zoom(res, (x.shape[0] / h, x.shape[1] / w), order=1)[: x.shape[0], : x.shape[1]]
    out = (x + float(strength) * res) * scale
    return out.astype(np.float32)


def series_score(series) -> float:
    """Mediana del punteggio di movimento su (al massimo) 7 fette distribuite nella serie."""
    key = getattr(series, "series_uid", id(series))
    with _lock:
        if key in _series_scores:
            return _series_scores[key]
    try:
        n = len(series)
    except TypeError:                               # oggetto senza fette: niente correzione
        return 0.0
    idx = sorted({int(round(i)) for i in np.linspace(n * 0.2, max(n * 0.8 - 1, n * 0.2), min(7, n))}) if n else []
    scores = []
    for i in idx:
        img = series.pixels(i)
        if img.ndim == 2:
            scores.append(motion_score(img))
    s = float(np.median(scores)) if scores else 0.0
    with _lock:
        _series_scores[key] = s
    return s


def run_step(img, series, stride, strength):
    if not AVAILABLE or img.ndim != 2 or series is None:
        return img
    if (getattr(series, "modality", "") or "").upper() != "MR":
        return img
    if series_score(series) <= THRESHOLD:
        return img                                  # nessun movimento rilevato: immagine invariata
    return correct(img, strength)


if AVAILABLE:
    from .pipeline import CAT_ARTIFACTS, ProcessingStep, Strength, register_step  # noqa: E402

    register_step(ProcessingStep(
        key="movimento", label="Movimento (rete)", short="Movimento",
        category=CAT_ARTIFACTS, order=15, modalities=("MR",), experimental=True,
        strength=Strength(0.2, 1.0, 1.0, 0.1, label="Intensità"),
        tooltip=("Riduce fantasmi e strisce da movimento nelle RM di tutti i distretti.\n"
                 "Un rilevatore controlla prima la serie: se non vede movimento,\n"
                 "l'immagine resta identica all'originale.\n"
                 "Addestrata su movimento reale (ginocchio, cervello) e simulato (altri distretti).\n"
                 "Non inventa strutture nei test; il movimento grave viene solo attenuato.\n"
                 "Sperimentale, non per diagnosi."),
        run=run_step,
    ))
else:  # pragma: no cover
    print(f"Correzione del movimento non disponibile: {_IMPORT_ERROR or 'modello mancante'}")
