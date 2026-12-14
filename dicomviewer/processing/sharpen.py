"""Nitidezza dei bordi (solo RM), da usare dopo la riduzione del rumore.

Maschera di contrasto lineare applicata solo dove c'è un bordo vero: il peso cresce
con il gradiente locale rispetto al rumore residuo stimato, quindi nelle zone
uniformi il rumore non viene amplificato e non nascono macchie. Non aggiunge
strutture: rende solo più ripido un bordo che c'è già.

Test sulle RM di ginocchio KMAR-50K (dopo la rete v2 a 0,6): con forza 0,3 la
pendenza dei bordi torna come nell'originale (0,98), alone sul bordo netto del
fantoccio 2%, nessuna macchia falsa. A forza 1,0 l'alone sale al 12%.
Una maschera di contrasto classica (senza il peso sui bordi) creava macchie sul
fantoccio uniforme: per questo non è usata.
Software non certificato come dispositivo medico: non usare per diagnosi.
"""
from __future__ import annotations

import numpy as np

from .denoiser import AVAILABLE as _DENOISE_AVAILABLE  # solo nella versione Denoise
from .pipeline import CAT_SHARP, ProcessingStep, Strength, register_step

if _DENOISE_AVAILABLE:  # scipy arriva con bm3d
    from scipy.ndimage import gaussian_filter, sobel


def sharpen_edges(img: np.ndarray, amount: float, radius: float = 1.0) -> np.ndarray:
    img = np.asarray(img, np.float32)
    if amount <= 0:
        return img
    valid = img > img.min()
    blur = gaussian_filter(img, radius)
    detail = img - blur
    d = detail[valid] if valid.sum() > 100 else detail.ravel()
    sigma = float(1.4826 * np.median(np.abs(d - np.median(d)))) + 1e-6  # rumore residuo
    grad = np.hypot(sobel(blur, 0), sobel(blur, 1)) / 8.0
    w = np.clip((grad / sigma - 1.5) / 2.0, 0.0, 1.0)
    out = img + amount * w * detail
    return np.where(valid, out, img).astype(np.float32)


if _DENOISE_AVAILABLE:
    register_step(ProcessingStep(
        key="nitidezza_bordi", label="Nitidezza dei bordi (filtro)", short="Bordi",
        category=CAT_SHARP, order=75, group="nitidezza", modalities=("MR",), experimental=True,
        strength=Strength(0.1, 1.0, 0.3, 0.1, label="Forza"),
        run=lambda img, series, stride, strength: sharpen_edges(img, strength, max(1.0, 0.8 * stride)),
        tooltip="Rende più ripidi i bordi già presenti, dopo la riduzione del rumore.\n"
                "Agisce solo sui bordi veri: non amplifica il rumore delle zone uniformi.\n"
                "Forza 0,3 consigliata; oltre 0,6 compare un alone chiaro/scuro sui bordi netti.",
    ))
