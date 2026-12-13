"""Rete neurale di riduzione del rumore per RM (SPERIMENTALE).

Piccola U-Net (~470 mila parametri) addestrata in modo self-supervised
(Neighbor2Neighbor) su serie RM reali, eseguita con ONNX Runtime.
Usa la stessa scomposizione in sotto-immagini (pixel shuffle) del filtro BM3D.

Limiti emersi nei test: toglie più rumore di BM3D sulle RM del rachide ma
smussa parte dei bordi fini e, su un'immagine uniforme, può creare piccole
macchie false. Per questo è marcata come sperimentale e si applica solo alle RM:
sulle altre modalità l'immagine resta invariata.
Software non certificato come dispositivo medico: non usare per diagnosi.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from .denoiser import CachedFilter, pd_merge, pd_split

try:
    import onnxruntime as _ort
except Exception as exc:  # pragma: no cover - dipende dall'installazione
    _ort = None
    _IMPORT_ERROR = str(exc)
else:
    _IMPORT_ERROR = ""


def _model_path() -> str:
    base = getattr(sys, "_MEIPASS", None)
    if base:  # app impacchettata con PyInstaller
        return os.path.join(base, "dicomviewer", "processing", "models", "nb2nb_mr.onnx")
    return os.path.join(os.path.dirname(__file__), "models", "nb2nb_mr.onnx")


AVAILABLE = _ort is not None and os.path.exists(_model_path())
_session = None


def _get_session():
    global _session
    if _session is None:
        _session = _ort.InferenceSession(_model_path(), providers=["CPUExecutionProvider"])
    return _session


def net_denoise(img: np.ndarray, stride: int) -> np.ndarray:
    img = np.asarray(img, np.float32)
    valid = img > img.min()
    if valid.sum() < 1000:
        return img
    scale = float(np.percentile(img[valid], 99.5)) or 1.0
    x = img / scale
    subs, shape = pd_split(x, stride)
    sess = _get_session()
    outs = []
    for a in subs:
        h, w = a.shape
        p = np.pad(a, ((0, (-h) % 4), (0, (-w) % 4)), mode="reflect")[None, None].astype(np.float32)
        y = sess.run(None, {"x": p})[0][0, 0, :h, :w]
        outs.append(y)
    out = pd_merge(outs, stride, shape, x) * scale
    return np.where(valid, out, img).astype(np.float32)


class NetDenoiser(CachedFilter):
    def filter_image(self, img, series, stride):
        if (getattr(series, "modality", "") or "").upper() != "MR":
            return img
        return net_denoise(img, stride)


def net_step(img, stride, strength):
    """Rete con intensità regolabile: 1 = uscita della rete, 0 = immagine originale."""
    out = net_denoise(img, stride)
    if strength >= 1:
        return out
    return (img + strength * (out - img)).astype(np.float32)


if AVAILABLE:
    from .pipeline import CAT_NOISE, ProcessingStep, Strength, register_step  # noqa: E402

    register_step(ProcessingStep(
        key="rete_nb2nb", label="Rete neurale (sperimentale)", short="Rete",
        category=CAT_NOISE, order=51, group="rumore", modalities=("MR",), experimental=True,
        strength=Strength(0.1, 1.0, 1.0, 0.1, label="Intensità"),
        run=lambda img, series, stride, strength: net_step(img, stride, strength),
        tooltip="Toglie più rumore di BM3D ma può smussare i bordi fini e,\n"
                "su zone uniformi, creare piccole macchie false. Sperimentale.\n"
                "Intensità: quanto del risultato della rete mescolare all'originale.",
    ))
else:  # pragma: no cover
    print(f"Rete di denoising non disponibile: {_IMPORT_ERROR or 'modello mancante'}")
