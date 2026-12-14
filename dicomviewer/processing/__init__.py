"""Elaborazioni delle immagini (denoiser, correzione artefatti, ...).

Il modo consigliato per aggiungere un'elaborazione è registrare un
`ProcessingStep` (vedi `dicomviewer/processing/pipeline.py`): comparirà da solo
nel pannello "Elaborazioni", combinabile con le altre, con cursore di forza se
serve e disattivato per le modalità a cui non si applica. Il nome del nuovo
modulo va aggiunto a PLUGIN_MODULES qui sotto.

Per compatibilità, anche un `ImageFilter` registrato con `register_filter`
compare nel pannello (nel riquadro "Altro").
"""
from __future__ import annotations

import importlib
import pkgutil

import numpy as np


class ImageFilter:
    """Interfaccia base: riceve e restituisce un'immagine 2D float32."""

    name: str = "Filtro"

    def apply(self, image: np.ndarray, series, index: int) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


_REGISTRY: list[ImageFilter] = []


def register_filter(f: ImageFilter) -> None:
    if all(x.name != f.name for x in _REGISTRY):
        _REGISTRY.append(f)


def available_filters() -> list[ImageFilter]:
    return list(_REGISTRY)


# Moduli dei filtri: aggiungere qui il nome del modulo del denoiser
# (necessario per l'app impacchettata, dove la scoperta automatica non funziona).
# denoiser, denoiser_net2, gibbs, sharpen e sharpen_net si attivano solo se sono installati bm3d / onnxruntime
# (versione "Denoise", vedi requirements-denoise.txt).
PLUGIN_MODULES = ["smoothing", "denoiser", "denoiser_net2", "gibbs", "motion_net", "sharpen", "sharpen_net"]


def load_plugins() -> None:
    """Importa i moduli dei filtri (ognuno registra i propri filtri)."""
    names = set(PLUGIN_MODULES)
    try:
        names |= {m.name for m in pkgutil.iter_modules(__path__)}
    except Exception:
        pass
    for name in sorted(names):
        try:
            importlib.import_module(f"{__name__}.{name}")
        except Exception as exc:  # un plugin rotto non deve bloccare il viewer
            print(f"Impossibile caricare il filtro {name}: {exc}")
