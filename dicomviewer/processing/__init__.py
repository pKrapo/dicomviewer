"""Pipeline di elaborazione immagini (punto di aggancio per il denoiser).

Per aggiungere il denoiser basta creare una classe che eredita da
`ImageFilter` e registrarla con `register_filter`, ad esempio in
`dicomviewer/processing/denoiser.py`:

    from dicomviewer.processing import ImageFilter, register_filter

    class MyDenoiser(ImageFilter):
        name = "Denoiser AI"

        def apply(self, image, series, index):
            return model.predict(image)   # stesso shape, float32

    register_filter(MyDenoiser())

e aggiungendo "denoiser" a PLUGIN_MODULES qui sotto.
Il filtro comparirà automaticamente nel menu "Elaborazione" e potrà essere
attivato per ogni finestra in modo indipendente.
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
# denoiser, denoiser_net2 e gibbs si attivano solo se sono installati bm3d / onnxruntime
# (versione "Denoise", vedi requirements-denoise.txt).
PLUGIN_MODULES = ["smoothing", "denoiser", "denoiser_net2", "gibbs"]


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
