"""Filtro di esempio (smoothing gaussiano 3x3), utile per provare il pannello
nella versione base, dove il denoiser non c'è. Nella versione Denoise non compare."""
import numpy as np

from . import ImageFilter
from .pipeline import CAT_OTHER, ProcessingStep, register_step


class GaussianSmooth(ImageFilter):
    name = "Smoothing gaussiano (demo)"

    def apply(self, image, series, index):
        if image.ndim != 2:
            return image
        k = np.array([1.0, 2.0, 1.0]) / 4.0
        p = np.pad(image, 1, mode="edge")
        h = k[0] * p[:, :-2] + k[1] * p[:, 1:-1] + k[2] * p[:, 2:]
        return (k[0] * h[:-2] + k[1] * h[1:-1] + k[2] * h[2:]).astype(np.float32)


register_step(ProcessingStep(
    key="smoothing_demo", label="Smoothing gaussiano (demo)", short="Smoothing",
    category=CAT_OTHER, order=60, only_if_alone=True,
    run=lambda img, series, stride, strength: GaussianSmooth().apply(img, series, 0),
    tooltip="Filtro dimostrativo 3×3, utile solo per provare il pannello.",
))
