"""Filtro di esempio (smoothing gaussiano 3x3), utile per provare la pipeline
finché il denoiser vero non è pronto."""
import numpy as np

from . import ImageFilter, register_filter


class GaussianSmooth(ImageFilter):
    name = "Smoothing gaussiano (demo)"

    def apply(self, image, series, index):
        if image.ndim != 2:
            return image
        k = np.array([1.0, 2.0, 1.0]) / 4.0
        p = np.pad(image, 1, mode="edge")
        h = k[0] * p[:, :-2] + k[1] * p[:, 1:-1] + k[2] * p[:, 2:]
        return (k[0] * h[:-2] + k[1] * h[1:-1] + k[2] * h[2:]).astype(np.float32)


register_filter(GaussianSmooth())
