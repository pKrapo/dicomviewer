"""Rimozione dell'artefatto di Gibbs (ringing da troncamento) nelle RM.

Metodo: Kellner E. et al., "Gibbs-ringing artifact removal based on local
subvoxel-shifts", Magn Reson Med 2016;76:1574-1581.
Per ogni pixel si cerca lo spostamento sub-pixel dell'immagine (via FFT) che
rende minima la variazione locale (total variation) attorno al pixel: le
oscillazioni del ringing si annullano, i bordi veri restano dove sono. In 2D
l'immagine è divisa in due parti pesate in frequenza, trattate una lungo le righe
e una lungo le colonne.

Le RM vengono spesso ricostruite su una matrice più grande di quella acquisita
(zero filling): il ringing allora ha un periodo di più pixel. Per questo lo
spettro viene prima ritagliato alla banda realmente acquisita (stimata dallo
spettro stesso), il metodo lavora a quella risoluzione e poi l'immagine torna
alla dimensione originale con zero filling.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

N_SHIFTS = 20      # spostamenti provati: j / (2 * N_SHIFTS), j = -N..N
MIN_W, MAX_W = 1, 3


def _tv_min(lines: np.ndarray) -> np.ndarray:
    """min(TV a sinistra, TV a destra) su finestre di MIN_W..MAX_W pixel, lungo l'ultimo asse."""
    n = lines.shape[-1]
    pad = MAX_W + 1
    p = np.concatenate([lines[..., -pad:], lines, lines[..., :pad]], axis=-1)
    d = np.abs(np.diff(p, axis=-1))  # d[i] = |p[i+1]-p[i]|
    right = np.zeros(lines.shape, lines.dtype)
    left = np.zeros(lines.shape, lines.dtype)
    for t in range(MIN_W - 1, MAX_W):
        right += d[..., pad + t: pad + t + n]          # |x+t+1 - x+t|
        left += d[..., pad - t - 1: pad - t - 1 + n]   # |x-t - x-t-1|
    return np.minimum(left, right)


def unring_1d(lines: np.ndarray) -> np.ndarray:
    """Toglie il ringing lungo l'ultimo asse (righe indipendenti)."""
    lines = np.asarray(lines, np.float64)
    n = lines.shape[-1]
    F = np.fft.fft(lines, axis=-1)
    k = np.fft.fftfreq(n) * n                       # frequenze intere
    if n % 2 == 0:
        k[n // 2] = 0                               # Nyquist: niente fase
    best_tv = np.full(lines.shape, np.inf)
    best_s = np.zeros(lines.shape)
    best_v0 = lines.copy()
    best_vm = np.roll(lines, 1, axis=-1)            # valore al pixel x-1 della versione spostata
    best_vp = np.roll(lines, -1, axis=-1)           # valore al pixel x+1
    for j in range(-N_SHIFTS, N_SHIFTS + 1):
        s = j / (2.0 * N_SHIFTS)
        sh = np.real(np.fft.ifft(F * np.exp(2j * np.pi * k * s / n), axis=-1))  # sh[x] = f(x + s)
        tv = _tv_min(sh)
        better = tv < best_tv
        best_tv[better] = tv[better]
        best_s[better] = s
        best_v0[better] = sh[better]
        best_vm[better] = np.roll(sh, 1, axis=-1)[better]
        best_vp[better] = np.roll(sh, -1, axis=-1)[better]
    # interpolazione lineare per tornare alla griglia originale
    pos = best_s > 0
    out = np.where(pos, best_v0 * (1 - best_s) + best_vm * best_s,
                   best_v0 * (1 + best_s) - best_vp * best_s)
    return out


def unring_2d(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, np.float64)
    h, w = img.shape
    F = np.fft.fft2(img)
    ky = 2 * np.pi * np.fft.fftfreq(h)[:, None]
    kx = 2 * np.pi * np.fft.fftfreq(w)[None, :]
    cy, cx = 1 + np.cos(ky), 1 + np.cos(kx)
    den = cy + cx
    den[den == 0] = 1
    gx, gy = cy / den, cx / den
    gx[0, 0] = gy[0, 0] = 0.5
    ix = np.real(np.fft.ifft2(F * gx))
    iy = np.real(np.fft.ifft2(F * gy))
    return unring_1d(ix) + unring_1d(iy.T).T


def acquired_band(img: np.ndarray, valid: Optional[np.ndarray] = None) -> tuple[int, int]:
    """Stima quante frequenze per asse contengono davvero segnale (zero filling)."""
    F = np.abs(np.fft.fftshift(np.fft.fft2(img)))
    out = []
    for axis in (0, 1):
        prof = np.log(F.mean(axis=1 - axis) + 1e-12)
        n = prof.size
        c = n // 2
        inner = np.median(prof[c - n // 8: c + n // 8])
        outer = np.median(np.concatenate([prof[: n // 16], prof[-(n // 16):]]))
        if inner - outer < 3.0:      # nessun gradino netto: niente zero filling
            out.append(n)
            continue
        thr = outer + 0.25 * (inner - outer)
        above = np.where(prof > thr)[0]
        half = max(c - above.min(), above.max() - c)
        m = int(min(n, 2 * half + 2))
        out.append(m + (m % 2))
    return out[0], out[1]


def remove_gibbs(img: np.ndarray, band: Optional[tuple[int, int]] = None) -> np.ndarray:
    """Immagine 2D RM (valori nativi) -> immagine senza ringing, stessa forma."""
    img = np.asarray(img, np.float32)
    h, w = img.shape
    mh, mw = band or acquired_band(img)
    mh, mw = min(mh, h), min(mw, w)
    if (mh, mw) == (h, w):
        out = unring_2d(img)
    else:
        F = np.fft.fftshift(np.fft.fft2(img))
        y0, x0 = h // 2 - mh // 2, w // 2 - mw // 2
        small = np.fft.ifft2(np.fft.ifftshift(F[y0:y0 + mh, x0:x0 + mw])) * (mh * mw) / (h * w)
        small_u = unring_2d(np.real(small))
        G = np.zeros_like(F)
        G[y0:y0 + mh, x0:x0 + mw] = np.fft.fftshift(np.fft.fft2(small_u))
        out = np.real(np.fft.ifft2(np.fft.ifftshift(G))) * (h * w) / (mh * mw)
    out = out.astype(np.float32)
    outside = img <= img.min()
    out[outside] = img[outside]       # fuori dal campo di vista: intatto
    return np.maximum(out, 0) if img.min() >= 0 else out


# ------------------------------------------------------------- filtri viewer
# Solo nella versione Denoise (stessa condizione dei filtri BM3D).
from .denoiser import AVAILABLE as _DENOISE_AVAILABLE  # noqa: E402
from .denoiser import CachedFilter, denoise_image  # noqa: E402


def _is_mr(series) -> bool:
    return (getattr(series, "modality", "") or "").upper() == "MR"


class GibbsFilter(CachedFilter):
    """Rimozione del ringing; con `bm3d_strength` > 0 applica poi BM3D."""

    def __init__(self, name: str, bm3d_strength: float = 0.0):
        super().__init__(name)
        self.bm3d_strength = bm3d_strength

    def filter_image(self, img, series, stride):
        if not _is_mr(series):
            return img
        out = remove_gibbs(img)
        if self.bm3d_strength > 0:
            out = denoise_image(out, self.bm3d_strength, stride, "MR")
        return out


if _DENOISE_AVAILABLE:
    from .pipeline import CAT_ARTIFACTS, ProcessingStep, register_step  # noqa: E402

    register_step(ProcessingStep(
        key="gibbs", label="Rimozione artefatto di Gibbs", short="Gibbs",
        category=CAT_ARTIFACTS, order=10, modalities=("MR",),
        run=lambda img, series, stride, strength: remove_gibbs(img),
        tooltip="Toglie le oscillazioni (ringing) vicino ai bordi netti delle RM.\n"
                "Viene applicata prima della riduzione del rumore.",
    ))
