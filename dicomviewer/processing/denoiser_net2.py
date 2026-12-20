"""Rete neurale di riduzione del rumore v2, con mappa di incertezza (SPERIMENTALE).

Piccola U-Net (~470 mila parametri) eseguita con ONNX Runtime. Sostituisce la
rete v1 (Neighbor2Neighbor, solo RM), che sul fantoccio uniforme creava macchie false:
- TC: addestrata in modo supervisionato su coppie reali dose piena / bassa dose
  (Mayo Clinic LDCT, TCIA/IDC, licenza CC BY 4.0): impara il rumore TC vero;
- RM: addestrata su volumi pubblici (BraTS, MSD Task01), RM reali del rachide lombare
  (Mendeley Data, Lumbar Spine MRI Dataset, CC BY 4.0) e di 10 distretti (IDC/TCIA,
  CC BY) con rumore Rician noto, più coppie con rumore vero: ripetizioni della stessa
  sezione del dataset M4Raw (Zenodo, CC BY 4.0, RM a basso campo) e, dalla versione 2.4,
  TSE 2D a 3T ripetuti nella stessa seduta (5 dataset OpenNeuro, CC0, ~100 soggetti,
  una ripetizione come ingresso e l'altra come bersaglio, passate dal pixel shuffle come nel viewer);
  dalla versione 2.6 anche acquisizioni simulate in k-space (matrice acquisita diversa per asse,
  zero-filling come le ricostruzioni Philips) su RM IDC di 27 collezioni, compresi rachide,
  ginocchio, spalla e arti; il viewer usa un passo del pixel shuffle per asse;
- ingresso a 3 slice (z-d, z, z+d). Nei test le slice vicine non miglioravano il
  risultato (slice spesse in RM, rumore correlato tra slice in TC): il viewer passa
  3 volte la slice corrente;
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

import threading
from collections import OrderedDict

from .cache import choose_axis_strides
from .denoiser import _steps, pd_merge, pd_split

try:
    import onnxruntime as _ort
except Exception as exc:  # pragma: no cover - dipende dall'installazione
    _ort = None
    _IMPORT_ERROR = str(exc)
else:
    _IMPORT_ERROR = ""

MODELS = {"CT": "rete2_ct.onnx", "MR": "rete2_mr.onnx"}
# Variante RM "preserva il dettaglio": v2.6 riaddestrata con una perdita che penalizza la perdita di
# gradienti ed energia fine (bersagli puliti), usata con la forza adattiva per zona.
DETAIL_MODEL = "rete2_mr_dettaglio.onnx"
# Forza per modalità: in RM a forza piena i dettagli di 1-2 pixel si attenuano
# (conservati ~60%); a 0,6 il dettaglio è come la rete v1 ma senza macchie false.
STRENGTH = {"CT": 1.0, "MR": 0.6}


def model_path(modality: str) -> str:
    name = MODELS.get(modality, modality)
    base = getattr(sys, "_MEIPASS", None)
    if base:  # app impacchettata con PyInstaller
        return os.path.join(base, "dicomviewer", "processing", "models", name)
    return os.path.join(os.path.dirname(__file__), "models", name)


AVAILABLE = {m: _ort is not None and os.path.exists(model_path(m)) for m in MODELS}
DETAIL_AVAILABLE = _ort is not None and os.path.exists(model_path(DETAIL_MODEL))
_sessions: dict = {}


def _session(modality: str):
    if modality not in _sessions:
        _sessions[modality] = _ort.InferenceSession(model_path(modality), providers=["CPUExecutionProvider"])
    return _sessions[modality]


def _run(sess, x3: np.ndarray):
    """x3: (3, H, W) normalizzato -> (pulita, deviazione standard incertezza). Media con specchiatura."""
    h, w = x3.shape[1:]
    p = np.pad(x3, ((0, 0), (0, (-h) % 8), (0, (-w) % 8)), mode="reflect")[None].astype(np.float32)
    a = sess.run(None, {"x": p})[0][0]
    b = sess.run(None, {"x": np.ascontiguousarray(p[..., ::-1])})[0][0][..., ::-1]
    mean = (a[0] + b[0])[:h, :w] / 2
    var = (np.exp(a[1]) + np.exp(b[1]))[:h, :w] / 2
    return mean, np.sqrt(var)


LOCAL_LIMIT = 7  # lato della finestra del limite locale (RM)


def _local_ext(img: np.ndarray, op, k: int = LOCAL_LIMIT) -> np.ndarray:
    """Minimo/massimo locale k x k (separabile, solo numpy)."""
    r = k // 2
    p = np.pad(img, r, mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(p, k, axis=0)
    t = op.reduce(w, axis=-1)
    w = np.lib.stride_tricks.sliding_window_view(t, k, axis=1)
    return op.reduce(w, axis=-1)


def _box_mean(img: np.ndarray, k: int = 3) -> np.ndarray:
    """Media locale k x k (solo numpy)."""
    r = k // 2
    p = np.pad(img, r, mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(p, (k, k))
    return w.mean(axis=(-1, -2))


DARK_LEVEL = 0.03  # frazione del 99,5° percentile sotto cui una zona è "aria"/fondo scuro


def adaptive_strength(x: np.ndarray, d: np.ndarray, valid: np.ndarray, stride, smax: float,
                      smin_ratio: float = 1 / 3, t0: float = 3.0, t1: float = 10.0) -> np.ndarray:
    """Forza per pixel che preserva il dettaglio: piena (smax) nelle zone piatte, ridotta fino a
    smax*smin_ratio sulle strutture. La struttura si riconosce confrontando il gradiente
    dell'immagine filtrata con il gradiente del rumore tolto (x - d), misurati allo stesso modo:
    così la soglia non dipende da quanto il rumore è correlato o l'immagine interpolata."""
    from scipy.ndimage import gaussian_filter, sobel

    s = max(_steps(stride)) * 0.5
    ds = gaussian_filter(d, s)
    r = gaussian_filter(x - d, s)
    g = np.hypot(sobel(ds, 0), sobel(ds, 1))
    gr = np.hypot(sobel(r, 0), sobel(r, 1))
    gn = float(np.median(gr[valid] if valid.sum() > 1000 else gr)) + 1e-8
    z = gaussian_filter(np.clip((g / gn - t0) / (t1 - t0), 0, 1), 1.0)
    return (smax - smax * (1 - smin_ratio) * z).astype(np.float32)


def net2_denoise(slices: np.ndarray, modality: str, stride=1,
                 strength: Optional[float] = None,
                 adaptive: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """slices: (3, H, W) in unità native (HU o intensità RM), slice centrale = quella da filtrare.

    stride: passo del pixel shuffle, intero o (verticale, orizzontale).
    adaptive: forza per zona, `strength` nelle zone piatte e un terzo sulle strutture
    (RM: modello "dettaglio"; TC: modello TC, sperimentale).
    Restituisce (immagine filtrata, incertezza) nelle stesse unità.
    """
    if strength is None:
        strength = STRENGTH[modality]
    slices = np.asarray(slices, np.float32)
    img = slices[1]
    sess = _session(DETAIL_MODEL if (adaptive and modality == "MR" and DETAIL_AVAILABLE) else modality)
    if modality == "CT":
        valid = img > -1500                       # fuori dal cerchio di ricostruzione
        x3 = np.clip(slices, -1024, 3071) / 1000.0
        m, u = _run(sess, x3)
        x = x3[1]
        if adaptive:  # TC "preserva il dettaglio": forza piena solo nelle zone piatte
            m = x + adaptive_strength(x, m, valid, 1, strength) * (m - x)
        else:
            m = x + strength * (m - x)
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
        ms.append(b + (1.0 if adaptive else strength) * (m - b)); us.append(u)
    out = pd_merge(ms, stride, shape, x3[1])
    if adaptive:
        x = x3[1]
        out = x + adaptive_strength(x, out, valid, stride, strength) * (out - x)
    # La rete ha imparato da coppie 3T che l'aria ha un fondo di rumore positivo (Rician): su
    # apparecchi che azzerano quasi il fondo (es. Philips, soprattutto con soppressione del
    # grasso) accenderebbe un alone grigio fuori dal corpo, più forte con "preserva il
    # dettaglio" che nelle zone piatte usa la forza piena. Il risultato resta quindi entro il
    # minimo e il massimo locali (7x7) dell'immagine originale.
    # Nelle zone scure (fondo, aria a ridosso della cute) la rete può solo abbassare il valore
    # verso la media locale dell'originale, mai accendere segnale.
    x = x3[1]
    out = np.clip(out, _local_ext(x, np.minimum), _local_ext(x, np.maximum))
    m3 = _box_mean(x, 3)
    out = np.where(m3 < DARK_LEVEL, np.minimum(out, np.maximum(m3, 0)), out)
    out = out * scale
    unc = pd_merge(us, stride, shape, np.zeros_like(x3[1])) * scale
    return np.where(valid, out, img).astype(np.float32), np.where(valid, unc, 0).astype(np.float32)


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



# ------------------------------------------------------------ mappa di incertezza
# La rete calcola l'incertezza insieme all'immagine; il viewport la ritrova a partire
# dall'immagine elaborata (impronta dei valori), perché l'elaborazione non conosce la finestra.
_OVERLAYS: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_OV_LOCK = threading.Lock()
MAX_OVERLAYS = 256  # come la cache delle slice elaborate


def _fingerprint(img: np.ndarray) -> tuple:
    sample = np.ascontiguousarray(img[::7, ::7], np.float32)
    return img.shape, hash(sample.tobytes())


def overlay_for(img: np.ndarray) -> Optional[np.ndarray]:
    """Mappa 0..1 dell'incertezza per un'immagine prodotta dalla rete v2 (se in memoria)."""
    with _OV_LOCK:
        m = _OVERLAYS.get(_fingerprint(img))
    return None if m is None else m.astype(np.float32) / 255.0


_AXIS_STRIDES: dict = {}


def _mr_strides(series, shape, stride):
    """RM: passo per asse dalla matrice acquisita (ricostruzioni ingrandite in modo diverso sui due assi)."""
    key = (id(series), tuple(shape))
    if key not in _AXIS_STRIDES:
        try:
            _AXIS_STRIDES[key] = choose_axis_strides(series, shape)
        except Exception:
            _AXIS_STRIDES[key] = (stride, stride)
    return _AXIS_STRIDES[key]


def run_step(img, series, stride, strength, keep_overlay=False, adaptive=False):
    mod = (getattr(series, "modality", "") or "").upper()
    if mod not in MODELS or not AVAILABLE.get(mod) or img.ndim != 2:
        return img
    if mod == "MR":
        stride = _mr_strides(series, img.shape, stride)
    out, unc = net2_denoise(np.stack([img] * 3), mod, stride, strength, adaptive=adaptive)
    if keep_overlay:
        valid = img > -500 if mod == "CT" else img > img.min()  # TC: solo il corpo
        m = (overlay_from_uncertainty(unc, valid, mod) * 255).astype(np.uint8)
        with _OV_LOCK:
            _OVERLAYS[_fingerprint(out)] = m
            while len(_OVERLAYS) > MAX_OVERLAYS:
                _OVERLAYS.popitem(last=False)
    return out


if any(AVAILABLE.values()):
    from .pipeline import CAT_NOISE, ProcessingStep, Strength, register_step  # noqa: E402

    _mods = tuple(m for m in MODELS if AVAILABLE[m])
    _strength = Strength(0.1, 1.0, STRENGTH["CT"], 0.1, label="Intensità",
                         defaults={m: STRENGTH[m] for m in MODELS})
    _tip = ("Rete addestrata su TC vere a dose piena e bassa dose (Mayo LDCT) e su RM\n"
            "pubbliche di molti distretti e su ripetizioni reali (M4Raw, TSE 3T OpenNeuro). Nei test toglie più rumore di BM3D senza macchie false.\n"
            "Intensità: quanto del risultato mescolare all'originale (consigliata 1,0 in TC,\n"
            "0,6 in RM: oltre, in RM i dettagli di 1-2 pixel si attenuano). Sperimentale.")
    register_step(ProcessingStep(
        key="rete_v2", label="Rete neurale v2", short="Rete v2",
        category=CAT_NOISE, order=51, group="rumore", modalities=_mods, experimental=True,
        strength=_strength, tooltip=_tip,
        run=lambda img, series, stride, strength: run_step(img, series, stride, strength),
    ))
    register_step(ProcessingStep(
        key="rete_v2_incertezza", label="Rete neurale v2 + mappa di incertezza", short="Rete v2 + incertezza",
        category=CAT_NOISE, order=52, group="rumore", modalities=_mods, experimental=True,
        strength=_strength,
        tooltip=_tip + "\nIn rosso le zone dove la rete stima di poter sbagliare di più:\n"
                       "lì conviene guardare l'immagine originale.",
        run=lambda img, series, stride, strength: run_step(img, series, stride, strength, True),
    ))
    # RM: modello v2.6 "dettaglio"; TC (sperimentale): modello TC con la stessa forza per zona
    _det_mods = tuple(m for m in ("MR", "CT") if AVAILABLE[m] and (m != "MR" or DETAIL_AVAILABLE))
    if _det_mods:
        register_step(ProcessingStep(
            key="rete_v2_dettaglio", label="Rete neurale v2, preserva il dettaglio", short="Rete v2 dettaglio",
            category=CAT_NOISE, order=53, group="rumore", modalities=_det_mods, experimental=True,
            strength=Strength(0.3, 1.0, 0.9, 0.1, label="Intensità", defaults={"MR": 0.9, "CT": 1.0}),
            tooltip="Forza diversa per zona decisa analizzando l'immagine: piena nelle zone piatte\n"
                    "(dove c'è solo rumore), un terzo sui contorni e sulle strutture fini, che così\n"
                    "non vengono smussate. Intensità = forza nelle zone piatte.\n"
                    "RM: rete v2.6 addestrata a non smussare. TC: rete v2 TC (prova sperimentale).",
            run=lambda img, series, stride, strength: run_step(img, series, stride, strength, adaptive=True),
        ))
else:  # pragma: no cover
    print(f"Rete v2 non disponibile: {_IMPORT_ERROR or 'modelli mancanti'}")
