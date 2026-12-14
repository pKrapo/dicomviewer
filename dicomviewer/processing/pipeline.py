"""Catena di elaborazioni combinabili, scelte dal pannello "Elaborazioni".

Ogni elaborazione è un `ProcessingStep` registrato con `register_step`, ad esempio
nel modulo di una nuova rete:

    from dicomviewer.processing.pipeline import ProcessingStep, Strength, register_step

    register_step(ProcessingStep(
        key="movimento",                       # identificativo stabile
        label="Correzione del movimento",
        category=CAT_ARTIFACTS,                # titolo del riquadro nel pannello
        order=15,                              # posizione nella catena
        modalities=("MR",),                    # None = tutte le modalità
        run=lambda img, series, stride, strength: correggi(img),
    ))

Il pannello mostra automaticamente la nuova voce. L'ordine di applicazione non
dipende dall'ordine dei clic ma da `order`: prima le correzioni degli artefatti,
poi la riduzione del rumore, poi la nitidezza. Le voci con lo stesso `group` si escludono a vicenda
(due denoiser in fila non hanno senso).

Il risultato di ogni combinazione è un `CachedFilter`: slice in cache e slice
vicine calcolate in anticipo in background, come per i singoli filtri.
Se una combinazione condivide l'inizio con un'altra già calcolata (es. Gibbs e poi
Gibbs + BM3D), il risultato intermedio già in cache viene riusato.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from . import available_filters
from .cache import CachedFilter, choose_stride

CAT_ARTIFACTS = "Correzione artefatti"
CAT_NOISE = "Riduzione del rumore"
CAT_SHARP = "Nitidezza"
CAT_OTHER = "Altro"
CATEGORIES = [CAT_ARTIFACTS, CAT_NOISE, CAT_SHARP, CAT_OTHER]


@dataclass(frozen=True)
class Strength:
    """Cursore di forza: valori da `minimum` a `maximum` a passi di `step`."""

    minimum: float
    maximum: float
    default: float
    step: float = 0.1
    label: str = "Forza"
    # limite per modalità (es. TC: BM3D oltre 0,6 cancella i dettagli piccoli)
    caps: dict = field(default_factory=dict)
    # valore iniziale per modalità (es. rete v2: 1,0 in TC, 0,6 in RM)
    defaults: dict = field(default_factory=dict)

    def default_for(self, modality: str) -> float:
        return self.defaults.get((modality or "").upper(), self.default)

    def maximum_for(self, modality: str) -> float:
        return min(self.maximum, self.caps.get((modality or "").upper(), self.maximum))


@dataclass(frozen=True)
class ProcessingStep:
    key: str
    label: str
    run: Callable  # run(img, series, stride, strength) -> img (stessa forma, float32)
    category: str = CAT_OTHER
    order: int = 50
    group: Optional[str] = None
    modalities: Optional[tuple] = None
    strength: Optional[Strength] = None
    short: str = ""        # nome breve per la scritta sull'immagine
    tooltip: str = ""
    experimental: bool = False
    only_if_alone: bool = False  # nascosto se ci sono altre elaborazioni (filtro demo)

    def applies_to(self, series) -> bool:
        if self.modalities is None or series is None:
            return True
        return (getattr(series, "modality", "") or "").upper() in self.modalities

    def modality_note(self) -> str:
        if self.modalities is None:
            return ""
        names = {"MR": "RM", "CT": "TC"}
        return "solo " + "/".join(names.get(m, m) for m in self.modalities)


_STEPS: dict[str, ProcessingStep] = {}


def register_step(step: ProcessingStep) -> None:
    _STEPS.setdefault(step.key, step)


def available_steps() -> list[ProcessingStep]:
    """Elaborazioni registrate, più i vecchi `ImageFilter` registrati con `register_filter`."""
    steps = dict(_STEPS)
    for f in available_filters():
        key = "filtro:" + f.name
        if key not in steps:
            steps[key] = ProcessingStep(
                key=key, label=f.name, category=CAT_OTHER, order=60,
                run=lambda img, series, stride, strength, f=f: f.apply(img, series, _index_of(series, img)),
            )
    if any(not s.only_if_alone for s in steps.values()):
        steps = {k: s for k, s in steps.items() if not s.only_if_alone}
    return sorted(steps.values(), key=lambda s: (CATEGORIES.index(s.category)
                                                 if s.category in CATEGORIES else 99, s.order, s.label))


def get_step(key: str) -> Optional[ProcessingStep]:
    return next((s for s in available_steps() if s.key == key), None)


def _index_of(series, img) -> int:  # i vecchi filtri ricevono l'indice; qui non serve
    return getattr(_CURRENT, "index", 0)


_CURRENT = threading.local()


# ------------------------------------------------------------ configurazione
Config = tuple  # ((chiave, forza), ...) già ordinata


def normalize(choices: Sequence[tuple[str, float]]) -> Config:
    """Ordina le scelte nell'ordine di applicazione e toglie i doppioni di gruppo."""
    out, groups = [], set()
    items = [(get_step(k), float(v)) for k, v in choices]
    items = [(s, v) for s, v in items if s is not None]
    items.sort(key=lambda sv: (sv[0].order, sv[0].key))
    for s, v in items:
        if s.group:
            if s.group in groups:
                continue
            groups.add(s.group)
        out.append((s.key, round(v, 3) if s.strength else 0.0))
    return tuple(out)


def _fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def describe(config: Config, series=None) -> str:
    """Testo breve, es. "Gibbs → BM3D 0,5"; vuoto se nulla si applica alla serie."""
    parts = []
    for key, v in config:
        s = get_step(key)
        if s is None or not s.applies_to(series):
            continue
        name = s.short or s.label
        if s.strength:
            if series is not None:
                v = min(v, s.strength.maximum_for(getattr(series, "modality", "")))
            name += f" {_fmt(v)}"
        parts.append(name)
    return " → ".join(parts)


# -------------------------------------------------------------------- filtro
class PipelineFilter(CachedFilter):
    def __init__(self, config: Config):
        super().__init__(describe(config) or "Nessuna elaborazione")
        self.config = config

    def applicable(self, series) -> list:
        out = []
        for key, v in self.config:
            s = get_step(key)
            if s is not None and s.applies_to(series):
                out.append((s, v))
        return out

    def peek(self, series, index) -> Optional[np.ndarray]:
        with self._lock:
            return self._cache.get(self._key(series, index))

    def filter_image(self, img, series, stride):  # pragma: no cover - usato da _compute
        return self._run(img, series, stride, self.applicable(series))

    @staticmethod
    def _run(img, series, stride, steps):
        out = np.asarray(img, np.float32)
        for s, v in steps:
            out = np.asarray(s.run(out, series, stride, v), np.float32)
        return out

    def _compute(self, series, index):
        steps = self.applicable(series)
        start, img = 0, None
        # riusa il risultato intermedio di una combinazione che inizia allo stesso modo
        for n in range(len(self.config) - 1, 0, -1):
            prev = _FILTERS.get(self.config[:n])
            if prev is not None:
                img = prev.peek(series, index)
                if img is not None:
                    start = len(prev.applicable(series))
                    break
        if img is None:
            img = series.pixels(index)
        sid = id(series)
        if sid not in self._strides:
            self._strides[sid] = choose_stride(series, img.shape)
        _CURRENT.index = index
        return self._run(img, series, self._strides[sid], steps[start:])

    def apply(self, image, series, index):
        if series is None or not self.applicable(series):
            return image
        return super().apply(image, series, index)


MAX_PIPELINES = 4  # combinazioni tenute in memoria (ognuna con la sua cache)
_FILTERS: "OrderedDict[Config, PipelineFilter]" = OrderedDict()
_FILTERS_LOCK = threading.Lock()


def pipeline_filter(config: Config) -> Optional[PipelineFilter]:
    """Filtro (con cache) per una combinazione; None se la combinazione è vuota."""
    config = normalize(config)
    if not config:
        return None
    with _FILTERS_LOCK:
        f = _FILTERS.get(config)
        if f is None:
            f = _FILTERS[config] = PipelineFilter(config)
        _FILTERS.move_to_end(config)
        while len(_FILTERS) > MAX_PIPELINES:
            _FILTERS.popitem(last=False)
        return f
