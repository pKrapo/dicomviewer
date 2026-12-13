"""Sincronizzazione dello scorrimento tra finestre sullo stesso piano.

Regole:
* due serie sono "compatibili" se le normali dei loro piani sono parallele
  (stesso orientamento: assiale con assiale, coronale con coronale, ...);
* se condividono il FrameOfReferenceUID (stesso esame / stesso lettino) la
  sincronizzazione è *assoluta*: si va alla slice più vicina alla stessa
  posizione in mm;
* altrimenti (es. confronto con un esame precedente) la sincronizzazione è
  *relativa*: lo spostamento in mm della finestra attiva viene applicato alle
  altre a partire dalla loro posizione corrente;
* se mancano le informazioni geometriche si sincronizza per indice relativo.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from .series import Series

PARALLEL_TOL = 0.98  # |cos| fra le normali (≈ 11°)


def same_plane(a: Series, b: Series) -> bool:
    na, nb = a.normal, b.normal
    if na is None or nb is None:
        return a.plane == b.plane
    return abs(float(np.dot(na, nb))) >= PARALLEL_TOL


def _positions_along(series: Series, normal: np.ndarray) -> Optional[np.ndarray]:
    if any(i.position is None for i in series.instances):
        return None
    return np.array([float(np.dot(i.position, normal)) for i in series.instances])


def nearest_index(positions: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(positions - target)))


class SyncManager:
    def __init__(self):
        self.enabled = True

    def propagate(self, source, viewports: Iterable) -> None:
        """Allinea le altre finestre alla finestra `source` appena scrollata."""
        if not self.enabled or not source.linked or source.series is None:
            return
        src: Series = source.series
        n = src.normal
        src_pos = _positions_along(src, n) if n is not None else None
        old_position = float(src_pos[source.prev_index]) if src_pos is not None else None
        for vp in viewports:
            if vp is source or not vp.linked or vp.series is None:
                continue
            dst: Series = vp.series
            if not same_plane(src, dst):
                continue
            dst_pos = _positions_along(dst, n) if n is not None else None
            if src_pos is not None and dst_pos is not None:
                target = float(src_pos[source.index])
                same_for = (src.frame_of_reference_uid
                            and src.frame_of_reference_uid == dst.frame_of_reference_uid)
                if not same_for and old_position is not None:
                    # relativo: sposta della stessa distanza
                    base = vp.sync_pos if vp.sync_pos is not None else float(dst_pos[vp.index])
                    target = base + (target - old_position)
                    vp.sync_pos = target
                vp.set_index(nearest_index(dst_pos, target))
            else:
                # Nessuna geometria: indice proporzionale
                if len(src) > 1 and len(dst) > 1:
                    frac = source.index / (len(src) - 1)
                    vp.set_index(int(round(frac * (len(dst) - 1))))
