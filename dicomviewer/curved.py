"""MPR curva: ricostruzione lungo una linea tracciata su una vista dell'MPR.

Si clicca una serie di punti su una vista (per esempio l'arcata dentaria su un'assiale);
la curva passante per i punti viene "srotolata": in orizzontale la lunghezza lungo la curva,
in verticale la direzione perpendicolare alla vista su cui è stata tracciata.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QVBoxLayout, QWidget)

from .volume import Volume


# ------------------------------------------------------------------ geometria
def spline(points: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Curva Catmull-Rom (centripeta) per i punti (N, 3), ricampionata ogni `step` mm.

    Restituisce (punti (M, 3), tangenti unitarie (M, 3))."""
    P = np.asarray(points, np.float64)
    keep = [0]
    for i in range(1, len(P)):  # toglie i punti doppi (doppio clic)
        if np.linalg.norm(P[i] - P[keep[-1]]) > 1e-6:
            keep.append(i)
    P = P[keep]
    if len(P) < 2:
        raise ValueError("servono almeno due punti distinti")
    # curva densa
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    dense = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]

        def tj(ti, a, b):
            return ti + max(np.linalg.norm(b - a), 1e-6) ** 0.5

        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        n = max(8, int(np.linalg.norm(p2 - p1) / max(step, 1e-3) * 4))
        for t in np.linspace(t1, t2, n, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            dense.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    dense.append(P[-1])
    D = np.array(dense)
    seg = np.linalg.norm(np.diff(D, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    length = s[-1]
    m = max(2, int(length / step) + 1)
    si = np.linspace(0, length, m)
    pts = np.stack([np.interp(si, s, D[:, k]) for k in range(3)], axis=1)
    tan = np.gradient(pts, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    return pts, tan


def depth_direction(normal: np.ndarray) -> np.ndarray:
    """Direzione delle righe dell'immagine curva: la normale della vista, orientata in modo
    che in alto ci sia il lato craniale (LPS: +z = superiore) quando possibile."""
    n = np.asarray(normal, np.float64)
    n = n / np.linalg.norm(n)
    if abs(n[2]) > 0.3:
        return n if n[2] < 0 else -n
    return n


def curved_reformat(volume: Volume, points: np.ndarray, normal: np.ndarray, pixel: float,
                    offset: float = 0.0, thickness: float = 0.0,
                    mode: str = "avg") -> tuple[np.ndarray, float]:
    """Immagine curva (righe = profondità lungo `normal`, colonne = lunghezza lungo la curva).

    offset: spostamento della curva (mm) di lato, nel piano su cui è stata tracciata.
    thickness: spessore (mm) combinato con media/MIP/MinIP di curve parallele.
    Restituisce (immagine, profondità della prima riga in mm rispetto alla curva)."""
    pts, tan = spline(points, pixel)
    d = depth_direction(normal)
    side = np.cross(d, tan)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    # estensione del volume lungo la profondità
    ref = float(np.mean(pts @ d))
    proj = volume.corners() @ d - ref
    lo, hi = float(proj.min()), float(proj.max())
    h = max(2, int(math.ceil((hi - lo) / pixel)))
    depths = lo + (np.arange(h) + 0.5) * pixel
    if thickness <= 0:
        offs = [offset]
    else:
        k = int(np.clip(np.ceil(thickness / max(volume.min_spacing, 0.1)), 2, 32))
        k += 1 - k % 2
        offs = list(offset + np.linspace(-thickness / 2, thickness / 2, k))
    imgs = []
    for o in offs:
        base = pts + o * side                                   # (W, 3)
        grid = base[None, :, :] + depths[:, None, None] * d[None, None, :]
        imgs.append(volume.sample(grid))
    if len(imgs) == 1:
        img = imgs[0]
    else:
        st = np.stack(imgs)
        img = st.max(0) if mode == "mip" else st.min(0) if mode == "minip" else st.mean(0)
    return np.asarray(img, np.float32), lo


# ------------------------------------------------------------------ finestra
class _CurvedImage(QWidget):
    """Mostra l'immagine curva; trascinamento = finestra W/L, rotella = spostamento."""

    windowDragged = Signal(float, float)
    offsetStep = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 200)
        self.img: Optional[np.ndarray] = None
        self.pixel = 1.0
        self.center, self.width_ = 0.0, 1.0
        self.invert = False
        self.text: list[str] = []
        self._drag = None
        self._buf = None

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.GlobalColor.black)
        if self.img is not None:
            lo = self.center - self.width_ / 2
            buf = np.clip((self.img - lo) * (255.0 / self.width_), 0, 255).astype(np.uint8)
            if self.invert:
                buf = 255 - buf
            self._buf = np.ascontiguousarray(buf)
            h, w = self._buf.shape
            q = QImage(self._buf.data, w, h, w, QImage.Format.Format_Grayscale8)
            s = min(self.width() / w, self.height() / h)
            r = QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(r, q)
        p.setPen(QColor(230, 230, 230))
        p.drawText(self.rect().adjusted(8, 6, -8, -6),
                   Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
                   "\n".join(self.text + [f"W: {self.width_:.0f}  L: {self.center:.0f}"]))
        p.end()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag = (e.position(), self.center, self.width_)

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        start, c0, w0 = self._drag
        d = e.position() - start
        scale = max(w0, 1.0) / 300.0
        self.windowDragged.emit(c0 - d.y() * scale, max(1.0, w0 + d.x() * scale))

    def mouseReleaseEvent(self, e):
        self._drag = None

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120
        if steps:
            self.offsetStep.emit(1 if steps > 0 else -1)


class CurvedMPRWindow(QWidget):
    """Finestra con la ricostruzione curva di un MPR (una per curva tracciata)."""

    def __init__(self, mpr, points: np.ndarray, normal: np.ndarray, plane_name: str):
        super().__init__(mpr, Qt.WindowType.Window)
        self.mpr = mpr
        self.points = np.asarray(points, np.float64)
        self.normal = np.asarray(normal, np.float64)
        vol = mpr.volume
        self.pixel = max(vol.min_spacing, 0.2)
        s = vol.series
        self.setWindowTitle(f"MPR curva — {s.description or 'serie'} (tracciata su {plane_name})")
        self.resize(1000, 560)

        self.view = _CurvedImage()
        self.view.windowDragged.connect(lambda c, w: mpr.set_window(c, w))
        self.view.offsetStep.connect(lambda k: self.offset.setValue(
            self.offset.value() + k * self.offset.singleStep()))
        self.offset = QDoubleSpinBox()
        self.offset.setRange(-100, 100)
        self.offset.setSingleStep(round(max(vol.min_spacing, 0.25), 2))
        self.offset.setSuffix(" mm")
        self.offset.setToolTip("Sposta la curva di lato (anche con la rotella sull'immagine)")
        self.thick = QDoubleSpinBox()
        self.thick.setRange(0, 50)
        self.thick.setSingleStep(1)
        self.thick.setSuffix(" mm")
        self.thick.setToolTip("Spessore: combina più curve parallele (come lo slab dell'MPR)")
        self.mode = QComboBox()
        self.mode.addItems(["Media", "MIP", "MinIP"])
        save = QPushButton("Salva immagine…")
        save.clicked.connect(self.save_image)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Spostamento:"))
        bar.addWidget(self.offset)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Spessore:"))
        bar.addWidget(self.thick)
        bar.addWidget(self.mode)
        bar.addStretch(1)
        bar.addWidget(save)
        hint = QLabel("Trascina col tasto sinistro per la finestra W/L, rotella per spostare la "
                      "curva. Solo visualizzazione.")
        hint.setStyleSheet("color:#999;")
        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.view, 1)
        lay.addWidget(hint)
        for w in (self.offset, self.thick):
            w.valueChanged.connect(self.recompute)
        self.mode.currentIndexChanged.connect(self.recompute)
        self.recompute()

    def recompute(self):
        img, _ = curved_reformat(self.mpr.volume, self.points, self.normal, self.pixel,
                                 self.offset.value(), self.thick.value(),
                                 ["avg", "mip", "minip"][self.mode.currentIndex()])
        if self.mpr.volume.series.photometric == "MONOCHROME1":
            img = img.max() + img.min() - img
        self.view.img = img
        length = (img.shape[1] - 1) * self.pixel
        self.view.text = [f"Lunghezza curva: {length:.0f} mm",
                          f"Spostamento: {self.offset.value():+.1f} mm"]
        self.sync_window()

    def sync_window(self):
        self.view.center, self.view.width_ = self.mpr.wl_center, self.mpr.wl_width
        self.view.invert = self.mpr.invert
        self.view.update()

    def save_image(self):
        from .dialogs import default_folder, remember_folder
        from .export import save_image

        path, _ = QFileDialog.getSaveFileName(
            self, "Salva immagine curva", os.path.join(default_folder(), "mpr_curva.png"),
            "Immagini (*.png *.jpg *.tif *.bmp)")
        if not path:
            return
        v = self.view
        lo = v.center - v.width_ / 2
        buf = np.clip((v.img - lo) * (255.0 / v.width_), 0, 255).astype(np.uint8)
        if v.invert:
            buf = 255 - buf
        try:
            save_image(buf, path)
            remember_folder(os.path.dirname(path))
        except Exception as exc:
            QMessageBox.warning(self, "Salva immagine", f"Impossibile salvare: {exc}")
