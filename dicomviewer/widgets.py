"""Piccoli widget riutilizzabili: selettore di layout, finestra W/L, zoom."""
from __future__ import annotations

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget)

MAX_ROWS = MAX_COLS = 4


class LayoutPicker(QWidget):
    """Griglia 4×4: passando col mouse si evidenzia righe×colonne, il clic sceglie."""

    chosen = Signal(int, int)

    CELL = 26
    GAP = 4

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.hover = (0, 0)
        self.current = (1, 1)
        side = MAX_COLS * (self.CELL + self.GAP) + self.GAP
        self.setFixedSize(QSize(side, side + 22))

    def _cell_at(self, pos: QPoint):
        c = int((pos.x() - self.GAP) // (self.CELL + self.GAP)) + 1
        r = int((pos.y() - self.GAP) // (self.CELL + self.GAP)) + 1
        if 1 <= r <= MAX_ROWS and 1 <= c <= MAX_COLS:
            return r, c
        return 0, 0

    def mouseMoveEvent(self, e):
        self.hover = self._cell_at(e.position().toPoint())
        self.update()

    def leaveEvent(self, e):
        self.hover = (0, 0)
        self.update()

    def mouseReleaseEvent(self, e):
        r, c = self._cell_at(e.position().toPoint())
        if r:
            self.current = (r, c)
            self.chosen.emit(r, c)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(40, 40, 40))
        hr, hc = self.hover if self.hover[0] else self.current
        for r in range(1, MAX_ROWS + 1):
            for c in range(1, MAX_COLS + 1):
                x = self.GAP + (c - 1) * (self.CELL + self.GAP)
                y = self.GAP + (r - 1) * (self.CELL + self.GAP)
                on = r <= hr and c <= hc
                p.setBrush(QColor(217, 164, 0) if on else QColor(70, 70, 70))
                p.setPen(QPen(QColor(110, 110, 110), 1))
                p.drawRect(QRectF(x, y, self.CELL, self.CELL))
        p.setPen(QColor(230, 230, 230))
        side = MAX_COLS * (self.CELL + self.GAP) + self.GAP
        p.drawText(QRectF(0, side, self.width(), 20), Qt.AlignmentFlag.AlignCenter,
                   f"{hr} × {hc}")
        p.end()


class WindowValuesDialog(QDialog):
    """Inserimento manuale di livello (centro) e ampiezza della finestra."""

    def __init__(self, center: float, width: float, unit: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Valori della finestra")
        form = QFormLayout()
        self.level = QDoubleSpinBox()
        self.level.setRange(-100000, 100000)
        self.level.setDecimals(0)
        self.level.setValue(center)
        self.level.setSuffix(f" {unit}" if unit else "")
        self.width = QDoubleSpinBox()
        self.width.setRange(1, 200000)
        self.width.setDecimals(0)
        self.width.setValue(width)
        self.width.setSuffix(f" {unit}" if unit else "")
        form.addRow("Livello (L, centro):", self.level)
        form.addRow("Ampiezza (W):", self.width)
        lo, hi = center - width / 2, center + width / 2
        self.range_label = QLabel(f"Intervallo visualizzato: {lo:.0f} … {hi:.0f}")
        self.range_label.setStyleSheet("color:#999;")
        self.level.valueChanged.connect(self._range)
        self.width.valueChanged.connect(self._range)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.range_label)
        lay.addWidget(bb)
        self.width.setFocus()
        self.width.selectAll()

    def _range(self):
        c, w = self.level.value(), self.width.value()
        self.range_label.setText(f"Intervallo visualizzato: {c - w / 2:.0f} … {c + w / 2:.0f}")

    def values(self) -> tuple[float, float]:
        return self.level.value(), self.width.value()


def ask_window(parent, center: float, width: float, unit: str = "", at=None):
    """Mostra il dialogo; restituisce (centro, ampiezza) oppure None."""
    dlg = WindowValuesDialog(center, width, unit, parent)
    if at is not None:
        dlg.adjustSize()
        dlg.move(at)
    return dlg.values() if dlg.exec() else None


class ZoomDialog(QDialog):
    """Inserimento manuale dello zoom (come per i valori della finestra)."""

    PRESETS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)

    def __init__(self, zoom: float, lo: float = 0.1, hi: float = 40.0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Zoom")
        self.fit = False
        form = QFormLayout()
        self.zoom = QDoubleSpinBox()
        self.zoom.setRange(lo, hi)
        self.zoom.setDecimals(2)
        self.zoom.setSingleStep(0.25)
        self.zoom.setSuffix(" x")
        self.zoom.setValue(zoom)
        form.addRow("Zoom:", self.zoom)
        quick = QHBoxLayout()
        quick.setSpacing(4)
        for z in self.PRESETS:
            if not lo <= z <= hi:
                continue
            b = QPushButton(f"{z:g}x")
            b.setAutoDefault(False)
            b.setMinimumWidth(40)
            b.clicked.connect(lambda _=False, z=z: (self.zoom.setValue(z), self.accept()))
            quick.addWidget(b)
        b_fit = QPushButton("Adatta")
        b_fit.setToolTip("Adatta l'immagine alla finestra e la centra")
        b_fit.setAutoDefault(False)
        b_fit.clicked.connect(self._fit)
        quick.addWidget(b_fit)
        hint = QLabel("1x = immagine adattata alla finestra")
        hint.setStyleSheet("color:#999;")
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(quick)
        lay.addWidget(hint)
        lay.addWidget(bb)
        self.zoom.setFocus()
        self.zoom.selectAll()

    def _fit(self):
        self.fit = True
        self.accept()

    def value(self):
        return "fit" if self.fit else self.zoom.value()


def ask_zoom(parent, zoom: float, lo: float = 0.1, hi: float = 40.0, at=None):
    """Mostra il dialogo; restituisce lo zoom scelto, "fit" (adatta) oppure None."""
    dlg = ZoomDialog(zoom, lo, hi, parent)
    if at is not None:
        dlg.adjustSize()
        dlg.move(at)
    return dlg.value() if dlg.exec() else None
