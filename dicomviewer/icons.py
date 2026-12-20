"""Icone della barra degli strumenti e dei menu, disegnate con QPainter.

Disegnate al volo (nessun file immagine da includere nel pacchetto), in grigio chiaro
con dettagli gialli come il resto dell'interfaccia scura.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

FG = QColor(225, 225, 225)
ACCENT = QColor(255, 196, 0)
DARK = QColor(40, 40, 40)
SIZE = 64  # le icone si disegnano su 64×64 e Qt le riduce


def _pen(p: QPainter, color=FG, width=4.5):
    pen = QPen(color, width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)


def _arrow_head(p: QPainter, tip: QPointF, angle_deg: float, size=11.0, color=FG):
    """Punta di freccia piena con la punta in `tip`, rivolta verso `angle_deg` (0 = destra)."""
    a = math.radians(angle_deg)
    back = QPointF(tip.x() - size * math.cos(a), tip.y() - size * math.sin(a))
    nx, ny = -math.sin(a) * size * 0.6, math.cos(a) * size * 0.6
    path = QPainterPath(tip)
    path.lineTo(back.x() + nx, back.y() + ny)
    path.lineTo(back.x() - nx, back.y() - ny)
    path.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)
    p.drawPath(path)


def _arc_arrow(p: QPainter, rect: QRectF, start: float, span: float, color=FG, width=4.5):
    """Arco (gradi Qt, antiorari) con la punta di freccia alla fine."""
    _pen(p, color, width)
    p.drawArc(rect, int(start * 16), int(span * 16))
    end = math.radians(start + span)
    c = rect.center()
    rx, ry = rect.width() / 2, rect.height() / 2
    sgn = 1 if span > 0 else -1
    # tangente nel verso di percorrenza (y dello schermo verso il basso)
    dx, dy = -math.sin(end) * sgn, -math.cos(end) * sgn
    tip = QPointF(c.x() + rx * math.cos(end) + dx * 9, c.y() - ry * math.sin(end) + dy * 9)
    _arrow_head(p, tip, math.degrees(math.atan2(dy, dx)), 16, color)


# ------------------------------------------------------------------ disegni
def _folder(p):
    _pen(p)
    path = QPainterPath(QPointF(6, 18))
    path.lineTo(24, 18)
    path.lineTo(29, 24)
    path.lineTo(58, 24)
    path.lineTo(58, 52)
    path.lineTo(6, 52)
    path.closeSubpath()
    p.drawPath(path)
    p.setBrush(QColor(255, 196, 0, 90))
    _pen(p, ACCENT, 4)
    p.drawLine(QPointF(6, 32), QPointF(58, 32))


def _disc(p):
    _pen(p)
    p.drawEllipse(QPointF(32, 32), 25, 25)
    _pen(p, ACCENT, 4)
    p.drawEllipse(QPointF(32, 32), 7, 7)
    _pen(p, FG, 3)
    p.drawArc(QRectF(15, 15, 34, 34), 100 * 16, 70 * 16)


def _export(p):
    _pen(p)
    path = QPainterPath(QPointF(24, 22))
    path.lineTo(10, 22)
    path.lineTo(10, 56)
    path.lineTo(48, 56)
    path.lineTo(48, 42)
    p.drawPath(path)
    _pen(p, ACCENT)
    p.drawLine(QPointF(26, 40), QPointF(52, 14))
    _arrow_head(p, QPointF(56, 10), -45, 16, ACCENT)


def _image(p):
    _pen(p)
    p.drawRoundedRect(QRectF(7, 11, 50, 42), 5, 5)
    path = QPainterPath(QPointF(12, 48))
    path.lineTo(26, 30)
    path.lineTo(36, 41)
    path.lineTo(43, 34)
    path.lineTo(53, 48)
    p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(ACCENT)
    p.drawEllipse(QPointF(44, 22), 5, 5)


def _grid(rows, cols, filled=None):
    def draw(p):
        x0, y0, w, h, g = 8, 10, 48, 44, 4
        cw, ch = (w - g * (cols - 1)) / cols, (h - g * (rows - 1)) / rows
        for r in range(rows):
            for c in range(cols):
                rect = QRectF(x0 + c * (cw + g), y0 + r * (ch + g), cw, ch)
                on = filled is None or (r, c) in filled
                _pen(p, ACCENT if on and filled else FG, 3.5)
                if on and filled:
                    p.setBrush(QColor(255, 196, 0, 110))
                p.drawRoundedRect(rect, 3, 3)
    return draw


def _contrast(p):
    _pen(p)
    p.drawEllipse(QPointF(32, 32), 24, 24)
    path = QPainterPath(QPointF(32, 8))
    path.arcTo(QRectF(8, 8, 48, 48), 90, -180)
    path.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(FG)
    p.drawPath(path)
    _pen(p, ACCENT, 3.5)
    p.drawLine(QPointF(32, 4), QPointF(32, 60))


def _pan(p):
    _pen(p)
    p.drawLine(QPointF(32, 12), QPointF(32, 52))
    p.drawLine(QPointF(12, 32), QPointF(52, 32))
    for tip, ang in ((QPointF(32, 4), -90), (QPointF(32, 60), 90),
                     (QPointF(4, 32), 180), (QPointF(60, 32), 0)):
        _arrow_head(p, tip, ang, 13)
    p.setBrush(ACCENT)
    p.drawEllipse(QPointF(32, 32), 5, 5)


def _zoom(p):
    _pen(p, FG, 5)
    p.drawEllipse(QPointF(26, 26), 17, 17)
    _pen(p, FG, 8)
    p.drawLine(QPointF(39, 39), QPointF(56, 56))
    _pen(p, ACCENT, 4)
    p.drawLine(QPointF(18, 26), QPointF(34, 26))
    p.drawLine(QPointF(26, 18), QPointF(26, 34))


def _scroll(p):
    for i, y in enumerate((40, 30, 20)):
        path = QPainterPath(QPointF(6, y))
        path.lineTo(22, y - 8)
        path.lineTo(44, y - 8)
        path.lineTo(28, y)
        path.closeSubpath()
        _pen(p, ACCENT if i == 1 else FG, 3.5)
        p.setBrush(DARK)
        p.drawPath(path)
    _pen(p, FG, 4)
    p.drawLine(QPointF(52, 18), QPointF(52, 50))
    _arrow_head(p, QPointF(52, 8), -90, 12)
    _arrow_head(p, QPointF(52, 60), 90, 12)


def _rotate(p):
    _arc_arrow(p, QRectF(10, 10, 44, 44), 120, -290)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(ACCENT)
    p.drawEllipse(QPointF(32, 32), 5, 5)


def _crosshair(p):
    _pen(p)
    p.drawEllipse(QPointF(32, 32), 17, 17)
    for a, b in (((32, 4), (32, 20)), ((32, 44), (32, 60)),
                 ((4, 32), (20, 32)), ((44, 32), (60, 32))):
        p.drawLine(QPointF(*a), QPointF(*b))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(ACCENT)
    p.drawEllipse(QPointF(32, 32), 5, 5)


def _link(p):
    p.translate(32, 32)
    p.rotate(-45)
    _pen(p, FG, 5)
    p.drawRoundedRect(QRectF(-27, -9, 30, 18), 9, 9)
    _pen(p, ACCENT, 5)
    p.drawRoundedRect(QRectF(-3, -9, 30, 18), 9, 9)


def _ref_lines(p):
    _pen(p)
    p.drawRect(QRectF(8, 8, 48, 48))
    _pen(p, ACCENT, 4)
    p.drawLine(QPointF(8, 24), QPointF(56, 40))
    _pen(p, QColor(120, 200, 255), 4)
    p.drawLine(QPointF(38, 8), QPointF(26, 56))


def _cube(p):
    _pen(p)
    top = [QPointF(32, 6), QPointF(56, 18), QPointF(32, 30), QPointF(8, 18)]
    path = QPainterPath(top[0])
    for q in top[1:]:
        path.lineTo(q)
    path.closeSubpath()
    p.setBrush(QColor(255, 196, 0, 90))
    _pen(p, ACCENT, 4)
    p.drawPath(path)
    _pen(p)
    p.drawLine(QPointF(8, 18), QPointF(8, 44))
    p.drawLine(QPointF(56, 18), QPointF(56, 44))
    p.drawLine(QPointF(32, 30), QPointF(32, 58))
    p.drawLine(QPointF(8, 44), QPointF(32, 58))
    p.drawLine(QPointF(56, 44), QPointF(32, 58))


def _reset(p):
    _arc_arrow(p, QRectF(11, 8, 42, 42), 30, 260)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(ACCENT)
    p.drawEllipse(QPointF(32, 29), 5, 5)


def _invert(p):
    _pen(p)
    p.drawRoundedRect(QRectF(8, 8, 48, 48), 6, 6)
    path = QPainterPath(QPointF(8, 56))
    path.lineTo(56, 8)
    path.lineTo(56, 50)
    path.quadTo(56, 56, 50, 56)
    path.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(FG)
    p.drawPath(path)
    _pen(p, ACCENT, 4)
    p.drawLine(QPointF(14, 20), QPointF(26, 20))
    _pen(p, DARK, 4)
    p.drawLine(QPointF(38, 44), QPointF(50, 44))
    p.drawLine(QPointF(44, 38), QPointF(44, 50))


def _info(p):
    _pen(p)
    p.drawEllipse(QPointF(32, 32), 25, 25)
    _pen(p, ACCENT, 6)
    p.drawLine(QPointF(32, 29), QPointF(32, 46))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(ACCENT)
    p.drawEllipse(QPointF(32, 19), 4, 4)


def _orientation(p):
    _pen(p, FG, 3.5)
    p.drawLine(QPointF(32, 6), QPointF(32, 58))
    left = QPainterPath(QPointF(26, 14))
    left.lineTo(26, 50)
    left.lineTo(6, 50)
    left.closeSubpath()
    p.setBrush(QColor(255, 196, 0, 120))
    _pen(p, ACCENT, 3.5)
    p.drawPath(left)
    right = QPainterPath(QPointF(38, 14))
    right.lineTo(38, 50)
    right.lineTo(58, 50)
    right.closeSubpath()
    _pen(p, FG, 3.5)
    p.drawPath(right)


def _sliders(p):
    for y, x in ((16, 22), (32, 42), (48, 28)):
        _pen(p, FG, 4)
        p.drawLine(QPointF(8, y), QPointF(56, y))
        p.setPen(QPen(DARK, 3))
        p.setBrush(ACCENT)
        p.drawEllipse(QPointF(x, y), 7, 7)


def _eye(p):
    _pen(p)
    path = QPainterPath(QPointF(4, 32))
    path.quadTo(32, 4, 60, 32)
    path.quadTo(32, 60, 4, 32)
    p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(ACCENT)
    p.drawEllipse(QPointF(32, 32), 9, 9)


def _help(p):
    _pen(p)
    p.drawEllipse(QPointF(32, 32), 25, 25)
    _pen(p, ACCENT, 5.5)
    path = QPainterPath(QPointF(23, 25))
    path.cubicTo(23, 12, 42, 12, 41, 24)
    path.cubicTo(40, 32, 32, 31, 32, 39)
    p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(ACCENT)
    p.drawEllipse(QPointF(32, 48), 3.5, 3.5)


def _close(p):
    _pen(p, FG, 6)
    p.drawLine(QPointF(14, 14), QPointF(50, 50))
    p.drawLine(QPointF(50, 14), QPointF(14, 50))


def _quit(p):
    _pen(p, FG, 5)
    p.drawArc(QRectF(10, 12, 44, 44), 120 * 16, 300 * 16)
    _pen(p, ACCENT, 6)
    p.drawLine(QPointF(32, 6), QPointF(32, 30))


def _keyboard(p):
    _pen(p)
    p.drawRoundedRect(QRectF(4, 16, 56, 34), 6, 6)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(FG)
    for row, y in enumerate((23, 32)):
        for i in range(6 - row):
            p.drawRect(QRectF(10 + i * 8 + row * 4, y, 5, 5))
    p.setBrush(ACCENT)
    p.drawRect(QRectF(18, 41, 28, 4))


def _zoom_value(p):
    """Lente con il segno "=" (scrivi il valore dello zoom)."""
    _pen(p, FG, 5)
    p.drawEllipse(QPointF(26, 26), 17, 17)
    _pen(p, FG, 8)
    p.drawLine(QPointF(39, 39), QPointF(56, 56))
    _pen(p, ACCENT, 4)
    p.drawLine(QPointF(18, 22), QPointF(34, 22))
    p.drawLine(QPointF(18, 30), QPointF(34, 30))


def _fit(p):
    _pen(p)
    for (x, y), (dx, dy) in (((8, 8), (1, 1)), ((56, 8), (-1, 1)),
                             ((8, 56), (1, -1)), ((56, 56), (-1, -1))):
        p.drawLine(QPointF(x, y), QPointF(x + 14 * dx, y))
        p.drawLine(QPointF(x, y), QPointF(x, y + 14 * dy))
    _pen(p, ACCENT, 4)
    p.drawRect(QRectF(22, 22, 20, 20))


def _curve(p):
    _pen(p, ACCENT, 5)
    path = QPainterPath(QPointF(8, 46))
    path.cubicTo(14, 10, 50, 10, 56, 46)
    p.drawPath(path)
    p.setPen(QPen(DARK, 2.5))
    p.setBrush(FG)
    for x, y in ((8, 46), (20, 22), (44, 22), (56, 46)):
        p.drawEllipse(QPointF(x, y), 6, 6)


_DRAW = {
    "open": _folder, "media": _disc, "export": _export, "image": _image,
    "layout": _grid(3, 3, {(r, c) for r in range(2) for c in range(2)}),
    "layout_1x1": _grid(1, 1), "layout_1x2": _grid(1, 2), "layout_2x2": _grid(2, 2),
    "window": _contrast, "pan": _pan, "zoom": _zoom, "scroll": _scroll,
    "rotate": _rotate, "locate": _crosshair, "sync": _link, "ref_lines": _ref_lines,
    "mpr": _cube, "reset": _reset, "invert": _invert, "info": _info,
    "orientation": _orientation, "panel": _sliders, "original": _eye, "help": _help,
    "close": _close, "quit": _quit, "keys": _keyboard, "zoom_value": _zoom_value,
    "fit": _fit, "curve": _curve,
}

_CACHE: dict[str, QIcon] = {}


def icon_names() -> list[str]:
    return list(_DRAW)


def pixmap(name: str, size: int = SIZE) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / SIZE, size / SIZE)
    _DRAW[name](p)
    p.end()
    return pm


def icon(name: str) -> QIcon:
    """Icona con questo nome (vedi `icon_names()`); vuota se il nome non esiste."""
    if name not in _DRAW:
        return QIcon()
    ic = _CACHE.get(name)
    if ic is None:
        ic = QIcon()
        for s in (16, 24, 32, 48, 64):
            ic.addPixmap(pixmap(name, s))
        _CACHE[name] = ic
    return ic
