"""Ricostruzione multiplanare (MPR) con piani obliqui.

Tre viste ortogonali fra loro (assiale, coronale, sagittale) che condividono
un punto 3D (il centro del mirino). In ogni vista le linee colorate mostrano
dove passano gli altri due piani:

* trascinare il **centro** del mirino sposta il punto;
* trascinare una **linea** sposta quel piano parallelamente a se stesso;
* trascinare una **maniglia** (cerchietto sulla linea) ruota gli altri due
  piani attorno all'asse della vista → paracoronali, parasagittali,
  parassiali; ruotando in due viste diverse si ottengono piani doppio obliqui;
* rotella: scorre la vista lungo la propria normale.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QLabel,
                               QMenu, QToolBar, QVBoxLayout, QWidget)

from .viewport import (WINDOW_PRESETS, _orientation_letter, add_orientation_actions,
                       draw_block, draw_letters, overlay_font)
from .volume import Volume

AX, COR, SAG = 0, 1, 2
NAMES = ["Assiale", "Coronale", "Sagittale"]
COLORS = [QColor(230, 70, 60), QColor(70, 200, 95), QColor(235, 200, 60)]
# assi iniziali (u = destra sullo schermo, v = giù sullo schermo) in coordinate LPS
STANDARD = [
    (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])),   # assiale: vista dai piedi
    (np.array([1.0, 0, 0]), np.array([0, 0, -1.0])),  # coronale: vista da davanti
    (np.array([0, 1.0, 0]), np.array([0, 0, -1.0])),  # sagittale: vista da sinistra
]


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Matrice di rotazione (Rodrigues) attorno ad `axis`."""
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


class MPRState:
    """Geometria condivisa fra le tre viste."""

    def __init__(self, volume: Volume):
        self.volume = volume
        self.reset()

    def reset(self):
        self.center = self.volume.center.copy()
        self.axes = [(u.copy(), v.copy()) for u, v in STANDARD]

    def normal(self, k: int) -> np.ndarray:
        u, v = self.axes[k]
        n = np.cross(u, v)
        return n / np.linalg.norm(n)

    def plane_origin(self, k: int) -> np.ndarray:
        """Centro dell'immagine della vista k: proiezione del centro volume sul piano."""
        n = self.normal(k)
        vc = self.volume.center
        return vc - float(np.dot(vc - self.center, n)) * n

    def rotate(self, about: int, angle: float):
        """Ruota gli altri due piani attorno alla normale della vista `about`."""
        Q = rotation(self.normal(about), angle)
        for k in range(3):
            if k != about:
                u, v = self.axes[k]
                u, v = Q @ u, Q @ v
                # ri-ortonormalizza per evitare deriva numerica
                u /= np.linalg.norm(u)
                v = v - np.dot(v, u) * u
                v /= np.linalg.norm(v)
                self.axes[k] = (u, v)

    def rotate_inplane(self, k: int, degrees: float):
        """Ruota l'immagine della vista k sullo schermo (positivo = orario).

        Cambia solo come la vista è orientata: il piano resta lo stesso.
        """
        t = math.radians(degrees)
        u, v = self.axes[k]
        self.axes[k] = (math.cos(t) * u - math.sin(t) * v, math.sin(t) * u + math.cos(t) * v)

    def flip(self, k: int, horizontal: bool):
        u, v = self.axes[k]
        self.axes[k] = (-u, v) if horizontal else (u, -v)

    def inplane_rotation(self, k: int) -> float:
        """Rotazione sullo schermo rispetto all'orientamento standard del piano (gradi)."""
        u, v = self.axes[k]
        u0, v0 = STANDARD[k]
        n = np.cross(u, v)
        # porta l'asse standard sul piano attuale e misura l'angolo fra le due "destre"
        ref = u0 - np.dot(u0, n) * n
        if np.linalg.norm(ref) < 1e-6:
            ref = v0 - np.dot(v0, n) * n
            ref = np.cross(ref, n)
        ref /= np.linalg.norm(ref)
        return math.degrees(math.atan2(float(np.dot(ref, v)), float(np.dot(ref, u))))

    def tilt(self, k: int) -> float:
        """Angolo (gradi) fra la normale attuale e quella standard."""
        n0 = np.cross(*STANDARD[k])
        return math.degrees(math.acos(min(1.0, abs(float(np.dot(self.normal(k), n0))))))

    def plane_name(self, k: int) -> str:
        t = self.tilt(k)
        if t < 0.5:
            return NAMES[k]
        prefix = {AX: "Parassiale", COR: "Paracoronale", SAG: "Parasagittale"}[k]
        return f"{prefix} ({t:.0f}°)"


class _ViewOrientation:
    """Adattatore: rende una vista MPR compatibile con le azioni di orientamento."""

    def __init__(self, view: "MPRView"):
        self.view = view

    @property
    def rotation(self) -> float:
        return self.view.st.inplane_rotation(self.view.k)

    def rotate_by(self, deg: float):
        self.view.ctrl.rotate_view(self.view, deg)

    def set_rotation(self, deg: float):
        self.view.ctrl.rotate_view(self.view, deg - self.rotation)

    def flip_horizontal(self):
        self.view.ctrl.flip_view(self.view, True)

    def flip_vertical(self):
        self.view.ctrl.flip_view(self.view, False)

    def reset_orientation(self):
        self.view.ctrl.reset_view_orientation(self.view)


class MPRView(QWidget):
    activated = Signal(object)
    maximizeRequested = Signal(object)

    def __init__(self, ctrl: "MPRWidget", k: int):
        super().__init__(ctrl)
        self.ctrl, self.k = ctrl, k
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self.active = False
        self.setMouseTracking(True)
        self.setMinimumSize(150, 150)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._img_key = None
        self._img = None
        self._qimage = None
        self._buf = None
        self._drag = None
        self._value: Optional[str] = None
        self._wl_rect = QRectF()
        self._zoom_rect = QRectF()

    # ------------------------------------------------------------- geometry
    @property
    def st(self) -> MPRState:
        return self.ctrl.state

    def _rect(self) -> QRectF:
        S = min(self.width(), self.height()) * self.zoom
        return QRectF(self.width() / 2 + self.pan.x() - S / 2,
                      self.height() / 2 + self.pan.y() - S / 2, S, S)

    def to_screen(self, p: np.ndarray) -> QPointF:
        u, v = self.st.axes[self.k]
        o = self.st.plane_origin(self.k)
        n, pix = self.ctrl.n, self.ctrl.pixel
        a = float(np.dot(p - o, u)) / pix + n / 2
        b = float(np.dot(p - o, v)) / pix + n / 2
        r = self._rect()
        return QPointF(r.x() + a / n * r.width(), r.y() + b / n * r.height())

    def to_patient(self, pos: QPointF) -> np.ndarray:
        u, v = self.st.axes[self.k]
        o = self.st.plane_origin(self.k)
        n, pix = self.ctrl.n, self.ctrl.pixel
        r = self._rect()
        a = (pos.x() - r.x()) / r.width() * n
        b = (pos.y() - r.y()) / r.height() * n
        return o + (a - n / 2) * pix * u + (b - n / 2) * pix * v

    def fit(self):
        """Zoom che adatta il volume alla vista."""
        u, v = self.st.axes[self.k]
        corners = self.ctrl.volume.corners()
        ext = max(np.ptp(corners @ u), np.ptp(corners @ v))
        self.zoom = float(np.clip(0.95 * self.ctrl.n * self.ctrl.pixel / max(ext, 1e-3), 0.2, 40))
        self.pan = QPointF(0, 0)

    def edit_zoom(self, at=None):
        from PySide6.QtCore import QPoint

        from .widgets import ask_zoom

        res = ask_zoom(self, self.zoom, 0.2, 40.0,
                       at - QPoint(260, 150) if at is not None else None)
        if res == "fit":
            self.fit()
        elif res is not None:
            self.zoom = float(res)
        self.update()

    def mm_per_screen_px(self) -> float:
        return self.ctrl.n * self.ctrl.pixel / self._rect().width()

    def _line_dirs(self) -> list[tuple[int, QPointF]]:
        """Direzione sullo schermo delle linee degli altri due piani."""
        u, v = self.st.axes[self.k]
        nk = self.st.normal(self.k)
        out = []
        for j in range(3):
            if j == self.k:
                continue
            d = np.cross(nk, self.st.normal(j))
            dd = QPointF(float(np.dot(d, u)), float(np.dot(d, v)))
            L = math.hypot(dd.x(), dd.y()) or 1.0
            out.append((j, QPointF(dd.x() / L, dd.y() / L)))
        return out

    def _handle_radius(self) -> float:
        return 0.32 * min(self.width(), self.height())

    # ------------------------------------------------------------ rendering
    def _render(self) -> Optional[QImage]:
        c = self.ctrl
        fast = c.interacting
        n = c.n // 2 if fast else c.n
        pix = c.pixel * (c.n / n)
        u, v = self.st.axes[self.k]
        o = self.st.plane_origin(self.k)
        key = (tuple(np.round(o, 4)), tuple(np.round(u, 6)), tuple(np.round(v, 6)),
               c.slab, c.mode, n)
        if key != self._img_key:
            self._img = c.volume.sample_plane(o, u, v, n, pix, c.slab, c.mode, fast)
            self._img_key = key
        lo = c.wl_center - c.wl_width / 2
        buf = np.clip((self._img - lo) * (255.0 / c.wl_width), 0, 255).astype(np.uint8)
        if c.volume.series.photometric == "MONOCHROME1":
            buf = 255 - buf
        if c.invert:
            buf = 255 - buf
        self._buf = np.ascontiguousarray(buf)
        self._qimage = QImage(self._buf.data, n, n, n, QImage.Format.Format_Grayscale8)
        return self._qimage

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.GlobalColor.black)
        img = self._render()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(self._rect(), img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self.ctrl.preview is not None:
            self._draw_preview(p)
        if self.ctrl.show_lines:
            self._draw_crosshair(p)
        if self.ctrl.curve_k == self.k and self.ctrl.curve_pts:
            self._draw_curve(p)
        self._draw_overlay(p)
        pen = QPen(COLORS[self.k], 3 if self.active else 1)
        p.setPen(pen)
        p.drawRect(self.rect().adjusted(1, 1, -2, -2))
        p.end()

    def _draw_preview(self, p: QPainter):
        """Disegna le slice della serie che si sta pianificando."""
        plan = self.ctrl.preview
        nx = self.st.normal(self.k)
        pn = plan.normal
        a0 = plan.corner_uv[0] - plan.pixel / 2
        b0 = plan.corner_uv[1] - plan.pixel / 2
        a1, b1 = a0 + plan.width * plan.pixel, b0 + plan.height * plan.pixel
        offs = np.array([a * plan.u + b * plan.v
                         for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))])
        pos = np.asarray(plan.positions)
        color = QColor(0, 200, 255)
        p.save()
        if abs(float(np.dot(nx, pn))) > 0.98:
            # stessa direzione della vista: mostra il campo dell'immagine
            poly = QPolygonF([self.to_screen(pos[0] * pn + o) for o in offs])
            pen = QPen(color, 1.5, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(QColor(0, 200, 255, 25))
            p.drawPolygon(poly)
            tl = poly.boundingRect().topLeft()
            at = QPointF(min(max(tl.x() + 4, 8), self.width() - 180),
                         min(max(tl.y() + 14, 52), self.height() - 50))
            p.drawText(at, f"{len(pos)} immagini · {plan.width}×{plan.height}")
            p.restore()
            return
        # altre viste: una linea per ogni slice (intersezione con il piano della vista)
        corners = pos[:, None, None] * pn[None, None, :] + offs[None, :, :]  # K×4×3
        dist = (corners - self.st.center) @ nx  # K×4
        segs = []
        for k in range(len(pos)):
            pts = []
            for i in range(4):
                j = (i + 1) % 4
                da, db = dist[k, i], dist[k, j]
                if (da <= 0 < db) or (db <= 0 < da):
                    t = da / (da - db)
                    pts.append(corners[k, i] + t * (corners[k, j] - corners[k, i]))
            segs.append((self.to_screen(pts[0]), self.to_screen(pts[1])) if len(pts) >= 2
                        else None)
        valid = [i for i, sg in enumerate(segs) if sg is not None]
        if not valid:
            p.restore()
            return
        # se le linee sono troppo fitte ne disegna una ogni n
        if len(valid) > 1:
            a, b = segs[valid[0]][0], segs[valid[-1]][0]
            px_per_slice = math.hypot(a.x() - b.x(), a.y() - b.y()) / (len(valid) - 1)
        else:
            px_per_slice = 99
        step = max(1, int(math.ceil(3.0 / max(px_per_slice, 1e-3))))
        thin = QColor(color)
        thin.setAlpha(110)
        p.setPen(QPen(thin, 1))
        for i in valid[::step]:
            p.drawLine(*segs[i])
        first, last = segs[valid[0]], segs[valid[-1]]
        p.setPen(QPen(color, 2))
        p.drawLine(*first)
        p.drawLine(*last)
        p.drawLine(first[0], last[0])
        p.drawLine(first[1], last[1])
        p.drawText(first[0] + QPointF(4, -4), "1")
        p.drawText(last[0] + QPointF(4, -4), str(valid[-1] + 1))
        p.restore()

    def _draw_curve(self, p: QPainter):
        """Curva dell'MPR curva tracciata su questa vista."""
        from .curved import spline

        pts = self.ctrl.curve_pts
        p.save()
        color = QColor(255, 196, 0)
        if len(pts) >= 2:
            try:
                dense, _ = spline(np.array(pts), max(self.mm_per_screen_px() * 3, 0.2))
                p.setPen(QPen(color, 2))
                p.drawPolyline(QPolygonF([self.to_screen(q) for q in dense]))
            except ValueError:
                pass
        p.setPen(QPen(QColor(40, 40, 40), 1.5))
        p.setBrush(color)
        for q in pts:
            p.drawEllipse(self.to_screen(q), 4, 4)
        p.restore()

    def _draw_crosshair(self, p: QPainter):
        c = self.to_screen(self.st.center)
        gap, R = 14.0, self._handle_radius()
        for j, d in self._line_dirs():
            col = QColor(COLORS[j])
            p.setPen(QPen(col, 1.4))
            for sgn in (1, -1):
                a = c + d * (gap * sgn)
                b = c + d * (4000 * sgn)
                p.drawLine(a, b)
                h = c + d * (R * sgn)
                p.setBrush(QColor(0, 0, 0, 160))
                p.drawEllipse(h, 5, 5)
                p.setBrush(Qt.BrushStyle.NoBrush)
            if self.ctrl.slab > 0:
                # spessore dello slab del piano j, tratteggiato
                half = self.ctrl.slab / 2 / self.mm_per_screen_px()
                perp = QPointF(-d.y(), d.x())
                pen = QPen(col, 1, Qt.PenStyle.DashLine)
                p.setPen(pen)
                for s in (1, -1):
                    off = perp * (half * s)
                    p.drawLine(c + off - d * 4000, c + off + d * 4000)

    def _draw_overlay(self, p: QPainter):
        c = self.ctrl
        r = self.rect().adjusted(8, 6, -8, -6)
        A = Qt.AlignmentFlag
        # il nome del piano resta sempre visibile (colore della vista)
        p.setFont(overlay_font(True))
        p.setPen(COLORS[self.k])
        p.drawText(r, A.AlignTop | A.AlignLeft, self.st.plane_name(self.k))
        self._wl_rect = QRectF()
        self._zoom_rect = QRectF()
        if not c.show_overlay:
            return
        p.setFont(overlay_font())
        p.setPen(QColor(230, 230, 230))
        s = c.volume.series
        draw_block(p, r, A.AlignTop | A.AlignRight, [s.patient_name, s.description])
        bl = []
        if c.slab > 0:
            bl.append(f"Slab {c.slab:g} mm  {dict(avg='Media', mip='MIP', minip='MinIP')[c.mode]}")
        if self._value:
            bl.append(self._value)
        draw_block(p, r, A.AlignBottom | A.AlignLeft, bl)
        rects: list = []
        draw_block(p, r, A.AlignBottom | A.AlignRight,
                   [f"W: {c.wl_width:.0f}  L: {c.wl_center:.0f}", f"Zoom: {self.zoom:.2f}x"],
                   rects)
        self._wl_rect = rects[0].adjusted(-4, -2, 4, 0)
        self._zoom_rect = rects[1].adjusted(-4, 0, 4, 2)
        u, v = self.st.axes[self.k]
        draw_letters(p, self.width(), self.height(), u, v, 0)

    # --------------------------------------------------------------- mouse
    def _hit(self, pos: QPointF) -> tuple[str, Optional[int]]:
        if not self.ctrl.show_lines:
            return "none", None
        c = self.to_screen(self.st.center)
        if math.hypot(pos.x() - c.x(), pos.y() - c.y()) < 12:
            return "center", None
        R = self._handle_radius()
        for j, d in self._line_dirs():
            for sgn in (1, -1):
                h = c + d * (R * sgn)
                if math.hypot(pos.x() - h.x(), pos.y() - h.y()) < 10:
                    return "rotate", j
        for j, d in self._line_dirs():
            rel = pos - c
            dist = abs(rel.x() * d.y() - rel.y() * d.x())
            if dist < 6:
                return "translate", j
        return "none", None

    def mousePressEvent(self, e):
        self.activated.emit(self)
        pos = e.position()
        if e.button() == Qt.MouseButton.RightButton:
            self._drag = None  # tasto destro: solo menu contestuale
            return
        if e.button() == Qt.MouseButton.LeftButton and self._wl_rect.contains(pos):
            self._drag = None
            self.ctrl.edit_window_values(e.globalPosition().toPoint())
            return
        if e.button() == Qt.MouseButton.LeftButton and self._zoom_rect.contains(pos):
            self._drag = None
            self.edit_zoom(e.globalPosition().toPoint())
            return
        if e.button() == Qt.MouseButton.LeftButton and self.ctrl.curve_mode:
            self._drag = None
            self.ctrl.add_curve_point(self.k, self.to_patient(pos))
            return
        hit, j = self._hit(pos) if e.button() == Qt.MouseButton.LeftButton else ("none", None)
        mode = hit if hit != "none" else {
            Qt.MouseButton.MiddleButton: "pan"
        }.get(e.button(), self.ctrl.mouse_mode)
        if mode == "spin_tool":
            mode = "spin"
        c = self.to_screen(self.st.center)
        vc = self._rect().center()  # rotazione libera attorno al centro della vista
        self._drag = dict(mode=mode, j=j, start=pos, last=pos, vc=vc,
                          spin=math.atan2(pos.y() - vc.y(), pos.x() - vc.x()),
                          angle=math.atan2(pos.y() - c.y(), pos.x() - c.x()),
                          wl=(self.ctrl.wl_center, self.ctrl.wl_width), zoom=self.zoom,
                          pan=QPointF(self.pan))
        if mode in ("center", "rotate", "translate", "scroll", "spin"):
            self.ctrl.interacting = True

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag is None:
            if self._wl_rect.contains(pos):
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                self.setToolTip("Clic per scrivere i valori della finestra")
                return
            if self._zoom_rect.contains(pos):
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                self.setToolTip("Clic per scrivere lo zoom")
                return
            self.setToolTip("")
            hit, _ = self._hit(pos)
            if self.ctrl.curve_mode:
                hit = "curve"
            self.setCursor({"curve": Qt.CursorShape.CrossCursor,
                            "center": Qt.CursorShape.SizeAllCursor,
                            "rotate": Qt.CursorShape.CrossCursor,
                            "translate": Qt.CursorShape.PointingHandCursor}.get(
                hit, Qt.CursorShape.ArrowCursor))
            self._update_value(pos)
            return
        dr = self._drag
        mode = dr["mode"]
        u, v = self.st.axes[self.k]
        step = pos - dr["last"]
        mm = self.mm_per_screen_px()
        delta3d = (step.x() * u + step.y() * v) * mm
        if mode == "center":
            self.st.center = self.st.center + delta3d
            self.ctrl.geometry_changed()
        elif mode == "translate":
            nj = self.st.normal(dr["j"])
            self.st.center = self.st.center + float(np.dot(delta3d, nj)) * nj
            self.ctrl.geometry_changed()
        elif mode == "rotate":
            c = self.to_screen(self.st.center)
            ang = math.atan2(pos.y() - c.y(), pos.x() - c.x())
            da = ang - dr["angle"]
            dr["angle"] = ang
            self.st.rotate(self.k, da)
            self.ctrl.geometry_changed()
        elif mode == "window":
            d = pos - dr["start"]
            c0, w0 = dr["wl"]
            scale = max(w0, 1.0) / 300.0
            self.ctrl.set_window(c0 - d.y() * scale, w0 + d.x() * scale)
        elif mode == "zoom":
            d = pos - dr["start"]
            self.zoom = float(np.clip(dr["zoom"] * (1.01 ** (-d.y())), 0.2, 40))
            self.update()
        elif mode == "pan":
            self.pan = dr["pan"] + (pos - dr["start"])
            self.update()
        elif mode == "scroll":
            self.move_along_normal(-step.y() * mm)
        elif mode == "spin":
            vc = dr["vc"]
            ang = math.atan2(pos.y() - vc.y(), pos.x() - vc.x())
            self.ctrl.rotate_view(self, math.degrees(ang - dr["spin"]))
            dr["spin"] = ang
        dr["last"] = pos

    def mouseReleaseEvent(self, e):
        self._drag = None
        if self.ctrl.interacting:
            self.ctrl.interacting = False
            self.ctrl.update_views()

    def mouseDoubleClickEvent(self, e):
        if self.ctrl.curve_mode:
            self.ctrl.finish_curve()
            return
        if self._hit(e.position())[0] == "none":
            self.maximizeRequested.emit(self)

    def wheelEvent(self, e):
        self.activated.emit(self)
        steps = e.angleDelta().y() / 120
        if not steps:
            return
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom = float(np.clip(self.zoom * (1.15 ** steps), 0.2, 40))
            self.update()
            return
        mult = 5 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        self.move_along_normal(-np.sign(steps) * max(1, int(abs(steps))) * mult
                               * self.ctrl.volume.min_spacing)

    def event(self, e):
        # pinch sul trackpad (macOS) → zoom
        if e.type() == QEvent.Type.NativeGesture and \
                e.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self.zoom = float(np.clip(self.zoom * (1 + e.value()), 0.2, 40))
            self.update()
            return True
        return super().event(e)

    def contextMenuEvent(self, e):
        self.activated.emit(self)
        c = self.ctrl
        menu = QMenu(self)
        menu.addAction(f"Crea serie da questo piano ({self.st.plane_name(self.k)})…",
                       c.createSeriesRequested.emit)
        menu.addAction("Salva immagine corrente…", lambda: c.saveImageRequested.emit(self))
        menu.addSeparator()
        wmenu = menu.addMenu("Finestra")
        wmenu.addAction("Scrivi i valori…", lambda: c.edit_window_values())
        wmenu.addAction("Predefinita", c.default_window)
        for name, (wc, ww) in WINDOW_PRESETS.items():
            wmenu.addAction(f"{name}  (L {wc} / W {ww})", lambda wc=wc, ww=ww: c.set_window(wc, ww))
        inv = QAction("Inverti scala di grigi", menu, checkable=True, checked=c.invert)
        inv.toggled.connect(lambda _: c.toggle_invert())
        menu.addAction(inv)
        lines = QAction("Mirino", menu, checkable=True, checked=c.show_lines)
        lines.toggled.connect(c.lines_check.setChecked)
        menu.addAction(lines)
        menu.addSeparator()
        omenu = menu.addMenu("Orientamento della vista")
        add_orientation_actions(omenu, _ViewOrientation(self))
        menu.addAction("Adatta alla finestra", lambda: (self.fit(), self.update()))
        menu.addAction("Scrivi lo zoom…", lambda: self.edit_zoom())
        menu.addAction("Piani standard", c.reset)
        menu.exec(e.globalPos())

    def rendered_image(self) -> np.ndarray:
        """Immagine a piena risoluzione della vista (valori originali)."""
        c = self.ctrl
        u, v = self.st.axes[self.k]
        return c.volume.sample_plane(self.st.plane_origin(self.k), u, v, c.n, c.pixel,
                                     c.slab, c.mode)

    def move_along_normal(self, mm: float):
        n = self.st.normal(self.k)
        self.st.center = self.st.center + mm * n
        self.ctrl.geometry_changed()

    def keyPressEvent(self, e):
        K = Qt.Key
        step = self.ctrl.volume.min_spacing
        moves = {K.Key_Up: -step, K.Key_Down: step, K.Key_Left: -step, K.Key_Right: step,
                 K.Key_PageUp: -10 * step, K.Key_PageDown: 10 * step}
        if self.ctrl.curve_mode and e.key() in (K.Key_Return, K.Key_Enter):
            self.ctrl.finish_curve()
        elif self.ctrl.curve_mode and e.key() == K.Key_Backspace:
            self.ctrl.undo_curve_point()
        elif self.ctrl.curve_mode and e.key() == K.Key_Escape:
            self.ctrl.cancel_curve()
        elif e.key() in moves:
            self.move_along_normal(moves[e.key()])
        else:
            super().keyPressEvent(e)

    def leaveEvent(self, e):
        self._value = None
        self.update()

    def _update_value(self, pos):
        if not self._rect().contains(pos):
            self._value = None
        else:
            p = self.to_patient(pos)
            val = float(self.ctrl.volume.sample(p[None, :])[0])
            unit = " HU" if self.ctrl.volume.series.modality == "CT" else ""
            self._value = f"{val:.0f}{unit}"
        self.update()


class MPRWidget(QWidget):
    """Scheda MPR: barra strumenti + tre viste."""

    createSeriesRequested = Signal()
    geometryChanged = Signal()
    saveImageRequested = Signal(object)  # MPRView

    def __init__(self, volume: Volume, parent=None):
        super().__init__(parent)
        self.volume = volume
        self.state = MPRState(volume)
        self.slab = 0.0
        self.mode = "avg"
        self.invert = False
        self.show_lines = True
        self.interacting = False
        self.preview = None  # MPRSeriesPlan mostrato come anteprima
        self.show_overlay = True
        self.mouse_mode = "window"
        # MPR curva: punti (coordinate paziente) tracciati sulla vista `curve_k`
        self.curve_mode = False
        self.curve_k: Optional[int] = None
        self.curve_pts: list = []
        self.curve_done = False
        self.curve_windows: list = []
        s = volume.series
        self.wl_center, self.wl_width = s.default_window()
        # risoluzione delle immagini ricostruite
        self.pixel = max(volume.min_spacing, volume.diagonal / 768)
        self.n = int(math.ceil(volume.diagonal / self.pixel))
        self.n += self.n % 2

        tb = QToolBar()
        tb.addAction("Piani standard", self.reset)
        tb.addSeparator()
        a_create = tb.addAction("Crea serie…", self.createSeriesRequested.emit)
        a_create.setToolTip("Genera una nuova serie dal piano della vista attiva "
                            "e la salva in DICOM o in altri formati")
        tb.addSeparator()
        from .icons import icon

        self.a_curve = QAction(icon("curve"), "MPR curva", self, checkable=True)
        self.a_curve.setToolTip(
            "Ricostruzione lungo una curva: clicca una serie di punti su una vista\n"
            "(es. l'arcata dentaria su un'assiale), doppio clic o Invio per finire.\n"
            "Backspace toglie l'ultimo punto, Esc annulla.")
        self.a_curve.toggled.connect(self._set_curve_mode)
        tb.addAction(self.a_curve)
        tb.widgetForAction(self.a_curve).setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        tb.addSeparator()
        tb.addWidget(QLabel(" Spessore slab: "))
        self.slab_spin = QDoubleSpinBox()
        self.slab_spin.setRange(0, 100)
        self.slab_spin.setSingleStep(1)
        self.slab_spin.setSuffix(" mm")
        self.slab_spin.valueChanged.connect(self._set_slab)
        tb.addWidget(self.slab_spin)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Media (MPR)", "MIP", "MinIP"])
        self.mode_combo.currentIndexChanged.connect(self._set_mode)
        tb.addWidget(self.mode_combo)
        tb.addSeparator()
        self.lines_check = QCheckBox("Mirino")
        self.lines_check.setChecked(True)
        self.lines_check.toggled.connect(self._set_lines)
        tb.addWidget(self.lines_check)
        tb.addSeparator()
        tb.addWidget(QLabel(" Layout: "))
        self.layout_combo = QComboBox()
        self.layout_combo.addItems(["Una grande + due", "Affiancate 1×3", "Griglia 2×2"])
        self.layout_combo.currentIndexChanged.connect(self.set_layout)
        tb.addWidget(self.layout_combo)
        tb.addSeparator()
        self.setToolTip("Mirino: trascina il centro per spostare il punto, una linea per "
                        "traslare quel piano, un cerchietto per ruotare.\nRotella: scorre. "
                        "Clic destro: menu (crea serie, salva immagine, finestra).")

        self.views = [MPRView(self, k) for k in range(3)]
        grid = QGridLayout()
        grid.setSpacing(2)
        grid.setContentsMargins(0, 0, 0, 0)
        for vw in self.views:
            vw.activated.connect(self.set_active)
            vw.maximizeRequested.connect(self._toggle_max)
            vw.fit()
        self._grid = grid
        self._maximized = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(tb)
        lay.addLayout(grid, 1)
        self.active = None
        self.set_layout(0)
        self.set_active(self.views[0])

    def set_layout(self, i: int):
        self._layout_i = i
        g = self._grid
        for v in self.views:
            g.removeWidget(v)
        for r in range(3):
            g.setRowStretch(r, 0)
            g.setColumnStretch(r, 0)
        if i == 0:  # assiale grande a sinistra, coronale e sagittale a destra
            g.addWidget(self.views[0], 0, 0, 2, 1)
            g.addWidget(self.views[1], 0, 1)
            g.addWidget(self.views[2], 1, 1)
            g.setColumnStretch(0, 2)
            g.setColumnStretch(1, 1)
            g.setRowStretch(0, 1)
            g.setRowStretch(1, 1)
        elif i == 1:
            for k, v in enumerate(self.views):
                g.addWidget(v, 0, k)
                g.setColumnStretch(k, 1)
        else:
            for k, v in enumerate(self.views):
                g.addWidget(v, k // 2, k % 2)
            for r in range(2):
                g.setRowStretch(r, 1)
                g.setColumnStretch(r, 1)
        self._maximized = None
        for v in self.views:
            v.show()

    # --------------------------------------------------------------- api
    def set_active(self, vw: MPRView):
        if self.active is vw:
            return
        for v in self.views:
            v.active = v is vw
            v.update()
        self.active = vw

    def _toggle_max(self, vw):
        if self._maximized is None:
            # la vista occupa tutto lo spazio (nascondere le altre non basta: la griglia
            # tiene le proporzioni delle colonne)
            g = self._grid
            for v in self.views:
                g.removeWidget(v)
                v.setVisible(v is vw)
            for r in range(3):
                g.setRowStretch(r, 0)
                g.setColumnStretch(r, 0)
            g.addWidget(vw, 0, 0)
            g.setRowStretch(0, 1)
            g.setColumnStretch(0, 1)
            self._maximized = vw
        else:
            self.set_layout(self._layout_i)  # torna al layout scelto

    def update_views(self):
        for v in self.views:
            v.update()

    def geometry_changed(self):
        self.update_views()
        self.geometryChanged.emit()

    def reset(self):
        self.state.reset()
        for v in self.views:
            v.fit()
        self.geometry_changed()

    def set_preview(self, plan):
        self.preview = plan
        self.update_views()

    # orientamento delle singole viste
    def rotate_view(self, view: "MPRView", degrees: float):
        self.state.rotate_inplane(view.k, degrees)
        self.geometry_changed()

    def flip_view(self, view: "MPRView", horizontal: bool):
        self.state.flip(view.k, horizontal)
        self.geometry_changed()

    def reset_view_orientation(self, view: "MPRView"):
        """Riporta la vista all'orientamento standard mantenendo il piano."""
        k = view.k
        u, v = self.state.axes[k]
        n = np.cross(u, v)
        n0 = np.cross(*STANDARD[k])
        if np.dot(n, n0) < 0:  # era specchiata: annulla la specchiatura
            self.state.flip(k, True)
        self.state.rotate_inplane(k, -self.state.inplane_rotation(k))
        self.geometry_changed()

    def set_window(self, c: float, w: float):
        self.wl_center, self.wl_width = c, max(1.0, w)
        self.update_views()
        for cw in self.curve_windows:
            cw.sync_window()

    def edit_window_values(self, at=None):
        from PySide6.QtCore import QPoint

        from .widgets import ask_window

        unit = "HU" if self.volume.series.modality == "CT" else ""
        res = ask_window(self, self.wl_center, self.wl_width, unit,
                         at - QPoint(260, 150) if at is not None else None)
        if res is not None:
            self.set_window(*res)

    def default_window(self):
        self.set_window(*self.volume.series.default_window())

    def toggle_invert(self):
        self.invert = not self.invert
        self.update_views()
        for cw in self.curve_windows:
            cw.sync_window()

    # ------------------------------------------------------------ MPR curva
    def _set_curve_mode(self, on: bool):
        self.curve_mode = on
        if not on:
            self.cancel_curve()
        for v in self.views:
            v.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)

    def add_curve_point(self, k: int, p: np.ndarray):
        if self.curve_k != k or self.curve_done:
            self.curve_pts, self.curve_k, self.curve_done = [], k, False
        self.curve_pts.append(np.asarray(p, np.float64))
        self.update_views()

    def undo_curve_point(self):
        if self.curve_pts and not self.curve_done:
            self.curve_pts.pop()
            self.update_views()

    def cancel_curve(self):
        self.curve_pts, self.curve_k, self.curve_done = [], None, False
        self.update_views()

    def finish_curve(self):
        """Apre la ricostruzione lungo la curva tracciata."""
        from .curved import CurvedMPRWindow

        if self.curve_k is None or self.curve_done:
            return None
        pts = np.array(self.curve_pts)
        if len(pts) < 2 or np.ptp(pts, axis=0).max() < 1.0:
            return None
        k = self.curve_k
        win = CurvedMPRWindow(self, pts, self.state.normal(k), self.state.plane_name(k))
        self.curve_windows = [w for w in self.curve_windows if w.isVisible()] + [win]
        self.curve_done = True
        win.show()
        self.update_views()
        return win

    def _set_slab(self, v: float):
        self.slab = float(v)
        self.update_views()

    def _set_mode(self, i: int):
        self.mode = ["avg", "mip", "minip"][i]
        self.update_views()

    def _set_lines(self, on: bool):
        self.show_lines = on
        self.update_views()
