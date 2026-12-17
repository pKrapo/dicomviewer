"""Finestra di visualizzazione di una serie (una "viewport")."""
from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QAction, QColor, QFont, QImage, QPainter, QPainterPath, QPen,
                           QPolygonF, QTransform)
from PySide6.QtWidgets import QInputDialog, QMenu, QWidget

from .processing import ImageFilter
from .series import Series

SERIES_MIME = "application/x-dicomviewer-series"

ZOOM_MIN, ZOOM_MAX = 0.1, 40.0  # zoom rispetto all'immagine adattata alla finestra

# Preset di finestra (centro, ampiezza) per TC
WINDOW_PRESETS = {
    "Polmone": (-600, 1500),
    "Mediastino": (40, 400),
    "Addome": (50, 350),
    "Fegato": (60, 160),
    "Osso": (400, 1800),
    "Encefalo": (40, 80),
    "Stroke": (35, 40),
}


# Dimensione delle scritte informative (punti); modificabile da Visualizza → Dimensione scritte
OVERLAY_STYLE = {"size": 11}
OVERLAY_SIZES = {"Piccole": 9, "Medie": 11, "Grandi": 13, "Molto grandi": 16}


def overlay_font(bold: bool = False) -> QFont:
    f = QFont()
    f.setPointSize(OVERLAY_STYLE["size"])
    f.setBold(bold)
    return f


def draw_letters(p: QPainter, w: int, h: int, right: np.ndarray, down: np.ndarray,
                 top_margin: float = 0) -> None:
    """Lettere anatomiche ai quattro lati, dimensionate in base al font."""
    p.setFont(overlay_font(True))
    fm = p.fontMetrics()
    bw, bh = fm.horizontalAdvance("WWW") + 4, fm.height() + 2
    A = Qt.AlignmentFlag
    p.setPen(QColor(255, 210, 90))
    p.drawText(QRectF(2, h / 2 - bh / 2, bw, bh), A.AlignLeft | A.AlignVCenter,
               _orientation_letter(-right))
    p.drawText(QRectF(w - bw - 2, h / 2 - bh / 2, bw, bh), A.AlignRight | A.AlignVCenter,
               _orientation_letter(right))
    p.drawText(QRectF(w / 2 - bw / 2, top_margin + 4, bw, bh), A.AlignCenter,
               _orientation_letter(-down))
    p.drawText(QRectF(w / 2 - bw / 2, h - bh - 4, bw, bh), A.AlignCenter,
               _orientation_letter(down))


def draw_block(p: QPainter, rect, align, lines: list[str], line_rects=None) -> QRectF:
    """Disegna un blocco di righe e restituisce il rettangolo della prima riga.

    Se `line_rects` è una lista, vi aggiunge il rettangolo di ogni riga (per i clic)."""
    shown = [x for x in lines if x]
    text = "\n".join(shown)
    if not text:
        return QRectF()
    br = QRectF(p.boundingRect(QRectF(rect), align, text))
    p.drawText(QRectF(rect), align, text)
    fm = p.fontMetrics()
    if line_rects is not None:
        step = br.height() / len(shown)
        for i, line in enumerate(shown):
            w = fm.horizontalAdvance(line)
            x = br.right() - w if align & Qt.AlignmentFlag.AlignRight else br.left()
            line_rects.append(QRectF(x, br.top() + i * step, w, step))
    return QRectF(br.left(), br.top(), br.width(), fm.height())


def _orientation_letter(v: np.ndarray) -> str:
    """Lettera anatomica per un vettore in coordinate paziente (LPS)."""
    letters = (("R", "L"), ("A", "P"), ("I", "S"))
    out = ""
    order = np.argsort(-np.abs(v))
    for axis in order[:2]:
        if abs(v[axis]) > 0.25:
            out += letters[axis][1] if v[axis] > 0 else letters[axis][0]
    return out


def ask_rotation(parent, current: float) -> Optional[float]:
    value, ok = QInputDialog.getDouble(parent, "Rotazione libera",
                                       "Angolo in gradi (positivo = orario):",
                                       current, -360.0, 360.0, 1)
    return value if ok else None


def add_orientation_actions(menu: QMenu, target) -> None:
    """Voci di orientamento per un oggetto con rotate_by / flip_* / set_rotation."""
    menu.addAction("Ruota 90° in senso orario\t]", lambda: target.rotate_by(90))
    menu.addAction("Ruota 90° in senso antiorario\t[", lambda: target.rotate_by(-90))
    menu.addAction("Ruota 180°", lambda: target.rotate_by(180))
    menu.addSeparator()
    menu.addAction("Specchia destra/sinistra\tH", target.flip_horizontal)
    menu.addAction("Specchia su/giù\tV", target.flip_vertical)
    menu.addSeparator()

    def free():
        v = ask_rotation(target, getattr(target, "rotation", 0.0))
        if v is not None:
            target.set_rotation(v)

    menu.addAction("Rotazione libera…", free)
    menu.addAction("Ripristina orientamento", target.reset_orientation)


class Viewport(QWidget):
    activated = Signal(object)  # self
    sliceChanged = Signal(object)  # self (solo per cambi fatti dall'utente)
    maximizeRequested = Signal(object)
    seriesDropped = Signal(object, str)  # self, chiave serie
    locateRequested = Signal(object, object)  # self, punto 3D (np.ndarray)
    mprRequested = Signal(object)  # serie
    saveImageRequested = Signal(object, bool)  # self, con le scritte?
    exportRequested = Signal(object)  # self
    seriesChanged = Signal(object)  # self
    processingChanged = Signal(object)  # self (elaborazioni o originale/elaborata)
    processingPanelRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(120, 120)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.series: Optional[Series] = None
        self.index = 0
        self.prev_index = 0
        self.center = 0.0
        self.width_ = 1.0
        self.zoom = 1.0  # rispetto al "fit"
        self.pan = QPointF(0, 0)
        self.invert = False
        # orientamento di visualizzazione: prima la specchiatura, poi la rotazione (gradi, orari)
        self.rotation = 0.0
        self.flip_h = False
        self.flip_v = False
        self.active = False
        self.linked = True  # partecipa alla sincronizzazione
        self.show_overlay = True
        self.filter: Optional[ImageFilter] = None
        self.processing: tuple = ()  # elaborazioni scelte dal pannello ((chiave, forza), ...)
        self.show_original = False   # elaborazioni sospese: mostra l'immagine originale
        self.sync_pos: Optional[float] = None  # posizione "virtuale" in mm
        self.mouse_mode = "window"  # tasto sinistro: window | pan | zoom | scroll
        self._drag_start = None
        self._drag_button = None
        self._drag_state = None
        self._qimage_key = None
        self._qimage: Optional[QImage] = None
        self._qimage_buf = None
        self._pixel_value: Optional[str] = None
        self._wl_rect = QRectF()
        self._zoom_rect = QRectF()
        # Linee di riferimento: lista di ((x0, y0), (x1, y1), QColor, etichetta) in pixel immagine
        self.ref_lines: list = []
        self.show_ref_lines = True
        self.cursor_patient: Optional[np.ndarray] = None  # punto del localizzatore 3D

    # ------------------------------------------------------------------ API
    def set_series(self, series: Optional[Series], index: Optional[int] = None) -> None:
        self.series = series
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        self.rotation, self.flip_h, self.flip_v = 0.0, False, False
        self._qimage_key = None
        self.sync_pos = None
        if series is not None and len(series):
            self.index = len(series) // 2 if index is None else max(0, min(index, len(series) - 1))
            self.center, self.width_ = series.default_window()
        else:
            self.index = 0
        self.update()
        self.seriesChanged.emit(self)

    def set_index(self, index: int, user: bool = False) -> None:
        if self.series is None or not len(self.series):
            return
        index = max(0, min(index, len(self.series) - 1))
        if index == self.index and not user:
            return
        changed = index != self.index
        self.prev_index = self.index
        self.index = index
        if user:
            self.sync_pos = None
        self.update()
        if user and changed:
            self.sliceChanged.emit(self)

    def scroll(self, delta: int) -> None:
        self.set_index(self.index + delta, user=True)

    def edit_window_values(self, at=None) -> None:
        from .widgets import ask_window

        unit = "HU" if self.series is not None and self.series.modality == "CT" else ""
        if at is not None:
            at = at - QPoint(260, 150)
        res = ask_window(self, self.center, self.width_, unit, at)
        if res is not None:
            self.set_window(*res)

    def set_window(self, center: float, width: float) -> None:
        self.center, self.width_ = center, max(1.0, width)
        self.update()

    def edit_zoom(self, at=None) -> None:
        from .widgets import ask_zoom

        if at is not None:
            at = at - QPoint(260, 150)
        res = ask_zoom(self, self.zoom, ZOOM_MIN, ZOOM_MAX, at)
        if res == "fit":
            self.zoom, self.pan = 1.0, QPointF(0, 0)
            self.update()
        elif res is not None:
            self.set_zoom(res)

    def set_zoom(self, zoom: float) -> None:
        """Zoom rispetto all'immagine adattata alla finestra (1 = adattata)."""
        self.zoom = float(np.clip(zoom, ZOOM_MIN, ZOOM_MAX))
        self.update()

    # ---------------------------------------------------------- orientamento
    def has_orientation(self) -> bool:
        return bool(self.rotation % 360 or self.flip_h or self.flip_v)

    def set_rotation(self, degrees: float) -> None:
        self.rotation = ((degrees + 180.0) % 360.0) - 180.0  # in (-180, 180]
        if abs(self.rotation + 180) < 1e-9:
            self.rotation = 180.0
        self.update()

    def rotate_by(self, degrees: float) -> None:
        self.set_rotation(self.rotation + degrees)

    def flip_horizontal(self) -> None:
        """Specchia destra/sinistra rispetto allo schermo (anche se l'immagine è ruotata)."""
        self.flip_h = not self.flip_h
        self.set_rotation(-self.rotation)

    def flip_vertical(self) -> None:
        self.flip_v = not self.flip_v
        self.set_rotation(-self.rotation)

    def reset_orientation(self) -> None:
        self.rotation, self.flip_h, self.flip_v = 0.0, False, False
        self.update()

    def reset_view(self) -> None:
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        self.rotation, self.flip_h, self.flip_v = 0.0, False, False
        if self.series is not None:
            self.center, self.width_ = self.series.default_window()
        self.update()

    def current_position(self) -> Optional[float]:
        """Posizione della slice corrente lungo la normale (mm)."""
        if self.series is None:
            return None
        pos = self.series.slice_positions()
        return None if pos is None else float(pos[self.index])

    # ------------------------------------------------------------ rendering
    def _image(self) -> Optional[np.ndarray]:
        if self.series is None or not len(self.series):
            return None
        img = self.series.pixels(self.index)
        if self.is_processed() and img.ndim == 2:
            img = self.filter.apply(img, self.series, self.index)
        return img

    def _build_qimage(self) -> Optional[QImage]:
        key = (id(self.series), self.index, self.center, self.width_, self.invert,
               self.filter.name if self.is_processed() else None)
        if key == self._qimage_key and self._qimage is not None:
            return self._qimage
        try:
            img = self._image()
        except Exception as exc:  # pixel non decodificabili
            self._qimage, self._qimage_key = None, None
            self._error = str(exc)
            return None
        self._error = None
        if img is None:
            return None
        if img.ndim == 3:
            buf = np.ascontiguousarray(255 - img if self.invert else img)
            h, w, _ = buf.shape
            qimg = QImage(buf.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        else:
            lo = self.center - self.width_ / 2.0
            buf = np.clip((img - lo) * (255.0 / self.width_), 0, 255).astype(np.uint8)
            if self.series.photometric == "MONOCHROME1":
                buf = 255 - buf
            if self.invert:
                buf = 255 - buf
            ov = self._filter_overlay(img)
            if ov is not None:  # es. mappa di incertezza della rete: rosso semitrasparente
                a = ov * 0.6
                rgb = np.repeat(buf[..., None].astype(np.float32), 3, axis=2)
                rgb[..., 0] = rgb[..., 0] * (1 - a) + 255 * a
                rgb[..., 1] *= 1 - a
                rgb[..., 2] *= 1 - a
                buf = np.ascontiguousarray(rgb.astype(np.uint8))
                h, w, _ = buf.shape
                qimg = QImage(buf.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            else:
                buf = np.ascontiguousarray(buf)
                h, w = buf.shape
                qimg = QImage(buf.data, w, h, w, QImage.Format.Format_Grayscale8)
        self._qimage_buf = buf  # mantiene viva la memoria
        self._qimage, self._qimage_key = qimg, key
        return qimg

    def _filter_overlay(self, img) -> Optional[np.ndarray]:
        """Mappa 0..1 da sovrapporre all'immagine (mappa di incertezza della rete v2)."""
        if not self.is_processed() or not any(k == "rete_v2_incertezza" for k, _ in self.processing):
            return None
        try:
            from .processing.denoiser_net2 import overlay_for

            ov = overlay_for(img)
        except Exception:
            return None
        return ov if ov is not None and ov.shape == img.shape else None

    def _image_rect(self, qimg: QImage) -> QRectF:
        """Rettangolo dell'immagine (prima della rotazione) rispettando il pixel spacing."""
        sy, sx = self.series.pixel_spacing if self.series else (1.0, 1.0)
        w_mm, h_mm = qimg.width() * sx, qimg.height() * sy
        # l'immagine ruotata deve stare tutta nella finestra
        a = np.radians(self.rotation)
        bw = abs(w_mm * np.cos(a)) + abs(h_mm * np.sin(a))
        bh = abs(w_mm * np.sin(a)) + abs(h_mm * np.cos(a))
        fit = min(self.width() / bw, self.height() / bh) * self.zoom
        w, h = w_mm * fit, h_mm * fit
        cx = self.width() / 2 + self.pan.x()
        cy = self.height() / 2 + self.pan.y()
        return QRectF(cx - w / 2, cy - h / 2, w, h)

    def _transform(self, rect: QRectF) -> QTransform:
        """Da coordinate del rettangolo immagine a coordinate schermo (rotazione + specchiatura)."""
        c = rect.center()
        t = QTransform()
        t.translate(c.x(), c.y())
        t.rotate(self.rotation)
        t.scale(-1 if self.flip_h else 1, -1 if self.flip_v else 1)
        t.translate(-c.x(), -c.y())
        return t

    def _screen_polygon(self, qimg: QImage) -> QPolygonF:
        r = self._image_rect(qimg)
        return self._transform(r).map(QPolygonF(r))

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.GlobalColor.black)
        qimg = self._build_qimage()
        if qimg is not None:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            r = self._image_rect(qimg)
            p.setTransform(self._transform(r))
            p.drawImage(r, qimg)
            p.resetTransform()
        if qimg is not None:
            self._draw_references(p, qimg)
        if self.show_overlay:
            self._draw_overlay(p)
        self._draw_processing_label(p)
        if self.series is None:
            p.setPen(QColor(110, 110, 110))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Trascina qui una serie\no fai doppio clic nell'elenco")
        elif getattr(self, "_error", None):
            p.setPen(QColor(230, 80, 80))
            p.drawText(self.rect().adjusted(10, 10, -10, -10),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       f"Impossibile decodificare l'immagine:\n{self._error}")
        pen = QPen(QColor(255, 196, 0) if self.active else QColor(60, 60, 60))
        pen.setWidth(2 if self.active else 1)
        p.setPen(pen)
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        p.end()

    # ------------------------------------------- linee di riferimento / cursore
    def pixel_to_screen(self, x: float, y: float) -> QPointF:
        q = self._qimage
        r = self._image_rect(q)
        local = QPointF(r.x() + (x + 0.5) / q.width() * r.width(),
                        r.y() + (y + 0.5) / q.height() * r.height())
        return self._transform(r).map(local)

    def screen_to_pixel(self, pos: QPointF) -> tuple[float, float]:
        q = self._qimage
        r = self._image_rect(q)
        local = self._transform(r).inverted()[0].map(QPointF(pos))
        return ((local.x() - r.x()) / r.width() * q.width() - 0.5,
                (local.y() - r.y()) / r.height() * q.height() - 0.5)

    def screen_direction(self, dx: float, dy: float) -> tuple[float, float]:
        """Direzione sullo schermo → direzione nelle coordinate immagine (colonna, riga)."""
        inv = self._transform(QRectF(0, 0, 1, 1)).inverted()[0]
        a, b = inv.map(QPointF(0, 0)), inv.map(QPointF(dx, dy))
        return b.x() - a.x(), b.y() - a.y()

    def current_plane(self):
        from .geometry import plane_of

        return plane_of(self.series, self.index) if self.series is not None else None

    def _draw_references(self, p: QPainter, qimg: QImage):
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        clip = QPainterPath()
        clip.addPolygon(self._screen_polygon(qimg))
        p.setClipPath(clip)
        if self.show_ref_lines:
            for (x0, y0), (x1, y1), color, label in self.ref_lines:
                a, b = self.pixel_to_screen(x0, y0), self.pixel_to_screen(x1, y1)
                pen = QPen(color, 1.5)
                p.setPen(pen)
                p.drawLine(a, b)
                if label:
                    p.drawText(a + QPointF(4, -4) if a.y() > 20 else a + QPointF(4, 14), label)
        plane = self.current_plane()
        if self.cursor_patient is not None and plane is not None:
            dist = abs(plane.distance(self.cursor_patient))
            tol = max(plane.thickness, self.series.pixel_spacing[0], 1.0) * 0.75
            spacing = self.series.slice_positions()
            if spacing is not None and len(spacing) > 1:
                tol = max(tol, float(np.median(np.abs(np.diff(spacing)))) * 0.6)
            if dist <= tol:
                c = self.pixel_to_screen(*plane.to_pixel(self.cursor_patient))
                p.setPen(QPen(QColor(0, 255, 120), 1.5))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    p.drawLine(c + QPointF(dx * 4, dy * 4), c + QPointF(dx * 14, dy * 14))
                p.drawEllipse(c, 2, 2)
        p.restore()

    def _locate(self, pos: QPointF):
        plane = self.current_plane()
        if plane is None or self._qimage is None:
            return
        x, y = self.screen_to_pixel(pos)
        self.locateRequested.emit(self, plane.to_patient(x, y))

    def processing_label(self) -> str:
        """Scritta che dice se l'immagine mostrata è elaborata (vuota se non lo è)."""
        if self.series is None or self.filter is None:
            return ""
        desc = self.processing_description()
        if not desc:
            return ""
        if self.show_original:
            return "ORIGINALE  (elaborazioni sospese, E)"
        return f"IMMAGINE ELABORATA: {desc}"

    def processing_description(self) -> str:
        if self.series is None or self.filter is None:
            return ""
        if self.processing:
            from .processing.pipeline import describe

            return describe(self.processing, self.series)
        return self.filter.name

    def _draw_processing_label(self, p: QPainter):
        # sempre visibile, anche con le scritte nascoste: non confondere elaborata e originale
        text = self.processing_label()
        if not text:
            return
        p.save()
        p.setFont(overlay_font(True))
        fm = p.fontMetrics()
        w, h = fm.horizontalAdvance(text) + 12, fm.height() + 4
        x = (self.width() - w) / 2
        y = 6 + (fm.height() * 3 + 6 if self.show_overlay and self.width() < 2.6 * w else 0)
        box = QRectF(x, y, w, h)
        color = QColor(120, 200, 255) if self.show_original else QColor(255, 196, 0)
        p.fillRect(box, QColor(0, 0, 0, 170))
        p.setPen(color)
        p.drawRect(box)
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()

    def _draw_overlay(self, p: QPainter):
        s = self.series
        if s is None:
            return
        font = overlay_font()
        p.setFont(font)
        m = 6
        r = self.rect().adjusted(m, m, -m, -m)
        p.setPen(QColor(230, 230, 230))
        tl = [s.patient_name, s.patient_id, s.study_description]
        tr = [f"Se: {s.series_number}  {s.modality}", s.description, s.plane.value]
        bl = [f"Img: {self.index + 1} / {len(s)}"]
        pos = self.current_position()
        if pos is not None:
            bl.append(f"Pos: {pos:.1f} mm")
        if s.slice_thickness:
            bl.append(f"Spess.: {s.slice_thickness:g} mm")
        if self._pixel_value:
            bl.append(self._pixel_value)
        br = [f"W: {self.width_:.0f}  L: {self.center:.0f}", f"Zoom: {self.zoom:.2f}x"]
        self._br_has_wl = True
        if self.has_orientation():
            parts = []
            if self.rotation % 360:
                parts.append(f"Rot. {self.rotation:+.0f}°")
            if self.flip_h:
                parts.append("Spec. ↔")
            if self.flip_v:
                parts.append("Spec. ↕")
            br.append("  ".join(parts))
        link_txt = "Sync ●" if self.linked else "Sync ○"
        br.append(link_txt)

        A = Qt.AlignmentFlag
        draw_block(p, r, A.AlignTop | A.AlignLeft, tl)
        draw_block(p, r, A.AlignTop | A.AlignRight, tr)
        draw_block(p, r, A.AlignBottom | A.AlignLeft, bl)
        # il valore della finestra è cliccabile: si può scrivere il valore desiderato
        rects: list = []
        draw_block(p, r, A.AlignBottom | A.AlignRight, br, rects)
        self._wl_rect = rects[0].adjusted(-4, -2, 4, 0)
        # anche lo zoom è cliccabile
        self._zoom_rect = rects[1].adjusted(-4, 0, 4, 2)

        ori = s.orientation
        if ori is not None:
            row, col = ori[:3], ori[3:]
            sy, sx = s.pixel_spacing

            def patient_dir(dx, dy):  # direzione schermo → direzione nel paziente
                cx, cy = self.screen_direction(dx, dy)
                return cx * row + cy * col

            right, down = patient_dir(1, 0), patient_dir(0, 1)
            # la lettera in alto va sotto le scritte se si sovrappongono
            draw_letters(p, self.width(), self.height(), right, down, 0)

        # Barra di scorrimento verticale
        if len(s) > 1:
            x = self.width() - 4
            top, bottom = 40, self.height() - 60
            p.setPen(QPen(QColor(80, 80, 80), 2))
            p.drawLine(x, top, x, bottom)
            y = top + (bottom - top) * self.index / (len(s) - 1)
            p.setPen(QPen(QColor(255, 196, 0), 4))
            p.drawLine(x, int(y) - 4, x, int(y) + 4)

    # ---------------------------------------------------------------- mouse
    def mousePressEvent(self, e):
        self.activated.emit(self)
        self._drag_start = e.position()
        self._drag_button = e.button()
        self._drag_state = (self.center, self.width_, self.zoom, QPointF(self.pan), self.index)
        c = QPointF(self.width() / 2 + self.pan.x(), self.height() / 2 + self.pan.y())
        self._rot_start = (self.rotation, np.degrees(np.arctan2(e.position().y() - c.y(),
                                                                e.position().x() - c.x())), c)
        if e.button() == Qt.MouseButton.RightButton:
            self._drag_start = None  # tasto destro: solo menu contestuale
            return
        if (e.button() == Qt.MouseButton.LeftButton and self.show_overlay and self.series
                is not None and self._wl_rect.contains(e.position())):
            self._drag_start = None
            self.edit_window_values(e.globalPosition().toPoint())
            return
        if (e.button() == Qt.MouseButton.LeftButton and self.show_overlay and self.series
                is not None and self._zoom_rect.contains(e.position())):
            self._drag_start = None
            self.edit_zoom(e.globalPosition().toPoint())
            return
        if e.button() == Qt.MouseButton.LeftButton and (
                self.mouse_mode == "locate" or e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self._drag_button = "locate"
            self._locate(e.position())

    def mouseMoveEvent(self, e):
        self._update_pixel_value(e.position())
        if self._drag_start is None:
            over_wl = self.show_overlay and self._wl_rect.contains(e.position())
            over_zoom = self.show_overlay and self._zoom_rect.contains(e.position())
            self.setCursor(Qt.CursorShape.PointingHandCursor if over_wl or over_zoom
                           else Qt.CursorShape.ArrowCursor)
            self.setToolTip("Clic per scrivere i valori della finestra" if over_wl
                            else "Clic per scrivere lo zoom" if over_zoom else "")
            return
        d = e.position() - self._drag_start
        c0, w0, z0, pan0, idx0 = self._drag_state
        btn = self._drag_button
        mode = self.mouse_mode
        if btn == "locate":
            self._locate(e.position())
            return
        if btn == Qt.MouseButton.MiddleButton:
            mode = "pan"
        if mode == "window":
            scale = max(w0, 1.0) / 300.0
            self.set_window(c0 - d.y() * scale, w0 + d.x() * scale)
        elif mode == "zoom":
            self.zoom = float(np.clip(z0 * (1.01 ** (-d.y())), ZOOM_MIN, ZOOM_MAX))
            self.update()
        elif mode == "pan":
            self.pan = pan0 + d
            self.update()
        elif mode == "scroll":
            self.set_index(idx0 + int(d.y() / 4), user=True)
        elif mode == "rotate":
            rot0, ang0, c = self._rot_start
            ang = np.degrees(np.arctan2(e.position().y() - c.y(), e.position().x() - c.x()))
            new = rot0 + ang - ang0
            snap = round(new / 45.0) * 45.0  # "calamita" sui multipli di 45°
            self.set_rotation(snap if abs(new - snap) < 2.0 else new)

    def mouseReleaseEvent(self, e):
        self._drag_start = None

    def mouseDoubleClickEvent(self, e):
        self.maximizeRequested.emit(self)

    def wheelEvent(self, e):
        self.activated.emit(self)
        steps = e.angleDelta().y() / 120
        if steps == 0:
            return
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom = float(np.clip(self.zoom * (1.15 ** steps), ZOOM_MIN, ZOOM_MAX))
            self.update()
            return
        step = -1 if steps > 0 else 1
        n = max(1, int(abs(steps)))
        self.scroll(step * n)

    def event(self, e):
        # pinch sul trackpad (macOS) → zoom
        if e.type() == QEvent.Type.NativeGesture and \
                e.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self.zoom = float(np.clip(self.zoom * (1 + e.value()), ZOOM_MIN, ZOOM_MAX))
            self.update()
            return True
        return super().event(e)

    def leaveEvent(self, e):
        self._pixel_value = None
        self.update()

    def _update_pixel_value(self, pos):
        qimg = self._qimage
        if qimg is None or self.series is None:
            return
        fx, fy = self.screen_to_pixel(pos)
        x, y = int(np.floor(fx + 0.5)), int(np.floor(fy + 0.5))
        if not (0 <= x < qimg.width() and 0 <= y < qimg.height()):
            if self._pixel_value:
                self._pixel_value = None
                self.update()
            return
        try:
            img = self.series.pixels(self.index)
            v = img[y, x]
            unit = " HU" if self.series.modality == "CT" else ""
            self._pixel_value = (f"({x}, {y})  {v:.0f}{unit}" if img.ndim == 2
                                 else f"({x}, {y})  RGB {tuple(int(c) for c in v)}")
        except Exception:
            self._pixel_value = None
        self.update()

    def contextMenuEvent(self, e):
        self.activated.emit(self)
        menu = QMenu(self)
        a = QAction("Sincronizza questa finestra", menu, checkable=True, checked=self.linked)
        a.toggled.connect(self._set_linked)
        menu.addAction(a)
        menu.addAction("Ripristina vista", self.reset_view)
        inv = QAction("Inverti scala di grigi", menu, checkable=True, checked=self.invert)
        inv.toggled.connect(lambda v: (setattr(self, "invert", v), self.update()))
        menu.addAction(inv)
        omenu = menu.addMenu("Orientamento")
        add_orientation_actions(omenu, self)
        wmenu = menu.addMenu("Finestra")
        wmenu.addAction("Scrivi i valori…", lambda: self.edit_window_values())
        menu.addAction("Scrivi lo zoom…", lambda: self.edit_zoom())
        wmenu.addAction("Predefinita", lambda: self.set_window(*self.series.default_window())
                        if self.series else None)
        for name, (c, w) in WINDOW_PRESETS.items():
            wmenu.addAction(f"{name}  (L {c} / W {w})", lambda c=c, w=w: self.set_window(c, w))
        fmenu = menu.addMenu("Elaborazioni")
        fmenu.addAction("Pannello elaborazioni…", self.processingPanelRequested.emit)
        orig = QAction("Mostra originale (E)", fmenu, checkable=True, checked=self.show_original)
        orig.setEnabled(self.filter is not None)
        orig.toggled.connect(self.set_show_original)
        fmenu.addAction(orig)
        none = fmenu.addAction("Nessuna elaborazione", lambda: self.set_processing(()))
        none.setEnabled(self.filter is not None)
        refl = QAction("Mostra linee di riferimento", menu, checkable=True,
                       checked=self.show_ref_lines)
        refl.toggled.connect(lambda v: (setattr(self, "show_ref_lines", v), self.update()))
        menu.addAction(refl)
        menu.addSeparator()
        if self.series is not None:
            menu.addAction("Apri MPR di questa serie", lambda: self.mprRequested.emit(self.series))
            menu.addSeparator()
            menu.addAction("Salva immagine corrente…",
                           lambda: self.saveImageRequested.emit(self, False))
            menu.addAction("Salva come appare (con scritte)…",
                           lambda: self.saveImageRequested.emit(self, True))
            menu.addAction("Esporta serie…", lambda: self.exportRequested.emit(self))
            menu.addSeparator()
        menu.addAction("Svuota finestra", lambda: self.set_series(None))
        menu.exec(e.globalPos())

    def _set_linked(self, v: bool):
        self.linked = v
        self.update()

    def set_filter(self, f: Optional[ImageFilter]):
        self.filter = f
        self.processing = tuple(getattr(f, "config", ()))
        self.show_original = False
        self._qimage_key = None
        self.update()
        self.processingChanged.emit(self)

    def set_processing(self, config) -> None:
        """Applica una combinazione di elaborazioni ((chiave, forza), ...); () = nessuna."""
        from .processing.pipeline import normalize, pipeline_filter

        config = normalize(config)
        if config == self.processing and (self.filter is not None) == bool(config):
            return
        self.set_filter(pipeline_filter(config))

    def set_show_original(self, on: bool) -> None:
        if bool(on) == self.show_original:
            return
        self.show_original = bool(on)
        self._qimage_key = None
        self.update()
        self.processingChanged.emit(self)

    def is_processed(self) -> bool:
        """True se l'immagine mostrata passa dalle elaborazioni."""
        return self.filter is not None and not self.show_original

    # ----------------------------------------------------------- drag&drop
    def dragEnterEvent(self, e):
        if e.mimeData().hasFormat(SERIES_MIME):
            e.acceptProposedAction()

    def dropEvent(self, e):
        key = bytes(e.mimeData().data(SERIES_MIME)).decode()
        self.seriesDropped.emit(self, key)
        e.acceptProposedAction()
