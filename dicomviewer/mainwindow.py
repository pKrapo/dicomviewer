"""Finestra principale: elenco studi/serie, griglia di viewport, toolbar."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PySide6.QtCore import QSettings, QMimeData, QObject, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import QWidgetAction
from PySide6.QtGui import (QAction, QActionGroup, QColor, QDrag, QIcon, QImage, QKeySequence,
                           QPixmap)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDockWidget, QFileDialog, QGridLayout, QInputDialog,
    QLabel, QMainWindow, QMenu, QMessageBox, QProgressDialog, QTabBar, QTabWidget, QToolBar,
    QToolButton,
    QTreeWidget, QTreeWidgetItem, QWidget,
)

from . import __version__
from .loader import load_studies
from .media import looks_like_dicom_media, removable_volumes
from .series import Series, Study
from .dialogs import ExportDialog, MPRSeriesDialog, app_data_folder, default_folder, remember_folder
from .export import (apply_orientation, aspect_resample, export_series, save_image,
                     window_to_uint8, write_mpr_series)
from .jobs import BackgroundTask
from .geometry import are_parallel, nearest_slice, reference_line, same_frame
from .mpr import MPRWidget
from .sync import SyncManager
from .volume import VolumeError, build_volume
from .icons import icon
from .widgets import LayoutPicker
from .viewport import OVERLAY_SIZES, OVERLAY_STYLE, SERIES_MIME, WINDOW_PRESETS, Viewport

LAYOUTS = [(r, c) for r in range(1, 5) for c in range(1, 5)]  # da 1×1 a 4×4


# --------------------------------------------------------------- workers
class ImportWorker(QObject):
    progress = Signal(int, int)
    finished = Signal(list, str)
    failed = Signal(str)

    def __init__(self, root: str):
        super().__init__()
        self.root = root
        self.cancel = False

    def run(self):
        try:
            studies = load_studies(self.root, self.progress.emit, lambda: self.cancel)
            self.finished.emit(studies, self.root)
        except Exception as exc:  # pragma: no cover
            self.failed.emit(str(exc))


class ThumbnailWorker(QObject):
    ready = Signal(str, object)  # chiave serie, array uint8
    done = Signal()

    def __init__(self, items: list[tuple[str, Series]]):
        super().__init__()
        self.items = items

    def run(self):
        for key, s in self.items:
            try:
                img = s.pixels(len(s) // 2)
                if img.ndim == 2:
                    c, w = s.default_window()
                    img = np.clip((img - (c - w / 2)) * (255.0 / w), 0, 255).astype(np.uint8)
                    if s.photometric == "MONOCHROME1":
                        img = 255 - img
                step = max(1, max(img.shape[:2]) // 96)
                self.ready.emit(key, np.ascontiguousarray(img[::step, ::step]))
            except Exception:
                pass
        self.done.emit()


class ImportJob(QObject):
    """Gestisce un'importazione: vive nel thread GUI, così i suoi slot
    (barra di avanzamento, risultati) vengono eseguiti nel thread corretto."""

    def __init__(self, win: "MainWindow", path: str):
        super().__init__(win)
        self.win, self.path = win, path
        self.dlg = QProgressDialog("Lettura delle immagini…", "Annulla", 0, 0, win)
        self.dlg.setWindowTitle("Importazione")
        self.dlg.setWindowModality(Qt.WindowModality.WindowModal)
        self.dlg.setMinimumDuration(300)
        self.worker = ImportWorker(path)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.dlg.canceled.connect(self.on_cancel)

    def start(self):
        self.thread.start()

    def on_cancel(self):
        self.worker.cancel = True

    def on_progress(self, done: int, total: int):
        self.dlg.setMaximum(total)
        self.dlg.setValue(done)
        self.dlg.setLabelText(f"Lettura delle immagini… {done}/{total}")

    def _finish(self):
        self.dlg.close()
        self.thread.quit()
        self.thread.wait()
        if self in self.win._jobs:
            self.win._jobs.remove(self)

    def on_finished(self, studies: list, root: str):
        self._finish()
        self.win._import_done(studies, root)

    def on_failed(self, msg: str):
        self._finish()
        QMessageBox.critical(self.win, "Errore di importazione", msg)


class VolumeWorker(QObject):
    progress = Signal(int, int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, series: Series):
        super().__init__()
        self.series = series
        self.cancel = False

    def run(self):
        try:
            vol = build_volume(self.series, self.progress.emit, lambda: self.cancel)
            self.finished.emit(vol)
        except VolumeError as exc:
            self.failed.emit(str(exc))
        except MemoryError:
            self.failed.emit("Memoria insufficiente per caricare il volume.")
        except Exception as exc:  # pragma: no cover
            self.failed.emit(f"Errore: {exc}")


class VolumeJob(QObject):
    """Costruisce il volume per l'MPR in background (slot eseguiti nel thread GUI)."""

    def __init__(self, win: "MainWindow", series: Series):
        super().__init__(win)
        self.win, self.series = win, series
        self.dlg = QProgressDialog("Caricamento del volume per l'MPR…", "Annulla", 0, len(series), win)
        self.dlg.setWindowTitle("MPR")
        self.dlg.setWindowModality(Qt.WindowModality.WindowModal)
        self.dlg.setMinimumDuration(300)
        self.worker = VolumeWorker(series)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.dlg.canceled.connect(self.on_cancel)

    def start(self):
        self.thread.start()

    def on_cancel(self):
        self.worker.cancel = True

    def on_progress(self, done: int, total: int):
        self.dlg.setMaximum(total)
        self.dlg.setValue(done)

    def _finish(self):
        self.dlg.close()
        self.thread.quit()
        self.thread.wait()
        if self in self.win._jobs:
            self.win._jobs.remove(self)

    def on_finished(self, vol):
        self._finish()
        self.win._mpr_ready(vol)

    def on_failed(self, msg: str):
        self._finish()
        if msg != "Annullato":
            QMessageBox.warning(self.win, "MPR non disponibile", msg)


# ------------------------------------------------------------ series tree
STUDY_ROLE = Qt.ItemDataRole.UserRole + 1


class SeriesTree(QTreeWidget):
    deleteRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setIconSize(QSize(64, 64))
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        # più elementi selezionabili (Cmd/Ctrl o Maiusc + clic) per rimuoverli insieme
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.deleteRequested.emit()
            return
        super().keyPressEvent(e)

    def startDrag(self, actions):
        item = self.currentItem()
        key = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        if not key:
            return
        mime = QMimeData()
        mime.setData(SERIES_MIME, key.encode())
        drag = QDrag(self)
        drag.setMimeData(mime)
        if not item.icon(0).isNull():
            drag.setPixmap(item.icon(0).pixmap(64, 64))
        drag.exec(Qt.DropAction.CopyAction)


# ------------------------------------------------------------ main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"DICOM Viewer {__version__}")
        self.resize(1400, 900)
        self.setAcceptDrops(True)
        self.studies: list[Study] = []
        self.series_by_key: dict[str, Series] = {}
        self.viewports: list[Viewport] = []
        self.active: Optional[Viewport] = None
        self.maximized: Optional[Viewport] = None
        self.sync = SyncManager()
        self.rows, self.cols = 1, 2
        self._threads: list[QThread] = []
        self._jobs: list[ImportJob] = []
        self._known_volumes = set(removable_volumes())
        self._asked_volumes: set[str] = set()

        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(2)
        self.grid_host.setStyleSheet("background:#111;")
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setTabsClosable(True)
        self.tabs.addTab(self.grid_host, "Visualizzatore")
        self.tabs.tabBar().setTabButton(0, QTabBar.ButtonPosition.RightSide, None)
        self.tabs.tabBar().setTabButton(0, QTabBar.ButtonPosition.LeftSide, None)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        self.setCentralWidget(self.tabs)
        self.ref_lines_on = True
        self.ref_lines_all = True

        self.tree = SeriesTree()
        self.tree.itemDoubleClicked.connect(self._tree_double_click)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.deleteRequested.connect(self.remove_selected)
        dock = QDockWidget("Studi e serie", self)
        dock.setObjectName("series_dock")
        dock.setWidget(self.tree)
        dock.setMinimumWidth(300)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.series_dock = dock

        from .processing_panel import ProcessingPanel

        self.processing_panel = ProcessingPanel(lambda: self.active,
                                                lambda: self.viewports[: self.rows * self.cols])
        pdock = QDockWidget("Elaborazioni", self)
        pdock.setObjectName("processing_dock")
        pdock.setWidget(self.processing_panel)
        pdock.setMinimumWidth(260)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, pdock)
        self.processing_dock = pdock

        self._build_actions()
        self.set_layout(1, 2)
        if QSettings().value("overlay/show", True) in (False, "false"):
            self.a_ovl.setChecked(False)
        self.statusBar().showMessage("Apri una cartella o inserisci un CD con immagini DICOM.")

        # Controllo periodico dei supporti rimovibili (CD/DVD/USB)
        self.media_timer = QTimer(self)
        self.media_timer.timeout.connect(self._poll_media)
        self.media_timer.start(3000)

    # --------------------------------------------------------------- UI
    def _build_actions(self):
        tb = QToolBar("Strumenti")
        tb.setObjectName("main_toolbar")
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        tb.setIconSize(QSize(18, 18))
        self.addToolBar(tb)

        file_menu = self.menuBar().addMenu("&File")
        a_open = QAction(icon("open"), "Apri cartella…", self, shortcut=QKeySequence.StandardKey.Open)
        a_open.triggered.connect(self.open_folder_dialog)
        a_cd = QAction(icon("media"), "Importa da CD/DVD/USB…", self, shortcut="Ctrl+D")
        a_cd.triggered.connect(self.import_from_media)
        a_clear = QAction(icon("close"), "Chiudi tutti gli studi", self)
        a_clear.triggered.connect(self.clear_all)
        a_quit = QAction(icon("quit"), "Esci", self, shortcut=QKeySequence.StandardKey.Quit)
        a_quit.triggered.connect(self.close)
        # nella barra degli strumenti scritte brevi (le icone dicono il resto)
        a_open.setIconText("Apri")
        a_cd.setIconText("CD/USB")
        for a in (a_open, a_cd):
            file_menu.addAction(a)
            tb.addAction(a)
        a_export = QAction(icon("export"), "Esporta serie attiva…", self, shortcut="Ctrl+E")
        a_export.triggered.connect(lambda: self.active and self._export_viewport(self.active))
        a_save = QAction(icon("image"), "Salva immagine corrente…", self, shortcut="Ctrl+S")
        a_save.triggered.connect(self._save_current_image)
        file_menu.addAction(a_export)
        file_menu.addAction(a_save)
        file_menu.addSeparator()
        file_menu.addAction(a_clear)
        file_menu.addAction(a_quit)
        tb.addSeparator()

        view_menu = self.menuBar().addMenu("&Visualizza")
        lay_menu = view_menu.addMenu(icon("layout"), "Layout")
        group = QActionGroup(self)
        for r, c in LAYOUTS:
            if c == 1 and r > 1:
                lay_menu.addSeparator()
            a = QAction(f"{r}×{c}", self, checkable=True)
            a.setChecked((r, c) == (self.rows, self.cols))
            a.triggered.connect(lambda _=False, r=r, c=c: self.set_layout(r, c))
            group.addAction(a)
            lay_menu.addAction(a)
        self.layout_group = group
        # pulsante con griglia 4×4 (come nei PACS)
        self.layout_button = QToolButton()
        self.layout_button.setIcon(icon("layout"))
        self.layout_button.setText("Layout")
        self.layout_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.layout_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        picker_menu = QMenu(self.layout_button)
        self.layout_picker = LayoutPicker()
        wa = QWidgetAction(picker_menu)
        wa.setDefaultWidget(self.layout_picker)
        picker_menu.addAction(wa)
        self.layout_picker.chosen.connect(lambda r, c: (picker_menu.close(), self.set_layout(r, c)))
        self.layout_button.setMenu(picker_menu)
        self.layout_button.setToolTip("Scegli quante finestre affiancare (fino a 4×4)")
        tb.addWidget(self.layout_button)
        for r, c in [(1, 1), (1, 2), (2, 2)]:  # scorciatoie rapide
            a = QAction(icon(f"layout_{r}x{c}"), f"{r}×{c}", self)
            a.setToolTip(f"Layout {r}×{c}")
            a.triggered.connect(lambda _=False, r=r, c=c: self.set_layout(r, c))
            tb.addAction(a)
            tb.widgetForAction(a).setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        tb.addSeparator()

        tb.addWidget(QLabel(" Mouse: "))
        mgroup = QActionGroup(self)
        for mode, label, key in [("window", "Finestra W/L", "W"), ("pan", "Sposta", "P"),
                                 ("zoom", "Zoom", "Z"), ("scroll", "Scorri", "X"),
                                 ("rotate", "Ruota", "T"), ("locate", "Localizza", "L")]:
            a = QAction(icon(mode), label, self, checkable=True, shortcut=key)
            if mode == "window":
                a.setIconText("W/L")
            a.setChecked(mode == "window")
            a.triggered.connect(lambda _=False, m=mode: self.set_mouse_mode(m))
            mgroup.addAction(a)
            tb.addAction(a)
            view_menu.addAction(a)
        a_zoom = QAction(icon("zoom_value"), "Scrivi lo zoom…", self, shortcut="Shift+Z")
        a_zoom.setToolTip("Scrivi il valore dello zoom (anche: clic su \"Zoom\" in basso a destra)")
        a_zoom.triggered.connect(self._edit_zoom)
        view_menu.addAction(a_zoom)
        tb.addSeparator()

        self.a_sync = QAction(icon("sync"), "Sincronizza scorrimento", self, checkable=True, checked=True,
                              shortcut="S")
        self.a_sync.setIconText("Sincronizza")
        self.a_sync.toggled.connect(self._toggle_sync)
        tb.addAction(self.a_sync)
        view_menu.addSeparator()
        view_menu.addAction(self.a_sync)
        a_ref = QAction(icon("ref_lines"), "Linee di riferimento", self, checkable=True, checked=True,
                        shortcut="Ctrl+R")
        a_ref.setIconText("Linee rif.")
        a_ref.toggled.connect(self._toggle_ref_lines)
        a_ref_all = QAction("Linee di riferimento da tutte le finestre", self, checkable=True,
                            checked=True)
        a_ref_all.toggled.connect(self._toggle_ref_all)
        a_clear_cursor = QAction(icon("locate"), "Nascondi localizzatore", self, shortcut="Esc")
        a_clear_cursor.triggered.connect(self.clear_cursor)
        view_menu.addAction(a_ref)
        view_menu.addAction(a_ref_all)
        view_menu.addAction(a_clear_cursor)
        tb.addAction(a_ref)
        tb.addSeparator()
        a_mpr = QAction(icon("mpr"), "MPR", self, shortcut="M")
        a_mpr.setToolTip("Apre la ricostruzione multiplanare della serie nella finestra attiva (M)")
        a_mpr.triggered.connect(lambda: self.active and self.active.series
                                and self.open_mpr(self.active.series))
        tb.addAction(a_mpr)
        view_menu.addSeparator()
        view_menu.addAction(a_mpr)
        tb.addSeparator()

        a_reset = QAction(icon("reset"), "Ripristina", self, shortcut="R")
        a_reset.triggered.connect(self._reset_current)
        a_inv = QAction(icon("invert"), "Inverti", self, shortcut="I")
        a_inv.triggered.connect(self._invert_active)
        a_ovl = QAction(icon("info"), "Mostra informazioni", self, checkable=True, checked=True, shortcut="O")
        a_ovl.toggled.connect(self._toggle_overlay)
        for a in (a_reset, a_inv):
            tb.addAction(a)
            view_menu.addAction(a)
        view_menu.addAction(a_ovl)
        self.a_ovl = a_ovl
        size_menu = view_menu.addMenu("Dimensione scritte")
        size_group = QActionGroup(self)
        saved = int(QSettings().value("overlay/size", OVERLAY_STYLE["size"]))
        OVERLAY_STYLE["size"] = saved
        for name, pt in OVERLAY_SIZES.items():
            a = QAction(f"{name} ({pt} pt)", self, checkable=True, checked=pt == saved)
            a.triggered.connect(lambda _=False, pt=pt: self.set_overlay_size(pt))
            size_group.addAction(a)
            size_menu.addAction(a)
        size_menu.addSeparator()
        a_bigger = QAction("Più grandi", self, shortcut="Ctrl++")
        a_bigger.triggered.connect(lambda: self.set_overlay_size(OVERLAY_STYLE["size"] + 1))
        a_smaller = QAction("Più piccole", self, shortcut="Ctrl+-")
        a_smaller.triggered.connect(lambda: self.set_overlay_size(OVERLAY_STYLE["size"] - 1))
        size_menu.addAction(a_bigger)
        size_menu.addAction(a_smaller)
        self.size_group = size_group
        orient_menu = self.menuBar().addMenu("&Orientamento")
        for key, label, sc in [("cw", "Ruota 90° in senso orario", "]"),
                               ("ccw", "Ruota 90° in senso antiorario", "["),
                               ("180", "Ruota 180°", None),
                               (None, None, None),
                               ("h", "Specchia destra/sinistra", "H"),
                               ("v", "Specchia su/giù", "V"),
                               (None, None, None),
                               ("free", "Rotazione libera (angolo)…", None),
                               ("reset", "Ripristina orientamento", "Shift+R")]:
            if key is None:
                orient_menu.addSeparator()
                continue
            a = QAction(label, self)
            if sc:
                a.setShortcut(sc)
            a.triggered.connect(lambda _=False, k=key: self._orient(k))
            orient_menu.addAction(a)
        orient_menu.addSeparator()
        orient_menu.addAction("Rotazione libera col mouse: strumento \"Ruota\" (T)").setEnabled(False)
        tb_orient = QToolButton()
        tb_orient.setText("Orientamento")
        tb_orient.setIcon(icon("orientation"))
        tb_orient.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        tb_orient.setMenu(orient_menu)
        tb_orient.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        tb.addWidget(tb_orient)
        view_menu.addAction(self.series_dock.toggleViewAction())

        wl_menu = self.menuBar().addMenu("&Finestra")
        a_wl = QAction(icon("window"), "Scrivi i valori della finestra…", self, shortcut="Shift+W")
        a_wl.triggered.connect(self._edit_window_values)
        wl_menu.addAction(a_wl)
        wl_menu.addSeparator()
        for i, (name, (c, w)) in enumerate(WINDOW_PRESETS.items(), 1):
            a = QAction(f"{name}  (L {c} / W {w})", self, shortcut=f"F{i + 1}")
            a.triggered.connect(lambda _=False, c=c, w=w: self._apply_window(c, w))
            wl_menu.addAction(a)
        a_def = QAction("Predefinita", self, shortcut="F1")
        a_def.triggered.connect(lambda: self._apply_window(None, None))
        wl_menu.insertAction(wl_menu.actions()[2], a_def)

        self.proc_menu = self.menuBar().addMenu("&Elaborazione")
        a_panel = self.processing_dock.toggleViewAction()
        a_panel.setText("Pannello elaborazioni")
        a_panel.setIcon(icon("panel"))
        self.proc_menu.addAction(a_panel)
        view_menu.addAction(a_panel)
        self.a_original = QAction(icon("original"), "Mostra originale (finestra attiva)", self, shortcut="E")
        self.a_original.setToolTip("Alterna immagine elaborata e originale (E)")
        self.a_original.triggered.connect(self._toggle_original)
        self.proc_menu.addAction(self.a_original)
        self.proc_menu.addSeparator()
        self.proc_menu.addAction("Copia le elaborazioni della finestra attiva in tutte",
                                 self._copy_processing_to_all)
        self.proc_menu.addAction("Nessuna elaborazione (finestra attiva)",
                                 lambda: self.active and self.active.set_processing(()))
        self.proc_menu.addAction("Nessuna elaborazione (tutte le finestre)",
                                 lambda: [v.set_processing(()) for v in self.viewports])

        help_menu = self.menuBar().addMenu("&Aiuto")
        help_menu.addAction(icon("keys"), "Comandi", self._show_help)

    def _toggle_original(self):
        vp = self.active
        if vp is None or vp.filter is None:
            return
        on = not vp.show_original
        targets = (self.visible_viewports() if self.processing_panel.apply_all.isChecked()
                   else [vp])
        for v in targets:
            if v.filter is not None:
                v.set_show_original(on)

    def _copy_processing_to_all(self):
        if self.active is None:
            return
        for v in self.viewports:
            if v is not self.active:
                v.set_processing(self.active.processing)

    def _on_processing_changed(self, vp):
        if vp is self.active:
            self.processing_panel.refresh()

    def _show_processing_panel(self):
        self.processing_dock.show()
        self.processing_dock.raise_()

    def _show_help(self):
        QMessageBox.information(self, "Comandi", (
            "Rotella: scorre le immagini\n"
            "Ctrl + rotella: zoom\n"
            "Tasto sinistro: strumento selezionato (W/L, Sposta, Zoom, Scorri)\n"
            "Clic destro: menu (finestra, MPR, salva, esporta…)\n"
            "Zoom: Ctrl + rotella, pinch sul trackpad o strumento Zoom (Z) —\n"
            "    clic sul valore dello zoom (o Maiusc+Z) per scriverlo\n"
            "Tasto centrale: sposta\n"
            "Doppio clic: la finestra a tutto schermo (come 1×1), di nuovo: torna al layout\n"
            "↑ ↓ / PagSu PagGiù / Home Fine: scorre le immagini\n"
            "Tab: finestra successiva\n"
            "S: attiva/disattiva sincronizzazione\n"
            "Maiusc + clic (o strumento Localizza, L): localizzatore 3D —\n"
            "    le altre finestre vanno alla slice che contiene il punto (Esc per nasconderlo)\n"
            "Ctrl+R: linee di riferimento on/off\n"
            "] / [: ruota 90° orario/antiorario — H / V: specchia dx-sx / su-giù\n"
            "T: strumento Ruota (rotazione libera col mouse) — Maiusc+R: ripristina orientamento\n"
            "M: MPR della serie nella finestra attiva\n"
            "E: alterna immagine elaborata / originale (pannello Elaborazioni a destra)\n"
            "F1–F8: preset di finestra — clic sui valori W/L (o Maiusc+W) per scriverli\n"
            "Ctrl + / Ctrl −: scritte più grandi/piccole — O: mostra/nasconde le scritte\n\n"
            "Trascina una serie dall'elenco in una finestra per visualizzarla.\n"
            "La sincronizzazione collega le finestre con serie sullo stesso piano\n"
            "(assiale con assiale, ecc.). Clic destro → \"Sincronizza questa finestra\"\n"
            "per escludere una singola finestra.\n\n"
            "MPR: trascina il centro del mirino per spostarlo, una linea per\n"
            "traslare quel piano, un cerchietto per ruotare i piani (paracoronali,\n"
            "parasagittali, parassiali, doppio obliqui). \"Piani standard\" ripristina.\n"
            "MPR curva: attiva \"MPR curva\", clicca i punti su una vista (es. l'arcata\n"
            "dentaria su un'assiale), doppio clic o Invio per aprire la ricostruzione;\n"
            "Backspace toglie l'ultimo punto, Esc annulla.\n"
            "\"Crea serie…\" genera una nuova serie dal piano della vista attiva e la\n"
            "salva in DICOM (e, se vuoi, in PNG/JPEG/TIFF/BMP o NumPy)."
        ))

    # ----------------------------------------------------------- layout
    def set_layout(self, rows: int, cols: int):
        self.rows, self.cols = rows, cols
        self.maximized = None
        needed = rows * cols
        while len(self.viewports) < needed:
            vp = Viewport()
            vp.activated.connect(self.set_active)
            vp.sliceChanged.connect(self._on_slice_changed)
            vp.maximizeRequested.connect(self._toggle_maximize)
            vp.seriesDropped.connect(self._on_series_dropped)
            vp.locateRequested.connect(self._on_locate)
            vp.mprRequested.connect(self.open_mpr)
            vp.saveImageRequested.connect(self.save_viewport_image)
            vp.seriesChanged.connect(self._on_processing_changed)
            vp.processingChanged.connect(self._on_processing_changed)
            vp.processingPanelRequested.connect(self._show_processing_panel)
            vp.exportRequested.connect(self._export_viewport)
            vp.mouse_mode = self._mouse_mode()
            vp.show_overlay = getattr(self, "_overlay", True)
            self.viewports.append(vp)
        for vp in self.viewports:
            self.grid.removeWidget(vp)
            vp.hide()
        for i, vp in enumerate(self.viewports[:needed]):
            self.grid.addWidget(vp, i // cols, i % cols)
            vp.show()
        for r in range(4):
            self.grid.setRowStretch(r, 1 if r < rows else 0)
        for c in range(4):
            self.grid.setColumnStretch(c, 1 if c < cols else 0)
        for a in self.layout_group.actions() if hasattr(self, "layout_group") else []:
            a.setChecked(a.text() == f"{rows}×{cols}")
        if hasattr(self, "layout_button"):
            self.layout_button.setText(f"Layout {rows}×{cols} ▾")
            self.layout_picker.current = (rows, cols)
        if self.active not in self.visible_viewports():
            self.set_active(self.viewports[0])
        self.update_references()

    def visible_viewports(self) -> list[Viewport]:
        if self.maximized is not None:
            return [self.maximized]
        return self.viewports[: self.rows * self.cols]

    def _toggle_maximize(self, vp: Viewport):
        """Doppio clic: la finestra occupa tutta la griglia (come 1×1); di nuovo: layout di prima."""
        shown = self.viewports[: self.rows * self.cols]
        if self.maximized is None:
            if vp not in shown or len(shown) == 1:
                return
            for v in shown:
                if v is not vp:
                    v.hide()
            # occupa tutte le righe e colonne (nascondere le altre non basta: la griglia
            # mantiene le proporzioni delle righe/colonne vuote)
            self.grid.removeWidget(vp)
            self.grid.addWidget(vp, 0, 0, self.rows, self.cols)
            self.maximized = vp
        else:
            big = self.maximized
            self.maximized = None
            if big in shown:
                i = shown.index(big)
                self.grid.removeWidget(big)
                self.grid.addWidget(big, i // self.cols, i % self.cols)
            for v in shown:
                v.show()
        self.set_active(vp)
        self.update_references()

    def set_active(self, vp: Viewport):
        if self.active is vp:
            return
        if self.active is not None:
            self.active.active = False
            self.active.update()
        self.active = vp
        vp.active = True
        vp.update()
        self.processing_panel.refresh()
        if vp.series:
            self.statusBar().showMessage(vp.series.label())
        self.update_references()

    def _mouse_mode(self) -> str:
        return getattr(self, "_mouse", "window")

    def set_mouse_mode(self, mode: str):
        self._mouse = mode
        for vp in self.viewports:
            vp.mouse_mode = mode
        for m in self._mpr_widgets():
            m.mouse_mode = self._mpr_mouse_mode(mode)

    @staticmethod
    def _mpr_mouse_mode(mode: str) -> str:
        return {"locate": "window", "rotate": "spin_tool"}.get(mode, mode)

    # ------------------------------------------------------- orientamento
    def _orientation_target(self):
        """Finestra (o vista MPR) a cui applicare rotazioni e specchiature."""
        m = self.current_mpr()
        if m is not None:
            from .mpr import _ViewOrientation

            return _ViewOrientation(m.active) if m.active is not None else None
        return self.active if self.active is not None and self.active.series else None

    def _orient(self, action: str):
        t = self._orientation_target()
        if t is None:
            return
        if action == "cw":
            t.rotate_by(90)
        elif action == "ccw":
            t.rotate_by(-90)
        elif action == "180":
            t.rotate_by(180)
        elif action == "h":
            t.flip_horizontal()
        elif action == "v":
            t.flip_vertical()
        elif action == "free":
            from .viewport import ask_rotation

            val = ask_rotation(self, t.rotation)
            if val is not None:
                t.set_rotation(val)
        elif action == "reset":
            t.reset_orientation()
        if isinstance(t, Viewport):
            self.update_references()

    def _toggle_sync(self, on: bool):
        self.sync.enabled = on
        if on and self.active is not None:
            self.sync.propagate(self.active, self.visible_viewports())
        self.statusBar().showMessage("Sincronizzazione " + ("attiva" if on else "disattivata"), 3000)

    def _toggle_overlay(self, on: bool):
        self._overlay = on
        QSettings().setValue("overlay/show", on)
        for vp in self.viewports:
            vp.show_overlay = on
            vp.update()
        for m in self._mpr_widgets():
            m.show_overlay = on
            m.update_views()

    def set_overlay_size(self, pt: int):
        pt = int(max(7, min(28, pt)))
        OVERLAY_STYLE["size"] = pt
        QSettings().setValue("overlay/size", pt)
        for a in self.size_group.actions():
            a.setChecked(a.text().endswith(f"({pt} pt)"))
        for vp in self.viewports:
            vp.update()
        for m in self._mpr_widgets():
            m.update_views()
        self.statusBar().showMessage(f"Dimensione scritte: {pt} pt", 2000)

    def _edit_window_values(self):
        m = self.current_mpr()
        if m is not None:
            m.edit_window_values()
        elif self.active is not None and self.active.series is not None:
            self.active.edit_window_values()

    def _edit_zoom(self):
        m = self.current_mpr()
        if m is not None:
            if m.active is not None:
                m.active.edit_zoom()
        elif self.active is not None and self.active.series is not None:
            self.active.edit_zoom()

    def _invert_active(self):
        m = self.current_mpr()
        if m is not None:
            m.toggle_invert()
            return
        if self.active:
            self.active.invert = not self.active.invert
            self.active.update()

    def _on_slice_changed(self, vp: Viewport):
        self.sync.propagate(vp, self.viewports[: self.rows * self.cols])
        self.update_references()

    # ------------------------------------------ linee di riferimento / localizzatore
    def update_references(self):
        """Ricalcola le linee che mostrano, su ogni finestra, la slice delle altre."""
        vis = self.visible_viewports()
        planes = {id(v): v.current_plane() for v in vis if v.series is not None}
        for v in self.viewports:
            lines = []
            tgt = planes.get(id(v))
            if self.ref_lines_on and tgt is not None:
                for src in vis:
                    if src is v or id(src) not in planes or planes[id(src)] is None:
                        continue
                    if not self.ref_lines_all and src is not self.active:
                        continue
                    if not same_frame(src.series, v.series):
                        continue
                    seg = reference_line(planes[id(src)], tgt)
                    if seg is None:
                        continue
                    if src is self.active:
                        color = QColor(255, 196, 0)
                    else:
                        color = QColor(90, 190, 255, 200)
                    label = f"{src.series.series_number}:{src.index + 1}"
                    lines.append((seg[0], seg[1], color, label))
            if lines != v.ref_lines:
                v.ref_lines = lines
                v.update()

    def _toggle_ref_lines(self, on: bool):
        self.ref_lines_on = on
        self.update_references()

    def _toggle_ref_all(self, on: bool):
        self.ref_lines_all = on
        self.update_references()

    def _on_locate(self, src: Viewport, point):
        """Localizzatore 3D: porta le altre finestre alla slice che contiene il punto."""
        for v in self.visible_viewports():
            v.cursor_patient = point
            if v is not src and v.series is not None and same_frame(v.series, src.series):
                res = nearest_slice(v.series, point)
                if res is not None:
                    v.sync_pos = None
                    v.set_index(res[0])
            v.update()
        self.update_references()

    def clear_cursor(self):
        for v in self.viewports:
            v.cursor_patient = None
            v.update()

    # ---------------------------------------------------------- keyboard
    def keyPressEvent(self, e):
        m = self.current_mpr()
        if m is not None:
            if m.active is not None:
                m.active.keyPressEvent(e)
            return
        vp = self.active
        k = e.key()
        if vp is not None and vp.series is not None:
            K = Qt.Key
            moves = {K.Key_Up: -1, K.Key_Down: 1, K.Key_Left: -1, K.Key_Right: 1,
                     K.Key_PageUp: -10, K.Key_PageDown: 10}
            if k in moves:
                vp.scroll(moves[k])
                return
            if k == K.Key_Home:
                vp.set_index(0, user=True)
                return
            if k == K.Key_End:
                vp.set_index(len(vp.series) - 1, user=True)
                return
        if k == Qt.Key.Key_Tab:
            vis = self.visible_viewports()
            i = vis.index(self.active) if self.active in vis else -1
            self.set_active(vis[(i + 1) % len(vis)])
            return
        super().keyPressEvent(e)

    def focusNextPrevChild(self, next):  # Tab gestito in keyPressEvent
        return False

    # -------------------------------------------------------------- MPR
    def _mpr_widgets(self) -> list[MPRWidget]:
        return [self.tabs.widget(i) for i in range(1, self.tabs.count())
                if isinstance(self.tabs.widget(i), MPRWidget)]

    def current_mpr(self) -> Optional[MPRWidget]:
        w = self.tabs.currentWidget()
        return w if isinstance(w, MPRWidget) else None

    def open_mpr(self, series: Series):
        for i in range(1, self.tabs.count()):
            w = self.tabs.widget(i)
            if isinstance(w, MPRWidget) and w.volume.series is series:
                self.tabs.setCurrentIndex(i)
                return
        job = VolumeJob(self, series)
        self._jobs.append(job)
        job.start()

    def _mpr_ready(self, vol):
        w = MPRWidget(vol)
        w.createSeriesRequested.connect(lambda w=w: self.create_mpr_series(w))
        w.saveImageRequested.connect(self.save_mpr_image)
        w.mouse_mode = self._mpr_mouse_mode(self._mouse_mode())
        w.show_overlay = getattr(self, "_overlay", True)
        title = f"MPR · {vol.series.series_number} {vol.series.description}"[:40]
        i = self.tabs.addTab(w, title)
        self.tabs.setCurrentIndex(i)
        if vol.warnings:
            self.statusBar().showMessage("Attenzione: " + " ".join(vol.warnings), 10000)

    # ------------------------------------------------------ export / nuove serie
    def create_mpr_series(self, mpr: MPRWidget):
        """Apre la pianificazione (non bloccante): l'anteprima si aggiorna dal vivo."""
        dlg = getattr(mpr, "_series_dialog", None)
        if dlg is not None and dlg.isVisible():
            dlg.raise_()
            dlg.activateWindow()
            return
        dlg = MPRSeriesDialog(mpr, self)
        mpr._series_dialog = dlg
        dlg.setModal(False)
        dlg.accepted.connect(lambda: self._run_mpr_series(mpr, dlg))
        dlg.finished.connect(lambda _: mpr.set_preview(None))
        dlg.show()

    def _run_mpr_series(self, mpr: MPRWidget, dlg: MPRSeriesDialog):
        plan = dlg.plan()
        out_dir = dlg.dicom_dir.path() if dlg.save_dicom.isChecked() else app_data_folder()
        img_fmt = dlg.img_fmt.currentData() if dlg.save_img.isChecked() else None
        img_dir = dlg.img_dir.path()
        window = (mpr.wl_center, mpr.wl_width)
        invert = mpr.invert
        vol = mpr.volume
        saved = dlg.save_dicom.isChecked()

        def work(progress, cancelled):
            n = len(plan)
            total = n * (2 if img_fmt else 1)
            folder = write_mpr_series(vol, plan, out_dir, window,
                                      lambda d, t: progress(d, total), cancelled)
            studies = load_studies(folder)
            img_folder = None
            if img_fmt and studies:
                s = studies[0].series[0]
                img_folder = export_series(s, img_dir, img_fmt, window, invert,
                                           lambda d, t: progress(n + d, total), cancelled)
            return folder, studies, img_folder

        def done(res):
            folder, studies, img_folder = res
            self._import_done(studies, folder)
            msg = f"Serie \"{plan.description}\" creata ({len(plan)} immagini)."
            if saved:
                msg += f"\n\nDICOM salvati in:\n{folder}"
            if img_folder:
                msg += f"\n\nImmagini esportate in:\n{img_folder}"
            QMessageBox.information(self, "Nuova serie", msg)

        BackgroundTask(self, "Crea serie", f"Creazione di {len(plan)} immagini…",
                       work, done).start()

    def export_series_dialog(self, series: Series, window=None, invert=False,
                             orientation=None):
        dlg = ExportDialog(series, window, invert, self, orientation)
        if not dlg.exec():
            return
        o = dlg.options()

        def work(progress, cancelled):
            return export_series(series, o["out_dir"], o["fmt"], o["window"], o["invert"],
                                 progress, cancelled, o["orientation"])

        BackgroundTask(self, "Esporta", f"Esportazione di {len(series)} immagini…", work,
                       lambda folder: QMessageBox.information(
                           self, "Esportazione completata", f"File salvati in:\n{folder}")
                       ).start()

    def _ask_image_path(self, name: str) -> Optional[str]:
        filters = "PNG (*.png);;JPEG (*.jpg);;TIFF (*.tif);;BMP (*.bmp)"
        path, flt = QFileDialog.getSaveFileName(
            self, "Salva immagine", os.path.join(default_folder(), name + ".png"), filters)
        if not path:
            return None
        if not os.path.splitext(path)[1]:
            path += "." + flt.split("*.")[1].rstrip(")")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        remember_folder(os.path.dirname(path))
        return path

    def _export_viewport(self, v: Viewport):
        if v.series is None:
            return
        orient = (v.rotation, v.flip_h, v.flip_v) if v.has_orientation() else None
        self.export_series_dialog(v.series, (v.center, v.width_), v.invert, orient)

    def _save_current_image(self):
        m = self.current_mpr()
        if m is not None and m.active is not None:
            self.save_mpr_image(m.active)
        elif self.active is not None:
            self.save_viewport_image(self.active, False)

    def save_viewport_image(self, vp: Viewport, with_overlay: bool):
        s = vp.series
        if s is None:
            return
        from .export import safe_name

        path = self._ask_image_path(safe_name(f"{s.description}_{vp.index + 1}"))
        if not path:
            return
        try:
            if with_overlay:
                if not vp.grab().save(path):
                    raise OSError("formato non supportato")
            else:
                img = vp._image()
                arr8 = window_to_uint8(img, vp.center, vp.width_, vp.invert,
                                       s.photometric == "MONOCHROME1")
                arr8 = apply_orientation(aspect_resample(arr8, s.pixel_spacing),
                                         vp.rotation, vp.flip_h, vp.flip_v)
                save_image(arr8, path)
            self.statusBar().showMessage(f"Immagine salvata: {path}", 5000)
        except Exception as exc:
            QMessageBox.warning(self, "Errore", f"Impossibile salvare l'immagine:\n{exc}")

    def save_mpr_image(self, view):
        from .export import safe_name

        c = view.ctrl
        path = self._ask_image_path(safe_name(f"MPR_{view.st.plane_name(view.k)}"))
        if not path:
            return
        try:
            arr8 = window_to_uint8(view.rendered_image(), c.wl_center, c.wl_width, c.invert,
                                   c.volume.series.photometric == "MONOCHROME1")
            save_image(arr8, path)
            self.statusBar().showMessage(f"Immagine salvata: {path}", 5000)
        except Exception as exc:
            QMessageBox.warning(self, "Errore", f"Impossibile salvare l'immagine:\n{exc}")

    def _close_tab(self, i: int):
        if i == 0:
            return
        w = self.tabs.widget(i)
        self.tabs.removeTab(i)
        w.deleteLater()  # libera la memoria del volume

    def _apply_window(self, c, w):
        m = self.current_mpr()
        if m is not None:
            m.default_window() if c is None else m.set_window(c, w)
        elif self.active is not None and self.active.series is not None:
            if c is None:
                self.active.set_window(*self.active.series.default_window())
            else:
                self.active.set_window(c, w)

    def _reset_current(self):
        m = self.current_mpr()
        if m is not None:
            m.reset()
        elif self.active is not None:
            self.active.reset_view()

    def _tree_menu(self, pos):
        item = self.tree.itemAt(pos)
        if item is None:
            return
        if not item.isSelected():
            self.tree.clearSelection()
            item.setSelected(True)
        key = item.data(0, Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        if key:
            s = self.series_by_key[key]
            menu.addAction("Mostra nella finestra attiva", lambda: self._tree_double_click(item, 0))
            menu.addAction("Apri MPR", lambda: self.open_mpr(s))
            menu.addAction("Esporta serie…", lambda: self.export_series_dialog(s))
            menu.addSeparator()
        n = len(self.tree.selectedItems())
        if n > 1:
            label = f"Rimuovi {n} elementi dall'elenco"
        elif key:
            label = "Rimuovi serie dall'elenco"
        else:
            label = "Rimuovi studio dall'elenco"
        menu.addAction(label + "\tCanc", self.remove_selected)
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    # ------------------------------------------------------ rimozione
    def remove_selected(self):
        """Rimuove dall'elenco gli studi/serie selezionati (i file non vengono toccati)."""
        studies_by_uid = {st.study_uid: st for st in self.studies}
        series: list[Series] = []
        n_studies = 0
        for item in self.tree.selectedItems():
            key = item.data(0, Qt.ItemDataRole.UserRole)
            uid = item.data(0, STUDY_ROLE)
            if key and key in self.series_by_key:
                series.append(self.series_by_key[key])
            elif uid in studies_by_uid:
                n_studies += 1
                series.extend(studies_by_uid[uid].series)
        series = list({id(s): s for s in series}.values())
        if not series:
            return
        if n_studies and len(series) > 0:
            what = (f"{n_studies} studi" if n_studies > 1 else "lo studio selezionato")
            what += f" ({len(series)} serie)"
        else:
            what = (f"{len(series)} serie" if len(series) > 1
                    else f"la serie \"{series[0].description or series[0].series_number}\"")
        ans = QMessageBox.question(
            self, "Rimuovi dall'elenco",
            f"Rimuovere {what} dall'elenco?\n\nI file sul disco o sul CD non vengono cancellati.")
        if ans != QMessageBox.StandardButton.Yes:
            return
        self.remove_series(series)

    def remove_series(self, series: list[Series]):
        gone = {id(s) for s in series}
        for st in self.studies:
            st.series = [s for s in st.series if id(s) not in gone]
        self.studies = [st for st in self.studies if st.series]
        # finestre e schede MPR che mostravano queste serie
        for vp in self.viewports:
            if vp.series is not None and id(vp.series) in gone:
                vp.set_series(None)
        for i in reversed(range(1, self.tabs.count())):
            w = self.tabs.widget(i)
            if isinstance(w, MPRWidget) and id(w.volume.series) in gone:
                dlg = getattr(w, "_series_dialog", None)
                if dlg is not None:
                    dlg.reject()
                self._close_tab(i)
        # memoria e miniature
        from .series import PIXEL_CACHE

        PIXEL_CACHE.purge({inst.path for s in series for inst in s.instances})
        for s in series:
            getattr(self, "_thumbs", {}).pop(self._key(s), None)
        # serie create dall'MPR senza salvataggio: i file temporanei si possono cancellare
        tmp = os.path.normcase(os.path.abspath(app_data_folder()))
        for s in series:
            dirs = {os.path.dirname(os.path.abspath(i.path)) for i in s.instances}
            for d in dirs:
                if os.path.normcase(d).startswith(tmp + os.sep):
                    import shutil

                    shutil.rmtree(d, ignore_errors=True)
        self._refresh_tree()
        self.update_references()
        self.statusBar().showMessage(f"Rimosse {len(series)} serie dall'elenco", 4000)

    # ----------------------------------------------------------- import
    def open_folder_dialog(self):
        path = QFileDialog.getExistingDirectory(self, "Seleziona la cartella con le immagini DICOM")
        if path:
            self.import_path(path)

    def import_from_media(self):
        vols = removable_volumes()
        if not vols:
            QMessageBox.information(
                self, "Nessun supporto",
                "Non è stato trovato nessun CD/DVD o disco rimovibile.\n"
                "Inserisci il supporto e attendi qualche secondo, oppure usa \"Apri cartella\".")
            return
        if len(vols) == 1:
            self.import_path(vols[0])
            return
        labels = [f"{v}{'  (DICOM)' if looks_like_dicom_media(v) else ''}" for v in vols]
        choice, ok = QInputDialog.getItem(self, "Importa", "Seleziona il supporto:", labels, 0, False)
        if ok:
            self.import_path(vols[labels.index(choice)])

    def _poll_media(self):
        try:
            vols = set(removable_volumes())
        except Exception:
            return
        new = vols - self._known_volumes
        self._known_volumes = vols
        for v in sorted(new):
            if v in self._asked_volumes or not looks_like_dicom_media(v):
                continue
            self._asked_volumes.add(v)
            ans = QMessageBox.question(
                self, "Nuovo supporto rilevato",
                f"È stato inserito un supporto con immagini DICOM:\n{v}\n\nVuoi importarlo?")
            if ans == QMessageBox.StandardButton.Yes:
                self.import_path(v)
        self._asked_volumes &= vols  # se viene espulso, alla reinserzione richiede di nuovo

    def import_path(self, path: str):
        job = ImportJob(self, path)
        self._jobs.append(job)
        job.start()

    def _import_done(self, studies: list[Study], root: str):
        if not studies:
            QMessageBox.warning(self, "Nessuna immagine",
                                f"Non sono state trovate immagini DICOM in:\n{root}")
            return
        known = {s.study_uid: s for s in self.studies}
        new_series: list[Series] = []
        for st in studies:
            if st.study_uid in known:
                existing = {s.series_uid for s in known[st.study_uid].series}
                add = [s for s in st.series if s.series_uid not in existing]
                known[st.study_uid].series.extend(add)
                new_series += add
            else:
                self.studies.append(st)
                known[st.study_uid] = st
                new_series += st.series
        self._refresh_tree()
        n_img = sum(len(s) for s in new_series)
        self.statusBar().showMessage(
            f"Importati {len(studies)} studi, {len(new_series)} serie, {n_img} immagini da {root}")
        # Riempie le finestre vuote con le prime serie importate
        empty = [v for v in self.visible_viewports() if v.series is None]
        for vp, s in zip(empty, [s for s in new_series if len(s) > 1] or new_series):
            vp.set_series(s)
        self.update_references()
        self._start_thumbnails(new_series)

    def _key(self, s: Series) -> str:
        return f"{s.study_uid}|{s.series_uid}|{s.rows}x{s.columns}"

    def _refresh_tree(self):
        self.tree.clear()
        self.series_by_key.clear()
        self._tree_items: dict[str, QTreeWidgetItem] = {}
        for st in self.studies:
            top = QTreeWidgetItem([st.label()])
            top.setData(0, STUDY_ROLE, st.study_uid)
            f = top.font(0)
            f.setBold(True)
            top.setFont(0, f)
            top.setFlags(top.flags() & ~Qt.ItemFlag.ItemIsDragEnabled)
            self.tree.addTopLevelItem(top)
            for s in st.series:
                key = self._key(s)
                self.series_by_key[key] = s
                it = QTreeWidgetItem([s.label()])
                it.setData(0, Qt.ItemDataRole.UserRole, key)
                it.setToolTip(0, f"{s.description}\n{s.rows}×{s.columns}, {len(s)} immagini\n"
                                 f"Piano: {s.plane.value}")
                if key in getattr(self, "_thumbs", {}):
                    it.setIcon(0, self._thumbs[key])
                top.addChild(it)
                self._tree_items[key] = it
            top.setExpanded(True)

    def _start_thumbnails(self, series: list[Series]):
        self._thumbs = getattr(self, "_thumbs", {})
        worker = ThumbnailWorker([(self._key(s), s) for s in series])
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.ready.connect(self._thumb_ready)
        worker.done.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        self._threads.append(thread)
        self._worker_refs = getattr(self, "_worker_refs", []) + [worker]
        thread.start()

    def _thumb_ready(self, key: str, arr: np.ndarray):
        if arr.ndim == 2:
            h, w = arr.shape
            img = QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        else:
            h, w, _ = arr.shape
            img = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        icon = QIcon(QPixmap.fromImage(img))
        self._thumbs[key] = icon
        it = getattr(self, "_tree_items", {}).get(key)
        if it is not None:
            it.setIcon(0, icon)

    def clear_all(self):
        self.studies.clear()
        for vp in self.viewports:
            vp.set_series(None)
        while self.tabs.count() > 1:
            self._close_tab(1)
        self.clear_cursor()
        self.update_references()
        self._refresh_tree()

    # ------------------------------------------------------ series → viewport
    def _tree_double_click(self, item: QTreeWidgetItem, col: int):
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if key and self.active is not None:
            self.tabs.setCurrentIndex(0)
            self.active.set_series(self.series_by_key[key])
            self._align_new(self.active)
            self.update_references()

    def _on_series_dropped(self, vp: Viewport, key: str):
        s = self.series_by_key.get(key)
        if s is not None:
            vp.set_series(s)
            self.set_active(vp)
            self._align_new(vp)
            self.update_references()

    def _align_new(self, vp: Viewport):
        """Una serie appena caricata si porta alla posizione delle altre."""
        if not self.sync.enabled:
            return
        for other in self.visible_viewports():
            if other is not vp and other.linked and other.series is not None:
                from .sync import same_plane

                if same_plane(other.series, vp.series):
                    if (other.series.frame_of_reference_uid
                            and other.series.frame_of_reference_uid == vp.series.frame_of_reference_uid):
                        other.prev_index = other.index
                        self.sync.propagate(other, [vp])
                    return

    # ---------------------------------------------------- drop folder on window
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            p = url.toLocalFile()
            if p:
                self.import_path(p if os.path.isdir(p) else os.path.dirname(p))

    def closeEvent(self, e):
        BackgroundTask.cancel_all()
        for job in list(self._jobs):
            job.worker.cancel = True
            job.dlg.close()
            job.thread.quit()
            job.thread.wait(3000)
        for t in list(self._threads):
            try:
                t.quit()
                t.wait(2000)
            except RuntimeError:  # già distrutto
                pass
        super().closeEvent(e)
