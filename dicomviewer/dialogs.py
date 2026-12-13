"""Finestre di dialogo: creazione serie MPR ed esportazione."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PySide6.QtCore import QSettings, QStandardPaths
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QRadioButton, QVBoxLayout, QWidget)

from .export import IMAGE_FORMATS, plan_mpr_series

SHORT = ["AX", "COR", "SAG"]


def default_folder() -> str:
    s = QSettings()
    last = s.value("export/last_folder", "")
    if last and os.path.isdir(last):
        return last
    docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    return os.path.join(docs or os.path.expanduser("~"), "DicomViewer")


def remember_folder(path: str):
    QSettings().setValue("export/last_folder", path)


def app_data_folder() -> str:
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    path = os.path.join(base or os.path.expanduser("~/.dicomviewer"), "MPR")
    os.makedirs(path, exist_ok=True)
    return path


class FolderPicker(QWidget):
    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(path)
        btn = QPushButton("Sfoglia…")
        btn.clicked.connect(self._browse)
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)

    def _browse(self):
        p = QFileDialog.getExistingDirectory(self, "Scegli la cartella", self.edit.text())
        if p:
            self.edit.setText(p)

    def path(self) -> str:
        return self.edit.text().strip()


def _spin(value, lo, hi, step=0.5, suffix=" mm", decimals=2):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setValue(value)
    return s


class MPRSeriesDialog(QDialog):
    """Parametri per creare una nuova serie dall'MPR."""

    def __init__(self, mpr, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Crea serie dall'MPR")
        self.mpr = mpr
        vol = mpr.volume
        st = mpr.state
        self._auto_desc = True

        form = QFormLayout()
        self.plane = QComboBox()
        for k in range(3):
            self.plane.addItem(st.plane_name(k))
        active = mpr.views.index(mpr.active) if mpr.active in mpr.views else 1
        self.plane.setCurrentIndex(active)
        form.addRow("Piano:", self.plane)

        self.range_all = QRadioButton("Tutto il volume")
        self.range_part = QRadioButton("Intervallo attorno al mirino:")
        self.range_all.setChecked(True)
        self.r_from = _spin(-50, -2000, 0, 5)
        self.r_to = _spin(50, 0, 2000, 5)
        rl = QHBoxLayout()
        rl.addWidget(self.range_part)
        rl.addWidget(QLabel("da"))
        rl.addWidget(self.r_from)
        rl.addWidget(QLabel("a"))
        rl.addWidget(self.r_to)
        rbox = QVBoxLayout()
        rbox.addWidget(self.range_all)
        rbox.addLayout(rl)
        form.addRow("Estensione:", rbox)

        default_sp = 3.0 if vol.min_spacing < 3 else round(vol.min_spacing, 2)
        self.spacing = _spin(default_sp, 0.1, 100, 0.5)
        form.addRow("Distanza fra le immagini:", self.spacing)
        self.thick = _spin(default_sp, 0, 100, 0.5)
        self.mode = QComboBox()
        self.mode.addItems(["Media", "MIP", "MinIP"])
        tl = QHBoxLayout()
        tl.addWidget(self.thick)
        tl.addWidget(self.mode)
        tl.addWidget(QLabel("(0 = piano sottile)"))
        form.addRow("Spessore:", tl)
        self.pixel = _spin(round(vol.min_spacing, 3), 0.1, 10, 0.1, decimals=3)
        form.addRow("Dimensione pixel:", self.pixel)
        self.desc = QLineEdit()
        self.desc.textEdited.connect(lambda _: setattr(self, "_auto_desc", False))
        form.addRow("Descrizione serie:", self.desc)
        self.info = QLabel()
        self.info.setStyleSheet("color:#d9a400;")
        form.addRow("", self.info)

        out = QGroupBox("Salvataggio")
        ol = QFormLayout(out)
        ol.addRow(QLabel("La nuova serie viene sempre aggiunta all'elenco e si può aprire "
                         "nelle finestre."))
        self.save_dicom = QCheckBox("Salva come DICOM in:")
        self.save_dicom.setChecked(True)
        self.dicom_dir = FolderPicker(default_folder())
        ol.addRow(self.save_dicom, self.dicom_dir)
        self.save_img = QCheckBox("Esporta anche come:")
        self.img_fmt = QComboBox()
        for k, (_, label) in IMAGE_FORMATS.items():
            self.img_fmt.addItem(label, k)
        self.img_dir = FolderPicker(default_folder())
        il = QVBoxLayout()
        il.addWidget(self.img_fmt)
        il.addWidget(self.img_dir)
        ol.addRow(self.save_img, il)
        self.save_dicom.toggled.connect(self.dicom_dir.setEnabled)
        self.save_img.toggled.connect(self.img_fmt.setEnabled)
        self.save_img.toggled.connect(self.img_dir.setEnabled)
        self.img_fmt.setEnabled(False)
        self.img_dir.setEnabled(False)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Crea serie")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        self.ok_button = bb.button(QDialogButtonBox.StandardButton.Ok)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(out)
        lay.addWidget(bb)

        for w in (self.spacing, self.thick, self.pixel, self.r_from, self.r_to):
            w.valueChanged.connect(self._update)
        for w in (self.plane, self.mode):
            w.currentIndexChanged.connect(self._update)
        self.range_all.toggled.connect(self._update)
        mpr.geometryChanged.connect(self._geometry_changed)
        self.setWindowTitle("Crea serie dall'MPR — l'anteprima è visibile nelle viste")
        self._update()

    def _geometry_changed(self):
        # i nomi dei piani cambiano con le rotazioni del mirino
        for k in range(3):
            self.plane.setItemText(k, self.mpr.state.plane_name(k))
        self._update()

    def done(self, r):
        try:
            self.mpr.geometryChanged.disconnect(self._geometry_changed)
        except (RuntimeError, TypeError):
            pass
        super().done(r)

    def plan(self):
        k = self.plane.currentIndex()
        u, v = self.mpr.state.axes[k]
        part = self.range_part.isChecked()
        slab = self.thick.value()
        mode = ["avg", "mip", "minip"][self.mode.currentIndex()]
        return plan_mpr_series(
            self.mpr.volume, np.array(u), np.array(v), self.mpr.state.center,
            self.spacing.value(), self.r_from.value() if part else None,
            self.r_to.value() if part else None,
            slab if slab > 0.01 else 0.0, mode, self.pixel.value(), self.desc.text().strip())

    def _update(self):
        part = self.range_part.isChecked()
        self.r_from.setEnabled(part)
        self.r_to.setEnabled(part)
        k = self.plane.currentIndex()
        if self._auto_desc:
            tilt = self.mpr.state.tilt(k)
            name = SHORT[k] + (f" obl{tilt:.0f}" if tilt >= 0.5 else "")
            t = self.thick.value()
            kind = ["MPR", "MIP", "MinIP"][self.mode.currentIndex()] if t > 0.01 else "MPR"
            self.desc.setText(f"{kind} {name} {t if t > 0.01 else self.spacing.value():g}mm")
        try:
            p = self.plan()
            self.info.setText(f"Verranno create {len(p)} immagini da {p.width}×{p.height} pixel")
            self.ok_button.setEnabled(True)
            self.mpr.set_preview(p)
        except ValueError as exc:
            self.info.setText(str(exc))
            self.ok_button.setEnabled(False)
            self.mpr.set_preview(None)

    def _accept(self):
        for chk, picker in ((self.save_dicom, self.dicom_dir), (self.save_img, self.img_dir)):
            if chk.isChecked():
                try:
                    os.makedirs(picker.path(), exist_ok=True)
                except OSError as exc:
                    self.info.setText(f"Cartella non valida: {exc}")
                    return
                remember_folder(picker.path())
        self.accept()


class ExportDialog(QDialog):
    """Esporta una serie in DICOM o in un formato immagine."""

    def __init__(self, series, window: Optional[tuple[float, float]] = None,
                 invert: bool = False, parent=None, orientation=None):
        super().__init__(parent)
        self.setWindowTitle("Esporta serie")
        self.series = series
        self.window = window
        form = QFormLayout()
        form.addRow("Serie:", QLabel(series.label()))
        self.fmt = QComboBox()
        self.fmt.addItem("DICOM (copia dei file originali)", "DICOM")
        for k, (_, label) in IMAGE_FORMATS.items():
            self.fmt.addItem(label, k)
        form.addRow("Formato:", self.fmt)
        self.folder = FolderPicker(default_folder())
        form.addRow("Cartella:", self.folder)
        self.win_current = QRadioButton(
            f"Finestra attuale (L {window[0]:.0f} / W {window[1]:.0f})" if window
            else "Finestra attuale")
        self.win_default = QRadioButton("Finestra predefinita della serie")
        self.win_current.setChecked(window is not None)
        self.win_default.setChecked(window is None)
        self.win_current.setEnabled(window is not None)
        wl = QVBoxLayout()
        wl.addWidget(self.win_current)
        wl.addWidget(self.win_default)
        self.invert = QCheckBox("Inverti scala di grigi")
        self.invert.setChecked(invert)
        wl.addWidget(self.invert)
        self.orientation = orientation
        self.apply_orient = QCheckBox("Applica rotazione/specchiatura della finestra")
        self.apply_orient.setChecked(orientation is not None)
        self.apply_orient.setVisible(orientation is not None)
        wl.addWidget(self.apply_orient)
        self.win_box = QWidget()
        self.win_box.setLayout(wl)
        form.addRow("Finestra:", self.win_box)
        self.fmt.currentIndexChanged.connect(self._update)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Esporta")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bb)
        self._update()

    def _update(self):
        self.win_box.setEnabled(self.fmt.currentData() not in ("DICOM", "NumPy"))

    def _accept(self):
        try:
            os.makedirs(self.folder.path(), exist_ok=True)
        except OSError:
            return
        remember_folder(self.folder.path())
        self.accept()

    def options(self) -> dict:
        return dict(fmt=self.fmt.currentData(), out_dir=self.folder.path(),
                    window=self.window if self.win_current.isChecked() else None,
                    invert=self.invert.isChecked(),
                    orientation=self.orientation if self.apply_orient.isChecked() else None)
