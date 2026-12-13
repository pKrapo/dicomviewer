"""Pannello fisso "Elaborazioni": sceglie quali elaborazioni applicare all'immagine.

Le voci vengono dal registro di `processing.pipeline` (una casella per ogni
elaborazione, raggruppate per categoria) e si applicano alla finestra attiva o,
con "Applica a tutte le finestre", a tutte. Le voci non adatte alla modalità della
serie (es. solo RM su una TC) sono disattivate.
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QSlider, QVBoxLayout, QWidget)

from .processing.pipeline import CATEGORIES, ProcessingStep, available_steps, describe, normalize

SLIDER_DELAY_MS = 350  # il ricalcolo parte quando il cursore si ferma


class _StepRow(QWidget):
    changed = Signal()

    def __init__(self, step: ProcessingStep, parent=None):
        super().__init__(parent)
        self.step = step
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(2)
        label = step.label
        note = step.modality_note()
        if note:
            label += f"  ({note})"
        self.check = QCheckBox(label)
        if step.experimental:
            self.check.setStyleSheet("QCheckBox { color: #ffb070; }")
        self.check.setToolTip(step.tooltip)
        self.check.toggled.connect(self._toggled)
        lay.addWidget(self.check)
        self.slider: Optional[QSlider] = None
        self.value_label: Optional[QLabel] = None
        if step.strength:
            st = step.strength
            row = QHBoxLayout()
            row.setContentsMargins(22, 0, 0, 0)
            name = QLabel(st.label + ":")
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(round(st.minimum / st.step), round(st.maximum / st.step))
            self.slider.setValue(round(st.default / st.step))
            self.slider.setToolTip(step.tooltip)
            self.value_label = QLabel()
            self.value_label.setMinimumWidth(32)
            self.slider.valueChanged.connect(self._slider_moved)
            row.addWidget(name)
            row.addWidget(self.slider, 1)
            row.addWidget(self.value_label)
            lay.addLayout(row)
            self.timer = QTimer(self, singleShot=True, interval=SLIDER_DELAY_MS)
            self.timer.timeout.connect(self.changed)
            self._update_value_label()
            self._update_slider_enabled()

    # ---------------------------------------------------------------- valori
    def strength(self) -> float:
        if self.slider is None:
            return 0.0
        return round(self.slider.value() * self.step.strength.step, 3)

    def set_strength(self, v: float) -> None:
        if self.slider is not None:
            self.slider.blockSignals(True)
            self.slider.setValue(round(v / self.step.strength.step))
            self.slider.blockSignals(False)
            self._update_value_label()

    def set_modality_limit(self, modality: str) -> None:
        if self.slider is None:
            return
        st = self.step.strength
        top = round(st.maximum_for(modality) / st.step)
        self.slider.blockSignals(True)
        self.slider.setMaximum(top)
        self.slider.blockSignals(False)
        self._update_value_label()

    def _update_value_label(self):
        if self.value_label is not None:
            self.value_label.setText(f"{self.strength():.1f}".replace(".", ","))

    def _update_slider_enabled(self):
        if self.slider is not None:
            on = self.check.isChecked() and self.check.isEnabled()
            self.slider.setEnabled(on)

    def _toggled(self, _on: bool):
        self._update_slider_enabled()
        self.changed.emit()

    def _slider_moved(self, _v: int):
        self._update_value_label()
        if self.check.isChecked():
            self.timer.start()


class ProcessingPanel(QWidget):
    """Contenuto del pannello. `target()` restituisce la finestra attiva,
    `all_targets()` tutte le finestre visibili."""

    def __init__(self, target: Callable, all_targets: Callable, parent=None):
        super().__init__(parent)
        from .processing import load_plugins

        load_plugins()
        self.target, self.all_targets = target, all_targets
        self._updating = False
        self.rows: list[_StepRow] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        self.target_label = QLabel()
        self.target_label.setWordWrap(True)
        self.target_label.setStyleSheet("color: #bbbbbb;")
        outer.addWidget(self.target_label)

        self.original = QCheckBox("Mostra originale  (E)")
        self.original.setToolTip("Sospende le elaborazioni per confrontare con l'immagine originale")
        self.original.toggled.connect(self._original_toggled)
        outer.addWidget(self.original)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        self.body_layout = QVBoxLayout(body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        self.order_label = QLabel()
        self.order_label.setWordWrap(True)
        outer.addWidget(self.order_label)

        self.apply_all = QCheckBox("Applica a tutte le finestre")
        self.apply_all.setToolTip("Le scelte valgono per tutte le finestre; ogni elaborazione\n"
                                  "si applica solo alle serie della modalità giusta.")
        self.apply_all.setChecked(QSettings().value("processing/apply_all", False) in (True, "true"))
        self.apply_all.toggled.connect(self._apply_all_toggled)
        outer.addWidget(self.apply_all)

        self.reset_button = QPushButton("Nessuna elaborazione")
        self.reset_button.clicked.connect(self.clear)
        outer.addWidget(self.reset_button)

        note = QLabel("Solo visualizzazione, non per refertare.")
        note.setStyleSheet("color: #888888; font-size: 11px;")
        outer.addWidget(note)

        self.rebuild()

    # ------------------------------------------------------------- struttura
    def rebuild(self) -> None:
        """(Ri)crea le caselle dalle elaborazioni registrate."""
        while self.body_layout.count():
            item = self.body_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.rows = []
        steps = available_steps()
        cats = [c for c in CATEGORIES if any(s.category == c for s in steps)]
        cats += sorted({s.category for s in steps} - set(CATEGORIES))
        for cat in cats:
            box = QGroupBox(cat)
            lay = QVBoxLayout(box)
            lay.setContentsMargins(6, 4, 6, 4)
            for s in steps:
                if s.category != cat:
                    continue
                row = _StepRow(s)
                row.changed.connect(lambda r=row: self._row_changed(r))
                lay.addWidget(row)
                self.rows.append(row)
            self.body_layout.addWidget(box)
        if not steps:
            self.body_layout.addWidget(QLabel("Nessuna elaborazione disponibile\n"
                                              "in questa versione del viewer."))
        self.body_layout.addStretch(1)
        self.refresh()

    def row(self, key: str) -> Optional[_StepRow]:
        return next((r for r in self.rows if r.step.key == key), None)

    # ---------------------------------------------------------- dalla finestra
    def refresh(self) -> None:
        """Allinea il pannello alla finestra attiva (serie, modalità, scelte)."""
        vp = self.target()
        series = getattr(vp, "series", None)
        modality = (getattr(series, "modality", "") or "").upper()
        self._updating = True
        try:
            if vp is None:
                self.target_label.setText("Nessuna finestra attiva.")
            elif series is None:
                self.target_label.setText("Finestra attiva vuota: trascina una serie.")
            else:
                self.target_label.setText(f"Finestra attiva: {series.label()}")
            config = dict(getattr(vp, "processing", ()) or ())
            for r in self.rows:
                applicable = r.step.applies_to(series)
                r.check.setEnabled(vp is not None and applicable)
                note = r.step.modality_note()
                tip = r.step.tooltip
                if not applicable and note:
                    tip = f"Non disponibile per questa serie ({note}).\n\n" + tip
                r.check.setToolTip(tip)
                r.set_modality_limit(modality)
                r.check.setChecked(r.step.key in config)
                if r.step.key in config and r.step.strength:
                    r.set_strength(config[r.step.key])
                elif r.step.strength and r.step.strength.defaults:
                    r.set_strength(r.step.strength.default_for(modality))  # es. rete v2: TC 1,0, RM 0,6
                r._update_slider_enabled()
            has = bool(getattr(vp, "filter", None))
            self.original.setEnabled(has)
            self.original.setChecked(bool(getattr(vp, "show_original", False)) and has)
            self.reset_button.setEnabled(has or any(r.check.isChecked() for r in self.rows))
            self._update_order_label(series)
        finally:
            self._updating = False

    def _update_order_label(self, series) -> None:
        text = describe(self.config(), series)
        self.order_label.setText(f"Ordine di applicazione: {text}" if " → " in text else "")

    # -------------------------------------------------------------- scelte
    def config(self) -> tuple:
        return normalize([(r.step.key, r.strength()) for r in self.rows if r.check.isChecked()])

    def _row_changed(self, row: _StepRow) -> None:
        if self._updating:
            return
        if row.check.isChecked() and row.step.group:
            # voci dello stesso gruppo si escludono (es. un solo denoiser)
            self._updating = True
            for r in self.rows:
                if r is not row and r.step.group == row.step.group:
                    r.check.setChecked(False)
                    r._update_slider_enabled()
            self._updating = False
        self.apply()

    def apply(self) -> None:
        config = self.config()
        targets = self.all_targets() if self.apply_all.isChecked() else [self.target()]
        for vp in targets:
            if vp is not None:
                vp.set_processing(config)
        self.refresh()

    def clear(self) -> None:
        self._updating = True
        for r in self.rows:
            r.check.setChecked(False)
        self._updating = False
        self.apply()

    def _original_toggled(self, on: bool) -> None:
        if self._updating:
            return
        targets = self.all_targets() if self.apply_all.isChecked() else [self.target()]
        for vp in targets:
            if vp is not None:
                vp.set_show_original(on)

    def _apply_all_toggled(self, on: bool) -> None:
        QSettings().setValue("processing/apply_all", on)
        if on and not self._updating:
            self.apply()
