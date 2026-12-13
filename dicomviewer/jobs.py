"""Esecuzione di lavori lunghi in un thread separato con barra di avanzamento."""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import QMessageBox, QProgressDialog, QWidget


class _Worker(QObject):
    progress = Signal(int, int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.cancel = False

    def run(self):
        try:
            self.finished.emit(self.fn(self.progress.emit, lambda: self.cancel))
        except Exception as exc:
            name = type(exc).__name__
            self.failed.emit("" if name in ("ExportCancelled",) else (str(exc) or name))


class BackgroundTask(QObject):
    """Esegue `fn(progress, cancelled)` in background.

    `on_done(result)` e `on_error(msg)` vengono chiamati nel thread dell'interfaccia.
    """

    _active: list["BackgroundTask"] = []

    def __init__(self, parent: QWidget, title: str, label: str,
                 fn: Callable, on_done: Callable, on_error: Optional[Callable] = None):
        super().__init__(parent)
        self.parent_widget = parent
        self.on_done, self.on_error = on_done, on_error
        self.dlg = QProgressDialog(label, "Annulla", 0, 0, parent)
        self.dlg.setWindowTitle(title)
        self.dlg.setWindowModality(Qt.WindowModality.WindowModal)
        self.dlg.setMinimumDuration(200)
        self.worker = _Worker(fn)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._finished)
        self.worker.failed.connect(self._failed)
        self.dlg.canceled.connect(self._cancel)

    def start(self):
        BackgroundTask._active.append(self)
        self.thread.start()
        return self

    def _cancel(self):
        self.worker.cancel = True

    def _progress(self, done: int, total: int):
        self.dlg.setMaximum(total)
        self.dlg.setValue(done)

    def _cleanup(self):
        self.dlg.close()
        self.thread.quit()
        self.thread.wait()
        if self in BackgroundTask._active:
            BackgroundTask._active.remove(self)

    def _finished(self, result):
        self._cleanup()
        self.on_done(result)

    def _failed(self, msg: str):
        self._cleanup()
        if not msg:  # annullato
            return
        if self.on_error:
            self.on_error(msg)
        else:
            QMessageBox.warning(self.parent_widget, "Errore", msg)

    @classmethod
    def cancel_all(cls):
        for t in list(cls._active):
            t.worker.cancel = True
            t.dlg.close()
            t.thread.quit()
            t.thread.wait(3000)
