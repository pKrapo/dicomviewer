import os
import sys

from PySide6.QtWidgets import QApplication


def _dark_palette(app):
    from PySide6.QtGui import QColor, QPalette

    pal = QPalette()
    R = QPalette.ColorRole
    for role, color in [
        (R.Window, "#2b2b2b"), (R.WindowText, "#e6e6e6"), (R.Base, "#1e1e1e"),
        (R.AlternateBase, "#2b2b2b"), (R.ToolTipBase, "#3c3c3c"), (R.ToolTipText, "#e6e6e6"),
        (R.Text, "#e6e6e6"), (R.Button, "#353535"), (R.ButtonText, "#e6e6e6"),
        (R.Highlight, "#d9a400"), (R.HighlightedText, "#000000"), (R.Link, "#ffc400"),
    ]:
        pal.setColor(role, QColor(color))
    app.setPalette(pal)


class _Splash:
    """Schermata di caricamento mostrata subito all'avvio (prima degli import pesanti)."""

    W, H = 480, 270

    def __init__(self, app):
        import importlib.util

        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QPixmap
        from PySide6.QtWidgets import QSplashScreen

        from dicomviewer import __version__
        from dicomviewer.icons import pixmap

        self.app = app
        # versione Denoise: ha onnxruntime installato (find_spec non lo importa)
        denoise = importlib.util.find_spec("onnxruntime") is not None
        self.ratio = app.primaryScreen().devicePixelRatio() if app.primaryScreen() else 1.0
        r = self.ratio
        pm = QPixmap(int(self.W * r), int(self.H * r))
        pm.setDevicePixelRatio(r)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        g = QLinearGradient(0, 0, 0, self.H)
        g.setColorAt(0, QColor(48, 48, 48))
        g.setColorAt(1, QColor(28, 28, 28))
        p.fillRect(QRectF(0, 0, self.W, self.H), g)
        p.setPen(QPen(QColor(217, 164, 0), 2))
        p.drawRect(QRectF(1, 1, self.W - 2, self.H - 2))
        p.drawPixmap(32, 52, pixmap("mpr", 88))
        f = QFont()
        f.setPointSize(24)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(235, 235, 235))
        p.drawText(QRectF(140, 52, 320, 44), Qt.AlignmentFlag.AlignVCenter, "DICOM Viewer")
        f.setPointSize(13)
        f.setBold(False)
        p.setFont(f)
        p.setPen(QColor(255, 196, 0))
        p.drawText(QRectF(140, 96, 320, 26), Qt.AlignmentFlag.AlignVCenter,
                   "Denoise · riduzione del rumore" if denoise else "Visualizzatore di immagini")
        f.setPointSize(9)
        p.setFont(f)
        p.setPen(QColor(150, 150, 150))
        p.drawText(QRectF(140, 122, 320, 20), Qt.AlignmentFlag.AlignVCenter,
                   f"Versione {__version__}")
        p.drawText(QRectF(140, 140, 320, 20), Qt.AlignmentFlag.AlignVCenter,
                   "Solo visualizzazione, non per refertare")
        p.end()
        self.base = pm
        self.splash = QSplashScreen(pm)
        self.splash.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, False)
        self.step(0.05, "Avvio…")
        self.splash.show()
        app.processEvents()

    def step(self, frac: float, text: str) -> None:
        """Aggiorna barra e messaggio (l'interfaccia è ferma durante gli import)."""
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor, QFont, QPainter

        pm = self.base.copy()
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x, y, w = 32, self.H - 52, self.W - 64
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(70, 70, 70))
        p.drawRoundedRect(QRectF(x, y, w, 6), 3, 3)
        p.setBrush(QColor(255, 196, 0))
        p.drawRoundedRect(QRectF(x, y, max(6.0, w * min(frac, 1.0)), 6), 3, 3)
        f = QFont()
        f.setPointSize(10)
        p.setFont(f)
        p.setPen(QColor(200, 200, 200))
        p.drawText(QRectF(x, y + 12, w, 22), Qt.AlignmentFlag.AlignLeft, text)
        p.end()
        self.splash.setPixmap(pm)
        self.splash.repaint()
        self.app.processEvents()

    def finish(self, win) -> None:
        self.splash.finish(win)


def selftest(folder: str, require_denoiser: bool = False) -> int:
    """Verifica senza GUI: importa `folder` e decodifica un'immagine per serie."""
    from dicomviewer.loader import load_studies
    from dicomviewer.processing import load_plugins
    from dicomviewer.processing.pipeline import available_steps

    load_plugins()
    steps = available_steps()
    print("Elaborazioni:", [s.label for s in steps])
    studies = load_studies(folder)
    ok = True
    for st in studies:
        for s in st.series:
            try:
                img = s.pixels(len(s) // 2)
                print(f"OK  {s.label()}  {img.shape}")
            except Exception as exc:
                ok = False
                print(f"ERR {s.label()}: {exc}")
    # versione Denoise: librerie native e modello inclusi nel pacchetto?
    if require_denoiser:
        try:
            import numpy as np

            keys = {s.key for s in steps}
            assert {"bm3d", "gibbs", "rete_v2", "rete_v2_incertezza", "nitidezza", "nitidezza_bordi", "movimento"} <= keys, f"elaborazioni mancanti: {keys}"
            from dicomviewer.processing.denoiser import denoise_image
            from dicomviewer.processing.denoiser_net2 import net2_denoise
            from dicomviewer.processing.gibbs import remove_gibbs

            rng = np.random.default_rng(0)
            test = (rng.normal(0, 20, (96, 96)) + 100).astype(np.float32)
            for name, fn in (("BM3D", lambda: denoise_image(test, 1.0, 2, "MR")),
                             ("rete v2 TC", lambda: net2_denoise(np.stack([test * 5] * 3), "CT")[0] / 5),
                             ("rete v2 RM", lambda: net2_denoise(np.stack([test] * 3), "MR", 2)[0]),
                             ("Gibbs", lambda: remove_gibbs(test))):
                out = fn()
                assert out.shape == test.shape and out.std() < test.std()
                print(f"OK  denoiser {name}")
            from dicomviewer.processing.sharpen_net import sharpen

            edge = np.full((96, 96), 50.0, np.float32)
            edge[:, 48:] = 150.0
            out = sharpen(edge, "MR")
            assert out.shape == edge.shape and np.isfinite(out).all()
            print("OK  rete di nitidezza")
            from dicomviewer.processing.motion_net import correct, motion_score

            mr = (rng.normal(0, 5, (128, 128)) + 100).astype(np.float32)
            assert 0.0 <= motion_score(mr) <= 1.0
            assert correct(mr).shape == mr.shape
            print("OK  correzione del movimento")
        except Exception as exc:
            ok = False
            print(f"ERR denoiser: {exc}")
    # formati immagine per l'esportazione (plugin Qt presenti nel pacchetto?)
    import tempfile

    import numpy as np

    from dicomviewer.export import save_image

    tmp = tempfile.mkdtemp()
    for ext in ("png", "jpg", "tif", "bmp"):
        try:
            save_image(np.zeros((8, 8), np.uint8), os.path.join(tmp, f"test.{ext}"))
            print(f"OK  esportazione {ext}")
        except Exception as exc:
            ok = False
            print(f"ERR esportazione {ext}: {exc}")
    return 0 if ok and studies and steps else 1


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        return selftest(sys.argv[2], "--with-denoiser" in sys.argv[3:])
    from PySide6.QtCore import Qt

    app = QApplication(sys.argv)
    app.setApplicationName("DICOM Viewer")
    app.setOrganizationName("DicomViewer")
    app.setStyle("Fusion")
    # icone anche nei menu (su macOS Qt le nasconde di serie)
    app.setAttribute(Qt.ApplicationAttribute.AA_DontShowIconsInMenus, False)
    _dark_palette(app)
    # la schermata di caricamento compare subito: gli import qui sotto (numpy, pydicom,
    # reti neurali...) possono richiedere parecchi secondi, soprattutto su Windows
    splash = _Splash(app)

    splash.step(0.25, "Caricamento dell'interfaccia…")
    from dicomviewer.mainwindow import MainWindow
    from dicomviewer.processing import load_plugins

    splash.step(0.55, "Caricamento delle elaborazioni…")
    load_plugins()
    splash.step(0.85, "Apertura della finestra…")
    win = MainWindow()
    splash.step(1.0, "Pronto")
    win.show()
    splash.finish(win)
    # Permette: DicomViewer /percorso/cartella
    for arg in sys.argv[1:]:
        if not arg.startswith("-"):
            win.import_path(arg)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
