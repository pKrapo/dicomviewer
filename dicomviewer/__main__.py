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
            assert {"bm3d", "gibbs", "rete_v2", "rete_v2_incertezza", "nitidezza", "nitidezza_bordi", "movimento_ginocchio"} <= keys, f"elaborazioni mancanti: {keys}"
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

            knee = (rng.normal(0, 5, (128, 128)) + 100).astype(np.float32)
            assert 0.0 <= motion_score(knee) <= 1.0
            assert correct(knee).shape == knee.shape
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
    app = QApplication(sys.argv)
    app.setApplicationName("DICOM Viewer")
    app.setOrganizationName("DicomViewer")
    app.setStyle("Fusion")
    _dark_palette(app)

    from dicomviewer.mainwindow import MainWindow
    from dicomviewer.processing import load_plugins

    load_plugins()
    win = MainWindow()
    win.show()
    # Permette: DicomViewer /percorso/cartella
    for arg in sys.argv[1:]:
        if not arg.startswith("-"):
            win.import_path(arg)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
