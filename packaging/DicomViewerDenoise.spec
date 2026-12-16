# -*- mode: python ; coding: utf-8 -*-
# Versione con riduzione del rumore (BM3D + rete sperimentale).
# Build:  pip install -r requirements-denoise.txt && pyinstaller packaging/DicomViewerDenoise.spec --noconfirm
import os
import sys

ROOT = os.path.dirname(SPECPATH)
sys.path.insert(0, ROOT)
from PyInstaller.utils.hooks import collect_submodules, collect_dynamic_libs, copy_metadata

hidden = (
    collect_submodules("dicomviewer")
    + collect_submodules("pydicom.pixels")
    + collect_submodules("libjpeg") + collect_submodules("openjpeg") + collect_submodules("rle")
    + ["pylibjpeg", "bm3d", "bm4d", "bm4d.bm4d_ctypes", "onnxruntime"]
)
binaries = collect_dynamic_libs("onnxruntime") + collect_dynamic_libs("libjpeg") + collect_dynamic_libs("openjpeg") + collect_dynamic_libs("rle")
# pylibjpeg trova i plugin tramite entry point: servono i metadati dei pacchetti
datas = []
for pkg in ("pylibjpeg", "pylibjpeg-libjpeg", "pylibjpeg-openjpeg", "pylibjpeg-rle", "pydicom"):
    datas += copy_metadata(pkg)
# bm4d (usato da bm3d) carica con ctypes le proprie librerie e un file .mat dalla cartella del pacchetto
import bm4d as _bm4d
_bm4d_dir = os.path.dirname(_bm4d.__file__)
for _f in os.listdir(_bm4d_dir):
    if _f.endswith((".so", ".dll", ".dylib", ".mat")):
        datas.append((os.path.join(_bm4d_dir, _f), "bm4d"))
# modelli ONNX della rete sperimentale v2 (TC e RM)
for _m in ("rete2_ct.onnx", "rete2_mr.onnx", "rete2_mr_dettaglio.onnx", "nitidezza.onnx",
           "movimento.onnx", "movimento_rilevatore.onnx"):
    datas.append((os.path.join(ROOT, "dicomviewer", "processing", "models", _m), "dicomviewer/processing/models"))

a = Analysis(
    [os.path.join(ROOT, "run.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=["tkinter", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
              "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtPdf",
              "PySide6.QtMultimedia", "matplotlib", "PIL", "cryptography", "yaml",
              "IPython", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="DicomViewerDenoise",
    console=False,
    icon=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="DicomViewerDenoise")

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="DicomViewerDenoise.app",
        bundle_identifier="com.dicomviewer.denoise",
        info_plist={
            "CFBundleShortVersionString": "0.1.0",
            "NSHighResolutionCapable": True,
            "NSRemovableVolumesUsageDescription": "Per importare immagini DICOM da CD/DVD e chiavette USB.",
        },
    )
