"""Rilevamento di CD/DVD/chiavette inseriti (Windows, macOS, Linux)."""
from __future__ import annotations

import os
import string
import sys


def _windows_drives() -> list[str]:
    import ctypes

    DRIVE_REMOVABLE, DRIVE_CDROM = 2, 5
    kernel32 = ctypes.windll.kernel32
    # Evita la finestra di errore "nessun disco nell'unità"
    old_mode = kernel32.SetErrorMode(1)
    drives = []
    try:
        bitmask = kernel32.GetLogicalDrives()
        for i, letter in enumerate(string.ascii_uppercase):
            if not bitmask & (1 << i):
                continue
            root = f"{letter}:\\"
            if kernel32.GetDriveTypeW(root) in (DRIVE_CDROM, DRIVE_REMOVABLE):
                if os.path.exists(root):  # disco presente
                    drives.append(root)
    finally:
        kernel32.SetErrorMode(old_mode)
    return drives


def _mac_volumes() -> list[str]:
    base = "/Volumes"
    out = []
    try:
        root_dev = os.stat("/").st_dev
        for name in os.listdir(base):
            p = os.path.join(base, name)
            try:
                if os.path.ismount(p) and os.stat(p).st_dev != root_dev:
                    out.append(p)
            except OSError:
                pass
    except OSError:
        pass
    return out


def _linux_volumes() -> list[str]:
    out = []
    user = os.environ.get("USER", "")
    for base in (f"/media/{user}", "/media", f"/run/media/{user}", "/mnt"):
        try:
            for name in os.listdir(base):
                p = os.path.join(base, name)
                if os.path.ismount(p):
                    out.append(p)
        except OSError:
            pass
    return sorted(set(out))


def removable_volumes() -> list[str]:
    """Percorsi radice dei supporti rimovibili attualmente montati."""
    if sys.platform.startswith("win"):
        return _windows_drives()
    if sys.platform == "darwin":
        return _mac_volumes()
    return _linux_volumes()


def looks_like_dicom_media(root: str) -> bool:
    """Euristica veloce: c'è un DICOMDIR o una cartella DICOM?"""
    try:
        names = {n.lower() for n in os.listdir(root)}
    except OSError:
        return False
    return bool(names & {"dicomdir", "dicom", "dcm", "images", "data"})
