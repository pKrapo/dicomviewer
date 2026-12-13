"""Scansione di cartelle / CD e raggruppamento in studi e serie."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Optional

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError

from .series import Instance, Series, Study, _floats

SKIP_NAMES = {"dicomdir", "autorun.inf", "desktop.ini", ".ds_store", "thumbs.db"}
SKIP_EXT = {
    ".exe", ".dll", ".inf", ".ini", ".txt", ".htm", ".html", ".xml", ".pdf",
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".ico", ".js", ".css", ".jar",
    ".class", ".zip", ".cab", ".msi", ".app", ".dylib", ".so", ".plist",
    ".json", ".bat", ".cmd", ".sh", ".lnk", ".url", ".chm", ".hlp",
}


def iter_candidate_files(root: str) -> Iterable[str]:
    """Tutti i file che potrebbero essere DICOM (spesso senza estensione)."""
    for dirpath, dirnames, filenames in os.walk(root):
        # Evita le cartelle dei viewer inclusi nei CD (molto grandi e inutili)
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            low = name.lower()
            if low in SKIP_NAMES or os.path.splitext(low)[1] in SKIP_EXT:
                continue
            yield os.path.join(dirpath, name)


def _read_header(path: str):
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
    except (InvalidDicomError, OSError, ValueError, TypeError, AttributeError, KeyError, EOFError):
        return None
    except Exception:
        return None
    if "SeriesInstanceUID" not in ds or "Rows" not in ds:
        return None  # non è un'immagine (es. SR, PR, DICOMDIR)
    return path, ds


def _str(ds, name: str, default: str = "") -> str:
    v = ds.get(name, default)
    return str(v).strip() if v is not None else default


def _int(ds, name: str, default: int = 0) -> int:
    try:
        return int(ds.get(name, default))
    except Exception:
        return default


def _first_float(value) -> Optional[float]:
    if value is None:
        return None
    try:
        if isinstance(value, (list, tuple, pydicom.multival.MultiValue)):
            value = value[0]
        return float(value)
    except Exception:
        return None


def _instances_from(path: str, ds) -> list[Instance]:
    nframes = _int(ds, "NumberOfFrames", 1) or 1
    pos = _floats(ds.ImagePositionPatient, 3) if "ImagePositionPatient" in ds else None
    ori = _floats(ds.ImageOrientationPatient, 6) if "ImageOrientationPatient" in ds else None
    sl = _first_float(ds.get("SliceLocation"))
    inum = _int(ds, "InstanceNumber")
    if nframes == 1:
        return [Instance(path, 0, inum, pos, ori, sl)]

    # Multi-frame (Enhanced CT/MR): posizioni per-frame nei functional groups
    shared_ori = ori
    try:
        sfg = ds.SharedFunctionalGroupsSequence[0]
        shared_ori = _floats(sfg.PlaneOrientationSequence[0].ImageOrientationPatient, 6)
    except Exception:
        pass
    out = []
    pffg = ds.get("PerFrameFunctionalGroupsSequence")
    for f in range(nframes):
        fpos, fori = None, shared_ori
        if pffg is not None and f < len(pffg):
            item = pffg[f]
            try:
                fpos = _floats(item.PlanePositionSequence[0].ImagePositionPatient, 3)
            except Exception:
                pass
            try:
                fori = _floats(item.PlaneOrientationSequence[0].ImageOrientationPatient, 6)
            except Exception:
                pass
        out.append(Instance(path, f, inum * 10000 + f, fpos, fori, None))
    return out


def _window(ds) -> tuple[Optional[float], Optional[float]]:
    c = _first_float(ds.get("WindowCenter"))
    w = _first_float(ds.get("WindowWidth"))
    if c is None or w is None:
        try:
            voi = ds.SharedFunctionalGroupsSequence[0].FrameVOILUTSequence[0]
            c = _first_float(voi.WindowCenter)
            w = _first_float(voi.WindowWidth)
        except Exception:
            pass
    return c, w


def load_studies(
    root: str,
    progress: Optional[Callable[[int, int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> list[Study]:
    """Legge ricorsivamente `root` e restituisce gli studi trovati."""
    files = list(iter_candidate_files(root))
    total = len(files)
    series_map: dict[str, Series] = {}
    studies: dict[str, Study] = {}
    seen_sop: set[str] = set()

    with ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 2) * 2)) as pool:
        for done, result in enumerate(pool.map(_read_header, files), 1):
            if cancelled and cancelled():
                pool.shutdown(wait=False, cancel_futures=True)
                break
            if progress and (done % 20 == 0 or done == total):
                progress(done, total)
            if result is None:
                continue
            path, ds = result
            sop = _str(ds, "SOPInstanceUID")
            if sop and sop in seen_sop:
                continue
            seen_sop.add(sop)

            suid = _str(ds, "SeriesInstanceUID")
            # Serie con dimensioni diverse (es. scout + assiali) vanno separate
            key = f"{suid}|{_int(ds, 'Rows')}x{_int(ds, 'Columns')}"
            s = series_map.get(key)
            if s is None:
                spacing = _floats(ds.PixelSpacing, 2) if "PixelSpacing" in ds else None
                if spacing is None and "ImagerPixelSpacing" in ds:
                    spacing = _floats(ds.ImagerPixelSpacing, 2)
                wc, ww = _window(ds)
                s = Series(
                    series_uid=suid,
                    study_uid=_str(ds, "StudyInstanceUID", "sconosciuto"),
                    frame_of_reference_uid=_str(ds, "FrameOfReferenceUID"),
                    modality=_str(ds, "Modality"),
                    description=_str(ds, "SeriesDescription"),
                    series_number=_int(ds, "SeriesNumber"),
                    patient_name=_str(ds, "PatientName").replace("^", " ").strip(),
                    patient_id=_str(ds, "PatientID"),
                    study_date=_str(ds, "StudyDate"),
                    study_description=_str(ds, "StudyDescription"),
                    rows=_int(ds, "Rows"),
                    columns=_int(ds, "Columns"),
                    pixel_spacing=tuple(spacing) if spacing is not None else (1.0, 1.0),
                    slice_thickness=_first_float(ds.get("SliceThickness")) or 0.0,
                    window_center=wc,
                    window_width=ww,
                    photometric=_str(ds, "PhotometricInterpretation", "MONOCHROME2"),
                )
                series_map[key] = s
                st = studies.get(s.study_uid)
                if st is None:
                    st = Study(
                        s.study_uid, s.patient_name, s.patient_id, s.study_date, s.study_description
                    )
                    studies[s.study_uid] = st
                st.series.append(s)
            s.instances.extend(_instances_from(path, ds))

    for st in studies.values():
        for s in st.series:
            s.sort_instances()
        st.series.sort(key=lambda s: (s.series_number, s.description))
    return sorted(studies.values(), key=lambda st: (st.study_date, st.patient_name))
