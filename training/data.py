"""Scarica e prepara i dati pubblici per l'addestramento (circa 30 GB su disco).

Uso:  python training/data.py --root ~/dn_data [--solo brats,spine,idc,m4raw,kmar]

Tutti i dataset sono pubblici con licenza CC BY; i pazienti di test vengono tenuti
da parte (stessi criteri usati nei test del progetto). Ogni passo si può rilanciare:
i file già pronti non vengono riscaricati.
- brats : MSD Task01 BrainTumour (FLAIR, T1Gd, T2), volumi 3D, rumore aggiunto in addestramento
- spine : Mendeley Lumbar Spine MRI Dataset (k57fr854j2), DICOM Siemens 1,5 T
- idc   : RM DICOM di 10 collezioni IDC/TCIA (prostata, mammella, encefalo, addome, arti)
- m4raw : M4Raw (Zenodo 8056074), ripetizioni della stessa sezione = coppie con rumore vero
- kmar  : KMAR-50K (Mendeley xw7mrg7ntg), ginocchio, solo le serie ferme
Le immagini 2D sono mediate 2x2 (rumore dimezzato) e usate come riferimento.
"""
import argparse
import collections
import glob
import io
import os
import re
import subprocess
import tarfile
import zipfile
import zlib

import numpy as np


def _save(path, items):
    a = np.empty(len(items), dtype=object)
    for i, x in enumerate(items):
        a[i] = x
    np.save(path, a, allow_pickle=True)


def _half(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3))


def _norm(a):
    v = a[a > 0]
    if v.size < 5000:
        return None
    s = np.percentile(v, 99.5)
    return None if s <= 0 else a / s


def _curl(url, out):
    if os.path.exists(out + ".ok"):
        return
    subprocess.run(["curl", "-L", "--retry", "10", "-C", "-", "-o", out, url], check=True)
    open(out + ".ok", "w").close()


# --------------------------------------------------------------------- BraTS
def brats(root):
    import nibabel as nib
    out = os.path.join(root, "brats")
    os.makedirs(out, exist_ok=True)
    tar = os.path.join(root, "Task01_BrainTumour.tar")
    _curl("https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar", tar)
    tf = tarfile.open(tar)
    names = sorted(m.name for m in tf.getmembers() if re.search(r"imagesTr/BRATS_\d+\.nii\.gz$", m.name))
    tmp = os.path.join(root, "tmp.nii.gz")
    for k, n in enumerate(names):
        if k < 15:  # primi 15 pazienti = test
            continue
        if os.path.exists(f"{out}/train_{k:03d}_T2.npy"):
            continue
        open(tmp, "wb").write(tf.extractfile(n).read())
        img = nib.load(tmp).get_fdata(dtype=np.float32)
        for ch, name in [(0, "FLAIR"), (2, "T1Gd"), (3, "T2")]:
            v = img[..., ch]
            v = v / np.percentile(v[v > 0], 99.5)
            np.save(f"{out}/train_{k:03d}_{name}.npy", np.ascontiguousarray(v.transpose(2, 1, 0)).astype(np.float16))
    os.remove(tar)
    print("brats ok")


# --------------------------------------------------------------- rachide Mendeley
def spine(root):
    import pydicom
    dst = os.path.join(root, "spine_train.npy")
    if os.path.exists(dst):
        return
    z0 = os.path.join(root, "spine.zip")
    _curl("https://data.mendeley.com/public-api/zip/k57fr854j2/download/2", z0)
    inner = os.path.join(root, "MRI_Data.zip")
    if not os.path.exists(inner):
        zipfile.ZipFile(z0).extract("MRI_Data.zip", root)
    os.remove(z0)
    z = zipfile.ZipFile(inner)
    n = sorted(x for x in z.namelist() if x.endswith(".ima") and "LOCALIZER" not in x and "POSDISP" not in x)
    by = collections.defaultdict(list)
    for x in n:
        by[x.rsplit("/", 1)[0]].append(x)
    pats = sorted({k.split("/")[1] for k in by})
    rng = np.random.default_rng(0)
    tr = []
    for k, files in by.items():
        if pats.index(k.split("/")[1]) < 30:  # primi 30 pazienti = test
            continue
        sel = files[len(files) // 6: 5 * len(files) // 6]
        for f in rng.choice(sel, min(8, len(sel)), replace=False):
            a = _norm(pydicom.dcmread(io.BytesIO(z.read(f))).pixel_array.astype(np.float32))
            if a is not None and min(a.shape) >= 256:
                tr.append(_half(a).astype(np.float16))
    _save(dst, tr)
    os.remove(inner)
    print("spine", len(tr))


# ---------------------------------------------------------------------- IDC
IDC_COLLECTIONS = ["prostate_mri_us_biopsy", "upenn_gbm", "soft_tissue_sarcoma", "pdmr_texture_analysis",
                   "tcga_lihc", "tcga_kirc", "acrin_contralateral_breast_mr", "cmb_mml", "eay131",
                   "vestibular_schwannoma_mc_rc", "prostatex", "duke_breast_cancer_mri", "ispy2"]


def idc(root):
    import pydicom
    from idc_index import index
    dst = os.path.join(root, "idc_train.npy")
    if os.path.exists(dst):
        return
    c = index.IDCClient()
    df = c.index
    mr = df[(df.Modality == "MR") & df.collection_id.isin(IDC_COLLECTIONS) & (df.instanceCount >= 15)
            & (df.instanceCount <= 150) & (df.series_size_MB < 150)]
    mr = mr[~mr.SeriesDescription.fillna("").str.contains(
        "loc|scout|survey|cal|adc|dwi|diff|trace|perf|dce|sub|map|fa|cbf|mip", case=False)]
    test = {tuple(l.split("\t")) for l in open(os.path.join(os.path.dirname(__file__), "idc_test_patients.tsv")).read().split("\n") if l}
    rng = np.random.default_rng(0)
    sel = []
    for col, g in mr.groupby("collection_id"):
        pats = [p for p in sorted(g.PatientID.unique()) if (col, p) not in test]  # pazienti di test esclusi
        rng.shuffle(pats)
        for p in pats[:60]:
            gg = g[g.PatientID == p]
            sel += list(gg.sample(min(2, len(gg)), random_state=0).SeriesInstanceUID)
    d = os.path.join(root, "idc_dicom")
    c.download_from_selection(seriesInstanceUID=sel, downloadDir=d, dirTemplate="%SeriesInstanceUID")
    tr = []
    for s in glob.glob(d + "/*"):
        fs = sorted(glob.glob(s + "/*.dcm"))
        mid = fs[len(fs) // 6: 5 * len(fs) // 6]
        for f in rng.choice(mid, min(10, len(mid)), replace=False) if mid else []:
            try:
                a = pydicom.dcmread(f).pixel_array.astype(np.float32)
            except Exception:
                continue
            if a.ndim != 2 or min(a.shape) < 200:
                continue
            a = _norm(a)
            if a is not None:
                tr.append(_half(a).astype(np.float16))
    _save(dst, tr)
    subprocess.run(["rm", "-rf", d])
    print("idc", len(tr))


# -------------------------------------------------------------------- M4Raw
def m4raw(root):
    import h5py
    dst = os.path.join(root, "m4raw_train.npy")
    if os.path.exists(dst):
        return
    items = []
    for part in ["M4RawV1.5_multicoil_train.zip", "M4Raw_multicoil_test.zip", "M4RawV1.5_multicoil_val.zip"]:
        z = os.path.join(root, part)
        _curl(f"https://zenodo.org/api/records/8056074/files/{part}/content", z)
        g = collections.defaultdict(list)
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            m = re.search(r"(\d+)_(T1|T2|FLAIR)(\d+)\.h5$", n)
            if m:
                g[(m[1], m[2])].append(n)
        subs = sorted({k[0] for k in g})
        for (s, c), ns in sorted(g.items()):
            if len(ns) < 2 or (part.endswith("val.zip") and subs.index(s) < 5):  # 5 soggetti val = test
                continue
            reps = np.stack([h5py.File(io.BytesIO(zf.read(n)))["reconstruction_rss"][()] for n in ns]).astype(np.float32)
            reps /= np.percentile(reps.mean(0), 99.5)
            items.append(reps.astype(np.float16))
        os.remove(z)
    _save(dst, items)
    print("m4raw", len(items))


# --------------------------------------------------------------------- KMAR
def kmar(root):
    import nibabel as nib
    import requests
    from remotezip import RemoteZip
    dst = os.path.join(root, "kmar_train.npy")
    if os.path.exists(dst):
        return

    def url():
        r = requests.get("https://data.mendeley.com/public-api/zip/xw7mrg7ntg/download/6", allow_redirects=False, timeout=60)
        return r.headers.get("Location") or r.url

    z = RemoteZip(url())
    names = [i.filename for i in z.infolist() if "GroundTruthData_part1" in i.filename and i.filename.endswith(".nii.gz")]
    tmp = os.path.join(root, "k.nii.gz")
    tr = []
    for k, n in enumerate(names):
        pid = "_".join(os.path.basename(n).split("_")[:2])
        if zlib.crc32(pid.encode()) % 5 == 0:  # stesso split di test usato nel progetto
            continue
        if k % 12 == 0:
            z = RemoteZip(url())
        open(tmp, "wb").write(z.read(n))
        v = nib.load(tmp).get_fdata(dtype=np.float32)
        for zz in range(int(v.shape[2] * 0.2), int(v.shape[2] * 0.8), 3):
            a = _norm(np.rot90(v[:, :, zz]).copy())
            if a is not None and min(a.shape) >= 256:
                tr.append(_half(a).astype(np.float16))
    _save(dst, tr)
    print("kmar", len(tr))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--solo", default="brats,spine,idc,m4raw,kmar")
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    os.makedirs(root, exist_ok=True)
    for name in a.solo.split(","):
        globals()[name](root)
