"""Addestra la rete RM su GPU Apple (MPS), CUDA o CPU.

Uso:  python training/train.py --root ~/dn_data --out ~/dn_runs/big --iters 120000
Riprende da solo dall'ultimo checkpoint in --out. Ogni lotto mescola tre fonti:
- volumi 3D BraTS con rumore Rician aggiunto (slice vicine a 1-4 mm, tre piani)
- immagini 2D di molti distretti (rachide, IDC, ginocchio KMAR) mediate 2x2 + rumore Rician
- coppie vere M4Raw: una ripetizione come ingresso, media delle altre come bersaglio
"""
import argparse
import warnings
import glob
import os
import time

import numpy as np
import torch

from model import UNet, loss_fn

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--iters", type=int, default=120000)
ap.add_argument("--batch", type=int, default=24)
ap.add_argument("--patch", type=int, default=128)
ap.add_argument("--width", type=int, default=64)
ap.add_argument("--levels", type=int, default=3)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--workers", type=int, default=6)
A = ap.parse_args()
warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*")
ROOT, OUT, P = os.path.expanduser(A.root), os.path.expanduser(A.out), A.patch
os.makedirs(OUT, exist_ok=True)


def flips(rng, f, y, ax):
    """Stesse rotazioni/riflessioni su riferimento f e ingresso y (assi spaziali ax, ax+1)."""
    if rng.random() < .5: f, y = np.flip(f, ax), np.flip(y, ax)
    if rng.random() < .5: f, y = np.flip(f, ax + 1), np.flip(y, ax + 1)
    if rng.random() < .5: f, y = np.swapaxes(f, ax, ax + 1), np.swapaxes(y, ax, ax + 1)
    return f, y


def rician(rng, f):
    s = rng.uniform(0.01, 0.12)
    return np.sqrt((f + rng.normal(0, s, f.shape)) ** 2 + rng.normal(0, s, f.shape) ** 2)


class Mix(torch.utils.data.IterableDataset):
    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng((info.id if info else 0) + 1000 * int(time.time()))
        vols = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(f"{ROOT}/brats/train_*.npy"))]
        flat = []
        for name, rep in [("spine", 1), ("idc", 2), ("kmar", 1)]:
            p = f"{ROOT}/{name}_train.npy"
            if os.path.exists(p):
                flat += [a for a in np.load(p, allow_pickle=True) if min(a.shape) > P] * rep
        m4p = f"{ROOT}/m4raw_train.npy"
        m4 = list(np.load(m4p, allow_pickle=True)) if os.path.exists(m4p) else []
        srcs = [s for s, ok in [(self.brats, vols), (self.flat, flat), (self.m4, m4)] if ok]
        k = 0
        while True:
            x, t = srcs[k % len(srcs)](rng, vols, flat, m4)
            k += 1
            yield torch.from_numpy(np.array(x, np.float32, copy=True)), torch.from_numpy(np.array(t, np.float32, copy=True))

    @staticmethod
    def brats(rng, vols, flat, m4):
        while True:
            v = np.moveaxis(vols[rng.integers(len(vols))], int(rng.integers(3)), 0)
            if min(v.shape[1:]) <= P: continue
            d = int(rng.integers(1, 5)); z = int(rng.integers(d, len(v) - d))
            i, j = rng.integers(0, v.shape[1] - P), rng.integers(0, v.shape[2] - P)
            f = np.asarray(v[[z - d, z, z + d], i:i + P, j:j + P], np.float32)
            if (f[1] > 0.02).mean() < 0.5: continue
            y = rician(rng, f)
            f, y = flips(rng, f, y, 1)
            if rng.random() < .5: f, y = f[::-1], y[::-1]
            if rng.random() < .2: y = np.stack([y[1]] * 3)  # slice vicine non disponibili
            return y, f[1:2]

    @staticmethod
    def flat(rng, vols, flat, m4):
        while True:
            a = flat[rng.integers(len(flat))]
            i, j = rng.integers(0, a.shape[0] - P), rng.integers(0, a.shape[1] - P)
            f = np.asarray(a[i:i + P, j:j + P], np.float32)
            if (f > 0.05).mean() < 0.5: continue
            y = rician(rng, f)
            f, y = flips(rng, f, y, 0)
            return np.stack([y] * 3), f[None]

    @staticmethod
    def m4(rng, vols, flat, m4):
        while True:
            r = m4[rng.integers(len(m4))]
            R, Z = r.shape[:2]
            k, z = int(rng.integers(R)), int(rng.integers(Z))
            i, j = rng.integers(0, r.shape[2] - P), rng.integers(0, r.shape[3] - P)
            y = np.asarray(r[k, z, i:i + P, j:j + P], np.float32)
            f = np.delete(np.asarray(r[:, z], np.float32), k, axis=0).mean(0)[i:i + P, j:j + P]
            if (f > 0.1).mean() < 0.4: continue
            a = rng.uniform(0.7, 1.3)
            f, y = flips(rng, f * a, y * a, 0)
            return np.stack([y] * 3), f[None]


dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
print("dispositivo:", dev, flush=True)
net = UNet(A.width, A.levels).to(dev)
print("parametri: %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6), flush=True)
opt = torch.optim.AdamW(net.parameters(), A.lr, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, total_steps=A.iters, pct_start=0.03)
start, ck = 0, os.path.join(OUT, "checkpoint.pt")
if os.path.exists(ck):
    s = torch.load(ck, map_location="cpu")
    net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); start = s["it"]
    for _ in range(min(start, A.iters - 1)):
        sch.step()
    print("riprendo da", start, flush=True)

dl = torch.utils.data.DataLoader(Mix(), batch_size=A.batch, num_workers=A.workers, persistent_workers=A.workers > 0)
t0, run, it = time.time(), None, start
for x, t in dl:
    if it >= A.iters: break
    x, t = x.to(dev), t.to(dev)
    loss, mse = loss_fn(net(x), t)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step(); sch.step()
    run = mse.item() if run is None else .99 * run + .01 * mse.item()
    it += 1
    if it % 200 == 0:
        el = time.time() - t0
        print(f"{it}/{A.iters} rmse {np.sqrt(run):.4f}  {el / (it - start):.3f} s/iter  restano {el / (it - start) * (A.iters - it) / 3600:.1f} h", flush=True)
    if it % 2000 == 0 or it == A.iters:
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "it": it,
                    "cfg": {"width": A.width, "levels": A.levels}}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
torch.save({"net": net.state_dict(), "cfg": {"width": A.width, "levels": A.levels}}, os.path.join(OUT, "finale.pt"))
print("fine", flush=True)
