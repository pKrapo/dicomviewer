"""U-Net per il denoising con ingresso a 3 slice e uscita (immagine, log-varianza).

Stessa interfaccia ONNX della rete v2 del viewer: ingresso "x" (1, 3, H, W), uscita
"y" (1, 2, H, W) = immagine pulita della slice centrale + log-varianza dell'errore.
`levels` = numero di livelli (2 = rete v2 da 0,47 M parametri; 3 con c=64 ≈ 7,8 M).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.LeakyReLU(0.1),
                         nn.Conv2d(o, o, 3, padding=1), nn.LeakyReLU(0.1))


class UNet(nn.Module):
    def __init__(self, c=64, levels=3, nin=3):
        super().__init__()
        ch = [c * 2 ** k for k in range(levels + 1)]
        self.enc = nn.ModuleList([block(nin, ch[0])] + [block(ch[k], ch[k + 1]) for k in range(levels - 1)])
        self.mid = block(ch[levels - 1], ch[levels])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k + 1], ch[k], 2, 2) for k in reversed(range(levels))])
        self.dec = nn.ModuleList([block(2 * ch[k], ch[k]) for k in reversed(range(levels))])
        self.out = nn.Conv2d(ch[0], 2, 1)

    def forward(self, x):
        skips, h = [], x
        for e in self.enc:
            h = e(h); skips.append(h); h = F.max_pool2d(h, 2)
        h = self.mid(h)
        for u, d in zip(self.up, self.dec):
            h = d(torch.cat([u(h), skips.pop()], 1))
        o = self.out(h)
        return torch.cat([x[:, 1:2] + o[:, 0:1], o[:, 1:2].clamp(-12, 2)], 1)


def loss_fn(out, target):
    mean, lv = out[:, 0:1], out[:, 1:2]
    err = mean - target
    mse = (err ** 2).mean()
    nll = 0.5 * (torch.exp(-lv) * err.detach() ** 2 + lv).mean()
    return mse + 0.01 * nll, mse
