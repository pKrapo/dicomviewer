"""Esporta un checkpoint in ONNX per il viewer.

Uso:  python training/export.py ~/dn_runs/big/finale.pt dicomviewer/models/rete3_mr.onnx
"""
import sys

import numpy as np
import onnxruntime as ort
import torch

from model import UNet

s = torch.load(sys.argv[1], map_location="cpu")
cfg = s.get("cfg", {"width": 64, "levels": 3})
net = UNet(cfg["width"], cfg["levels"]).eval()
net.load_state_dict(s["net"])
x = torch.rand(1, 3, 128, 96)
torch.onnx.export(net, x, sys.argv[2], input_names=["x"], output_names=["y"], opset_version=17, dynamo=False,
                  dynamic_axes={"x": {2: "h", 3: "w"}, "y": {2: "h", 3: "w"}})
y = ort.InferenceSession(sys.argv[2]).run(None, {"x": x.numpy()})[0]
with torch.no_grad():
    d = np.abs(y - net(x).numpy()).max()
print("esportato", sys.argv[2], "differenza max torch/onnx %.2e" % d)
assert d < 1e-3
