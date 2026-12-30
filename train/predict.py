"""Predict blocked-road % for one image using the saved best model.
Usage: python predict.py path/to/image.png [--model effnet] [--size 256]
Output: blocked % (0 if no blocked road is predicted).
"""
import argparse, os, numpy as np, torch
from PIL import Image
from common import blocked_pct, ROOT
from smp_models import build

p = argparse.ArgumentParser()
p.add_argument("image")
p.add_argument("--model", default="effnet", choices=["effnet", "ynet", "cnet"])
p.add_argument("--size", type=int, default=256)
p.add_argument("--weights", default=None)
a = p.parse_args()
w = a.weights or os.path.join(ROOT, "train", "runs", f"{a.model}.pt")
net = build(a.model); net.load_state_dict(torch.load(w, map_location="cpu")); net.eval()
img = Image.open(a.image).convert("RGB").resize((a.size, a.size), Image.BILINEAR)
x = torch.from_numpy(np.asarray(img).transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255.0
with torch.no_grad():
    pred = net(x).argmax(1)[0].numpy()
print(f"{blocked_pct(pred):.2f}")
