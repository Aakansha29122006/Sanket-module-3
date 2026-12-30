"""Convert RescueNet road masks to YOLO-seg polygon labels (0 = Road-Clear, 1 = Road-Blocked)."""
import os, shutil, numpy as np, cv2
from PIL import Image
from common import load_rows, ROOT, CLEAR, BLOCKED
OUT = os.path.join(ROOT, "train", "yolo_ds")
for split, folder in [("train", "train"), ("validation", "val"), ("test", "test")]:
    os.makedirs(f"{OUT}/images/{folder}", exist_ok=True); os.makedirs(f"{OUT}/labels/{folder}", exist_ok=True)
    for r in load_rows(split):
        m = np.asarray(Image.open(os.path.join(ROOT, "masks", r["id"] + ".png")))
        h, w = m.shape
        lines = []
        for cls, val in [(0, CLEAR), (1, BLOCKED)]:
            bin_ = (m == val).astype(np.uint8)
            cs, _ = cv2.findContours(bin_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cs:
                if cv2.contourArea(c) < 16: continue
                pts = c.reshape(-1, 2).astype(float)
                pts[:, 0] /= w; pts[:, 1] /= h
                lines.append(f"{cls} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in pts))
        open(f"{OUT}/labels/{folder}/{r['id']}.txt", "w").write("\n".join(lines))
        shutil.copy(os.path.join(ROOT, "images", r["id"] + ".png"), f"{OUT}/images/{folder}/{r['id']}.png")
    print(split, "done", flush=True)
open(f"{OUT}/road.yaml", "w").write(f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: road_clear\n  1: road_blocked\n")
print("wrote", f"{OUT}/road.yaml")
