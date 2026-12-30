import csv, os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

ROOT = os.environ.get("RN_ROOT", os.path.dirname(os.path.abspath(__file__)) + "/..")
CLEAR, BLOCKED = 7, 8   # RescueNet mask values

def load_rows(split):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "labels.csv"))))
    return [r for r in rows if r["split"] == split]

def to_binary(mask):
    # 0 = background/ignore, 1 = Road-Clear, 2 = Road-Blocked
    out = np.zeros(mask.shape, dtype=np.int64)
    out[mask == CLEAR] = 1
    out[mask == BLOCKED] = 2
    return out

class RoadSet(Dataset):
    def __init__(self, split, size=256):
        self.rows = load_rows(split); self.size = size
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(ROOT, "images", r["id"] + ".png")).convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        m = Image.open(os.path.join(ROOT, "masks", r["id"] + ".png")).resize((self.size, self.size), Image.NEAREST)
        x = torch.from_numpy(np.asarray(img).transpose(2, 0, 1).copy()).float() / 255.0
        y = torch.from_numpy(to_binary(np.asarray(m)))
        return x, y, r["id"]

def blocked_pct(pred):
    """pred: HxW array of 0 bg, 1 clear, 2 blocked. Returns percent blocked over road pixels; 0 if no road."""
    clear = int((pred == 1).sum()); blocked = int((pred == 2).sum())
    road = clear + blocked
    return 100.0 * blocked / road if road else 0.0

def dice_ce_loss(logits, y, class_weights=None):
    ce = torch.nn.functional.cross_entropy(logits, y, weight=class_weights)
    p = torch.softmax(logits, 1)
    oh = torch.nn.functional.one_hot(y, 3).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3)); union = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    dice = 1 - ((2 * inter + 1) / (union + 1)).mean()
    return ce + dice
