"""Road obstruction model: shared code for training and prediction.

One ConvNeXt-Tiny U-Net with three outputs:
  road     per pixel: is this road (clear or blocked)?
  blocked  per pixel: if it is road, is it blocked?   (trained on road pixels only)
  image    per image: is there any blocked road at all?

obstruction % = share of the visible road area that is blocked.
"""
import glob
import os
import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class RoadNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.net = smp.Unet("tu-convnext_tiny", encoder_weights=True if pretrained else None,
                            classes=2, aux_params=dict(classes=1, pooling="avg", dropout=0.3))
        # Normalisation lives inside the model so training and prediction can never disagree.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        """x: Bx3xHxW in 0..1. Returns logits: road BxHxW, blocked BxHxW, image B."""
        seg, img = self.net((x - self.mean) / self.std)
        return seg[:, 0], seg[:, 1], img[:, 0]


class Ensemble(nn.Module):
    """Several RoadNets whose probabilities are averaged by predict_probs."""
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)


@torch.no_grad()
def predict_probs(model, x):
    """Average over 4 flips (and over ensemble members). Returns probabilities: road, blocked, image."""
    if isinstance(model, Ensemble):
        each = [predict_probs(m, x) for m in model.members]
        return [sum(p) / len(each) for p in zip(*each)]
    total = None
    for dims in ([], [2], [3], [2, 3]):
        r, b, i = model(torch.flip(x, dims) if dims else x)
        back = [d - 1 for d in dims]
        r, b = r.float().sigmoid(), b.float().sigmoid()
        if back:
            r, b = torch.flip(r, back), torch.flip(b, back)
        out = [r, b, i.float().sigmoid()]
        total = out if total is None else [t + o for t, o in zip(total, out)]
    return [t / 4 for t in total]


def summarise(road_p, blocked_p, image_p):
    """Reduce probability maps to the four numbers the decision rule needs, per image."""
    road = (road_p > 0.5).float()
    n = road.sum((1, 2))
    soft = (blocked_p * road).sum((1, 2)) / n.clamp(min=1)
    hard = ((blocked_p > 0.5).float() * road).sum((1, 2)) / n.clamp(min=1)
    return torch.stack([n / road[0].numel(), soft, hard, image_p], 1).cpu().numpy()


def decide(s, rule):
    """s: Nx4 array from summarise(). Returns obstruction % per image; NaN = no road visible."""
    pct = 100 * np.where(rule["hard"], s[:, 2], s[:, 1])
    pct = np.where((s[:, 3] < rule["image_thr"]) | (pct < rule["min_pct"]), 0.0, pct)
    return np.where(s[:, 0] < rule["min_road"], np.nan, pct)


def load_model(path, device="cpu"):
    if not os.path.exists(path):          # GitHub copy: join path.part-00, path.part-01, ... once
        parts = sorted(glob.glob(glob.escape(path) + ".part-*"))
        if not parts:
            raise FileNotFoundError(path)
        with open(path + ".tmp", "wb") as out:
            for p in parts:
                with open(p, "rb") as f:
                    out.write(f.read())
        os.replace(path + ".tmp", path)
    ck = torch.load(path, map_location=device, weights_only=True)
    if "state_dicts" in ck:
        model = Ensemble([RoadNet() for _ in ck["state_dicts"]])
        for m, sd in zip(model.members, ck["state_dicts"]):
            m.load_state_dict(sd)
    else:
        model = RoadNet()
        model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck
