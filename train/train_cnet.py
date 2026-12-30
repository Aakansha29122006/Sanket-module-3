"""Train ONLY the cnet model (U-Net with ConvNeXt-Tiny encoder) on the RescueNet road subset,
then score it on the test split. Saves the best checkpoint to train/runs/cnet.pt.

Usage (from the train folder):
    python train_cnet.py --epochs 30 --size 256 --batch 16
"""
import argparse, json, os, time
import numpy as np, torch
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader
from common import RoadSet, dice_ce_loss, blocked_pct, load_rows, ROOT
from PIL import Image

WEIGHTS = None if os.environ.get("RN_NO_PRETRAINED") else "imagenet"

def build():
    return smp.Unet("tu-convnext_tiny", encoder_weights=WEIGHTS, classes=3)

def test_scores(model, size, dev, runs):
    model.eval(); rows = load_rows("test"); preds = {}
    dl = DataLoader(RoadSet("test", size), batch_size=8, num_workers=2)
    with torch.no_grad():
        for x, _, ids in dl:
            pr = model(x.to(dev)).argmax(1).cpu().numpy()
            for i, rid in enumerate(ids): preds[rid] = pr[i]
    inter = union = zero_ok = 0; errs = []
    for r in rows:
        pred = preds[r["id"]]
        gt = np.asarray(Image.open(os.path.join(ROOT, "masks", r["id"] + ".png")).resize((size, size), Image.NEAREST)) == 8
        pb = pred == 2
        inter += int((pb & gt).sum()); union += int((pb | gt).sum())
        p = blocked_pct(pred); g = float(r["blocked_pct"])
        errs.append(abs(p - g)); zero_ok += int((p == 0) == (g == 0))
    res = {"model": "cnet", "test_images": len(rows),
           "blocked_iou": inter / union if union else 0.0,
           "blocked_pct_mae": float(np.mean(errs)),
           "zero_vs_nonzero_accuracy": zero_ok / len(rows)}
    json.dump(res, open(os.path.join(runs, "cnet_results.json"), "w"), indent=1)
    return res

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, flush=True)
    runs = os.path.join(ROOT, "train", "runs"); os.makedirs(runs, exist_ok=True)
    tr = DataLoader(RoadSet("train", a.size), batch_size=a.batch, shuffle=True, num_workers=4, pin_memory=True)
    va = DataLoader(RoadSet("validation", a.size), batch_size=a.batch, num_workers=4)
    model = build().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    cw = torch.tensor([0.2, 1.0, 4.0], device=dev)  # background, clear, blocked (blocked is rare)
    best = -1.0; log = []
    for ep in range(a.epochs):
        model.train(); t = time.time(); tl = 0.0
        for x, y, _ in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = dice_ce_loss(model(x), y, cw); loss.backward(); opt.step(); tl += loss.item()
        sched.step()
        model.eval(); inter = {1: 0, 2: 0}; union = {1: 0, 2: 0}
        with torch.no_grad():
            for x, y, _ in va:
                pr = model(x.to(dev)).argmax(1).cpu()
                for c in (1, 2):
                    pc, tc = pr == c, y == c
                    inter[c] += int((pc & tc).sum()); union[c] += int((pc | tc).sum())
        iou_c = inter[1] / union[1] if union[1] else 0.0
        iou = (iou_c + (inter[2] / union[2] if union[2] else 0.0)) / 2  # selection score
        torch.save(model.state_dict(), os.path.join(runs, 'cnet_last.pt'))
        log.append({"epoch": ep + 1, "loss": round(tl / len(tr), 4), "val_clear_iou": round(iou_c, 4), "val_blocked_iou": round(inter[2] / union[2] if union[2] else 0.0, 4), "val_score": round(iou, 4), "sec": round(time.time() - t)})
        print(log[-1], flush=True)
        if iou > best:
            best = iou; torch.save(model.state_dict(), os.path.join(runs, "cnet.pt"))
    model.load_state_dict(torch.load(os.path.join(runs, "cnet.pt"), map_location=dev))  # best checkpoint by val_score
    res = test_scores(model, a.size, dev, runs)
    res["best_val_blocked_iou"] = best; res["epochs"] = a.epochs; res["size"] = a.size; res["train_log"] = log
    json.dump(res, open(os.path.join(runs, "cnet_results.json"), "w"), indent=1)
    print({k: v for k, v in res.items() if k != "train_log"}, flush=True)
