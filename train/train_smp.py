import argparse, json, os, time, torch
WEIGHTS = None if os.environ.get("RN_NO_PRETRAINED") else "imagenet"
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader
from common import RoadSet, dice_ce_loss, blocked_pct, ROOT

def build(name):
    if name == "effnet":   # EfficientNet-B0 U-Net
        return smp.Unet("efficientnet-b0", encoder_weights=WEIGHTS, classes=3)
    if name == "ynet":     # stand-in: U-Net++ (nested skips), ResNet34 encoder
        return smp.UnetPlusPlus("resnet34", encoder_weights=WEIGHTS, classes=3)
    if name == "cnet":     # stand-in: U-Net with ConvNeXt-Tiny encoder
        return smp.Unet("tu-convnext_tiny", encoder_weights=WEIGHTS, classes=3)
    raise SystemExit(f"unknown model {name}")

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["effnet", "ynet", "cnet"])
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--size", type=int, default=256)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--out", default=os.path.join(ROOT, "train", "runs"))
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
tr = DataLoader(RoadSet("train", a.size), batch_size=a.batch, shuffle=True, num_workers=4)
va = DataLoader(RoadSet("validation", a.size), batch_size=a.batch, num_workers=4)
model = build(a.model).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
best = -1.0; log = []
for ep in range(a.epochs):
    model.train(); t = time.time(); tl = 0
    for x, y, _ in tr:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(); loss = dice_ce_loss(model(x), y); loss.backward(); opt.step(); tl += loss.item()
    sched.step()
    model.eval(); inter = union = 0
    with torch.no_grad():
        for x, y, _ in va:
            pr = model(x.to(dev)).argmax(1).cpu()
            b_p, b_t = pr == 2, y == 2
            inter += int((b_p & b_t).sum()); union += int((b_p | b_t).sum())
    iou = inter / union if union else 0.0
    log.append({"epoch": ep + 1, "loss": tl / len(tr), "val_blocked_iou": iou, "sec": round(time.time() - t)})
    print(log[-1], flush=True)
    if iou > best:
        best = iou; torch.save(model.state_dict(), os.path.join(a.out, f"{a.model}.pt"))
json.dump({"model": a.model, "best_val_blocked_iou": best, "log": log}, open(os.path.join(a.out, f"{a.model}_train.json"), "w"), indent=1)
print("best val blocked IoU", round(best, 4))
