"""Score all four models on the TEST split: blocked-% error and 0% vs non-zero accuracy."""
import json, os, numpy as np, torch
from torch.utils.data import DataLoader
from common import RoadSet, load_rows, blocked_pct, ROOT
from PIL import Image

def gt_pct(r):
    return float(r["blocked_pct"])

def smp_predict(name, size):
    import smp_models
    model = smp_models.build(name); model.load_state_dict(torch.load(os.path.join(ROOT, "train", "runs", f"{name}.pt"), map_location="cpu")); model.eval()
    dl = DataLoader(RoadSet("test", size), batch_size=8, num_workers=2)
    out = {}
    with torch.no_grad():
        for x, _, ids in dl:
            pr = model(x).argmax(1).numpy()
            for i, rid in enumerate(ids): out[rid] = pr[i]
    return out

def yolo_predict(size):
    from ultralytics import YOLO
    m = YOLO(os.path.join(ROOT, "train", "runs", "yolo", "weights", "best.pt"))
    out = {}
    for r in load_rows("test"):
        path = os.path.join(ROOT, "train", "yolo_ds", "images", "test", r["id"] + ".png")
        res = m.predict(path, verbose=False, imgsz=size)[0]
        pred = np.zeros((size, size), dtype=np.int64)
        if res.masks is not None:
            for mk, c in zip(res.masks.data.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                mk = np.array(Image.fromarray((mk > 0.5).astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 0
                pred[mk] = 1 if int(c) == 0 else 2
        out[r["id"]] = pred
    return out

def score(pred_map, size=512):
    rows = load_rows("test")
    err, zero_hits, n, iou_i, iou_u = [], 0, 0, 0, 0
    for r in rows:
        pred = pred_map[r["id"]]
        gt_b = np.asarray(Image.open(os.path.join(ROOT, "masks", r["id"] + ".png")).resize((pred.shape[1], pred.shape[0]), Image.NEAREST))
        gt_b = (gt_b == 8)
        pb = (pred == 2)
        iou_i += int((pb & gt_b).sum()); iou_u += int((pb | gt_b).sum())
        p = blocked_pct(pred); g = gt_pct(r)
        err.append(abs(p - g)); n += 1
        zero_hits += int((p == 0) == (g == 0))
    return {"blocked_iou": iou_i / iou_u if iou_u else 0.0, "pct_mae": float(np.mean(err)),
            "zero_vs_nonzero_acc": zero_hits / n, "n": n}

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(ROOT, "train"))
    results = {}
    for name in ["effnet", "ynet", "cnet"]:
        if os.path.exists(os.path.join(ROOT, "train", "runs", f"{name}.pt")):
            results[name] = score(smp_predict(name, 256), 256)
    if os.path.exists(os.path.join(ROOT, "train", "runs", "yolo", "weights", "best.pt")):
        results["yolo"] = score(yolo_predict(512), 512)
    best = min(results, key=lambda k: results[k]["pct_mae"]) if results else None
    out = {"results": results, "best_by_pct_mae": best}
    json.dump(out, open(os.path.join(ROOT, "train", "runs", "comparison.json"), "w"), indent=1)
    for k, v in results.items(): print(k, v)
    print("BEST:", best)
