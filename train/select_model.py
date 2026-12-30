"""Compare trained models and their average on the VALIDATION split; save the average as one file.

Usage: python select_model.py --cache <folder> --current runs/road_model.pt --models runs/rgb_seed0.pt runs/rgb_seed1.pt ...
"""
import argparse, json, os
import numpy as np
import torch
from road_model import Ensemble, load_model, decide
from train_road import Reader, collect, metrics, score, tune


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--current")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", default="runs/rgb_ensemble.pt")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y = Reader(os.path.join(a.cache, "images.npy")), Reader(os.path.join(a.cache, "masks.npy"))
    meta = np.load(os.path.join(a.cache, "meta.npz"))
    va = np.where((meta["split"] == "validation") & ~meta["drop"])[0]; pct = meta["pct"][va]
    loaded = [load_model(f, dev) for f in a.models]
    assert all(ck.get("natural") for _, ck in loaded) and len({ck["size"] for _, ck in loaded}) == 1
    todo = {os.path.basename(f): (m, True) for f, (m, _) in zip(a.models, loaded)}
    todo["ensemble"] = (Ensemble([m for m, _ in loaded]), True)
    if a.current:
        m, ck = load_model(a.current, dev); todo["current"] = (m, ck.get("natural", False))
    size = loaded[0][1]["size"]; out = {}; halves = []
    rng = np.random.default_rng(0)
    for _ in range(20):       # split-half pairs with the same share of blocked images in each half
        h = np.zeros(len(va), bool)
        for g in (np.where(pct > 0)[0], np.where(pct == 0)[0]):
            h[rng.permutation(g)[:len(g) // 2]] = True
        halves += [h, ~h]
    for name, (m, natural) in todo.items():
        s, iou = collect(m, X, Y, va, size, dev, natural=natural)
        rule = tune(s, pct); full = metrics(decide(s, rule), pct); full["road_iou"], full["blocked_iou"] = iou.round(4).tolist()
        held = [metrics(decide(s[~h], tune(s[h], pct[h])), pct[~h]) for h in halves]
        cv = {k: round(float(np.mean([q[k] for q in held])), 3) for k in ("mae", "zero_acc", "precision", "recall", "f1")}
        cv["score"] = round(float(np.mean([score(q) for q in held])), 3)
        out[name] = {"held_out": cv, "full": full, "rule": rule}
        print(name, "\n  held-out", cv, "\n  full    ", full, "\n  rule    ", rule, flush=True)
    json.dump(out, open(os.path.splitext(a.out)[0] + "_selection.json", "w"), indent=1)
    torch.save({"state_dicts": [ck["state_dict"] for _, ck in loaded], "size": size, "natural": True,
                "rule": out["ensemble"]["rule"], "val": out["ensemble"]["full"]}, a.out)


if __name__ == "__main__":
    main()
