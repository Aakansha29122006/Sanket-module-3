"""Train the road obstruction model.

Checkpoint choice and all thresholds use the VALIDATION split only.
The test split is scored only when --test is given.

Usage:
  python train_road.py --cache <folder from prepare_cache.py> --epochs 30 --seed 0
  python train_road.py --cache <folder> --test runs/road_seed0.pt
"""
import argparse, copy, itertools, json, os, queue, threading, time
import numpy as np
import torch
import torch.nn.functional as F
from road_model import RoadNet, predict_probs, summarise, decide, load_model

HERE = os.path.dirname(os.path.abspath(__file__))


class Reader:
    """Reads single items from a .npy file without memory-mapping it, which keeps RAM use low."""
    def __init__(self, path):
        m = np.load(path, mmap_mode="r")
        self.shape, self.offset = m.shape[1:], m.offset
        self.f = open(path, "rb")

    def __getitem__(self, i):
        n = int(np.prod(self.shape))
        self.f.seek(self.offset + int(i) * n)
        return np.frombuffer(self.f.read(n), np.uint8).reshape(self.shape)


def batches(X, Y, order, bs):
    """Read batches on a background thread so the GPU does not wait for the disk."""
    q = queue.Queue(4)

    def work():
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]
            q.put((idx, np.stack([X[j] for j in idx]), np.stack([Y[j] for j in idx])))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (b := q.get()) is not None:
        yield b


def to_gpu(x, y, dev, natural=True):
    """The dataset stores red and blue swapped; natural=True puts the colours right."""
    x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255
    return (x.flip(1) if natural else x), torch.from_numpy(y).to(dev).long()


def augment(x, y, size):
    """Per-image random rotation (any angle), flip, zoom and shift, plus colour changes."""
    B, dev = len(x), x.device
    ang = torch.rand(B, device=dev) * 2 * np.pi
    sc = torch.empty(B, device=dev).uniform_(0.6, 1.1)
    flip = (torch.rand(B, device=dev) < .5).float() * 2 - 1
    sh = (torch.rand(B, 2, device=dev) - .5) * 0.4
    c, s = torch.cos(ang) * sc, torch.sin(ang) * sc
    M = torch.stack([torch.stack([c * flip, -s, sh[:, 0]], 1), torch.stack([s * flip, c, sh[:, 1]], 1)], 1)
    g = F.affine_grid(M, (B, 3, size, size), align_corners=False)
    x = F.grid_sample(x, g, mode="bilinear", padding_mode="reflection", align_corners=False)
    y = F.grid_sample(y[:, None].float(), g, mode="nearest", padding_mode="reflection", align_corners=False)[:, 0].long()
    u = lambda lo, hi, ch=1: torch.empty(B, ch, 1, 1, device=dev).uniform_(lo, hi)
    x = x * u(.7, 1.3) * u(.92, 1.08, 3)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(.75, 1.25) + m
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * u(.6, 1.3)
    return x.clamp(0, 1), y


def loss_fn(out, y):
    r, b, im = [o.float() for o in out]
    road, blk = (y > 0).float(), (y == 2).float()
    n = road.sum((1, 2))
    pr = r.sigmoid()
    dice = 1 - (2 * (pr * road).sum() + 1) / (pr.sum() + road.sum() + 1)
    l_road = F.binary_cross_entropy_with_logits(r, road) + dice
    # Each image counts equally here, so large roads do not dominate small ones.
    has = n > 50
    bce = (F.binary_cross_entropy_with_logits(b, blk, reduction="none") * road).sum((1, 2)) / n.clamp(min=1)
    share = (b.sigmoid() * road).sum((1, 2)) / n.clamp(min=1)
    err = (share - blk.sum((1, 2)) / n.clamp(min=1)).abs()
    k = has.float().sum().clamp(min=1)
    l_blk = (bce * has).sum() / k
    l_pct = (err * has).sum() / k
    l_img = F.binary_cross_entropy_with_logits(im, (blk.sum((1, 2)) > 20).float())
    return l_road + l_blk + .5 * l_pct + .5 * l_img


@torch.no_grad()
def collect(model, X, Y, idx, size, dev, bs=8, natural=True):
    """Per-image summaries plus pooled IoU for road and blocked."""
    model.eval(); out = []; I = np.zeros(2); U = np.zeros(2)
    for _, x, y in batches(X, Y, idx, bs):
        x, y = to_gpu(x, y, dev, natural)
        if size != x.shape[-1]:
            x = F.interpolate(x, (size, size), mode="area")
            y = F.interpolate(y[:, None].float(), (size, size), mode="nearest")[:, 0].long()
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            r, b, i = predict_probs(model, x)
        out.append(summarise(r, b, i))
        pr = r > .5
        for k, (p, t) in enumerate([(pr, y > 0), (pr & (b > .5), y == 2)]):
            I[k] += (p & t).sum().item(); U[k] += (p | t).sum().item()
    return np.concatenate(out), I / np.maximum(U, 1)


def metrics(pred, pct):
    """pred may hold NaN ('no road visible'); that is scored as 0%, like the old model."""
    p = np.nan_to_num(pred, nan=0.0); e = np.abs(p - pct)
    pos, hit = pct > 0, p > 0
    tp = (pos & hit).sum(); prec = tp / max(hit.sum(), 1); rec = tp / max(pos.sum(), 1)
    grp = lambda m: round(float(e[m].mean()), 2) if m.any() else None
    return {"mae": round(float(e.mean()), 2), "zero_acc": round(float((pos == hit).mean()), 4),
            "precision": round(float(prec), 3), "recall": round(float(rec), 3),
            "f1": round(float(2 * prec * rec / max(prec + rec, 1e-9)), 3),
            "mae_clear": grp(~pos), "mae_partial": grp(pos & (pct < 99.5)), "mae_full": grp(pct >= 99.5),
            "mae_all_zero": round(float(pct.mean()), 2), "acc_all_zero": round(float((~pos).mean()), 4), "n": len(pct)}


def score(m):
    """Lower is better: overall error, plus a penalty for confusing clear with blocked."""
    return m["mae"] + 10 * (1 - m["f1"])


def tune(s, pct):
    best = None
    for it, mp, h in itertools.product(np.arange(0, .96, .05), (0, 1, 2, 5, 10, 15, 20), (False, True)):
        rule = {"image_thr": float(it), "min_pct": float(mp), "hard": h, "min_road": 0.0005}
        v = score(metrics(decide(s, rule), pct))
        if best is None or v < best[0]:
            best = (v, rule)
    return best[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0, help="stop each epoch early (smoke test)")
    p.add_argument("--name", default="rgb", help="prefix for the saved files")
    p.add_argument("--stop-after", type=int, default=0, help="quit after this epoch (to test resuming)")
    p.add_argument("--out", default=os.path.join(HERE, "runs"))
    p.add_argument("--test", nargs="+", help="score these checkpoints on the test split and exit")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    X = Reader(os.path.join(a.cache, "images.npy"))
    Y = Reader(os.path.join(a.cache, "masks.npy"))
    meta = np.load(os.path.join(a.cache, "meta.npz")); pct = meta["pct"]
    pick = lambda s: np.where((meta["split"] == s) & ~meta["drop"])[0]

    if a.test:
        te = pick("test")
        for path in a.test:
            model, ck = load_model(path, dev)
            s, iou = collect(model, X, Y, te, ck["size"], dev, natural=ck.get("natural", False))
            m = metrics(decide(s, ck["rule"]), pct[te]); m["road_iou"], m["blocked_iou"] = iou.round(4).tolist()
            print(os.path.basename(path), json.dumps(m), flush=True)
            json.dump({"rule": ck["rule"], "validation": ck["val"], "test": m},
                      open(os.path.splitext(path)[0] + "_test.json", "w"), indent=1)
        return

    if os.name == "nt":     # keep Windows awake while training; ends with this process
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    tr, va = pick("train"), pick("validation")
    w = np.where(pct[tr] > 0, 2.0, 1.0); w /= w.sum()     # show images with blockage twice as often
    model = RoadNet(pretrained=True).to(dev)
    enc = [q for n, q in model.named_parameters() if ".encoder." in n]
    dec = [q for n, q in model.named_parameters() if ".encoder." not in n]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr / 5}, {"params": dec, "lr": a.lr}], weight_decay=.02)
    steps = min(len(tr) // a.batch, a.max_steps or 10 ** 9)
    total = steps * a.epochs; warm = max(1, min(300, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, .5 * (1 + np.cos(np.pi * min(1, i / total))) + .01))
    ema = copy.deepcopy(model).eval(); it = 0; best = 1e9; log = []
    path = os.path.join(a.out, f"{a.name}_seed{a.seed}.pt"); os.makedirs(a.out, exist_ok=True)
    print(f"{dev} | train {len(tr)} val {len(va)} | {steps} steps/epoch", flush=True)
    # Everything needed to continue after an interruption is kept in the cache folder.
    state = os.path.join(a.cache, f"{a.name}_seed{a.seed}_resume.pt"); start = 1
    if os.path.exists(state):
        st = torch.load(state, map_location="cpu", weights_only=False)
        assert st["args"] == [a.epochs, a.size, a.batch, a.lr, a.max_steps], "resume file has other settings"
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); rng.bit_generator.state = st["np"]
        torch.set_rng_state(st["cpu"]); torch.cuda.set_rng_state(st["gpu"]) if dev == "cuda" else None
        it, best, log, start = st["it"], st["best"], st["log"], st["ep"] + 1
        del st; print("resuming at epoch", start, flush=True)

    def checkpoint(ep):
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": {k: v for k, v in sched.state_dict().items() if k != "lr_lambdas"} | {"lr_lambdas": [None, None]},
                    "np": rng.bit_generator.state, "cpu": torch.get_rng_state(),
                    "gpu": torch.cuda.get_rng_state() if dev == "cuda" else None, "it": it, "best": best, "log": log,
                    "ep": ep, "args": [a.epochs, a.size, a.batch, a.lr, a.max_steps]}, state + ".tmp")
        os.replace(state + ".tmp", state)
        if ep == a.stop_after:
            raise SystemExit("stopped on request")

    for ep in range(start, a.epochs + 1):
        model.train(); t = time.time(); tl = 0.0
        order = rng.choice(tr, steps * a.batch, p=w)
        for _, x, y in batches(X, Y, order, a.batch):
            x, y = augment(*to_gpu(x, y, dev), a.size)
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                out = model(x)
            loss = loss_fn(out, y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); it += 1; tl += loss.item()
            d = min(.998, it / (it + 10))
            with torch.no_grad():
                for e, q in zip(ema.state_dict().values(), model.state_dict().values()):
                    e.lerp_(q, 1 - d) if e.is_floating_point() else e.copy_(q)
        ttrain = time.time() - t
        if ep % 2 and ep != a.epochs:      # validate every second epoch
            print(f"ep {ep} loss {tl / steps:.3f} {ttrain:.0f}s", flush=True); checkpoint(ep); continue
        s, iou = collect(ema, X, Y, va, a.size, dev)
        rule = tune(s, pct[va]); m = metrics(decide(s, rule), pct[va])
        m["road_iou"], m["blocked_iou"] = iou.round(4).tolist(); v = score(m)
        log.append({"epoch": ep, "loss": round(tl / steps, 4), "score": round(v, 3), **m})
        print(f"ep {ep} loss {tl / steps:.3f} {ttrain:.0f}s+{time.time() - t - ttrain:.0f}s score {v:.2f} {json.dumps(m)}", flush=True)
        if v < best:
            best = v
            torch.save({"state_dict": ema.state_dict(), "size": a.size, "rule": rule, "val": m,
                        "epoch": ep, "seed": a.seed, "natural": True}, path)
        checkpoint(ep)
    if dev == "cuda":
        print("peak GPU MB", torch.cuda.max_memory_allocated() // 2 ** 20)
    json.dump(log, open(os.path.join(a.out, f"{a.name}_seed{a.seed}_log.json"), "w"), indent=1)
    print("best validation score", round(best, 3), "saved", path)


if __name__ == "__main__":
    main()
