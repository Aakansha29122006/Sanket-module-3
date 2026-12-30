"""Decode the dataset once into fast .npy arrays, check it, and drop cross-split duplicates.

Usage: python prepare_cache.py --parquet <folder of .parquet shards> --cache <output folder>
"""
import argparse, csv, glob, io, os, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 512


def signature(im):
    """Small normalised grey thumbnail, used to find near-identical photos."""
    v = np.asarray(im.convert("L").resize((16, 16), Image.BOX), dtype=np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", required=True)
    p.add_argument("--cache", required=True)
    a = p.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(ROOT, "labels.csv"))))
    z = zipfile.ZipFile(os.path.join(ROOT, "masks.zip"))
    n = len(rows)
    X = np.lib.format.open_memmap(os.path.join(a.cache, "images.npy"), "w+", np.uint8, (n, S, S, 3))
    Y = np.lib.format.open_memmap(os.path.join(a.cache, "masks.npy"), "w+", np.uint8, (n, S, S))
    sig = np.zeros((n, 256), np.float32)
    def one(i, rec, split, shard, other):
        """Decode one image and its mask; returns (pairs checked, pairs mismatched)."""
        r = rows[i]
        assert r["split"] == split, (i, shard, r)
        im = Image.open(io.BytesIO(rec["image"]["bytes"])).convert("RGB")
        m = Image.open(io.BytesIO(z.read(f"masks/{r['id']}.png")))
        full, c, bad = np.asarray(m), 0, 0
        # The shard carries its own mask: prove that image i really belongs to label i.
        for k in other:
            if isinstance(rec[k], dict) and rec[k].get("bytes"):
                src = np.asarray(Image.open(io.BytesIO(rec[k]["bytes"])))
                c += 1
                bad += not (src.shape == full.shape and ((src == 8) == (full == 8)).all() and ((src == 7) == (full == 7)).all())
        X[i] = np.asarray(im.resize((S, S), Image.BILINEAR))
        y = np.asarray(m.resize((S, S), Image.NEAREST))
        Y[i] = np.where(y == 7, 1, np.where(y == 8, 2, 0))
        sig[i] = signature(im)
        return c, bad

    pool = ThreadPoolExecutor(8)
    i = checked = mismatched = 0
    for split in ("train", "validation", "test"):
        for shard in sorted(glob.glob(os.path.join(a.parquet, split + "-*.parquet"))):
            pf = pq.ParquetFile(shard)
            other = [c for c in pf.schema_arrow.names if c != "image"]
            print(os.path.basename(shard), "columns:", pf.schema_arrow.names, flush=True)
            for batch in pf.iter_batches(batch_size=64):
                recs = batch.to_pylist()
                for c, bad in pool.map(lambda kr: one(kr[0], kr[1], split, os.path.basename(shard), other), enumerate(recs, i)):
                    checked += c
                    mismatched += bad
                i += len(recs)
    assert i == n, (i, n)
    X.flush(); Y.flush()
    print("images", i, "| image/label pairs checked", checked, "mismatched", mismatched)
    # Test is never changed. Drop train images that repeat val/test, and val images that repeat test.
    split = np.array([r["split"] for r in rows])
    sim = sig @ sig.T
    flat = Y.reshape(n, -1)
    key = np.array([hash(f.tobytes()) if f.any() else -k - 1 for k, f in enumerate(flat)])
    same = (sim > 0.98) | (key[:, None] == key[None, :])
    drop = ((split == "train") & same[:, split != "train"].any(1)) | \
           ((split == "validation") & same[:, split == "test"].any(1))
    for t in (0.90, 0.95, 0.98):
        print(f"train images similar (>{t}) to a val/test image:",
              int(((split == "train") & (sim[:, split != "train"] > t).any(1)).sum()))
    print("dropped as cross-split duplicates:", {s: int(drop[split == s].sum()) for s in ("train", "validation", "test")})
    np.savez(os.path.join(a.cache, "meta.npz"), split=split, drop=drop,
             pct=np.array([float(r["blocked_pct"]) for r in rows]),
             has_road=np.array([r["has_road"] == "1" for r in rows]), ids=np.array([r["id"] for r in rows]))


if __name__ == "__main__":
    main()
