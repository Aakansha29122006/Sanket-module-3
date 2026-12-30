"""Road obstruction % for one or more images.

Usage: python predict_road.py image1.png [image2.jpg ...] [--model runs/road_model.pt] [--overlay folder] [--dataset-image]
The overlay shows clear road in green and blocked road in red. A result of 0% does not prove the road is clear.

The training dataset stores its images with red and blue swapped. Add --dataset-image for images taken
from the dataset itself; normal photos need no flag.
"""
import argparse, os
import numpy as np
import torch
from PIL import Image
from road_model import load_model, predict_probs, summarise, decide

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--model", default=os.path.join(HERE, "runs", "road_model.pt"))
    p.add_argument("--overlay")
    p.add_argument("--dataset-image", action="store_true", help="input already has the dataset's swapped colours")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(a.model, dev); size = ck["size"]
    for path in a.images:
        im = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
        px = np.array(im)
        if a.dataset_image == ck.get("natural", False):   # match the colour order this model learned
            px = px[..., ::-1].copy()
        x = torch.from_numpy(px).to(dev).permute(2, 0, 1)[None].float() / 255
        r, b, i = predict_probs(model, x)
        s = summarise(r, b, i); v = decide(s, ck["rule"])[0]
        text = "no road visible" if np.isnan(v) else f"{v:.1f}% of visible road blocked"
        print(f"{path}: {text} (chance of any blockage: {100 * s[0, 3]:.0f}%)")
        if a.overlay:
            os.makedirs(a.overlay, exist_ok=True)
            arr = np.array(im).astype(np.float32)
            road = (r[0] > .5).cpu().numpy(); blk = road & (b[0] > .5).cpu().numpy() & (v > 0)
            for m, c in ((road & ~blk, (0, 200, 0)), (blk, (230, 0, 0))):
                arr[m] = .55 * arr[m] + .45 * np.array(c)
            name = os.path.splitext(os.path.basename(path))[0] + "_overlay.png"
            Image.fromarray(arr.astype(np.uint8)).save(os.path.join(a.overlay, name))


if __name__ == "__main__":
    main()
