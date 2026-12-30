"""Rebuild images/ for the RescueNet road-blockage dataset.

Downloads the public parquet shards from
https://huggingface.co/datasets/asolodin/rescuenet-roads
and writes each image to images/<id>.png, matching labels.csv.

Usage:  python build_images.py   (needs: pip install pyarrow pillow huggingface_hub)
"""
import os, io, csv, glob
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "images")
os.makedirs(out, exist_ok=True)

files = {
    "train": [f"data/train-0000{i}-of-00004.parquet" for i in range(4)],
    "validation": ["data/validation-00000-of-00001.parquet"],
    "test": ["data/test-00000-of-00001.parquet"],
}
rows = list(csv.DictReader(open(os.path.join(here, "labels.csv"))))
i = 0
for split, paths in files.items():
    for p in paths:
        local = hf_hub_download("asolodin/rescuenet-roads", p, repo_type="dataset")
        pf = pq.ParquetFile(local)
        for rg in range(pf.num_row_groups):
            for cell in pf.read_row_group(rg, columns=["image"]).column("image").to_pylist():
                name = rows[i]["id"]
                Image.open(io.BytesIO(cell["bytes"])).convert("RGB").save(os.path.join(out, name + ".png"))
                i += 1
print("wrote", i, "images to", out)
