"""
fetch_rs_datasets.py  --  UC Merced, RSSCN7 and OPTIMAL-31 as ImageFolder trees
==============================================================================
The TGRS study tests whether the source-size asymmetry found on AID and
NWPU-RESISC45 generalises, so it needs more datasets. The original hosts are
unreachable from this machine; these are the Hugging Face parquet mirrors.
Each becomes data/<name>/<class>/<n>.<ext>, the layout train_progressive.py
already reads, with the class names taken from the parquet schema metadata.

    python fetch_rs_datasets.py
"""

import io
import json
import os
import urllib.request
from collections import Counter

import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
SETS = {
    "ucm": ("blanchon/UC_Merced", "data/train-00000-of-00001.parquet"),
    "rsscn7": ("jonathan-roberts1/RSSCN7",
               "data/train-00000-of-00001-0031e216612a4732.parquet"),
    "optimal31": ("jonathan-roberts1/Optimal-31",
                  "data/train-00000-of-00001-6f3929acf058ef6f.parquet"),
}


def class_names(pf, label_col):
    meta = pf.schema_arrow.metadata or {}
    hf = json.loads(meta.get(b"huggingface", b"{}"))
    feat = hf.get("info", {}).get("features", {}).get(label_col, {})
    return feat.get("names")


def fetch(name, repo, path):
    dst = os.path.join(ROOT, "data", name)
    if os.path.isdir(dst) and len(os.listdir(dst)) > 1:
        print(f"{name}: already present, skipping")
        return
    cache = os.path.join(ROOT, "data", f"_{name}.parquet")
    if not os.path.isfile(cache):
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
        print(f"{name}: downloading {url}")
        urllib.request.urlretrieve(url, cache + ".part")
        os.replace(cache + ".part", cache)
    pf = pq.ParquetFile(cache)
    cols = pf.schema_arrow.names
    img_col = next(c for c in cols if c in ("image", "img"))
    lab_col = next(c for c in cols if c in ("label", "labels", "class"))
    names = class_names(pf, lab_col)
    tbl = pf.read()
    imgs, labs = tbl[img_col].to_pylist(), tbl[lab_col].to_pylist()
    counts = Counter()
    for i, (im, lb) in enumerate(zip(imgs, labs)):
        cls = names[lb] if names else str(lb)
        d = os.path.join(dst, cls)
        os.makedirs(d, exist_ok=True)
        raw = im["bytes"] if isinstance(im, dict) else im
        img = Image.open(io.BytesIO(raw))
        # TIFF (UC Merced) is not something every loader handles; store PNG.
        ext = "jpg" if img.format == "JPEG" else "png"
        if img.mode != "RGB":
            img = img.convert("RGB")
        if ext == "jpg":
            with open(os.path.join(d, f"{i:05d}.jpg"), "wb") as f:
                f.write(raw)
        else:
            img.save(os.path.join(d, f"{i:05d}.png"))
        counts[cls] += 1
    sizes = Counter(Image.open(os.path.join(dst, c, os.listdir(os.path.join(dst, c))[0])).size
                    for c in counts)
    print(f"{name}: {sum(counts.values())} images, {len(counts)} classes, "
          f"per class {min(counts.values())}-{max(counts.values())}, "
          f"sizes {dict(sizes)}")


if __name__ == "__main__":
    for n, (repo, path) in SETS.items():
        fetch(n, repo, path)
