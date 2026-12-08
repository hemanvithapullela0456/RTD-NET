"""
eval_tta.py  --  inference-only accuracy sweep over saved best checkpoints
==========================================================================
No training. For every finished run it reloads <config>_best.pt, rebuilds the
run's exact validation split (same seed, same train_ratio) and scores it under

  view sets   none   the plain single view (must reproduce the logged number)
              flip4  identity + h-flip + v-flip + both   (the trainer's own tta)
              d8     the full dihedral group: 4 rotations x {id, h-flip}
  test views  base   Resize(1.143 x S) -> CenterCrop(S) at S = 224   (as trained)
              full   Resize(256) -> CenterCrop(256), i.e. the whole 256 px tile
              up292  Resize(292) -> CenterCrop(256)

Why these: the models were trained on flips + 90-degree rotations + RandomResizedCrop
at 224, and NWPU tiles are natively 256 px, so the centre crop at 224 throws away
the border and the train/test object-scale mismatch is the usual FixRes effect.
S = 256 keeps the ASPP dilation cap at (2, 3) (feat map 8x8 -> (8-1)//2 = 3),
so the trained weights see the same dilations they were trained with.

The 'none/base' cell is a correctness check: it must equal the run's logged
best_val_acc, because it is the identical checkpoint on the identical images.
Everything else is an inference-time change and is reported separately from
the training results, never merged into them.

    python eval_tta.py                       # every NWPU run found under runs/
    python eval_tta.py --runs runs/p400/nwpu10_s42
"""

import argparse
import glob
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent))
from train_progressive import build_model  # noqa: E402

MEAN = [0.3680, 0.3810, 0.3436]
STD = [0.2034, 0.1854, 0.1844]

# (name, resize, crop, model img_size). img_size sets feat_hw = img_size // 32.
VIEWS = (("base", 256, 224, 224),
         ("full", 256, 256, 256),
         ("up292", 292, 256, 256))


class _Tee:
    def __init__(self, path, stream):
        self.f, self.s = open(path, "a", encoding="utf-8"), stream

    def write(self, x):
        self.s.write(x)
        self.f.write(x)
        self.f.flush()

    def flush(self):
        self.s.flush()
        self.f.flush()


def val_indices(root, train_ratio, seed):
    """Exactly the split get_dataloaders_strong() builds: same RNG, same order."""
    full = datasets.ImageFolder(root)
    per_class = {c: [] for c in range(len(full.classes))}
    for idx, (_, label) in enumerate(full.samples):
        per_class[label].append(idx)
    rng = random.Random(seed)
    val = []
    for label, indices in per_class.items():
        sh = indices[:]
        rng.shuffle(sh)
        val.extend(sh[int(len(sh) * train_ratio):])
    return val


def make_loader(root, idx, resize, crop, bs, workers):
    tf = transforms.Compose([
        transforms.Resize(resize,
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(crop),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    ds = Subset(datasets.ImageFolder(root, transform=tf), idx)
    return DataLoader(ds, batch_size=bs, shuffle=False,
                      num_workers=workers, pin_memory=True)


@torch.no_grad()
def scores(model, x):
    """Summed logits for each view set, one forward per distinct view."""
    v = {}
    for k in range(4):                       # rotations
        r = torch.rot90(x, k, dims=(2, 3))
        v[(k, 0)] = model(r)
        v[(k, 1)] = model(r.flip(-1))
    none = v[(0, 0)]
    # the trainer's flip4 = id, h-flip, v-flip, h+v-flip. v-flip = rot180 + h-flip
    # and h+v-flip = rot180, so they are members of the d8 set already computed.
    flip4 = (v[(0, 0)] + v[(0, 1)] + v[(2, 1)] + v[(2, 0)]) / 4
    d8 = sum(v.values()) / 8
    return {"none": none, "flip4": flip4, "d8": d8}


def evaluate(run_dir, device, bs, workers, limit=0):
    res = json.load(open(run_dir / "results.json"))
    s, r = res["settings"], res["results"][0]
    cfg = r["config"]
    root = s["data"]
    idx = val_indices(root, s["train_ratio"], s["seed"])
    if limit:
        idx = idx[::max(1, len(idx) // limit)]     # smoke test only
    nc = len(datasets.ImageFolder(root).classes)
    ck = torch.load(run_dir / f"{cfg}_best.pt", map_location="cpu")
    sd = ck.get("model_state", ck)

    out = {"run": str(run_dir), "config": cfg, "seed": s["seed"],
           "train_ratio": s["train_ratio"], "n_val": len(idx),
           "logged_best": r["best_val_acc"], "cells": {}}
    for name, resize, crop, img_size in VIEWS:
        try:
            model = build_model(cfg, nc, s["base_ch"], s["num_heads"], s["C"],
                                s["dropout"], img_size).to(device)
            model.load_state_dict(sd, strict=True)
        except Exception as e:      # e.g. a tensor sized from the feature map
            out.setdefault("skipped", {})[name] = f"{type(e).__name__}: {e}"[:200]
            continue
        model.eval()
        hit = {"none": 0, "flip4": 0, "d8": 0}
        for imgs, labels in make_loader(root, idx, resize, crop, bs, workers):
            imgs, labels = imgs.to(device), labels.to(device)
            for k, lg in scores(model, imgs).items():
                hit[k] += (lg.argmax(1) == labels).sum().item()
        for k, h in hit.items():
            out["cells"][f"{k}/{name}"] = round(100.0 * h / len(idx), 2)
        del model
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None,
                    help="run folders containing results.json + *_best.pt")
    ap.add_argument("--save_dir", default="runs/eval_tta")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0,
                    help="score only ~N validation images (smoke test; the "
                         "logged-accuracy check is then meaningless)")
    a = ap.parse_args()

    save = Path(a.save_dir) / datetime.now().strftime("sweep_%Y%m%d_%H%M%S")
    save.mkdir(parents=True, exist_ok=True)
    # mirror stdout into training.log: the queue's stall guard watches that file
    sys.stdout = _Tee(save / "training.log", sys.stdout)

    if a.runs:
        runs = [Path(p) for p in a.runs]
    else:
        found = []
        for pat in ("runs/p400/nwpu*/*/results.json",
                    "runs/sched/nwpu*/*/results.json"):
            found += glob.glob(pat)
        runs = sorted(Path(p).parent for p in found)
        # a finished run only: the checkpoint has to be the final best one
        runs = [p for p in runs if (p / "results.json").exists()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{len(runs)} runs on {device}", flush=True)

    rows = []
    for run in runs:
        t0 = time.time()
        try:
            row = evaluate(run, device, a.batch_size, a.num_workers, a.limit)
        except Exception as e:                    # one bad run must not stop the sweep
            print(f"  {run}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        c = row["cells"]
        ok = abs(c.get("none/base", -1) - row["logged_best"]) <= 0.05
        cell = lambda k: f"{c[k]:6.2f}" if k in c else "  skip"
        print(f"  {'/'.join(run.parts[-3:-1]):28s} logged={row['logged_best']:6.2f} "
              f"none/base={cell('none/base')} {'OK ' if ok else 'MISMATCH'} "
              f"d8/base={cell('d8/base')} d8/full={cell('d8/full')} "
              f"d8/up292={cell('d8/up292')}  [{time.time()-t0:.0f}s]", flush=True)
        for name, why in row.get("skipped", {}).items():
            print(f"      view '{name}' skipped: {why}", flush=True)
        row["reproduces_logged"] = ok
        rows.append(row)

    cols = [f"{k}/{v[0]}" for k in ("none", "flip4", "d8") for v in VIEWS]
    # per-protocol mean over seeds, best-of-columns not taken: every cell is
    # reported so nothing is chosen on the test images
    summary = {}
    for row in rows:
        proto = f"nwpu{int(round(row['train_ratio'] * 100))}"
        summary.setdefault(proto, []).append(row)
    lines = []
    for proto, rs in sorted(summary.items()):
        lines.append(f"\n{proto}  (n={len(rs)} runs)")
        lines.append("  " + f"{'view set / test view':24s}{'mean':>8}{'vs none/base':>14}")
        base = sum(r["cells"]["none/base"] for r in rs) / len(rs)
        for c in cols:
            if not all(c in r["cells"] for r in rs):
                lines.append(f"  {c:24s}{'skipped':>8}")
                continue
            m = sum(r["cells"][c] for r in rs) / len(rs)
            lines.append(f"  {c:24s}{m:8.2f}{m - base:>+14.2f}")
    print("\n".join(lines), flush=True)

    # results.json in the shape the queue runner's result() expects. The number
    # is the plain single-view mean, a sanity value -- no test-set maximum taken.
    plain = [r["cells"]["none/base"] for r in rows if "none/base" in r["cells"]]
    (save / "results.json").write_text(json.dumps({
        "results": [{"config": "eval_tta",
                     "best_val_acc": round(sum(plain) / max(len(plain), 1), 2),
                     "best_epoch": 0}],
        "settings": {"runs": [str(r["run"]) for r in rows]},
        "rows": rows}, indent=1))
    (save / "summary.txt").write_text("\n".join(lines))
    print(f"\nsaved -> {save}", flush=True)


if __name__ == "__main__":
    main()
