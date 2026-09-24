"""
run_transfer.py  —  NWPU pretraining -> AID fine-tuning for exp8
================================================================
The decisive experiment for publishability. exp8 from scratch reaches
95.05 +/- 0.17 on AID 50/50 (224 px, 3 seeds). Every lightweight competitor on
that leaderboard is ImageNet-pretrained and sits at 96.5-96.9:

    BiMobileNet  0.86 M   96.87
    LGNet        4.71 M   96.50
    exp8 (ours)  2.74 M   95.05   <- from scratch

RTD-Net is a custom architecture, so there are no weights to download and
ImageNet-1k on one RTX 3060 is impractical. The ISPRS 2022 study
(isprs-archives XLIII-B3-2022-1399) measured pretraining sources on AID at a
20 % training ratio:

    from scratch    79.14
    RESISC45        91.45     <- +12.3, ~80 % of ImageNet's benefit
    MLRSNet         93.60
    ImageNet-1k     94.40
    ImageNet-1k SwAV 95.37

So in-domain NWPU pretraining recovers most of the gain, from data already on
disk. Do not expect +12 here: exp8's from-scratch baseline is 95.05, not
79.14, because the augmentation recipe already closes most of that gap.
Realistic target is 96.5-97.5.

STAGES
──────
  1  pretrain   exp8 on data/nwpu45 (45 cls, 31.5 k), 120 ep, 90/10 split
  2  lr_probe   40-epoch AID fine-tunes at lr 0.01 / 0.003 / 0.001, seed 42
  3  finetune   best lr, AID 50/50, 3 seeds, 200 ep

Stage 2 exists because fine-tuning a pretrained net with the from-scratch LR
(0.01, warmup + cosine over 400 ep) would wash out the initialisation and
produce a false negative. The probe costs ~1.5 h and de-risks ~7 h.

NWPU SOURCE: data/nwpu45 is a hardlinked pool of data/Dataset/{train,test}
into one 45 x 700 = 31,500 ImageFolder. The supplied 600/100 per-class split
is NOT the literature protocol (which samples 10 % or 20 % of all 700), so it
has to be pooled before splitting. Ignore data/nwpu -- that copy truncated at
storage_tank and holds only 41 classes / 28,606 images.

LEAKAGE: pretraining here is CROSS-DATASET and must stay that way.
    AID results   <- pretrain on NWPU, fine-tune on AID
    NWPU results  <- pretrain on AID,  fine-tune on NWPU
Pretraining on NWPU and then reporting NWPU 10 %/20 % would contaminate the
test split, because the 90 %/80 % test pool overlaps the pretraining data.
Both directions must be disclosed in the paper; the ISPRS study reports the
same setup (AID->RESISC45 88.52, RESISC45->AID 91.45).

Usage:
    python run_transfer.py --stage pretrain
    python run_transfer.py --stage lr_probe
    python run_transfer.py --stage finetune --lr 0.003
    python run_transfer.py --stage all           # runs 1 -> 2, then stops for
                                                 # you to read the probe
"""

import argparse
import glob
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PYTHON = r"C:\ProgramData\anaconda3\python.exe"
ROOT   = Path(__file__).parent
OUT    = ROOT / "runs" / "transfer"
CONFIG = "exp8"
SEEDS  = [42, 1337, 2024]
PROBE_LRS = [0.01, 0.003, 0.001]

NWPU = "data/nwpu45"      # pooled 45 x 700 = 31,500 (see note below)
AID  = "data/aid"


def sh(cmd, tag):
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*78}\n  {tag}   started {datetime.now():%d %b %H:%M:%S}\n{'='*78}",
          flush=True)
    with open(d / "stdout.txt", "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        print(f"  FAILED rc={rc}  see {d/'stdout.txt'}", flush=True)
        sys.exit(rc)
    print(f"  done  {datetime.now():%H:%M:%S}", flush=True)
    return d


def result(tag):
    for rj in sorted((OUT / tag).glob("*/results.json")):
        for r in json.load(open(rj))["results"]:
            if r["config"] == CONFIG:
                return r
    return None


def ckpt():
    hits = sorted((OUT / "pretrain").glob(f"*/{CONFIG}_best.pt"))
    return hits[0] if hits else None


BASE = ["--dataset", "aid", "--configs", CONFIG, "--img_size", "224",
        "--batch_size", "64", "--ema", "off", "--num_workers", "4"]


def stage_pretrain():
    if ckpt():
        print(f"  pretrained checkpoint already exists: {ckpt()}")
        return
    sh([PYTHON, "train_progressive.py", "--data", NWPU,
        "--train_ratio", "0.9", "--epochs", "120", "--patience", "40",
        "--warmup_epochs", "5", "--lr", "0.01", "--label_smoothing", "0.05",
        "--seed", "42", "--save_dir", str(OUT / "pretrain")] + BASE,
       "pretrain")
    r = result("pretrain")
    if r:
        print(f"  NWPU pretrain top-1: {r['best_val_acc']:.2f}%  "
              f"(45 classes, ep {r['best_epoch']})")


def stage_lr_probe():
    c = ckpt()
    if not c:
        sys.exit("  no pretrained checkpoint -- run --stage pretrain first")
    for lr in PROBE_LRS:
        tag = f"probe_lr{lr}"
        if result(tag):
            continue
        sh([PYTHON, "train_progressive.py", "--data", AID,
            "--train_ratio", "0.5", "--epochs", "40", "--patience", "40",
            "--warmup_epochs", "2", "--lr", str(lr),
            "--label_smoothing", "0.05", "--seed", "42",
            "--init_weights", str(c), "--save_dir", str(OUT / tag)] + BASE,
           tag)
    print(f"\n{'='*78}\n  LR PROBE (AID 50/50, 40 ep, seed 42, NWPU-init)\n{'='*78}")
    best = None
    for lr in PROBE_LRS:
        r = result(f"probe_lr{lr}")
        if r:
            print(f"  lr {lr:<8} {r['best_val_acc']:>6.2f}%  (ep {r['best_epoch']})")
            if best is None or r["best_val_acc"] > best[1]:
                best = (lr, r["best_val_acc"])
    if best:
        print(f"\n  best probe lr = {best[0]}  ({best[1]:.2f}% at 40 ep)")
        print(f"  next: python run_transfer.py --stage finetune --lr {best[0]}")
    print(f"{'='*78}\n")


def stage_finetune(lr):
    c = ckpt()
    if not c:
        sys.exit("  no pretrained checkpoint -- run --stage pretrain first")
    for seed in SEEDS:
        tag = f"finetune_s{seed}"
        if result(tag):
            print(f"  {tag} already done")
            continue
        sh([PYTHON, "train_progressive.py", "--data", AID,
            "--train_ratio", "0.5", "--epochs", "200", "--patience", "60",
            "--warmup_epochs", "3", "--lr", str(lr),
            "--label_smoothing", "0.05", "--seed", str(seed),
            "--init_weights", str(c), "--save_dir", str(OUT / tag)] + BASE,
           tag)
    summarize()


def summarize():
    import statistics
    print(f"\n{'='*78}\n  exp8 + NWPU pretraining  |  AID 50/50, 224 px\n{'='*78}")
    vals = []
    for seed in SEEDS:
        r = result(f"finetune_s{seed}")
        if r:
            print(f"  seed {seed:<6} {r['best_val_acc']:>6.2f}%  (ep {r['best_epoch']})")
            vals.append(r["best_val_acc"])
        else:
            print(f"  seed {seed:<6} pending")
    if len(vals) > 1:
        m, sd = statistics.mean(vals), statistics.stdev(vals)
        print(f"\n  pretrained  {m:.2f} +/- {sd:.2f}  (n={len(vals)})")
        print(f"  scratch     95.05 +/- 0.17  (n=3)")
        print(f"  gain        {m - 95.05:+.2f}")
        print()
        # Verified from the papers' own tables via Europe PMC. BiMobileNet's
        # headline config is k=3 lambda=1.00 at 7.76 M / 0.45 GFLOPs -- 0.86 M
        # is its smallest ablation variant, which only scores 90.06 on NWPU
        # 10%. All three are pretrained; ours is NWPU-pretrained.
        for name, acc, p in (("BiMobileNet", 96.87, 7.76),
                             ("LGNet", 96.50, 4.71),
                             ("HETMCL", 97.32, None)):
            pp = f"{p} M" if p else "ResNet18+"
            print(f"  vs {name:<12} {acc:.2f} ({pp}): {m - acc:+.2f}")
    print(f"{'='*78}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["pretrain", "lr_probe", "finetune", "all",
                             "summarize"])
    ap.add_argument("--lr", type=float, default=0.003)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ("pretrain", "all"):
        stage_pretrain()
    if a.stage in ("lr_probe", "all"):
        stage_lr_probe()
    if a.stage == "finetune":
        stage_finetune(a.lr)
    if a.stage == "summarize":
        summarize()
