"""
run_benchmarks.py  —  the remaining standard-protocol results for the paper
===========================================================================
Fills the benchmark table: NWPU-RESISC45 at 10 % and 20 %, and AID at 20 %.
AID 50 % is already done (exp8 + NWPU pretrain: 96.15 +/- 0.31, n=3).

CROSS-DATASET PRETRAINING, AND WHY
──────────────────────────────────
Pretraining is cross-dataset in both directions so no target's test split is
ever contaminated:

    AID results   <- init from the NWPU-pretrained checkpoint
    NWPU results  <- init from the AID-pretrained checkpoint

Pretraining on NWPU and then reporting NWPU 10 %/20 % would be leakage: the
protocol draws its train split from the pooled 700-per-class set, so the
remaining 90 %/80 % test pool overlaps whatever the backbone already saw. The
ISPRS 2022 study reports the same cross-dataset setup (AID->RESISC45 88.52,
RESISC45->AID 91.45), so it is a recognised protocol -- but it must be
disclosed in the paper.

Fine-tuning uses lr 0.003, chosen by the 40-epoch probe in run_transfer.py
(0.003 -> 95.18, 0.01 -> 95.14, 0.001 -> 94.70).

Usage:
    python run_benchmarks.py                 # run everything pending
    python run_benchmarks.py --dry_run
    python run_benchmarks.py --summarize
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PYTHON = r"C:\ProgramData\anaconda3\python.exe"
ROOT   = Path(__file__).parent
OUT    = ROOT / "runs" / "benchmarks"
CONFIG = "exp8"
SEEDS  = [42, 1337, 2024]

NWPU_CKPT_GLOB = "runs/transfer/pretrain/*/exp8_best.pt"        # NWPU-trained
AID_CKPT_GLOB  = "runs/transfer/pretrain_aid/*/exp8_best.pt"    # AID-trained

# (tag, data root, dataset flag, train_ratio, checkpoint glob)
JOBS = [
    ("nwpu20", "data/nwpu45", "nwpu", "0.2", AID_CKPT_GLOB),
    ("nwpu10", "data/nwpu45", "nwpu", "0.1", AID_CKPT_GLOB),
    ("aid20",  "data/aid",    "aid",  "0.2", NWPU_CKPT_GLOB),
]

# Published references, verified from the papers' own tables via Europe PMC.
# All are ImageNet-pretrained; ours is cross-dataset RS-pretrained.
REFERENCE = {
    "nwpu10": [("BiMobileNet 7.76M", 92.06), ("HETMCL", 92.54),
               ("PCNet", 92.64), ("GLDBS", 92.24)],
    "nwpu20": [("BiMobileNet 7.76M", 94.08), ("HETMCL", 95.02),
               ("PCNet", 94.59), ("GLDBS", 94.46)],
    "aid20":  [("BiMobileNet 7.76M", 94.83), ("HETMCL", 95.91),
               ("PCNet", 95.53), ("GLDBS", 95.45)],
}


def ckpt(glob_pat):
    hits = sorted(ROOT.glob(glob_pat))
    return hits[0] if hits else None


def run_dir(tag, seed):
    return OUT / f"{tag}_s{seed}"


def result(tag, seed):
    d = run_dir(tag, seed)
    if not d.is_dir():
        return None
    for rj in sorted(d.glob("*/results.json")):
        try:
            for r in json.loads(rj.read_text())["results"]:
                if r["config"] == CONFIG:
                    return r
        except (OSError, ValueError, KeyError):
            continue
    return None


def summarize():
    print(f"\n{'='*78}\n  RTD-Net exp8 (2.74 M) -- standard protocols, "
          f"cross-dataset pretrained\n{'='*78}")
    for tag, _, _, ratio, _ in JOBS:
        vals = []
        print(f"\n  {tag}  (train ratio {ratio})")
        for s in SEEDS:
            r = result(tag, s)
            if r:
                print(f"    seed {s:<6} {r['best_val_acc']:>6.2f}%  "
                      f"(ep {r['best_epoch']})")
                vals.append(r["best_val_acc"])
            else:
                print(f"    seed {s:<6} pending")
        if len(vals) > 1:
            m, sd = statistics.mean(vals), statistics.stdev(vals)
            print(f"    ours       {m:>6.2f} +/- {sd:.2f}  (n={len(vals)})")
            for name, acc in REFERENCE.get(tag, []):
                print(f"      vs {name:<20} {acc:.2f}   {m-acc:+.2f}")
    print(f"\n{'='*78}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
        return

    OUT.mkdir(parents=True, exist_ok=True)
    pending = [(t, d, ds, r, g, s) for (t, d, ds, r, g) in JOBS
               for s in SEEDS if result(t, s) is None]
    print(f"  {len(pending)} runs pending\n")
    for t, _, _, ratio, g, s in pending:
        have = "ok" if ckpt(g) else "MISSING CHECKPOINT"
        print(f"    {t:<8} ratio {ratio:<5} seed {s:<6} init {have}")
    if not pending:
        summarize()
        return

    if a.dry_run:
        t, data, dsflag, ratio, g, s = pending[0]
        c = ckpt(g)
        print(f"\n  first command would be:\n    {PYTHON} "
              f"train_progressive.py --data {data} --dataset {dsflag} "
              f"--configs {CONFIG} --train_ratio {ratio} --seed {s} "
              f"--init_weights {c}\n")
        return

    for i, (tag, data, dsflag, ratio, glob_pat, seed) in enumerate(pending, 1):
        c = ckpt(glob_pat)
        if not c:
            print(f"  SKIP {tag} s{seed}: no checkpoint matching {glob_pat}")
            continue
        d = run_dir(tag, seed)
        d.mkdir(parents=True, exist_ok=True)
        cmd = [PYTHON, "train_progressive.py",
               "--data", data, "--dataset", dsflag,
               "--configs", CONFIG, "--train_ratio", ratio,
               "--img_size", "224", "--batch_size", "64",
               "--epochs", "200", "--patience", "60",
               "--warmup_epochs", "3", "--lr", "0.003",
               "--label_smoothing", "0.05", "--ema", "off",
               "--num_workers", "4", "--seed", str(seed),
               "--init_weights", str(c), "--save_dir", str(d)]
        print(f"\n{'='*78}\n  [{i}/{len(pending)}] {tag} seed {seed}"
              f"   started {datetime.now():%d %b %H:%M:%S}\n"
              f"  init: {c.name}\n{'='*78}", flush=True)
        t0 = time.time()
        with open(d / "stdout.txt", "w", encoding="utf-8") as fh:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=fh,
                                 stderr=subprocess.STDOUT)
        mins = (time.time() - t0) / 60
        if rc != 0:
            # Keep going: one bad protocol should not block the others.
            print(f"  FAILED rc={rc} after {mins:.0f} min -- {d/'stdout.txt'}",
                  flush=True)
            continue
        r = result(tag, seed)
        print(f"  done in {mins:.0f} min -> "
              f"{r['best_val_acc']:.2f}%" if r else "  done (no results.json?)",
              flush=True)

    summarize()


if __name__ == "__main__":
    main()
