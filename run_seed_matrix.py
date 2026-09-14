"""
run_seed_matrix.py  —  exp4 vs exp7 at 224 px, 3 seeds each (AID 50/50)
=======================================================================
Answers one question: is the exp4 -> exp7 gain (+0.30 at 640 px, n=1) larger
than seed-to-seed noise? If not, exp5/exp6/exp7 were noise and exp4 is the
model to keep.

Protocol — identical for every run, only (config, seed) varies:
    img_size 224   train_ratio 0.5   batch 64   400 epochs   patience 80
    label_smoothing 0.05   warmup 5   EMA OFF (uniform)

EMA is off deliberately. The trainer's default 'legacy' policy enables it for
exp7 ONLY, which would confound the comparison -- but enabling it uniformly is
worse, because the EMA class is broken: the shadow is seeded from the random
init at step 0 and never reset, and it exponentially averages BatchNorm
buffers (running_mean/var/num_batches_tracked) that must be copied instead.
Validating on those weights at ema_warmup_epochs collapsed val top-1 from
74.04% to 29.68% in one epoch while train acc kept climbing. EMA off is also
what produced the published 95.88%, so this matches that protocol.

Seeds control BOTH the split and the init (see get_dataloaders_strong), which
matches how the AID literature reports mean +/- std over random splits.

Usage:
    python run_seed_matrix.py                 # run everything still pending
    python run_seed_matrix.py --dry_run       # print the plan, run nothing
    python run_seed_matrix.py --summarize     # aggregate what has finished

Safe to interrupt and re-run: completed runs are detected and skipped.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

PYTHON   = r"C:\ProgramData\anaconda3\python.exe"   # torch 2.5.1+cu121
ROOT     = Path(__file__).parent
OUT      = ROOT / "runs" / "seedmatrix"
CONFIGS  = ["exp4", "exp7"]          # overridable with --configs
SEEDS    = [42, 1337, 2024]          # overridable with --seeds
BRANCH_DROP = 0.0                    # overridable with --branch_drop (exp10)

# Established 2026-08-29 over 3 seeds on this exact protocol. New configs are
# judged against it instead of re-running exp4 every time.
BASELINE = ("exp4", 95.13, 0.19)

# Per-epoch seconds measured on the RTX 3060 at 224 px, used only for ETA.
# num_workers swept: 4 -> 47s, 6 -> 53s, 8 -> 56s, 24 -> 136s. More workers
# hurt (process contention on Windows spawn), so 4 it is.
EPOCH_SECS = {"exp4": 47, "exp7": 55, "exp8": 48, "exp9": 49, "exp10": 49}

COMMON = [
    "--data", "data/aid",
    "--dataset", "aid",
    "--train_ratio", "0.5",
    "--img_size", "224",
    "--batch_size", "64",
    "--epochs", "400",
    "--patience", "80",
    "--warmup_epochs", "5",
    "--label_smoothing", "0.05",
    "--ema", "off",
    "--ema_warmup_epochs", "30",
    "--num_workers", "4",
]


def run_dir(config: str, seed: int) -> Path:
    # p goes in the directory name so several branch_drop values coexist
    # instead of colliding on one exp10_s42 dir.
    if BRANCH_DROP > 0:
        return OUT / f"{config}_p{BRANCH_DROP:g}_s{seed}"
    return OUT / f"{config}_s{seed}"


def find_result(config: str, seed: int):
    """Return the parsed results.json for a finished run, else None."""
    d = run_dir(config, seed)
    if not d.is_dir():
        return None
    for rj in sorted(d.glob("*/results.json")):
        try:
            with open(rj) as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        for r in payload.get("results", []):
            if r.get("config") == config:
                r = dict(r)
                r["_path"] = str(rj)
                r["_seed"] = payload.get("settings", {}).get("seed", seed)
                return r
    return None


def eta(pending) -> str:
    secs = sum(EPOCH_SECS.get(c, 50) * 400 for c, _ in pending)
    return f"{secs/3600:.1f} h (finishes ~{(datetime.now()+timedelta(seconds=secs)):%a %d %b %H:%M})"


def summarize() -> None:
    print(f"\n{'='*78}\n  exp4 vs exp7  |  AID 50/50, 224 px, 400 ep, no EMA\n{'='*78}")
    print(f"  {'config':<8}{'seed':>6}{'best top-1':>12}"
          f"{'ep':>6}{'params M':>10}{'FPS':>7}")
    print("-" * 78)

    by_config = {}
    for config in CONFIGS:
        for seed in SEEDS:
            r = find_result(config, seed)
            if r is None:
                print(f"  {config:<8}{seed:>6}{'  pending':>12}")
                continue
            print(f"  {config:<8}{seed:>6}{r['best_val_acc']:>12.2f}"
                  f"{r['best_epoch']:>6}{r['params_M']:>10.4f}{r['fps']:>7.1f}")
            by_config.setdefault(config, []).append(r["best_val_acc"])

    print("-" * 78)
    stats = {}
    for config in CONFIGS:
        vals = by_config.get(config, [])
        if not vals:
            continue
        mean = statistics.mean(vals)
        sd   = statistics.stdev(vals) if len(vals) > 1 else float("nan")
        stats[config] = (mean, sd, len(vals))
        print(f"  {config:<8} mean {mean:6.2f}  sd {sd:5.2f}  (n={len(vals)})")

    base_name, base_mean, base_sd = BASELINE
    for config, (mean, sd, n) in stats.items():
        if config == base_name or n < 2:
            continue
        delta  = mean - base_mean
        pooled = ((sd**2 * (n - 1) + base_sd**2 * 2) / (n + 3 - 2)) ** 0.5
        z      = abs(delta) / pooled if pooled else 0.0
        print()
        print(f"  {config} vs {base_name} baseline "
              f"({base_mean:.2f} +/- {base_sd:.2f}): {delta:+.2f}   "
              f"pooled sd {pooled:.2f}   = {z:.1f} sd")
        if z < 1:
            print("           inside 1 sd -- no real difference.")
        elif z < 2:
            print("           1-2 sd -- suggestive, needs more seeds.")
        else:
            word = "BETTER" if delta > 0 else "WORSE"
            print(f"           >2 sd -- genuinely {word} than {base_name}.")
    print(f"{'='*78}\n")


def main() -> None:
    global CONFIGS, SEEDS, BRANCH_DROP, COMMON
    p = argparse.ArgumentParser()
    p.add_argument("--dry_run",   action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--configs",   nargs="+", default=CONFIGS)
    p.add_argument("--seeds",     nargs="+", type=int, default=SEEDS)
    p.add_argument("--branch_drop", type=float, default=BRANCH_DROP,
                   help="exp10 BS-LEM drop probability; also tags the run dir")
    args = p.parse_args()
    CONFIGS, SEEDS = args.configs, args.seeds
    BRANCH_DROP = args.branch_drop
    if BRANCH_DROP > 0:
        COMMON = COMMON + ["--branch_drop", str(BRANCH_DROP)]

    if args.summarize:
        summarize()
        return

    OUT.mkdir(parents=True, exist_ok=True)
    plan    = [(c, s) for c in CONFIGS for s in SEEDS]
    pending = [(c, s) for c, s in plan if find_result(c, s) is None]

    print(f"\n  {len(plan) - len(pending)}/{len(plan)} runs already complete")
    for c, s in plan:
        print(f"    {'DONE   ' if (c, s) not in pending else 'pending'}  {c}  seed {s}")
    if not pending:
        print("\n  Nothing to do.\n")
        summarize()
        return
    print(f"\n  ETA for the {len(pending)} pending runs: {eta(pending)}\n")

    if args.dry_run:
        c, s = pending[0]
        print("  first command would be:")
        print("   ", " ".join([PYTHON, "train_progressive.py", "--configs", c,
                              "--seed", str(s), "--save_dir",
                              str(run_dir(c, s))] + COMMON), "\n")
        return

    for i, (config, seed) in enumerate(pending, 1):
        d = run_dir(config, seed)
        d.mkdir(parents=True, exist_ok=True)
        cmd = [PYTHON, "train_progressive.py",
               "--configs", config, "--seed", str(seed),
               "--save_dir", str(d)] + COMMON

        print(f"\n{'='*78}\n  [{i}/{len(pending)}]  {config}  seed {seed}"
              f"   started {datetime.now():%H:%M:%S}\n{'='*78}", flush=True)
        t0 = time.time()
        # Child writes its own training.log; keep only a tail here for triage.
        with open(d / "stdout.txt", "w", encoding="utf-8") as fh:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=fh,
                                 stderr=subprocess.STDOUT)
        mins = (time.time() - t0) / 60

        if rc != 0:
            # Continue rather than exit. A transient CUDA fault killed
            # exp10 p=0.1 seed 1337 at epoch 325/400 on 2026-09-05
            # (c10_cuda_check_implementation -> CUDAEvent::record), and the
            # old sys.exit() meant seed 2024 never ran at all -- one flaky
            # run silently cost the whole remaining sweep. Re-running the
            # script picks up whatever is still missing.
            print(f"  FAILED rc={rc} after {mins:.0f} min -- see {d/'stdout.txt'}",
                  flush=True)
            print("  continuing to the next run; re-run the script to retry "
                  "this one.", flush=True)
            continue

        r = find_result(config, seed)
        got = f"{r['best_val_acc']:.2f}%" if r else "no results.json (?)"
        print(f"  done in {mins:.0f} min -> {got}", flush=True)

    summarize()


if __name__ == "__main__":
    main()
