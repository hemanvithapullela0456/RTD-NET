"""
run_queue.py  —  resumable, retry-tolerant job queue
====================================================
Replaces the ad-hoc shell chains. Written after 2026-09-07, when a transient
Windows virtual-memory fault (WinError 1455, "the paging file is too small")
killed three consecutive runs at 18:38-18:55 and left the GPU idle for 20
hours. The system was fine by morning -- 58 GB RAM free, pagefile peak 317 MB
of 34 GB -- so the condition was a spike, most likely orphaned DataLoader
shared-memory mappings left by force-killed processes.

Two properties that matters here:
  * RESUMABLE  -- a job whose results.json exists is skipped, so re-running
                  this script picks up exactly what is missing.
  * RETRYING   -- each job gets `--retries` attempts before being given up on,
                  and one failure never stops the queue.

Order is deliberate: the ASMP screen comes first because it is the only
decision-relevant experiment pending. The schedule references are
informational and sit at the back. The ASMP screen compares at 200 epochs
against the existing 3-seed baseline (96.15 +/- 0.31, same protocol), so it is
already schedule-matched and does not depend on those references.

Usage:
    python run_queue.py                 # run everything pending
    python run_queue.py --dry_run
    python run_queue.py --summarize
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PYTHON = r"C:\ProgramData\anaconda3\python.exe"
ROOT = Path(__file__).parent

AID = ["--data", "data/aid", "--dataset", "aid", "--train_ratio", "0.5"]
COMMON = ["--img_size", "224", "--batch_size", "64", "--patience", "60",
          "--warmup_epochs", "3", "--label_smoothing", "0.05",
          "--ema", "off", "--num_workers", "4"]


def nwpu_ckpt():
    hits = sorted(ROOT.glob("runs/transfer/pretrain/*/exp8_best.pt"))
    return str(hits[0]) if hits else None


def aid_ckpt():
    hits = sorted(ROOT.glob("runs/transfer/pretrain_aid/*/exp8_best.pt"))
    return str(hits[0]) if hits else None


def jobs():
    nw, ad = nwpu_ckpt(), aid_ckpt()
    J = []

    # ---- 1. ASMP screen: the only decision-relevant work pending ----------
    for tag, mode in (("asmp32", "32"), ("asmp3216", "32+16")):
        J.append((
            f"s1_{tag}_s42", "runs/asmp/s1_" + tag + "_s42",
            AID + COMMON + ["--configs", "exp12", "--asmp", mode,
                            "--epochs", "200", "--lr", "0.003",
                            "--seed", "42", "--init_weights", nw]))

    # ---- 2. BS-LEM error bars (killed by the 1455 fault) ------------------
    for seed in (1337, 2024):
        J.append((
            f"bslem_s{seed}", f"runs/seedmatrix/exp10_p0.1_s{seed}",
            AID + COMMON + ["--configs", "exp10", "--branch_drop", "0.1",
                            "--epochs", "400", "--lr", "0.01",
                            "--warmup_epochs", "5", "--seed", str(seed)]))

    # ---- 3. Schedule references: informational, run last ------------------
    J.append((
        "nwpu20_400ep", "runs/nwpu/sched400_s42",
        ["--data", "data/nwpu45", "--dataset", "nwpu", "--train_ratio", "0.2"]
        + COMMON + ["--configs", "exp8", "--epochs", "400", "--patience", "120",
                    "--lr", "0.003", "--seed", "42", "--init_weights", ad]))
    J.append((
        "aid_exp8_400ep", "runs/asmp/s0_exp8_400ep",
        AID + COMMON + ["--configs", "exp8", "--epochs", "400",
                        "--lr", "0.003", "--seed", "42",
                        "--init_weights", nw]))

    # ---- 4. Schedule effect is DATASET-DEPENDENT -------------------------
    # Measured, not assumed:
    #   NWPU 20%:  89.57 +/- 0.19 (200 ep, n=3) -> 90.95 (400 ep)   +1.38
    #              peaked at epoch 392/400, i.e. still climbing.
    #   AID  50%:  96.15 +/- 0.31 (200 ep, n=3) -> 95.72 (400 ep)   -0.43
    #              peaked at epoch 169/400.
    # AID's optimum sits near epoch 170-195 whatever the total length, so a
    # longer cosine merely holds the LR high and yields a worse peak. Only
    # NWPU is schedule-limited, so only NWPU gets longer schedules -- the
    # three AID schedule jobs originally queued here were dropped as
    # pointless before they burned ~25 h.
    J.append((
        "nwpu20_800ep", "runs/sched/nwpu20_800ep_s42",
        ["--data", "data/nwpu45", "--dataset", "nwpu", "--train_ratio", "0.2"]
        + COMMON + ["--configs", "exp8", "--epochs", "800",
                    "--patience", "200", "--lr", "0.003", "--seed", "42",
                    "--init_weights", ad]))

    # ---- 5. NWPU error bars AT THE BEST SCHEDULE -------------------------
    # The sweep settled it: 200 -> 400 -> 800 ep gives 89.57 -> 90.95 -> 91.98,
    # i.e. +1.38 then +1.03, and the 800-ep run peaked at epoch 735/800 (92 %
    # of schedule) rather than 392/400 (98 %), so 800 is near saturation while
    # 400 was still truncated. Seeds are therefore run at 800, not 400 -- the
    # 400-ep seed jobs queued earlier were dropped as the wrong schedule to
    # report.
    for seed in (1337, 2024):
        J.append((
            f"nwpu20_800ep_s{seed}", f"runs/sched/nwpu20_800ep_s{seed}",
            ["--data", "data/nwpu45", "--dataset", "nwpu",
             "--train_ratio", "0.2"]
            + COMMON + ["--configs", "exp8", "--epochs", "800",
                        "--patience", "200", "--lr", "0.003",
                        "--seed", str(seed), "--init_weights", ad]))

    # ---- 7. The PRETRAINING stage is truncated too ------------------------
    # The target-side schedule was worth +2.30 (NWPU 20%) and +2.12 (10%).
    # Nobody checked the source side: both pretrain checkpoints ran only 120
    # epochs and peaked at 116/120 (NWPU) and 106/120 (AID) -- the same
    # truncation signature. A better source checkpoint should transfer better,
    # which attacks NWPU, the weakest protocol.
    # This is also why ImageNet pretraining is NOT queued: exp8 is a custom
    # architecture so no weights exist to download, and at the measured
    # 295 img/s ImageNet-1k is ~1.2 h/epoch, i.e. ~5 days for 100 epochs plus
    # a 150 GB download -- for ~0 on AID (94.08 vs ISPRS's 94.40 ImageNet
    # figure) and ~2 on NWPU. 16 h here beats 120 h there.
    J.append((
        "pretrain_nwpu_400ep", "runs/transfer/pretrain400_nwpu",
        ["--data", "data/nwpu45", "--dataset", "nwpu", "--train_ratio", "0.9"]
        + COMMON + ["--configs", "exp8", "--epochs", "400", "--patience", "120",
                    "--lr", "0.01", "--warmup_epochs", "5", "--seed", "42"]))
    J.append((
        "pretrain_aid_400ep", "runs/transfer/pretrain400_aid",
        ["--data", "data/aid", "--dataset", "aid", "--train_ratio", "0.9"]
        + COMMON + ["--configs", "exp8", "--epochs", "400", "--patience", "120",
                    "--lr", "0.01", "--warmup_epochs", "5", "--seed", "42"]))

    # ---- 6. Does the gain carry to the 10 % protocol? --------------------
    # NWPU 10 % is 85.46 +/- 0.17 at 200 ep -- the weakest number in the
    # project, -6.60 against BiMobileNet -- and it peaked at 190-194/200, the
    # same truncation signature. One seed first: if the gain does not carry,
    # two more are wasted.
    for seed in (42, 1337, 2024):
        J.append((
            f"nwpu10_800ep_s{seed}", f"runs/sched/nwpu10_800ep_s{seed}",
            ["--data", "data/nwpu45", "--dataset", "nwpu",
             "--train_ratio", "0.1"]
            + COMMON + ["--configs", "exp8", "--epochs", "800",
                        "--patience", "200", "--lr", "0.003",
                        "--seed", str(seed), "--init_weights", ad]))
    return J


def _wait_with_stall_guard(proc, save_dir, stall_minutes):
    """Wait for `proc`, killing it if its training.log stops advancing.

    A plain wait is not enough on Windows. On 2026-09-07 a WinError 1455
    (paging file) hit the DataLoader workers; they hung instead of exiting, the
    trainer blocked waiting on them, and the queue blocked waiting on the
    trainer. Nothing crashed, so nothing was retried -- the GPU sat idle for
    20 hours and five processes were still alive the next afternoon holding
    8.5 GB of leaked shared-memory reservations.

    Progress is measured by the mtime of the child's own training.log rather
    than by a wall-clock cap, so a legitimately long run is never killed while
    a wedged one dies in `stall_minutes`.
    """
    limit = stall_minutes * 60
    last_seen, last_change = None, time.time()
    while proc.poll() is None:
        time.sleep(60)
        logs = sorted(Path(save_dir).glob("*/training.log"))
        stamp = max((f.stat().st_mtime for f in logs), default=None)
        if stamp is not None and stamp != last_seen:
            last_seen, last_change = stamp, time.time()
        if time.time() - last_change > limit:
            print(f"  STALLED: no log progress for {stall_minutes} min "
                  f"-- killing", flush=True)
            proc.kill()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
            return -9
    return proc.returncode


def result(save_dir):
    d = ROOT / save_dir
    if not d.is_dir():
        return None
    for rj in sorted(d.glob("*/results.json")):
        try:
            rs = json.loads(rj.read_text())["results"]
            if rs:
                return rs[0]
        except (OSError, ValueError, KeyError):
            continue
    return None


def summarize():
    print(f"\n{'='*74}\n  queue status\n{'='*74}")
    print(f"  {'job':<20}{'top-1':>9}{'ep':>6}{'params M':>11}")
    print("  " + "-" * 60)
    for tag, sd, _ in jobs():
        r = result(sd)
        if r:
            print(f"  {tag:<20}{r['best_val_acc']:>9.2f}{r['best_epoch']:>6}"
                  f"{r['params_M']:>11.4f}")
        else:
            print(f"  {tag:<20}{'pending':>9}")
    print(f"\n  reference: exp8 + NWPU pretrain, AID 50/50, 200 ep = "
          f"96.15 +/- 0.31 (n=3)")
    print(f"  a gain counts only above ~1 sd (0.31)\n{'='*74}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--stall_minutes", type=int, default=30,
                    help="kill a run whose training.log has not "
                         "advanced for this long (hang guard)")
    a = ap.parse_args()

    if a.summarize:
        summarize()
        return

    all_jobs = jobs()
    missing_ckpt = [t for t, _, c in all_jobs if None in c]
    if missing_ckpt:
        print(f"  WARNING: missing checkpoint for {missing_ckpt}")
    pending = [(t, sd, c) for t, sd, c in all_jobs
               if result(sd) is None and None not in c]

    print(f"\n  {len(all_jobs) - len(pending)}/{len(all_jobs)} done, "
          f"{len(pending)} pending")
    for t, _, _ in pending:
        print(f"    pending  {t}")
    if not pending:
        summarize()
        return
    if a.dry_run:
        print(f"\n  first: {' '.join(pending[0][2][:12])} ...\n")
        return

    for i, (tag, sd, extra) in enumerate(pending, 1):
        d = ROOT / sd
        for attempt in range(1, a.retries + 1):
            d.mkdir(parents=True, exist_ok=True)
            print(f"\n{'='*74}\n  [{i}/{len(pending)}] {tag}"
                  f"  attempt {attempt}/{a.retries}"
                  f"  {datetime.now():%d %b %H:%M:%S}\n{'='*74}", flush=True)
            t0 = time.time()
            with open(d / f"stdout_try{attempt}.txt", "w",
                      encoding="utf-8") as fh:
                proc = subprocess.Popen(
                    [PYTHON, "train_progressive.py", "--save_dir", str(d)]
                    + extra, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
                rc = _wait_with_stall_guard(proc, d, a.stall_minutes)
            mins = (time.time() - t0) / 60
            r = result(sd)
            if rc == 0 and r:
                print(f"  done in {mins:.0f} min -> {r['best_val_acc']:.2f}%",
                      flush=True)
                break
            print(f"  FAILED rc={rc} after {mins:.0f} min", flush=True)
            if attempt < a.retries:
                # give Windows time to reclaim shared-memory mappings before
                # retrying -- that is what WinError 1455 was about
                print("  waiting 120 s before retry", flush=True)
                time.sleep(120)
        else:
            print(f"  giving up on {tag}; continuing queue", flush=True)

    summarize()


if __name__ == "__main__":
    main()
