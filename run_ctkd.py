"""
run_ctkd.py  —  the CTKD experiment schedule
=============================================
Resumable, retrying, stall-guarded queue for the Confusion-Targeted Knowledge
Distillation experiments. Same machinery as run_queue.py; separate file so the
CTKD stages can be reordered without disturbing the completed schedule work.

STAGE 0 IS MANDATORY. Distillation needs teacher logits over the target label
space, so the teacher must be fine-tuned on the target protocol first. The
smoke test with a randomly-initialised teacher head reached only 6-12 % -- it
was distilling noise. Stage 0 also doubles as a sanity check: an
ImageNet-ResNet-50 teacher should land near 96-97 on AID 50 %, and RSP report
97.89 for their MillionAID version.

TEACHER CHOICE. This uses torchvision's ImageNet ResNet-50, which needs no
download and is already cached. RSP's MillionAID-pretrained ResNet-50 would be
a ~1.3-point stronger teacher (97.89 vs ~96.6) but requires a manual Google
Drive fetch. Starting with the guaranteed teacher keeps the GPU busy; if the
RSP checkpoint is obtained later, rerun stage 0 with
--distill_teacher rsp_resnet50 --distill_teacher_ckpt <path>.

Usage:
    python run_ctkd.py              # run everything pending
    python run_ctkd.py --summarize
"""

import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

PYTHON = r"C:\ProgramData\anaconda3\python.exe"
ROOT = Path(__file__).parent
TEACHER = "resnet50"
# Which architecture gets the multi-day ImageNet pretrain. Set to "exp14"
# if the /16 head clears exp8's 96.89 +/- 0.18; exp8 is the safe default
# so the queue never stalls waiting on that verdict.
ARCH = "exp8"
# MillionAID-pretrained backbone from RSP (TGRS'22), 318/320 tensors match
# torchvision ResNet-50. Deliberately the PRETRAINED backbone, not RSP's
# AID/NWPU task checkpoints: those were fine-tuned on the authors' own
# random splits, which overlap ~50 % with our validation split, so
# distilling from them would leak validation labels.
RSP_BACKBONE = "teachers/rsp_resnet50_millionaid.pth"

AID = ["--data", "data/aid", "--dataset", "aid", "--train_ratio", "0.5"]
COMMON = ["--img_size", "224", "--batch_size", "64", "--patience", "60",
          "--warmup_epochs", "3", "--label_smoothing", "0.05",
          "--ema", "off", "--num_workers", "4"]

TEACHER_DIR = "runs/ctkd/teacher_aid"
# Each z3 job re-runs a protocol whose reported number came from a 120-epoch
# source checkpoint, so each must be scored against its own baseline -- not
# against AID 50 %.
PROTO_BASE = {"z3_aid50_p400": 96.15,
              "a1_exp14_aid50_s42": 96.89, "a1_exp14_aid50_s1337": 96.89,
              "a1_exp14_aid50_s2024": 96.89,
              "z4_aid50_p400_s1337": 96.15, "z4_aid50_p400_s2024": 96.15, "z3_aid20_p400": 94.08,
              "z3_nwpu20_p400": 91.87, "z3_nwpu10_p400": 87.58,
              "z6_nwpu10_p400_s1337": 87.58, "z6_nwpu10_p400_s2024": 87.58,
              "z6_nwpu20_p400_s1337": 91.87, "z6_nwpu20_p400_s2024": 91.87}
BASELINE = 96.15          # exp8 + NWPU pretrain, AID 50/50, 3 seeds
BASELINE_SD = 0.31


def nwpu_init():
    h = sorted(ROOT.glob("runs/transfer/pretrain/*/exp8_best.pt"))
    return str(h[0]) if h else None


def teacher_ckpt():
    # The teacher is trained as a plain classifier run; its checkpoint is the
    # config-named best file inside the stage-0 directory.
    for pat in ("*/exp8_best.pt", "*/teacher_best.pt"):
        h = sorted((ROOT / TEACHER_DIR).glob(pat))
        if h:
            return str(h[0])
    return None


def jobs():
    init, tck = nwpu_init(), teacher_ckpt()
    J = []

    # ---- stage 0: fine-tune the teacher on the target label space ---------
    # Trained as a normal run: --distill_teacher is empty, so this is plain
    # supervised training of the ResNet-50 itself.
    J.append(("s0_teacher_aid", TEACHER_DIR, None,
              AID + COMMON + ["--configs", "teacher", "--epochs", "120",
                              "--lr", "0.003", "--seed", "42"]
              + (["--init_weights", RSP_BACKBONE]
                 if (ROOT / RSP_BACKBONE).is_file() else [])))

    # ---- stage 1: uniform KD (lambda = 0, bitwise-equal to plain KD) ------
    J.append(("s1_kd_uniform", "runs/ctkd/kd_uniform_s42", tck,
              AID + COMMON + ["--configs", "exp13", "--epochs", "200",
                              "--lr", "0.003", "--seed", "42",
                              "--init_weights", init,
                              "--distill_teacher", TEACHER,
                              "--ctkd_lambda", "0.0"]))

    # ---- stage 2: confusion targeting ------------------------------------
    # lambda=1.0 dropped after lambda=0.5 measured 96.30 against uniform KD's
    # 96.32 -- a -0.02 difference, i.e. confusion weighting has no effect here.
    # Uniform KD itself only recovered 11 % of the teacher-student gap
    # (+0.17, 0.55 sd, below the 1 sd bar), so there is no signal for the
    # weighting to redistribute. A third point on a null mechanism is worth
    # less than the open questions in the fallback tail.
    for lam in ("0.5",):
        J.append((f"s2_ctkd_lam{lam}", f"runs/ctkd/ctkd_lam{lam}_s42", tck,
                  AID + COMMON + ["--configs", "exp13", "--epochs", "200",
                                  "--lr", "0.003", "--seed", "42",
                                  "--init_weights", init,
                                  "--distill_teacher", TEACHER,
                                  "--ctkd_lambda", lam]))

    # ---- fallback tail: useful whatever CTKD does -------------------------
    # The queue must never drain to idle. These two were stopped mid-flight to
    # free the GPU for CTKD and remain genuinely open questions: both source
    # checkpoints were themselves truncated (peaked at 116/120 and 106/120),
    # and the target-side schedule was worth +2.30. They need no teacher, so
    # they run even if stage 0 fails.
    J.append(("z1_pretrain_nwpu_400", "runs/transfer/pretrain400_nwpu", None,
              ["--data", "data/nwpu45", "--dataset", "nwpu",
               "--train_ratio", "0.9"]
              + COMMON + ["--configs", "exp8", "--epochs", "400",
                          "--patience", "120", "--lr", "0.01",
                          "--warmup_epochs", "5", "--seed", "42"]))
    J.append(("z2_pretrain_aid_400", "runs/transfer/pretrain400_aid", None,
              ["--data", "data/aid", "--dataset", "aid",
               "--train_ratio", "0.9"]
              + COMMON + ["--configs", "exp8", "--epochs", "400",
                          "--patience", "120", "--lr", "0.01",
                          "--warmup_epochs", "5", "--seed", "42"]))
    # ---- stage z3: does the better SOURCE checkpoint transfer? -----------
    # The whole point of z1/z2. Every headline number in the paper was
    # fine-tuned from a 120-epoch pretrain that peaked at 116/120 (NWPU) and
    # 106/120 (AID) -- truncated on the source side. z1/z2 rebuild both at
    # 400 epochs; these re-run the four reported protocols from them, so the
    # only thing that changed is the quality of the initialisation.
    #
    # Recipes are copied verbatim from the runs that produced the baselines
    # (run_benchmarks.py for AID, run_queue.py stage 6/7 for NWPU) so the
    # comparison is controlled: AID peaks near epoch 170-195 at any schedule
    # length, so it stays at 200 ep; NWPU is schedule-limited and gets 800.
    #
    # These appear only once their init checkpoint exists, so the supervisor
    # picks them up on the pass after z1/z2 finish. Ordered cheap-and-decisive
    # first: aid50 reads against a 3-seed baseline in under an hour, nwpu10 is
    # the weakest protocol and the biggest opportunity.
    # Gate on the pretrain having FINISHED, not on the checkpoint existing:
    # exp8_best.pt is rewritten at every new best, so a bare glob matches a
    # half-trained checkpoint from a run still in flight. results.json is only
    # written at the end, so it is the honest completion signal.
    def done_ckpt(d):
        hits = sorted(ROOT.glob(f"{d}/*/exp8_best.pt"))
        return str(hits[0]) if (hits and result(d)) else None

    n4 = done_ckpt("runs/transfer/pretrain400_nwpu")
    a4 = done_ckpt("runs/transfer/pretrain400_aid")
    AID200 = ["--configs", "exp8", "--epochs", "200", "--patience", "60",
              "--lr", "0.003", "--seed", "42"]
    NWPU800 = ["--configs", "exp8", "--epochs", "800", "--patience", "200",
               "--lr", "0.003", "--seed", "42"]
    if n4:
        J.append(("z3_aid50_p400", "runs/p400/aid50_s42", None,
                  ["--data", "data/aid", "--dataset", "aid",
                   "--train_ratio", "0.5"] + COMMON + AID200
                  + ["--init_weights", n4]))
    if a4:
        J.append(("z3_nwpu10_p400", "runs/p400/nwpu10_s42", None,
                  ["--data", "data/nwpu45", "--dataset", "nwpu",
                   "--train_ratio", "0.1"] + COMMON + NWPU800
                  + ["--init_weights", a4]))
        J.append(("z3_nwpu20_p400", "runs/p400/nwpu20_s42", None,
                  ["--data", "data/nwpu45", "--dataset", "nwpu",
                   "--train_ratio", "0.2"] + COMMON + NWPU800
                  + ["--init_weights", a4]))
    if n4:
        J.append(("z3_aid20_p400", "runs/p400/aid20_s42", None,
                  ["--data", "data/aid", "--dataset", "aid",
                   "--train_ratio", "0.2"] + COMMON + AID200
                  + ["--init_weights", n4]))
    # ---- stage z4: confirm the z3 AID gain with the remaining seeds -------
    # z3_aid50_p400 measured 97.10 against a 96.15 +/- 0.31 three-seed
    # baseline: +0.95, or 3.06 sd, and it peaked at 185/200 so it is not a
    # truncation artefact. That is the first change to clear the noise floor
    # since the schedule finding, and the only one that is architecture-free
    # on BOTH sides. A single seed is not reportable, so seeds 1337 and 2024
    # run before anything else is attempted.
    if n4:
        for seed in ("1337", "2024"):
            J.append((f"z4_aid50_p400_s{seed}", f"runs/p400/aid50_s{seed}",
                      None,
                      ["--data", "data/aid", "--dataset", "aid",
                       "--train_ratio", "0.5"] + COMMON
                      + ["--configs", "exp8", "--epochs", "200",
                         "--patience", "60", "--lr", "0.003", "--seed", seed,
                         "--init_weights", n4]))

    # ---- stage z5: the source checkpoint is STILL truncated ---------------
    # The chain is now measured end to end: a +1.14 better NWPU pretrain
    # produced a +0.95 better AID result, so source quality transfers at
    # roughly 0.8x. And the 400-epoch NWPU pretrain peaked at 392/400 -- 98 %
    # of schedule, the same truncation signature that justified rebuilding it
    # from 120 in the first place. The AID pretrain peaked at 338/400 and has
    # converged, so only NWPU gets a longer run.
    # ~18.5 h. Queued last because it is the most expensive job in the
    # project, and it is only worth that because the transfer is no longer a
    # hypothesis.
    J.append(("z5_pretrain_nwpu_800", "runs/transfer/pretrain800_nwpu", None,
              ["--data", "data/nwpu45", "--dataset", "nwpu",
               "--train_ratio", "0.9"]
              + COMMON + ["--configs", "exp8", "--epochs", "800",
                          "--patience", "200", "--lr", "0.01",
                          "--warmup_epochs", "5", "--seed", "42"]))
    # ---- stage a1: the architecture test, /16 head vs /32 -----------------
    # Placed AHEAD of z6 deliberately. The architecture decision is on the
    # critical path -- it determines which model gets the 2-4 day ImageNet
    # pretrain -- whereas z6 confirms exp8 numbers that may not end up as the
    # headline. Pretraining the wrong architecture wastes days; confirming
    # exp8 late wastes nothing.
    #
    # Controlled against exp8's 96.89 +/- 0.18: same init (the 400-epoch NWPU
    # pretrain), same protocol, same recipe, same seeds. exp14 is exp8 with
    # conv5 stride 1, so the parameter count and every tensor shape are
    # identical and the exp8 checkpoint loads with strict=True.
    #
    # CAVEAT worth stating before the numbers land: the init was pretrained at
    # /32, so exp14 fine-tunes at a feature resolution its initialisation never
    # saw. That biases this test AGAINST exp14. A win here is therefore strong
    # evidence; a marginal result would justify re-pretraining at /16 before
    # concluding anything.
    if n4:
        for seed in ("42", "1337", "2024"):
            J.append((f"a1_exp14_aid50_s{seed}", f"runs/arch/exp14_aid50_s{seed}",
                      None,
                      ["--data", "data/aid", "--dataset", "aid",
                       "--train_ratio", "0.5"] + COMMON
                      + ["--configs", "exp14", "--epochs", "200",
                         "--patience", "60", "--lr", "0.003", "--seed", seed,
                         "--init_weights", n4]))

    # ---- stage in1: ImageNet pretraining -- the decisive experiment -------
    # Ahead of z6 because it is the longest pole and the one that decides the
    # venue. z6 confirms exp8's RS-pretrained NWPU numbers, which stay valuable
    # as the in-domain arm of the comparison but are not on the critical path.
    #
    # The corpus is the last uncontrolled variable: both competitors initialise
    # from ImageNet-1k (verified from their own papers) while we use ~31 K
    # in-domain images. Matching them makes the architecture the only remaining
    # difference. The bar to clear is NWPU 10 % >= 91.9, which is where
    # BiMobileNet k=1 sits at 2.52 M -- essentially our size.
    #
    # 224 px, not a cheaper progressive-resize schedule: below 224 the /32 map
    # drops to 6x6 or less and LiteASPP's size-aware cap changes the dilations,
    # so the pretrain would run a different ASPP configuration from the
    # fine-tune. 60 epochs x 1.28 M = 77 M image presentations, roughly 7x the
    # 400-epoch NWPU pretrain that was worth +0.74.
    #
    # --configs is set from ARCH so the exp14 verdict can redirect this to the
    # winning architecture before it starts, without touching anything else.
    IMAGENET = r"G:\imagenet1k_256_shuf"
    if os.path.isdir(IMAGENET):
        J.append(("in1_pretrain_imagenet",
                  f"runs/imagenet/pretrain_{ARCH}", None,
                  ["--data", IMAGENET, "--dataset", "imagenet"]
                  + COMMON + ["--configs", ARCH, "--epochs", "60",
                              "--patience", "60", "--lr", "0.01",
                              "--warmup_epochs", "5", "--seed", "42",
                              "--num_classes", "1000"]))

    # ---- stage z6: confirmation seeds for the two NWPU protocols ----------
    # AID 50 % is now three-seed (96.89 +/- 0.18 against 96.15 +/- 0.31).
    # NWPU 10 %, NWPU 20 % and AID 20 % are still single-seed and therefore
    # not reportable. The NWPU pair is queued here and the AID 20 % pair is
    # NOT, deliberately: z5 rebuilds the NWPU pretrain, which is the source
    # for both AID protocols, so re-running AID now risks being superseded
    # the moment z5 lands. NWPU initialises from the AID pretrain, which
    # converged at 338/400 and is not being rebuilt -- so these seeds are
    # final whatever z5 does.
    if a4:
        for ratio, tag in (("0.1", "nwpu10"), ("0.2", "nwpu20")):
            for seed in ("1337", "2024"):
                J.append((f"z6_{tag}_p400_s{seed}",
                          f"runs/p400/{tag}_s{seed}", None,
                          ["--data", "data/nwpu45", "--dataset", "nwpu",
                           "--train_ratio", ratio] + COMMON
                          + ["--configs", "exp8", "--epochs", "800",
                             "--patience", "200", "--lr", "0.003",
                             "--seed", seed, "--init_weights", a4]))
    return J


def _wait(proc, save_dir, stall_minutes=30):
    """Kill a run whose training.log stops advancing (see run_queue.py)."""
    limit, last, changed = stall_minutes * 60, None, time.time()
    while proc.poll() is None:
        time.sleep(60)
        logs = sorted(Path(save_dir).glob("*/training.log"))
        st = max((f.stat().st_mtime for f in logs), default=None)
        if st is not None and st != last:
            last, changed = st, time.time()
        if time.time() - changed > limit:
            print(f"  STALLED {stall_minutes} min -- killing", flush=True)
            proc.kill()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
            return -9
    return proc.returncode


def result(sd):
    d = ROOT / sd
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
    print(f"\n{'='*72}\n  CTKD schedule\n{'='*72}")
    print(f"  {'stage':<22}{'top-1':>9}{'ep':>6}{'vs base':>10}")
    print("  " + "-" * 58)
    for tag, sd, _, _ in jobs():
        r = result(sd)
        if r:
            d = ("" if tag.startswith(("s0", "z1", "z2")) else
                 f"{r['best_val_acc'] - PROTO_BASE.get(tag, BASELINE):>+10.2f}")
            print(f"  {tag:<22}{r['best_val_acc']:>9.2f}{r['best_epoch']:>6}{d}")
        else:
            print(f"  {tag:<22}{'pending':>9}")
    print(f"\n  control: exp8 + NWPU pretrain = {BASELINE} +/- {BASELINE_SD} (n=3)")
    print(f"  stage 1 must clear ~1 sd ({BASELINE_SD}) or the teacher is not "
          f"transferring\n{'='*72}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()
    if a.summarize:
        summarize()
        return

    for i, (tag, sd, needs_teacher, extra) in enumerate(jobs(), 1):
        if result(sd):
            print(f"  [{i}] {tag} already done")
            continue
        # stage 1+ need the stage-0 checkpoint, which only exists once stage 0
        # has run -- so resolve it now rather than at queue-build time
        if tag.startswith(("s1_", "s2_")):
            tck = teacher_ckpt()
            if not tck:
                print(f"  [{i}] {tag}: no teacher checkpoint yet -- skipping "
                      f"(rerun after stage 0 completes)")
                continue
            extra = extra + ["--distill_teacher_ckpt", tck]
        d = ROOT / sd
        for attempt in range(1, a.retries + 1):
            d.mkdir(parents=True, exist_ok=True)
            print(f"\n{'='*72}\n  [{i}] {tag}  attempt {attempt}"
                  f"  {datetime.now():%d %b %H:%M:%S}\n{'='*72}", flush=True)
            t0 = time.time()
            with open(d / f"stdout_try{attempt}.txt", "w",
                      encoding="utf-8") as fh:
                p = subprocess.Popen(
                    [PYTHON, "train_progressive.py", "--save_dir", str(d)]
                    + extra, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
                rc = _wait(p, d)
            mins = (time.time() - t0) / 60
            r = result(sd)
            if rc == 0 and r:
                print(f"  done in {mins:.0f} min -> {r['best_val_acc']:.2f}%",
                      flush=True)
                break
            print(f"  FAILED rc={rc} after {mins:.0f} min", flush=True)
            if attempt < a.retries:
                time.sleep(120)
        else:
            print(f"  giving up on {tag}", flush=True)
    summarize()


if __name__ == "__main__":
    main()
