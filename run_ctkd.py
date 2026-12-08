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
import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

# Under pythonw there is no console, so every console child (powershell,
# tasklist, taskkill) would pop up its own window for a moment. Default every
# subprocess to CREATE_NO_WINDOW unless flags are given.
if os.name == "nt":
    _popen_init = subprocess.Popen.__init__

    def _no_window_init(self, *a, **kw):
        kw.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
        _popen_init(self, *a, **kw)

    subprocess.Popen.__init__ = _no_window_init

# The interpreter that launches the queue also runs the jobs. This used to be
# a hardcoded anaconda base path, which has no torch installed: every job
# failed in one second with ModuleNotFoundError.
PYTHON = sys.executable
# Never run training under pythonw.exe: with no console, DataLoader worker
# spawning hangs on Windows -- on 29-30 Sep every ImageNet attempt sat at
# zero workers until the stall guard killed it. The supervisor may itself run
# under pythonw (the logon watchdog); its children always use python.exe,
# launched with CREATE_NO_WINDOW so no console window appears.
if os.path.basename(PYTHON).lower() == "pythonw.exe":
    _py = os.path.join(os.path.dirname(PYTHON), "python.exe")
    if os.path.isfile(_py):
        PYTHON = _py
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
TEACHER_NWPU_DIR = "runs/ctkd/teacher_nwpu10"
# Each z3 job re-runs a protocol whose reported number came from a 120-epoch
# source checkpoint, so each must be scored against its own baseline -- not
# against AID 50 %.
PROTO_BASE = {"z3_aid50_p400": 96.15,
              "a1_exp14_aid50_s42": 96.89, "a1_exp14_aid50_s1337": 96.89,
              "a1_exp14_aid50_s2024": 96.89,
              "z4_aid50_p400_s1337": 96.15, "z4_aid50_p400_s2024": 96.15, "z3_aid20_p400": 94.08,
              "z3_nwpu20_p400": 91.87, "z3_nwpu10_p400": 87.58,
              "z6_nwpu10_p400_s1337": 87.58, "z6_nwpu10_p400_s2024": 87.58,
              "z6_nwpu20_p400_s1337": 91.87, "z6_nwpu20_p400_s2024": 91.87,
              # z7: AID from the 800-epoch NWPU source, scored against the
              # 400-epoch-source numbers (aid50 = 3-seed mean, aid20 = n=1)
              "z7_aid50_p800_s42": 96.89, "z7_aid50_p800_s1337": 96.89,
              "z7_aid50_p800_s2024": 96.89,
              "z7_aid20_p800_s42": 95.08, "z7_aid20_p800_s1337": 95.08,
              "z7_aid20_p800_s2024": 95.08,
              # n2/n3: NWPU 10 %, seed 42, scored against the SAME-seed control
              # (identical split, init and recipe): z3_nwpu10_p400 = 88.93
              "n2_kd_nwpu10_s42": 88.93, "n3_lowaug_nwpu10_s42": 88.93,
              "n5_lowaug_nwpu10_s1337": 88.69}
# in2: fine-tunes from the ImageNet pretrain, scored against the best
# RS-pretrained three-seed mean for the same protocol
for _s in ("42", "1337", "2024"):
    for _n, _b in (("aid50", 96.89), ("nwpu10", 88.83),
                   ("nwpu20", 92.09), ("aid20", 95.24)):
        PROTO_BASE[f"in2_{_n}_s{_s}"] = _b
BASELINE = 96.15          # exp8 + NWPU pretrain, AID 50/50, 3 seeds
BASELINE_SD = 0.31


def nwpu_init():
    h = sorted(ROOT.glob("runs/transfer/pretrain/*/exp8_best.pt"))
    return str(h[0]) if h else None


def teacher_ckpt(teacher_dir=None):
    # The teacher is trained as a plain classifier run; its checkpoint is the
    # config-named best file inside the stage-0 directory. Only a FINISHED
    # teacher counts: teacher_best.pt is rewritten at every new best, so a
    # bare glob would hand a half-trained teacher to the student.
    teacher_dir = teacher_dir or TEACHER_DIR
    if not result(teacher_dir):
        return None
    for pat in ("*/exp8_best.pt", "*/teacher_best.pt"):
        h = sorted((ROOT / teacher_dir).glob(pat))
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
    # ---- stage z7: AID from the 800-epoch NWPU source ---------------------
    # pretrain800_nwpu finished at 96.86 against 96.51 for the 400-epoch one
    # (+0.35), but nothing has been fine-tuned from it yet. AID 50 % is the
    # headline protocol, so all three seeds run before the long NWPU jobs;
    # AID 20 % follows because its seeds were held back until this source
    # existed (z6 comment). Same recipe as z3/z4, only --init_weights differs.
    n8 = done_ckpt("runs/transfer/pretrain800_nwpu")
    if n8:
        for seed in ("42", "1337", "2024"):
            J.append((f"z7_aid50_p800_s{seed}", f"runs/p800/aid50_s{seed}",
                      None,
                      ["--data", "data/aid", "--dataset", "aid",
                       "--train_ratio", "0.5"] + COMMON
                      + ["--configs", "exp8", "--epochs", "200",
                         "--patience", "60", "--lr", "0.003", "--seed", seed,
                         "--init_weights", n8]))
        for seed in ("42", "1337", "2024"):
            J.append((f"z7_aid20_p800_s{seed}", f"runs/p800/aid20_s{seed}",
                      None,
                      ["--data", "data/aid", "--dataset", "aid",
                       "--train_ratio", "0.2"] + COMMON
                      + ["--configs", "exp8", "--epochs", "200",
                         "--patience", "60", "--lr", "0.003", "--seed", seed,
                         "--init_weights", n8]))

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
    # Prefer a LOCAL copy. G: is a Google Drive for Desktop mount: on 25 Sep
    # a network blip made Drive drop G: entirely at epoch 36 of 60, killing
    # the pretrain. A copy on the internal disk has no such failure mode.
    IMAGENET = next((p for p in (r"C:\data\imagenet1k_256_shuf",
                                 r"G:\imagenet1k_256_shuf")
                     if len(glob.glob(os.path.join(p, "train-*.parquet")))
                     == 64), r"G:\imagenet1k_256_shuf")
    if os.path.isdir(IMAGENET):
        # Recipe calls made for the 24 Sep launch (change any of them by
        # dropping runs/in1_overrides.json -- {"args": [...]} -- before the job
        # starts; later flags win):
        #  * 16 loader workers, not 4: measured 692 / 1156 / 931 img/s at
        #    8 / 16 / 24 workers on this 32-thread CPU. 4 would starve the GPU.
        #  * mixup/cutmix 0.25 + 0.25 (default 0.5 + 0.5 mixes EVERY batch):
        #    a 3.7 M-parameter net that sees 1.28 M images for only 60 epochs
        #    is far more likely to underfit than to overfit.
        #  * weight decay 1e-4 (the 5e-4 used for the small RS pretrains is high
        #    for ImageNet-scale data with a small model). Fine-tunes keep 5e-4.
        #  * the trainer now writes a full-state <config>_last.pt every epoch
        #    and the runner resumes from it, so a power cut costs one epoch.
        J.append(("in1_pretrain_imagenet",
                  f"runs/imagenet/pretrain_{ARCH}", None,
                  ["--data", IMAGENET, "--dataset", "imagenet"]
                  + COMMON + ["--configs", ARCH, "--epochs", "60",
                              "--patience", "60", "--lr", "0.01",
                              "--warmup_epochs", "5", "--seed", "42",
                              "--num_classes", "1000", "--num_workers", "12",
                              "--weight_decay", "0.0001",
                              "--mixup_prob", "0.25", "--cutmix_prob", "0.25"]))
        # ---- stage in2: all four protocols from the ImageNet checkpoint ----
        # Same recipes as z3/z4/z6/z7, only the init differs, so every number
        # is directly comparable to the RS-pretrained ones. ImageNet contains no
        # AID or NWPU images, so unlike NWPU-on-NWPU there is no leakage.
        # Seed 42 across all four protocols first (an early read on each), then
        # the other two seeds.
        def _ft(name, ratio, data, ds, epochs, patience, seed):
            return (f"in2_{name}_s{seed}", f"runs/imagenet/ft_{name}_s{seed}",
                    None,
                    ["--data", data, "--dataset", ds, "--train_ratio", ratio]
                    + COMMON + ["--configs", ARCH, "--epochs", epochs,
                                "--patience", patience, "--lr", "0.003",
                                "--seed", seed, "--init_weights", "@IN1_CKPT"])
        for seed in ("42", "1337", "2024"):
            J.append(_ft("aid50", "0.5", "data/aid", "aid", "200", "60", seed))
            J.append(_ft("nwpu10", "0.1", "data/nwpu45", "nwpu", "800", "200", seed))
            J.append(_ft("nwpu20", "0.2", "data/nwpu45", "nwpu", "800", "200", seed))
            J.append(_ft("aid20", "0.2", "data/aid", "aid", "200", "60", seed))

    # ---- stage d1: where is the architecture weak? (ImageNet-100) ---------
    # Eight mechanisms read as null on AID/NWPU, where a real effect is
    # smaller than the +/-0.18 seed noise. Pretraining is what moved accuracy,
    # and the ImageNet pretrain stalled at 46 % -- low for 2.7 M parameters.
    # So screen on ImageNet-100 (make_imagenet100.py: every tenth class), where
    # learnability differences of a few points are unambiguous:
    #   exp8        the model as it is
    #   exp8_plain  its backbone + GAP + FC, the RTD head stack removed
    #   mnv2        MobileNetV2 x1.0, random init, the standard net of this size
    # Identical recipe for all three: in1's, so exp8 here is a scaled-down in1.
    # mnv2 >> exp8 means the architecture caps learning; exp8_plain >= exp8
    # points at the head stack as the block to replace.
    IN100 = r"C:\data\imagenet100_shuf"
    if len(glob.glob(os.path.join(IN100, "train-*.parquet"))) >= 1:
        # Result (60 ep): mnv2 81.24, exp8 77.18, exp8_plain 70.16. d2 follows
        # it up: exp8_deep moves capacity from the /32 head into the backbone
        # (RepLEM depth 1-2-4, one ECTB, 2.59 M); mnv2_rtdhead puts exp8's head
        # on a strong backbone to see whether the head adds anything there.
        for cfg in ("exp8", "exp8_plain", "mnv2", "exp8_deep", "mnv2_rtdhead"):
            J.append((f"d1_in100_{cfg}", f"runs/in100/{cfg}_s42", None,
                      ["--data", IN100, "--dataset", "imagenet"]
                      + COMMON + ["--configs", cfg, "--epochs", "60",
                                  "--patience", "60", "--lr", "0.01",
                                  "--warmup_epochs", "5", "--seed", "42",
                                  "--num_classes", "100", "--num_workers", "12",
                                  "--weight_decay", "0.0001",
                                  "--mixup_prob", "0.25",
                                  "--cutmix_prob", "0.25"]))

    # ---- stage r1: built-in rotation invariance (c4net.py) ------------------
    # Screened on AID 50 % from scratch, not on ImageNet-100: natural images
    # do have an orientation, so ImageNet cannot reward rotation invariance.
    # From scratch so no pretraining choice confounds the comparison; recipe
    # copied from the exp8 seed matrix (95.05 +/- 0.17, 400 ep, lr 0.01).
    # All three at 225 px, the size at which C4 invariance is exact. Augment-
    # ation keeps the random flips and rotations, so mnv2 still LEARNS
    # invariance: the comparison is built-in versus learned, at
    #   c4mnv2     same FLOPs as mnv2, 0.57 M params
    #   c4mnv2_w2  ~same params as mnv2 (2.19 M), ~4x FLOPs
    # Order (set 12 Oct for an unattended run to 14 Oct 14:00 that must never
    # go idle): seed 42 of the FLOPs-matched pair first, then the source study
    # g1, then seeds 1337/2024 of the pair, and the 4x-FLOPs c4mnv2_w2 last.
    def _rot(cfg, seed):
        return (f"r1_aid50_scratch_{cfg}" + ("" if seed == "42" else f"_s{seed}"),
                f"runs/rot/{cfg}_aid50_s{seed}", None,
                AID + COMMON + ["--configs", cfg, "--img_size", "225",
                                "--epochs", "400", "--patience", "80",
                                "--lr", "0.01", "--warmup_epochs", "5",
                                "--seed", seed])
    J.append(_rot("mnv2", "42"))
    J.append(_rot("c4mnv2", "42"))

    # ---- stage g1: does the source-size asymmetry generalise? -------------
    # AID/NWPU showed: an in-domain source beats ImageNet when it is large
    # (NWPU, 31.5 K) and loses when it is small (AID, 10 K). Three datasets
    # never used so far (fetch_rs_datasets.py), standard ratios, three
    # sources for the same exp8, three seeds. PREDICTION written before any
    # run: NWPU init >= ImageNet init > AID init on all three, because each
    # target is small and NWPU is the largest in-domain source.
    # Same fine-tune recipe as the AID protocols (200 ep, lr 0.003).
    # Caveat for the paper: OPTIMAL-31 and NWPU both come from Google Earth,
    # so scene overlap cannot be ruled out for that pair.
    srcs = {"nwpu": n8, "aid": a4, "imagenet": "@IN1_CKPT"}
    for seed in ("42", "1337", "2024"):
        for ds, ratio in (("ucm", "0.8"), ("rsscn7", "0.5"), ("optimal31", "0.8")):
            if not os.path.isdir(ROOT / "data" / ds):
                continue
            for src, ck in srcs.items():
                if not ck:
                    continue
                J.append((f"g1_{ds}_{src}_s{seed}", f"runs/gen/{ds}_{src}_s{seed}",
                          None,
                          ["--data", f"data/{ds}", "--dataset", "aid",
                           "--train_ratio", ratio] + COMMON
                          + ["--configs", "exp8", "--epochs", "200",
                             "--patience", "60", "--lr", "0.003",
                             "--seed", seed, "--init_weights", ck]))

    for seed in ("1337", "2024"):
        J.append(_rot("mnv2", seed))
        J.append(_rot("c4mnv2", seed))
    J.append(_rot("c4mnv2_w2", "42"))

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

    # ---- stage n: improve NWPU while the ImageNet corpus is being fetched ---
    # NWPU 10 % is the weakest protocol (88.83 +/- 0.12 against BiMobileNet's
    # 91.89 at matched size) and the one with the most headroom. Evidence that
    # shaped what is queued here:
    #   * Lengthening the NWPU fine-tune again is a weak lever now. With the
    #     400-epoch AID source the 800-epoch runs peak at 88-97 % of their
    #     schedule (701, 725, 774 of 800), not at 94-100 % as they did from the
    #     120-epoch source, so they are plateauing rather than being truncated.
    #   * The recipe applies mixup or cutmix to EVERY batch (0.5 + 0.5 = 1.0,
    #     the two are exclusive), and BS-LEM already showed extra
    #     regularisation hurts here. Half clean batches is a real test.
    #   * NWPU 10 % is the most data-starved protocol (70 images per class) with
    #     the biggest student-teacher gap, which is where distillation was
    #     expected to work and where AID (gap 1.6) gave it too little to move.
    # All three fine-tunes are seed 42 and compared against the same-seed control
    # (z3_nwpu10_p400 = 88.93): identical split, init and recipe bar the one
    # change, so a paired difference is far tighter than the 0.12-0.30 sd across
    # seeds. One seed still cannot separate a gain under ~0.3; a gain that
    # size is followed up with more seeds, not reported.
    NWPU10 = ["--data", "data/nwpu45", "--dataset", "nwpu",
              "--train_ratio", "0.1"]
    # n0: inference-only sweep over every saved NWPU checkpoint: flip / dihedral
    # test-time augmentation and the full 256 px tile instead of a 224 crop.
    # Costs no training; reported separately from the training results.
    J.append(("n0_eval_tta", "runs/eval_tta", None, ["@eval_tta.py"]))
    if a4:
        # n1: the teacher on the SAME split the student will see (seed 42, 10 %).
        J.append(("n1_teacher_nwpu10", TEACHER_NWPU_DIR, None,
                  NWPU10 + COMMON + ["--configs", "teacher", "--epochs", "80",
                                     "--patience", "30", "--lr", "0.003",
                                     "--seed", "42"]
                  + (["--init_weights", RSP_BACKBONE]
                     if (ROOT / RSP_BACKBONE).is_file() else [])))
        # n2: uniform KD (lambda 0), same recipe as the control otherwise.
        J.append(("n2_kd_nwpu10_s42", "runs/ctkd/kd_nwpu10_s42", None,
                  NWPU10 + COMMON + ["--configs", "exp13", "--epochs", "800",
                                     "--patience", "200", "--lr", "0.003",
                                     "--seed", "42", "--init_weights", a4,
                                     "--distill_teacher", TEACHER,
                                     "--ctkd_lambda", "0.0"]))
        # n3 (half the batches un-mixed) was stopped at epoch ~445/800 on
        # 24 Sep to give the GPU to the ImageNet pretrain, and dropped: it was
        # tracking the control (-0.2 to -1.1 over epochs 200-316) with no sign
        # of a gain. Its partial run stays in runs/nwpu_push/lowaug_nwpu10_s42.
        # ---- fallback tail: the queue must never drain to idle. ------------
        # Seed 1337 repeats of n3 and n2, each against its own same-seed
        # control (z6_nwpu10_p400_s1337 = 88.69). Useful whichever way n2/n3
        # land: a second paired seed either confirms a gain or shows it was a
        # seed-42 draw. Preempt this when the ImageNet corpus arrives.
        # n2 (uniform KD from a 93.66 % teacher) landed at 89.09 against the
        # control's 88.93 -- a tie -- so its seed-1337 repeat (teacher + student,
        # ~12 h) was dropped from this tail: a second seed of a null adds little.
        # What replaces it are SHORT jobs, so that being preempted when the
        # ImageNet corpus arrives loses almost nothing: a learning-rate probe.
        # lr 0.003 was chosen on AID and never tuned for NWPU. 200 epochs, same
        # seed, split and init; the lr 0.003 run is the control for the other two.
        for name, lr in (("a", "0.003"), ("b", "0.006"), ("c", "0.0015")):
            J.append((f"n4{name}_lrprobe_nwpu10_lr{lr}",
                      f"runs/nwpu_push/lrprobe_lr{lr}_e200", None,
                      NWPU10 + COMMON + ["--configs", "exp8", "--epochs", "200",
                                         "--patience", "200", "--lr", lr,
                                         "--seed", "42", "--init_weights", a4]))
        # ---- n6: fallback while the ImageNet data (G:) is unavailable -----
        # Chosen by the probes, so it only exists once all three finished.
        # If a probe lr beat 0.003 by >= 0.3 at 200 epochs, confirm it at the
        # full 800 epochs (control: z3_nwpu10_p400 = 88.93, same seed/split).
        # Otherwise the open architecture question: exp14 (/16 head) was only
        # ever fine-tuned from a /32 pretrain, which biased the test against it
        # -- give it its own 400-epoch NWPU pretrain. Both resume from
        # *_last.pt, so pre-empting them for ImageNet costs at most an epoch.
        pr = {lr: result(f"runs/nwpu_push/lrprobe_lr{lr}_e200")
              for lr in ("0.003", "0.006", "0.0015")}
        if all(pr.values()):
            base = pr["0.003"]["best_val_acc"]
            win = max(("0.006", "0.0015"),
                      key=lambda k: pr[k]["best_val_acc"])
            if pr[win]["best_val_acc"] - base >= 0.3:
                J.append((f"n6_lr{win}_nwpu10_e800_s42",
                          f"runs/nwpu_push/lr{win}_e800_s42", None,
                          NWPU10 + COMMON + ["--configs", "exp8", "--epochs",
                                             "800", "--patience", "200",
                                             "--lr", win, "--seed", "42",
                                             "--init_weights", a4]))
            else:
                J.append(("n6_pretrain_nwpu_400_exp14",
                          "runs/transfer/pretrain400_nwpu_exp14", None,
                          ["--data", "data/nwpu45", "--dataset", "nwpu",
                           "--train_ratio", "0.9"]
                          + COMMON + ["--configs", "exp14", "--epochs", "400",
                                      "--patience", "120", "--lr", "0.01",
                                      "--warmup_epochs", "5", "--seed", "42",
                                      # exp14 destabilised twice at lr ~0.0075
                                      # (epochs 141 and ~139) with clip 10;
                                      # exp8's pretrain never did. Resumed
                                      # from epoch 129 with clip 1.0 -- a
                                      # recipe difference to state when
                                      # comparing the two sources.
                                      "--clip_grad", "1.0"]))
    return J


def _kill_tree(pid):
    """Kill a process AND its data-loader workers. proc.kill() alone leaves
    the workers orphaned, each still holding the multi-GB commit charge of the
    CUDA DLLs it loaded; on 27-28 Sep ~20 retries piled up orphans until every
    new start failed with WinError 1455 ('paging file is too small')."""
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                   capture_output=True)


def reap_orphan_workers():
    """Kill multiprocessing workers whose parent process no longer exists.
    Only true orphans: a worker's parent pid is in its own command line
    ('spawn_main(parent_pid=N, ...)'), and a worker of any live job, ours or
    another session's, has a live parent and is left alone."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%.exe'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                         capture_output=True, text=True).stdout
    procs = {}
    for line in out.splitlines():
        pid, _, cmd = line.partition("\t")
        if pid.strip().isdigit():
            procs[int(pid)] = cmd
    n = 0
    for pid, cmd in procs.items():
        m = re.search(r"spawn_main\(parent_pid=(\d+)", cmd)
        if m and int(m.group(1)) not in procs and _pid_alive(int(m.group(1))) is False:
            _kill_tree(pid)
            n += 1
    if n:
        print(f"  reaped {n} orphaned data-loader workers", flush=True)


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
            _kill_tree(proc.pid)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
            return -9
    # the main process exited (crash or normal end): make sure no worker of
    # it outlives it
    reap_orphan_workers()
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
            d = ("" if tag.startswith(("s0", "z1", "z2", "in1", "n0", "n1", "n4"))
                 else
                 f"{r['best_val_acc'] - PROTO_BASE.get(tag, BASELINE):>+10.2f}")
            print(f"  {tag:<22}{r['best_val_acc']:>9.2f}{r['best_epoch']:>6}{d}")
        else:
            print(f"  {tag:<22}{'pending':>9}")
    print(f"\n  control: exp8 + NWPU pretrain = {BASELINE} +/- {BASELINE_SD} (n=3)")
    print(f"  stage 1 must clear ~1 sd ({BASELINE_SD}) or the teacher is not "
          f"transferring\n{'='*72}\n")


# Wall-clock hours per job kind, used only by --deadline to decide whether a
# job can still finish in time. AID runs take 2.7-3.1 h when the GPU is
# shared and ~2.0 h alone; NWPU 800-epoch runs took 9.4 h (10 %) and 11.1 h
# (20 %) under the same sharing. Deliberately a little above the lone-GPU
# speed. Anything not listed is assumed too long to fit.
EST_HOURS = (("z7_aid", 2.2), ("z4_aid", 2.2), ("z3_aid", 2.2), ("a1_", 2.6),
             ("z6_nwpu10", 8.0), ("z6_nwpu20", 9.5),
             ("in1", 45.0), ("in2_aid", 2.2), ("in2_nwpu", 9.5), ("n0_", 1.5), ("n1_", 1.8), ("n2_", 10.5), ("n3_", 9.5),
             ("n4", 2.4), ("n5_", 9.5), ("d1_", 5.0), ("r1_", 6.0), ("g1_", 0.6))


def est_hours(tag):
    for prefix, h in EST_HOURS:
        if tag.startswith(prefix):
            return h
    return 24.0


def _pid_alive(pid):
    # os.kill(pid, 0) is not a liveness probe on Windows (0 is CTRL_C_EVENT),
    # so ask tasklist.
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                         capture_output=True, text=True).stdout
    return str(pid) in out


def acquire_launch_lock(d):
    """Atomic per-job lock so two supervisors can never start the same job.

    Two watchdogs (or a person and a watchdog) can each start a supervisor, and
    the supervisors' own in_flight() check has a gap: a job that is launching
    has no log yet. mkdir is atomic on every platform; the pid file lets a lock
    left by a dead supervisor be reclaimed instead of blocking forever.
    Returns True if this process now holds the lock."""
    lock = Path(d) / ".launch.lock"
    for _ in range(2):
        try:
            lock.mkdir()
            (lock / "pid").write_text(str(os.getpid()))
            return True
        except FileExistsError:
            try:
                holder = int((lock / "pid").read_text().strip())
            except (OSError, ValueError):
                holder = None
            if holder is not None and _pid_alive(holder):
                return False
            for f in lock.glob("*"):        # stale: holder is gone
                f.unlink(missing_ok=True)
            try:
                lock.rmdir()
            except OSError:
                return False
    return False


def release_launch_lock(d):
    lock = Path(d) / ".launch.lock"
    try:
        (lock / "pid").unlink(missing_ok=True)
        lock.rmdir()
    except OSError:
        pass


def imagenet_ckpt():
    """Best checkpoint of a FINISHED ImageNet pretrain, or None."""
    d = f"runs/imagenet/pretrain_{ARCH}"
    if not result(d):
        return None
    hits = sorted((ROOT / d).glob(f"*/{ARCH}_best.pt"))
    return str(hits[-1]) if hits else None


def other_gpu_jobs(d):
    """save_dirs of training/eval processes running for any job but this one.
    The queue assumes one GPU job at a time; two supervisors (a watchdog
    relaunch, a person) must not put a second job on the card."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%.exe'\" | "
          "ForEach-Object { $_.CommandLine }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                         capture_output=True, text=True).stdout
    mine, found = str(d).lower().rstrip("\\/"), []
    for line in out.splitlines():
        if ("train_progressive.py" in line or "eval_tta.py" in line) \
                and "multiprocessing" not in line:
            m = re.search(r"--save_dir\s+(\"[^\"]+\"|\S+)", line)
            sd = (m.group(1).strip('"') if m else "?").lower().rstrip("\\/")
            if sd != mine:
                found.append(sd)
    return found


def wait_for_free_gpu(d, label, stall_minutes=45):
    """Wait while another queue job holds the GPU. That job may belong to a
    supervisor that has since died, so nobody's stall guard covers it: on
    13 Oct a run hung on a GPU fault and this loop waited on it for 31 hours.
    If the other job's training.log has been silent for stall_minutes, kill
    its process tree (queue jobs only -- other_gpu_jobs lists nothing else);
    it resumes later from its <config>_last.pt."""
    waited, told = 0, 0
    while True:
        others = other_gpu_jobs(d)
        if not others:
            return
        for sd in others:
            logs = sorted(Path(sd).glob("*/training.log"))
            age = (time.time() - max(f.stat().st_mtime for f in logs)) / 60 \
                if logs else 0
            if age > stall_minutes:
                for pid in train_pids(sd):
                    print(f"  {label}: {sd} silent for {age:.0f} min -- "
                          f"killing its pid {pid} (it resumes later)",
                          flush=True)
                    _kill_tree(pid)
        if waited >= told:
            print(f"  {label}: GPU busy with {others[0]} -- waiting "
                  f"{datetime.now():%d %b %H:%M:%S}", flush=True)
            told = waited + 1800
        time.sleep(30)
        waited += 30


def train_pids(sd):
    """PIDs of the trainer processes (not loader workers) for a save_dir."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%.exe'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                         capture_output=True, text=True).stdout
    want = str(sd).lower().rstrip("\\/")
    pids = []
    for line in out.splitlines():
        pid, _, cmd = line.partition("\t")
        if ("train_progressive.py" in cmd and "multiprocessing" not in cmd
                and pid.strip().isdigit()):
            m = re.search(r"--save_dir\s+(\"[^\"]+\"|\S+)", cmd)
            if m and m.group(1).strip('"').lower().rstrip("\\/") == want:
                pids.append(int(pid))
    return pids


def in_flight(sd, quiet_minutes=10):
    """A run for this job is alive: no result yet, log written recently."""
    d = ROOT / sd
    if not d.is_dir() or result(sd):
        return False
    logs = sorted(d.glob("*/training.log"))
    return any(time.time() - f.stat().st_mtime < quiet_minutes * 60
               for f in logs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--pending", action="store_true",
                    help="print how many queued jobs have no result yet, "
                         "then exit (used by watchdog.py)")
    ap.add_argument("--deadline", default=None,
                    help='"YYYY-MM-DD HH:MM" local time; only launch a job '
                         "whose estimated finish is before it")
    a = ap.parse_args()
    if a.summarize:
        summarize()
        return
    if a.pending:
        print(sum(1 for _, sd, _, _ in jobs() if not result(sd)))
        return
    deadline = (datetime.strptime(a.deadline, "%Y-%m-%d %H:%M")
                if a.deadline else None)
    reap_orphan_workers()          # leftovers from a crashed earlier supervisor

    for i, (tag, sd, needs_teacher, extra) in enumerate(jobs(), 1):
        if result(sd):
            print(f"  [{i}] {tag} already done")
            continue
        # A run started by an earlier supervisor is still training: wait for
        # it instead of launching a second copy into the same folder.
        if in_flight(sd):
            print(f"  [{i}] {tag} already running -- waiting for it "
                  f"{datetime.now():%d %b %H:%M:%S}", flush=True)
            while in_flight(sd):
                time.sleep(60)
            r = result(sd)
            if r:
                print(f"  [{i}] {tag} finished -> {r['best_val_acc']:.2f}%",
                      flush=True)
                continue
            print(f"  [{i}] {tag} stopped without a result -- rerunning",
                  flush=True)
        if deadline:
            end = datetime.now() + timedelta(hours=est_hours(tag))
            if end > deadline:
                print(f"  [{i}] {tag}: est. finish {end:%d %b %H:%M} is after "
                      f"the {deadline:%d %b %H:%M} deadline -- skipping",
                      flush=True)
                continue
        # stage 1+ need the stage-0 checkpoint, which only exists once stage 0
        # has run -- so resolve it now rather than at queue-build time
        # Gate on the teacher only for jobs that actually distil. Matching on
        # "--distill_teacher" in the arguments, not on the tag prefix: a
        # stale "n6_" prefix entry (from a dropped KD job) once made an
        # unrelated pretrain wait forever for a teacher that never comes.
        if "--distill_teacher" in extra:
            # each seed has its own split, so its own teacher
            tdir = (TEACHER_NWPU_DIR if tag.startswith("n2_")
                    else TEACHER_DIR)
            tck = teacher_ckpt(tdir)
            if not tck:
                print(f"  [{i}] {tag}: no finished teacher checkpoint yet -- "
                      f"skipping (rerun after its teacher stage completes)")
                continue
            extra = extra + ["--distill_teacher_ckpt", tck]
        # a job whose first argument is "@name.py" runs that script instead of
        # the trainer (the inference-only sweep); it takes --save_dir too
        script, args = "train_progressive.py", extra
        if extra and str(extra[0]).startswith("@") \
                and str(extra[0]) != "@IN1_CKPT":
            script, args = extra[0][1:], extra[1:]
        # in2_* fine-tunes start from the finished ImageNet pretrain, which
        # does not exist yet when the queue is built
        if "@IN1_CKPT" in args:
            ick = imagenet_ckpt()
            if not ick:
                print(f"  [{i}] {tag}: no finished ImageNet pretrain yet -- "
                      f"skipping", flush=True)
                continue
            args = [ick if x == "@IN1_CKPT" else x for x in args]
        # optional per-launch overrides for the ImageNet pretrain: later flags
        # win, so {"args": ["--epochs", "40"]} shortens it without an edit
        if tag.startswith("in1_"):
            ov = ROOT / "runs" / "in1_overrides.json"
            if ov.is_file():
                try:
                    more = [str(x) for x in json.loads(ov.read_text())["args"]]
                    args = args + more
                    print(f"  [{i}] {tag}: overrides from {ov.name}: {more}",
                          flush=True)
                except (OSError, ValueError, KeyError) as e:
                    print(f"  [{i}] {tag}: ignoring unreadable {ov.name}: {e}",
                          flush=True)
        d = ROOT / sd
        d.mkdir(parents=True, exist_ok=True)
        # another supervisor may be launching or running this very job: wait
        # for it rather than starting a second copy into the same folder
        while not acquire_launch_lock(d):
            print(f"  [{i}] {tag}: another supervisor holds the launch lock "
                  f"-- waiting", flush=True)
            time.sleep(60)
            if result(sd):
                break
        if result(sd):
            release_launch_lock(d)
            print(f"  [{i}] {tag} finished while waiting for the lock",
                  flush=True)
            continue
        for attempt in range(1, a.retries + 1):
            d.mkdir(parents=True, exist_ok=True)
            # one GPU job at a time: wait while any other job's process is
            # alive. Checked before EVERY attempt, not once per job -- a retry
            # two minutes after a failure must not land on a card that has
            # since been given to another job.
            wait_for_free_gpu(d, f"[{i}] {tag}")
            print(f"\n{'='*72}\n  [{i}] {tag}  attempt {attempt}"
                  f"  {datetime.now():%d %b %H:%M:%S}\n{'='*72}", flush=True)
            t0 = time.time()
            # A run that was killed part-way (power cut, reboot, stall guard,
            # crash) left <config>_last.pt in its own folder: continue it
            # there, with its optimiser and LR schedule, instead of starting
            # over. Matters most for the multi-day ImageNet pretrain.
            resume = []
            if script == "train_progressive.py":
                lasts = sorted(
                    (p for p in d.glob("*/*_last.pt")
                     if not (p.parent / "results.json").exists()),
                    key=lambda p: p.stat().st_mtime)
                if lasts:
                    resume = ["--resume", str(lasts[-1])]
                    print(f"  resuming {tag} from {lasts[-1]}", flush=True)
            with open(d / f"stdout_try{attempt}.txt", "a" if resume else "w",
                      encoding="utf-8") as fh:
                # CREATE_NO_WINDOW: a supervisor started detached (by the
                # watchdog) has no console, so Windows gives each child a NEW
                # visible console window. Closing one aborts the run ("forrtl:
                # program aborting due to window-CLOSE event") -- the first
                # ImageNet launch died that way 17 s in. With no window there
                # is nothing to close.
                p = subprocess.Popen(
                    [PYTHON, script, "--save_dir", str(d)]
                    + args + resume, cwd=ROOT, stdout=fh,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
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
        release_launch_lock(d)
    summarize()


if __name__ == "__main__":
    main()
