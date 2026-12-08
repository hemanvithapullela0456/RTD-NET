"""
train_progressive.py  —  Progressive ablation: augmentation + 5 architecture runs
===================================================================================
Runs configurations in order:

    baseline  — rtdnet_slim.py
    exp1      — rtdnet_liteaspp.py       (LiteASPP)
    exp2      — rtdnet_replem.py         (LiteASPP + RepLEM)
    exp3      — rtdnet_v2.py             (LiteASPP + RepLEM + ECTBPlus
                                          + LateralFusion + TwoScalePool)

Usage — run only V2:
    python train_progressive.py --data data/aid --dataset aid --configs exp3

Usage — run full progressive sweep:
    python train_progressive.py --data data/aid --dataset aid

Usage — 50/50 split (matches your reported result):
    python train_progressive.py --data data/aid --dataset aid \
        --train_ratio 0.5 --configs exp3

Resume / compare against existing exp2:
    python train_progressive.py --data data/aid --configs exp2 exp3
"""

import os, sys, time, json, logging, argparse
from pathlib import Path
from datetime import datetime
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.amp import GradScaler, autocast
from torchvision import datasets

# Local imports
from augmentations import (MixupCutMixCollator, LabelSmoothingLoss,
                            WarmupCosineScheduler, get_strong_transforms)
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.stdout.reconfigure(encoding='utf-8')
# ─── Model registry ───────────────────────────────────────────────────────────

def build_model(config: str, num_classes: int, base_ch: int,
                num_heads: int, C: int, dropout: float, img_size: int,
                branch_drop: float = 0.0, asmp=None, asmp_dim: int = 128):
    if config == 'baseline':
        from rtdnet_slim import RTDNetClassifier
        return RTDNetClassifier(num_classes=num_classes, base_ch=base_ch,
                                num_heads=num_heads, C=C, dropout=dropout)
    elif config == 'exp1':
        from rtdnet_liteaspp import RTDNetLiteASPP
        return RTDNetLiteASPP(num_classes=num_classes, base_ch=base_ch,
                              num_heads=num_heads, C=C, dropout=dropout)
    elif config == 'exp2':
        from rtdnet_replem import RTDNetRepLEM
        return RTDNetRepLEM(num_classes=num_classes, base_ch=base_ch,
                            num_heads=num_heads, C=C, dropout=dropout)
    elif config == 'exp3':
        from rtdnet_v2 import RTDNetV2
        return RTDNetV2(num_classes=num_classes, base_ch=base_ch,
                        num_heads=num_heads, C=C, dropout=dropout)
    elif config == 'exp4':
        from rtdnet_v3 import RTDNetV3
        return RTDNetV3(num_classes=num_classes, base_ch=base_ch,
                        num_heads=num_heads, C=C, dropout=dropout)
    elif config == 'exp5':
        from rtdnet_v4 import RTDNetV4
        return RTDNetV4(num_classes=num_classes, base_ch=base_ch,
                        num_heads=num_heads, C=C, dropout=dropout)
    elif config == 'exp6':
        from rtdnet_v5 import RTDNetV5
        return RTDNetV5(num_classes=num_classes, base_ch=base_ch,
                        num_heads=num_heads, C=C, dropout=dropout)
    elif config == 'exp7':
        from rtdnet_v7 import RTDNetV7

        h = w = img_size

        # compute /16
        h16, w16 = h, w
        for _ in range(4):
            h16 = (h16 + 1) // 2
            w16 = (w16 + 1) // 2

        # compute /32
        h32 = (h16 + 1) // 2
        w32 = (w16 + 1) // 2

        return RTDNetV7(
            num_classes=num_classes,
            base_ch=base_ch,
            num_heads=num_heads,
            C=C,
            dropout=dropout,
            feat_spatial=(h32, w32),
            lfg_spatial=(h16, w16)
        )
    elif config in ('exp8', 'exp9', 'exp10', 'exp12', 'exp13', 'exp14'):
        from rtdnet_v8 import RTDNetV8
        # exp8 keeps exp4's width; exp9 widens to spend the parameters freed by
        # the restructuring, landing on exp4's 5.0 M budget for a matched-size
        # comparison. feat_hw lets LiteASPPv2 cap its dilations to the map.
        # exp10 is exp8 plus BS-LEM (branch-stochastic masking); identical
        # parameter count and zero inference cost, so it is only a
        # training-time change.
        # exp12 is exp8 plus ASMP (rotation-invariant spatial moment pooling),
        # which keeps the geometry CheapTwoScalePool discards. See asmp.py.
        # exp13 is exp8 VERBATIM -- the architecture is unchanged and the whole
        # difference is the CTKD training objective (see distill.py), so exp8's
        # 96.15 +/- 0.31 stays the control.
        return RTDNetV8(num_classes=num_classes,
                        base_ch=(44 if config == 'exp9' else base_ch),
                        num_heads=num_heads, C=C, dropout=dropout,
                        feat_hw=max(1, img_size // 32),
                        branch_drop=(branch_drop if config == 'exp10' else 0.0),
                        asmp=(asmp if config == 'exp12' else None),
                        asmp_dim=asmp_dim,
                        # exp14 runs the head at /16 rather than /32. Stride is
                        # not a parameter, so this is exp8's parameter count and
                        # exp8's tensor shapes exactly -- exp8 checkpoints load
                        # with strict=True, which makes it a clean controlled
                        # comparison and lets it reuse every existing pretrain.
                        last_stride=(1 if config == 'exp14' else 2))
    elif config == 'exp8_plain':
        # Diagnostic: exp8's backbone with GAP + FC instead of the RTD head
        # stack. See RTDNetV8Plain.
        from rtdnet_v8 import RTDNetV8Plain
        return RTDNetV8Plain(num_classes=num_classes, base_ch=base_ch,
                             num_heads=num_heads, C=C, dropout=dropout,
                             feat_hw=max(1, img_size // 32))
    elif config in ('exp8_deep', 'mnv2_rtdhead'):
        # Follow-ups to the ImageNet-100 diagnosis; see the class docstrings.
        from rtdnet_v8 import RTDNetV8Deep, MNv2RTDHead
        cls = RTDNetV8Deep if config == 'exp8_deep' else MNv2RTDHead
        return cls(num_classes=num_classes, base_ch=base_ch,
                   num_heads=num_heads, C=C, dropout=dropout,
                   feat_hw=max(1, img_size // 32))
    elif config in ('c4mnv2', 'c4mnv2_w2'):
        # Rotation-equivariant MobileNetV2 (p4 group convolutions); see
        # c4net.py. x1 matches MobileNetV2's FLOPs at ~1/4 of its parameters,
        # w2 roughly matches its parameters at ~4x the FLOPs. Exactly
        # rotation-invariant at odd-sided inputs such as 225 px.
        from c4net import C4MobileNetV2
        return C4MobileNetV2(num_classes=num_classes,
                             width_mult=(2.0 if config == 'c4mnv2_w2' else 1.0),
                             dropout=dropout)
    elif config == 'mnv2':
        # Diagnostic reference: torchvision MobileNetV2 at width 1.0, randomly
        # initialised, the standard network of RTD-Net's size. Trained with the
        # identical recipe, it says whether 46 % on ImageNet is RTD-Net's
        # ceiling or the recipe's.
        from torchvision.models import mobilenet_v2
        return mobilenet_v2(weights=None, width_mult=1.0,
                            num_classes=num_classes, dropout=dropout)
    elif config == 'teacher':
        # Stage 0 of CTKD: the distillation teacher, trained as an ordinary
        # classifier so it acquires a head over the target label space.
        # Distillation needs teacher LOGITS, and a randomly-initialised head
        # produces noise -- the CTKD smoke test reached only 6-12 % that way.
        from distill import build_teacher
        import os as _os
        return build_teacher(_os.environ.get('TEACHER_ARCH', 'resnet50'),
                             num_classes, imagenet_init=True)
    else:
        raise ValueError(f'Unknown config: {config}')


CONFIG_DESC = {
    'baseline': 'Slim baseline + new training recipe only',
    'exp1':     'Slim + LiteASPP                        (arch +1)',
    'exp2':     'Slim + LiteASPP + RepLEM               (arch +2)',
    'exp3':     'Slim + LiteASPP + RepLEM + ECTBPlus + LateralFusion + TwoScalePool  (arch +3)',
    'exp4':     'Slim + LiteASPP + RepLEM + ECTBPlus + LateralFusion + TwoScalePool + V3  (arch +4)',
    'exp5': 'Slim + LiteASPP + RepLEM + ECTBPlus + MultiFPN + APH + TwoScalePool (arch +5)',
    'exp6': 'Slim + LiteASPP + RepLEM + ECTBPlus + MultiFPN + APH + TwoScalePool (arch +6)',
    'exp7': 'RTDNet V7: DualLateralFusion + LightFreqGate + SEChannelAttention + GeMPool (arch +7)',
    'exp8': 'RTDNet V8 @base32 (~2.7 M): size-aware dilations + DS-ASPP + cheap GeM head',
    'exp9': 'RTDNet V8 @base44 (~5.1 M): same, widened to the exp4 budget',
    'exp10': 'RTDNet V8 + BS-LEM: branch-stochastic masking over the C '
             'block-diagonal LEM paths (train-time only, 0 inference cost)',
    'exp12': 'RTDNet V8 + ASMP: rotation-invariant spatial moment pooling '
             '(radial offset, spread, anisotropy) -- keeps the geometry that '
             'global pooling discards',
    'exp14': 'RTDNet V8 with the head at /16 (conv5 stride 1): same 2.737 M '
             'parameters, 0.641 vs 0.358 GFLOPs, ECTB attends over 196 tokens '
             'instead of 49, ASPP recovers its intended (2,4) dilations',
    'exp13': 'RTDNet V8 + CTKD: distillation from a frozen MillionAID/ImageNet '
             'teacher, KD weighted by the student confusion matrix '
             '(architecture identical to exp8)',
    'teacher': 'CTKD stage 0: the distillation teacher itself (ResNet-50), '
               'fine-tuned on the target label space',
    'exp8_plain': 'exp8 backbone + GAP + FC (no ECTB / ASPP / fusion / APH / '
                  'GeM): diagnostic for the head stack',
    'exp8_deep': 'exp8 with RepLEM depth 1-2-4 (was 1-1-1) and one ECTB: '
                 'capacity moved from the /32 head into the backbone',
    'mnv2_rtdhead': 'MobileNetV2 x1.0 features + exp8 head stack: does the '
                    'head help on a strong backbone?',
    'c4mnv2': 'C4 rotation-equivariant MobileNetV2 x1 (p4 group convs): '
              'same FLOPs as MobileNetV2, ~1/4 of the parameters',
    'c4mnv2_w2': 'C4 rotation-equivariant MobileNetV2 x2: about the same '
                 'parameters as MobileNetV2, ~4x the FLOPs',
    'mnv2': 'torchvision MobileNetV2 x1.0, random init: size-matched '
                'reference network',
}

ALL_CONFIGS = ['baseline', 'exp1', 'exp2', 'exp3', 'exp4', 'exp5', 'exp6',
               'exp7', 'exp8', 'exp9', 'exp10', 'exp12', 'exp13', 'exp14',
               'teacher', 'exp8_plain', 'mnv2', 'exp8_deep', 'mnv2_rtdhead', 'c4mnv2', 'c4mnv2_w2']


# ─── Data loading ─────────────────────────────────────────────────────────────

def get_dataloaders_strong(root, train_ratio, image_size, batch_size,
                           num_workers, seed, num_classes,
                           mixup_prob=0.5, cutmix_prob=0.5):
    import random
    full_ds = datasets.ImageFolder(root)
    nc      = len(full_ds.classes)

    class_indices = {c: [] for c in range(nc)}
    for idx, (_, label) in enumerate(full_ds.samples):
        class_indices[label].append(idx)

    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for label, indices in class_indices.items():
        sh = indices[:]
        rng.shuffle(sh)
        sp = int(len(sh) * train_ratio)
        train_idx.extend(sh[:sp])
        val_idx.extend(sh[sp:])

    train_ds_full = datasets.ImageFolder(
        root, transform=get_strong_transforms(image_size, True))
    val_ds_full   = datasets.ImageFolder(
        root, transform=get_strong_transforms(image_size, False))

    train_ds = Subset(train_ds_full, train_idx)
    val_ds   = Subset(val_ds_full,   val_idx)

    collator = MixupCutMixCollator(
        mixup_alpha=0.4, cutmix_alpha=1.0,
        cutmix_prob=cutmix_prob, mixup_prob=mixup_prob,
        num_classes=num_classes)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collator, num_workers=num_workers,
        pin_memory=True, drop_last=True)
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, full_ds.classes


# ─── Training helpers ─────────────────────────────────────────────────────────

def setup_logger(save_dir: Path) -> logging.Logger:
    logger = logging.getLogger('train_progressive')
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fmt = logging.Formatter('%(asctime)s  %(message)s')
    for h in [logging.FileHandler(save_dir / 'training.log', encoding='utf-8'),
              logging.StreamHandler(open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1))]:
        h.setFormatter(fmt)
        logger.addHandler(h)
    logger.propagate = False
    return logger


class AverageMeter:
    def __init__(self): self.reset()
    def reset(self): self.val = self.avg = self.sum = self.count = 0
    def update(self, val, n=1):
        self.val = val; self.sum += val * n; self.count += n
        self.avg  = self.sum / self.count


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()}
        self.backup = {}

    @torch.no_grad()
    def update(self):
        for k, v in self.model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach().float(),
                                                 alpha=1.0 - self.decay)

    def apply_shadow(self):
        self.backup = {k: v.detach().clone()
                       for k, v in self.model.state_dict().items()}
        device = next(self.model.parameters()).device
        self.model.load_state_dict({k: v.to(device)
                                    for k, v in self.shadow.items()})

    def restore(self):
        self.model.load_state_dict(self.backup)
        self.backup = {}

    def state_dict(self):
        return {'shadow': self.shadow, 'decay': self.decay}


def load_trusted_checkpoint(path, device):
    """torch.load for local checkpoints we chose to load.

    torch >= 2.6 defaults to weights_only=True, which rejects the RSP
    MillionAID file because it pickles a yacs.config.CfgNode next to its
    tensors. Every checkpoint of ours loads on the safe path; only when that
    is refused do we fall back to a full unpickle, with a stub standing in for
    yacs so the package need not be installed. Never point this at a file you
    did not download deliberately.
    """
    import pickle
    try:
        return torch.load(path, map_location=device)
    except pickle.UnpicklingError:
        import types
        if 'yacs.config' not in sys.modules:
            class CfgNode(dict):
                def __setstate__(self, state):
                    if isinstance(state, dict):
                        self.__dict__.update(state)
            pkg, mod = types.ModuleType('yacs'), types.ModuleType('yacs.config')
            mod.CfgNode = CfgNode
            pkg.config = mod
            sys.modules['yacs'], sys.modules['yacs.config'] = pkg, mod
        return torch.load(path, map_location=device, weights_only=False)


@torch.no_grad()
def tta_predict(model, x):
    logits = model(x)
    logits += model(x.flip(-1))
    logits += model(x.flip(-2))
    logits += model(x.flip(-1).flip(-2))
    return logits * 0.25


def topk_acc(output, target, topk=(1,)):
    if target.dim() == 2:
        target = target.argmax(dim=1)
    maxk = max(topk); bsz = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    correct = pred.t().eq(target.view(1, -1).expand_as(pred.t()))
    return [correct[:k].reshape(-1).float().sum().mul_(100. / bsz).item()
            for k in topk]


CLIP_GRAD = 10.0   # max grad norm; set from --clip_grad in main()


def train_epoch(model, loader, criterion, optimizer, scaler,
                ema, device, logger, ep, log_every=20,
                teacher=None, ctkd=None, tracker=None):
    model.train()
    lm, am = AverageMeter(), AverageMeter()
    for step, (imgs, labels) in enumerate(loader):
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type=device.type, enabled=scaler is not None):
            logits = model(imgs)
            if teacher is not None:
                assert ctkd is not None, "teacher given without a CTKD loss"
                # Teacher sees the same augmented batch. no_grad keeps it out
                # of the graph entirely -- it is frozen and in eval mode, so
                # its BatchNorm statistics never drift either.
                with torch.no_grad():
                    t_logits = teacher(imgs)
                loss = ctkd(logits, t_logits.detach(), labels,
                            tracker.weights if tracker is not None else None)
            else:
                loss = criterion(logits, labels)

        if tracker is not None:
            tracker.update(logits.detach(), labels)

        optimizer.zero_grad()
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            optimizer.step()

        if ema is not None:
            ema.update()

        with torch.no_grad():
            acc1, = topk_acc(logits, labels, topk=(1,))
        lm.update(loss.item(), imgs.size(0))
        am.update(acc1,        imgs.size(0))

        if (step + 1) % log_every == 0:
            logger.info(f'  Ep{ep:3d} {step+1:4d}/{len(loader)} '
                        f'loss={lm.avg:.4f} acc={am.avg:.2f}%')
    return lm.avg, am.avg


@torch.no_grad()
def validate(model, loader, criterion, device, use_tta=False):
    model.eval()
    lm, am1, am5 = AverageMeter(), AverageMeter(), AverageMeter()
    for imgs, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        out    = tta_predict(model, imgs) if use_tta else model(imgs)
        if labels.dim() == 2:
            labels = labels.argmax(dim=1)
        loss   = F.cross_entropy(out, labels)
        k      = min(5, out.size(1))
        a1, a5 = topk_acc(out, labels, topk=(1, k))
        n = imgs.size(0)
        lm.update(loss.item(), n)
        am1.update(a1, n)
        am5.update(a5, n)
    return lm.avg, am1.avg, am5.avg


# ─── Single experiment ────────────────────────────────────────────────────────

def run_experiment(config, args, train_loader, val_loader,
                   num_classes, save_dir, logger, device, class_names=None):
    logger.info(f'\n{"="*72}')
    logger.info(f'  Config : {config}')
    logger.info(f'  Desc   : {CONFIG_DESC[config]}')
    logger.info(f'{"="*72}')

    model = build_model(config, num_classes, args.base_ch,
                    args.num_heads, args.C, args.dropout,
                    args.img_size, args.branch_drop,
                    args.asmp, args.asmp_dim).to(device)
    if config == 'exp12':
        logger.info(f'  ASMP         : {args.asmp}  dim={args.asmp_dim}  '
                    f'(rotation-invariant spatial moments; moments are '
                    f'parameter-free)')
    if config == 'exp10':
        logger.info(f'  Branch drop  : {args.branch_drop}  (BS-LEM active on '
                    f'lem1/lem2/lem3; zero inference cost)')
    if args.ema == 'on':
        use_ema = True
    elif args.ema == 'off':
        use_ema = False
    else:                     # 'legacy' — reproduces the pre-Aug-2026 runs
        use_ema = (config == 'exp7')
    ema = EMA(model, decay=args.ema_decay) if use_ema else None

    total = sum(p.numel() for p in model.parameters())
    logger.info(f'  Params : {total:,}  ({total/1e6:.3f} M)  '
                f'| {total*4/1024**2:.2f} MB')

    criterion = LabelSmoothingLoss(num_classes=num_classes,
                                   smoothing=args.label_smoothing)

    # ── CTKD: distillation from a frozen teacher, weighted by the student's
    #    own confusion. ctkd_lambda = 0 is uniform KD exactly (see distill.py).
    teacher = ctkd = tracker = None
    if args.distill_teacher:
        from distill import load_teacher, CTKDLoss, ConfusionTracker
        teacher = load_teacher(args.distill_teacher, num_classes,
                               checkpoint=args.distill_teacher_ckpt or None,
                               device=device)
        ctkd = CTKDLoss(criterion, alpha=args.distill_alpha,
                        T=args.distill_T, lam=args.ctkd_lambda)
        tracker = ConfusionTracker(num_classes, device=device)
        tp = sum(p.numel() for p in teacher.parameters())
        logger.info(f'  Distill      : teacher={args.distill_teacher} '
                    f'({tp/1e6:.2f} M, frozen)  alpha={args.distill_alpha} '
                    f'T={args.distill_T}  ctkd_lambda={args.ctkd_lambda}'
                    f'{"  (= uniform KD)" if args.ctkd_lambda == 0 else ""}')

    optimizer = optim.SGD(model.parameters(), lr=args.lr,
                          momentum=args.momentum,
                          weight_decay=args.weight_decay,
                          nesterov=True)

    scheduler = WarmupCosineScheduler(optimizer,
                                      warmup_epochs=args.warmup_epochs,
                                      total_epochs=args.epochs,
                                      min_lr=args.min_lr)

    scaler = (
        GradScaler(device=device.type)
        if (device.type == 'cuda' and not args.no_amp)
        else None
    )

    best_acc, best_ep, no_imp = 0., 0, 0
    start_epoch = 1

    history = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[])

    if args.init_weights and os.path.isfile(args.init_weights):
        # Transfer init: load every tensor whose name AND shape match. The
        # classifier is skipped because the source task has a different class
        # count, so it stays randomly initialised.
        ckpt = load_trusted_checkpoint(args.init_weights, device)
        # Accept our own checkpoints ('model_state') and third-party ones:
        # RSP's MillionAID weights use 'model', timm/mmcv use 'state_dict'.
        src = ckpt
        for k in ('model_state', 'model', 'state_dict'):
            if isinstance(ckpt, dict) and k in ckpt:
                src = ckpt[k]
                break
        src = {k.replace('module.', '').replace('backbone.', ''): v
               for k, v in src.items()}
        tgt  = model.state_dict()
        keep = {k: v for k, v in src.items()
                if k in tgt and tgt[k].shape == v.shape and not k.startswith('fc.')}
        skipped = [k for k in src if k not in keep]
        model.load_state_dict(keep, strict=False)
        logger.info(f'  Init weights  : {args.init_weights}')
        logger.info(f'  Loaded {len(keep)}/{len(src)} tensors '
                    f'({sum(v.numel() for v in keep.values())/1e6:.3f} M); '
                    f'skipped {len(skipped)}')
        if skipped:
            logger.info(f'  Skipped: {skipped[:6]}{" ..." if len(skipped) > 6 else ""}')
        if not keep:
            raise RuntimeError('init_weights matched nothing -- wrong checkpoint?')

    if args.resume and os.path.isfile(args.resume):
        ckpt = load_trusted_checkpoint(args.resume, device)
        model.load_state_dict(ckpt['model_state'])
        if 'optimizer_state' in ckpt:
            # A *_last.pt written every epoch: restore everything that shapes
            # the rest of the run, so the resumed run continues the SAME
            # learning-rate schedule with the same momentum and loss scale.
            optimizer.load_state_dict(ckpt['optimizer_state'])
            scheduler.load_state_dict(ckpt['scheduler_state'])
            if scaler is not None and ckpt.get('scaler_state'):
                scaler.load_state_dict(ckpt['scaler_state'])
            if ema is not None and ckpt.get('ema_shadow'):
                ema.shadow = {k: v.to(device)
                              for k, v in ckpt['ema_shadow'].items()}
            best_acc, best_ep = ckpt['best_acc'], ckpt['best_ep']
            no_imp, history = ckpt['no_imp'], ckpt['history']
            start_epoch = ckpt['epoch'] + 1
            logger.info(f"Resumed FULL state from {args.resume}: finished "
                        f"epoch {ckpt['epoch']}, best {best_acc:.2f}% @ ep "
                        f"{best_ep}, lr now {scheduler.get_last_lr()[0]:.6f}")
        else:
            # Weights of a best checkpoint only (no optimiser state). Salvage
            # path for a run that died before it wrote a *_last.pt: continue
            # from that epoch with the LR schedule put where that epoch left
            # it (it is a pure function of the epoch) and the history kept up
            # to it. Only the SGD momentum buffers restart from zero, which
            # they rebuild within a few dozen iterations.
            best_acc = ckpt.get('val_acc', 0.0)
            best_ep = ckpt.get('epoch', 0)
            start_epoch = best_ep + 1
            for _ in range(best_ep):
                scheduler.step()
            _hp = save_dir / f'{config}_history.json'
            if _hp.is_file():
                try:
                    with open(_hp) as _f:
                        history = {k: v[:best_ep]
                                   for k, v in json.load(_f).items()}
                except (OSError, ValueError):
                    pass
            logger.info(f"Resumed WEIGHTS ONLY from {args.resume} at epoch "
                        f"{best_ep}: LR schedule advanced to "
                        f"{scheduler.get_last_lr()[0]:.6f}, momentum restarts")

    for ep in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        # A sampler that reshuffles per epoch needs telling the epoch; the
        # ImageNet parquet sampler seeds its permutation from it. Without this
        # every epoch would walk the identical order.
        _samp = getattr(train_loader, 'sampler', None)
        if hasattr(_samp, 'set_epoch'):
            _samp.set_epoch(ep)
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion,
                                      optimizer, scaler, ema, device, logger, ep,
                                      teacher=teacher, ctkd=ctkd,
                                      tracker=tracker)

        if tracker is not None:
            # Fold this epoch's confusion into next epoch's weights. Once per
            # epoch, not per step: 78 batches is far too few for a stable
            # per-step estimate, and per-step weights would couple to batch
            # composition rather than to genuine class confusability.
            w = tracker.finalise(args.ctkd_lambda)
            if ep % 20 == 0 and args.ctkd_lambda > 0:
                top = torch.topk(w, 3)
                names = ', '.join(
                    f'{class_names[i] if class_names else i}={w[i]:.2f}'
                    for i in top.indices.tolist())
                logger.info(f'   [CTKD] most-weighted classes: {names}')

        use_ema_this_epoch = bool(ema is not None and ep >= args.ema_warmup_epochs)
        if use_ema_this_epoch:
            ema.apply_shadow()

        va_loss, va_acc, va5 = validate(model, val_loader, criterion, device)

        if use_ema_this_epoch:
            ema.restore()

        scheduler.step()
        cur_lr = scheduler.get_last_lr()[0]

        logger.info(
            f'Ep{ep:3d}/{args.epochs}  lr={cur_lr:.6f} | '
            f'tr {tr_loss:.4f}/{tr_acc:.2f}% | '
            f'va {va_loss:.4f}/{va_acc:.2f}% top5={va5:.2f}%  '
            f'[{time.time()-t0:.0f}s]')

        for k, v in zip(['train_loss', 'train_acc', 'val_loss', 'val_acc'],
                        [tr_loss, tr_acc, va_loss, va_acc]):
            history[k].append(round(v, 4))

        if va_acc > best_acc:
            best_acc, best_ep, no_imp = va_acc, ep, 0
            checkpoint_state = (
                {k: v.detach().cpu() for k, v in ema.shadow.items()}
                if ema is not None else model.state_dict()
            )
            torch.save(dict(epoch=ep,
                            model_state=checkpoint_state,
                            val_acc=va_acc, config=config,
                            ema_state=(ema.state_dict() if ema is not None else None),
                            ),
                       save_dir / f'{config}_best.pt')
            logger.info(f'   [BEST] new best {best_acc:.2f}%  (epoch {best_ep})')
        else:
            no_imp += 1

        with open(save_dir / f'{config}_history.json', 'w') as f:
            json.dump(history, f, indent=2)

        # Full state after EVERY epoch, written to a temp file and renamed so
        # a power cut mid-write cannot leave a truncated checkpoint. A killed
        # run resumes from here (see --resume) instead of starting over; for a
        # multi-day ImageNet pretrain that is the difference between losing
        # one epoch and losing everything. Deleted once results.json exists.
        _last = dict(
            epoch=ep, config=config, model_state=model.state_dict(),
            optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict(),
            scaler_state=(scaler.state_dict() if scaler is not None else None),
            ema_shadow=({k: v.detach().cpu() for k, v in ema.shadow.items()}
                        if ema is not None else None),
            best_acc=best_acc, best_ep=best_ep, no_imp=no_imp, history=history)
        _tmp = save_dir / f'{config}_last.pt.tmp'
        torch.save(_last, _tmp)
        os.replace(_tmp, save_dir / f'{config}_last.pt')

        if no_imp >= args.patience:
            logger.info(f'  Early stop at epoch {ep}  '
                        f'(best {best_acc:.2f}% @ ep {best_ep})')
            break

    final_tta_acc = None
    if ema is not None:
        ema.apply_shadow()
        final_use_tta = not args.no_tta
        final_loss, final_tta_acc, final_top5 = validate(
            model, val_loader, criterion, device, use_tta=final_use_tta)
        logger.info(
            f'  Final EMA eval | loss={final_loss:.4f} '
            f'acc={final_tta_acc:.2f}% top5={final_top5:.2f}% '
            f'tta={final_use_tta}')

    # ── Reparameterize if applicable ──────────────────────────────────────────
    if hasattr(model, 'reparameterize'):
        model.reparameterize()
        # Save inference-ready checkpoint
        torch.save(dict(epoch=best_ep,
                        model_state=model.state_dict(),
                        val_acc=best_acc,
                        config=config,
                        reparameterized=True),
                   save_dir / f'{config}_best_fused.pt')
        logger.info(f'  Saved fused checkpoint → {config}_best_fused.pt')

    # ── Latency benchmark ─────────────────────────────────────────────────────
    model.eval()
    dummy = torch.randn(1, 3, args.img_size, args.img_size).to(device)
    with torch.no_grad():
        for _ in range(5): model(dummy)
        t0 = time.perf_counter()
        for _ in range(100): model(dummy)
    inf_ms = (time.perf_counter() - t0) / 100 * 1000

    return dict(
        config       = config,
        description  = CONFIG_DESC[config],
        # PRIMARY metric: best-epoch top-1, no TTA. Comparable across configs.
        best_val_acc = round(best_acc, 2),
        # Secondary, EMA-only: final-weights top-1 with TTA. Never mix with the
        # primary metric (the old code took max() of the two, which is invalid).
        final_tta_acc= (round(final_tta_acc, 2)
                        if final_tta_acc is not None else None),
        ema_best_val_acc = round(best_acc, 2),
        best_epoch   = best_ep,
        seed         = args.seed,
        img_size     = args.img_size,
        train_ratio  = args.train_ratio,
        ema_used     = bool(ema is not None),
        params_M     = round(total / 1e6, 4),
        size_MB      = round(total * 4 / 1024**2, 2),
        inf_ms       = round(inf_ms, 2),
        fps          = round(1000 / inf_ms, 1),
    )


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description='RTD-Net progressive architecture ablation trainer')
    p.add_argument('--data',            default='data/aid',
                   help='Path to dataset root (ImageFolder structure)')
    p.add_argument('--dataset',         default='aid',
                   choices=['aid', 'nwpu', 'imagenet'])
    p.add_argument('--num_classes',     type=int,   default=None,
                   help='Override class count (auto-detected if omitted)')
    p.add_argument('--train_ratio',     type=float, default=0.5,
                   help='Train split fraction. 0.5 = 50/50, 0.8 = 80/20')
    p.add_argument('--img_size',        type=int,   default=640)
    p.add_argument('--base_ch',         type=int,   default=32)
    p.add_argument('--num_heads',       type=int,   default=4)
    p.add_argument('--C',               type=int,   default=16)
    p.add_argument('--dropout',         type=float, default=0.3)
    p.add_argument('--epochs',          type=int,   default=400)
    p.add_argument('--batch_size',      type=int,   default=64)
    p.add_argument('--lr',              type=float, default=0.01)
    p.add_argument('--min_lr',          type=float, default=1e-6)
    p.add_argument('--warmup_epochs',   type=int,   default=5)
    p.add_argument('--momentum',        type=float, default=0.937)
    p.add_argument('--weight_decay',    type=float, default=0.0005)
    p.add_argument('--label_smoothing', type=float, default=0.05)
    p.add_argument('--clip_grad',       type=float, default=10.0,
                   help='Max gradient norm (default 10, the value every '
                        'result so far used)')
    p.add_argument('--mixup_prob',      type=float, default=0.5,
                   help='Per-batch probability of mixup (default 0.5, the '
                        'value every result so far was trained with)')
    p.add_argument('--cutmix_prob',     type=float, default=0.5,
                   help='Per-batch probability of cutmix (default 0.5)')
    p.add_argument('--patience',        type=int,   default=80)
    p.add_argument('--ema_decay',       type=float, default=0.999)
    p.add_argument('--ema_warmup_epochs', type=int, default=30)
    p.add_argument('--no_tta',          action='store_true')
    p.add_argument('--branch_drop', type=float, default=0.0,
                   help='exp10 only: BS-LEM branch drop probability. Masks '
                        'whole block-diagonal LEM paths during training; '
                        'inactive at eval, so inference cost and parameter '
                        'count are unchanged. 0.0 == plain RepLEM.')
    p.add_argument('--asmp', choices=['32', '32+16'], default=None,
                   help="exp12 only: where to attach ASMP. '32' reads the aph "
                        "output (/32); '32+16' adds a second head on the lem3 "
                        "output (/16, 4x the positions so less noisy second "
                        "moments). Omit for plain exp8.")
    p.add_argument('--asmp_dim', type=int, default=128,
                   help='exp12 only: ASMP projection width per attachment '
                        'point. The moments themselves are parameter-free.')
    p.add_argument('--distill_teacher', type=str, default='',
                   help="exp13: frozen teacher, e.g. resnet50 / rsp_resnet50 / "
                        "swin_t. Empty disables distillation entirely.")
    p.add_argument('--distill_teacher_ckpt', type=str, default='',
                   help='Fine-tuned teacher checkpoint. Required in practice: '
                        'the teacher needs a head over the target label space.')
    p.add_argument('--distill_alpha', type=float, default=0.7,
                   help='Weight on the KD term; 1-alpha goes to cross-entropy.')
    p.add_argument('--distill_T', type=float, default=4.0,
                   help='Distillation temperature.')
    p.add_argument('--ctkd_lambda', type=float, default=0.0,
                   help='Confusion targeting strength. 0 == uniform KD '
                        'EXACTLY (verified bitwise in distill.py). Weights are '
                        'renormalised to mean 1, so this moves KD weight '
                        'between classes without changing the total.')
    p.add_argument('--ema', choices=['on', 'off', 'legacy'],
                   default='legacy',
                   help="EMA policy. 'legacy' = EMA for exp7 only, which "
                        "reproduces the earlier runs. Use 'on' or 'off' to "
                        "apply it uniformly -- required for any fair "
                        "cross-config comparison.")
    p.add_argument('--configs',         nargs='+',  default=['exp3'],
                   choices=ALL_CONFIGS,
                   help='Which experiments to run. Default: exp3 only')
    p.add_argument('--num_workers',     type=int,   default=4)
    p.add_argument('--seed',            type=int,   default=42)
    p.add_argument('--save_dir',        default='runs/progressive')
    p.add_argument('--no_amp',          action='store_true',
                   help='Disable automatic mixed precision')
    p.add_argument('--resume', type=str, default='',
               help='Checkpoint to resume from. A <config>_last.pt (written '
                    'every epoch) restores the optimiser, LR schedule, loss '
                    'scale, history and best-so-far and continues IN THAT '
                    "RUN'S FOLDER; a <config>_best.pt restores weights only.")
    p.add_argument('--init_weights', type=str, default='',
                   help='Checkpoint to initialise from (transfer learning). '
                        'Loads name+shape-matching tensors except the fc head, '
                        'so the source task may have a different class count. '
                        'Unlike --resume this does not restore epoch/optimiser.')
    args = p.parse_args()
    global CLIP_GRAD
    CLIP_GRAD = args.clip_grad

    if args.resume and os.path.isfile(args.resume):
        # Continue in the run's own folder, so best.pt, history and
        # results.json stay together instead of being split across two runs.
        save_dir = Path(args.resume).resolve().parent
    else:
        save_dir = (Path(args.save_dir) /
                    f"{args.dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    save_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(save_dir)

    logger.info('=' * 72)
    logger.info('  RTD-Net Progressive Ablation Trainer')
    logger.info(f'  Configs      : {args.configs}')
    logger.info(f'  Train ratio  : {args.train_ratio}')
    logger.info(f'  Label smooth : {args.label_smoothing}')
    logger.info(f'  Epochs       : {args.epochs}  patience={args.patience}')
    logger.info(f'  Img size     : {args.img_size}')
    logger.info('=' * 72)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'  Device : {device}')

    if not os.path.isdir(args.data):
        logger.error(f'Dataset directory not found: {args.data}')
        sys.exit(1)

    # ImageNet arrives as parquet shards rather than an ImageFolder tree --
    # 1.28 M loose JPEGs would be unusable on NTFS -- so detect that layout and
    # route to the parquet reader. It uses the dataset's own train/val split,
    # so --train_ratio does not apply and is ignored with a warning rather than
    # silently doing something different from what the command line says.
    import glob as _glob
    parquet_root = bool(_glob.glob(os.path.join(args.data, 'train-*.parquet')))

    if parquet_root:
        from imagenet_parquet import get_dataloaders_parquet
        num_classes = args.num_classes or 1000
        logger.info(f'  Classes : {num_classes}  (parquet shards)')
        if abs(args.train_ratio - 0.5) > 1e-9:
            logger.warning(f'  --train_ratio {args.train_ratio} ignored: '
                           f'parquet datasets carry their own train/val split')
        collator = MixupCutMixCollator(
            mixup_alpha=0.4, cutmix_alpha=1.0, cutmix_prob=args.cutmix_prob,
            mixup_prob=args.mixup_prob, num_classes=num_classes)
        train_loader, val_loader, _sampler = get_dataloaders_parquet(
            root=args.data, image_size=args.img_size,
            batch_size=args.batch_size, num_workers=args.num_workers,
            seed=args.seed, collator=collator)
        class_names = [str(i) for i in range(num_classes)]
    else:
        tmp_ds      = datasets.ImageFolder(args.data)
        num_classes = args.num_classes or len(tmp_ds.classes)
        del tmp_ds
        logger.info(f'  Classes : {num_classes}')

        train_loader, val_loader, class_names = get_dataloaders_strong(
            root=args.data, train_ratio=args.train_ratio,
            image_size=args.img_size, batch_size=args.batch_size,
            num_workers=args.num_workers, seed=args.seed,
            num_classes=num_classes,
            mixup_prob=args.mixup_prob, cutmix_prob=args.cutmix_prob)

    logger.info(f'  Train batches : {len(train_loader)}')
    logger.info(f'  Val   batches : {len(val_loader)}')

    results = []
    for config in args.configs:
        r = run_experiment(config, args, train_loader, val_loader,
                           num_classes, save_dir, logger, device, class_names)
        results.append(r)

    # ── Summary table ─────────────────────────────────────────────────────────
    logger.info('\n' + '=' * 72)
    logger.info('  RESULTS')
    logger.info('=' * 72)
    logger.info(f"  {'Config':<12} {'Acc%':>7} {'DeltaAcc':>7} "
                f"{'Params(M)':>10} {'MB':>6} {'InfMS':>7} {'FPS':>6}")
    logger.info('-' * 72)

    baseline_acc = next(
        (r['best_val_acc'] for r in results if r['config'] == 'baseline'),
        None)

    for r in results:
        delta  = ((r['best_val_acc'] - baseline_acc)
                  if baseline_acc is not None else 0.0)
        marker = ('   [TOP]' if r['best_val_acc'] ==
                  max(x['best_val_acc'] for x in results) else '')
        logger.info(
            f"  {r['config']:<12} {r['best_val_acc']:>7.2f} "
            f"{delta:>+7.2f} {r['params_M']:>10.4f} "
            f"{r['size_MB']:>6.2f} {r['inf_ms']:>7.2f} "
            f"{r['fps']:>6.1f}{marker}")

    logger.info('=' * 72)

    summary = dict(results=results, settings=vars(args))
    with open(save_dir / 'results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f'  Saved -> {save_dir / "results.json"}')
    # the run is complete; its resume checkpoint has done its job
    for f in save_dir.glob('*_last.pt*'):
        f.unlink(missing_ok=True)


if __name__ == '__main__':
    main()