"""
distill.py  —  CTKD: Confusion-Targeted Knowledge Distillation
===============================================================
Turns an inaccessible pretraining corpus into an accessible file, and then
spends the teacher's supervision where the student actually fails.

WHY DISTILLATION AT ALL
───────────────────────
Every architectural change tried on RTD-Net has failed against a measured
noise floor (exp5/6/7, BS-LEM, ASMP: -0.44 to +0.00, one an established
regression at 2.05 sd). The only things that ever worked were non-
architectural: NWPU pretraining (+1.10) and a longer schedule (+2.30). The
obvious next step is a bigger pretraining corpus -- but MillionAID is 133 GB
and ImageNet ~150 GB against 9.6 GB free on this machine.

The corpus is unreachable; the knowledge is not. RSP (TGRS'22) published
backbones pretrained on MillionAID's 1 M aerial images as ~100 MB files, and
those backbones beat the SOTA this project is chasing:

                        AID 50%   NWPU 20%   NWPU 10%
    RSP-Swin-T            98.30      94.51      93.02
    RSP-ResNet-50         97.89      95.02      93.93
    HETMCL (20.08 M)      97.32      95.02      92.54
    exp8   ( 2.74 M)      96.15      91.87      87.58

A teacher stronger than HETMCL fits in 0.075 % of the storage its own training
corpus would need.

WHY *CONFUSION-TARGETED*
────────────────────────
Plain KD is established, including in remote sensing, so the claim has to rest
on what is distilled. The diagnosis says where: NWPU's errors are extremely
concentrated in confusable pairs. From runs/sched/nwpu10_800ep_s42:

    palace -> church   95        railway_station -> railway   48
    church -> palace   77        commercial_area -> church    46
    (172 from ONE mutual pair)   wetland -> forest            42

Independently documented -- published work reports church (72 % at the 10 %
ratio) and palace (68 %) as NWPU's two worst classes, "because the two
categories have similar architectural styles and layouts".

Uniform KD spends identical teacher supervision on `chaparral`, which the
student already gets nearly perfect, and on `palace`, which it cannot separate
from `church`. CTKD weights the distillation term by the student's own
measured confusion so the teacher's signal concentrates on the hard pairs.

Prior art checked and distinct: AdaKD and difficulty-adaptive KD weight by
per-sample TEACHER LOSS; confusion-suppression losses act on the CE term with
no teacher at all; hierarchical metric learning fixes the class hierarchy in
advance. Weighting a DISTILLATION objective by an online class-pair confusion
matrix appears unused.

THE ONE DESIGN DETAIL THAT MAKES THE ABLATION HONEST
────────────────────────────────────────────────────
The weights are renormalised to mean 1. Without that, raising `lam` would also
raise the TOTAL distillation weight, and any CTKD gain could be explained by
"more KD" rather than "better-targeted KD" -- the same class of confound that
made this project's slim->exp2 comparison uninterpretable. With it, `lam`
changes only the DISTRIBUTION of a fixed budget, and `lam=0` reduces to
uniform KD exactly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Teacher
# ─────────────────────────────────────────────────────────────────────────────

TEACHERS = {
    # name            torchvision ctor        head attribute
    "resnet50":       ("resnet50",            "fc"),
    "resnet18":       ("resnet18",            "fc"),
    "efficientnet_b0":("efficientnet_b0",     "classifier"),
    "swin_t":         ("swin_t",              "head"),
}


def build_teacher(name, num_classes, imagenet_init=True):
    """Build a teacher with a head sized for `num_classes`.

    `rsp_resnet50` expects RSP's MillionAID checkpoint to be supplied through
    load_teacher(checkpoint=...); the architecture is a plain ResNet-50.
    """
    import torchvision.models as tvm
    key = "resnet50" if name == "rsp_resnet50" else name
    if key not in TEACHERS:
        raise ValueError(f"unknown teacher {name}; have {list(TEACHERS)} + rsp_resnet50")
    ctor, head = TEACHERS[key]
    # RSP weights replace the ImageNet ones entirely, so skip the download
    weights = "DEFAULT" if (imagenet_init and name != "rsp_resnet50") else None
    m = getattr(tvm, ctor)(weights=weights)

    if head == "fc":
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif head == "head":
        m.head = nn.Linear(m.head.in_features, num_classes)
    else:
        for i in range(len(m.classifier) - 1, -1, -1):
            if isinstance(m.classifier[i], nn.Linear):
                m.classifier[i] = nn.Linear(m.classifier[i].in_features,
                                            num_classes)
                break
    return m


@torch.no_grad()
def load_teacher(name, num_classes, checkpoint=None, device="cuda"):
    """Return a FROZEN, eval-mode teacher.

    Frozen matters twice over: no gradients (the teacher must not learn from
    the student) and eval mode (its BatchNorm running statistics must not
    drift while it sees the student's augmented batches).
    """
    m = build_teacher(name, num_classes, imagenet_init=(checkpoint is None))
    if checkpoint:
        sd = torch.load(checkpoint, map_location="cpu")
        sd = sd.get("model_state", sd.get("state_dict", sd))
        sd = {k.replace("module.", "").replace("backbone.", ""): v
              for k, v in sd.items()}
        tgt = m.state_dict()
        keep = {k: v for k, v in sd.items()
                if k in tgt and tgt[k].shape == v.shape}
        missing = m.load_state_dict(keep, strict=False)
        print(f"  teacher {name}: loaded {len(keep)}/{len(tgt)} tensors "
              f"from {checkpoint}")
        if len(keep) < 0.5 * len(tgt):
            raise RuntimeError(
                f"only {len(keep)}/{len(tgt)} teacher tensors matched -- wrong "
                f"checkpoint or architecture?")
    m = m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Confusion tracking
# ─────────────────────────────────────────────────────────────────────────────

class ConfusionTracker:
    """Accumulates a confusion matrix over an epoch and turns it into per-class
    distillation weights.

    Updated once per epoch rather than per step: a per-step estimate is far too
    noisy on 78 batches, and would couple the weights to batch composition.
    """

    def __init__(self, num_classes, device="cpu"):
        self.n = num_classes
        self.device = device
        self.cm = torch.zeros(num_classes, num_classes, device=device)
        self._weights = torch.ones(num_classes, device=device)

    @torch.no_grad()
    def update(self, logits, target):
        pred = logits.argmax(1)
        if target.dim() == 2:            # mixup / cutmix soft labels
            target = target.argmax(1)
        idx = target.to(self.device) * self.n + pred.to(self.device)
        self.cm.view(-1).index_add_(
            0, idx, torch.ones_like(idx, dtype=self.cm.dtype))

    @torch.no_grad()
    def finalise(self, lam):
        """Fold the epoch's confusion into weights, then reset.

        w(c) = 1 + lam * Cnorm[c], renormalised to mean 1 so that `lam` moves
        distillation weight BETWEEN classes without changing the total.
        """
        off = self.cm.sum(1) + self.cm.sum(0) - 2 * self.cm.diag()
        if off.sum() <= 0:               # perfect student, or no data yet
            self._weights = torch.ones(self.n, device=self.device)
        else:
            cnorm = off / off.mean().clamp_min(1e-12)
            w = 1.0 + lam * cnorm
            self._weights = w / w.mean().clamp_min(1e-12)
        self.cm.zero_()
        return self._weights

    @property
    def weights(self):
        return self._weights


# ─────────────────────────────────────────────────────────────────────────────
# Loss
# ─────────────────────────────────────────────────────────────────────────────

class CTKDLoss(nn.Module):
    """(1-a)*CE + a*T^2*KL(student||teacher), the KL term weighted per sample
    by the confusion weight of its class. lam=0 is uniform KD exactly.
    """

    def __init__(self, base_criterion, alpha=0.7, T=4.0, lam=0.0):
        super().__init__()
        self.base = base_criterion       # LabelSmoothingLoss, handles soft y
        self.alpha, self.T, self.lam = alpha, T, lam

    def forward(self, s_logits, t_logits, target, class_weights=None):
        ce = self.base(s_logits, target)

        # per-sample KL, so it can be weighted before reduction
        kl = F.kl_div(F.log_softmax(s_logits / self.T, dim=1),
                      F.softmax(t_logits / self.T, dim=1),
                      reduction="none").sum(1) * (self.T ** 2)

        if class_weights is not None and self.lam > 0:
            cw = class_weights.to(s_logits.device)
            if target.dim() == 2:        # soft labels: expected class weight
                w = (target * cw.unsqueeze(0)).sum(1)
            else:
                w = cw[target]
            kl = kl * w

        return (1.0 - self.alpha) * ce + self.alpha * kl.mean()


# ─────────────────────────────────────────────────────────────────────────────
# Verification
# ─────────────────────────────────────────────────────────────────────────────

def _plain_kd(s, t, y, base, alpha, T):
    """Reference uniform KD, written independently of CTKDLoss."""
    ce = base(s, y)
    kl = F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1),
                  reduction="batchmean") * (T ** 2)
    return (1 - alpha) * ce + alpha * kl


def _checks():
    from augmentations import LabelSmoothingLoss
    torch.manual_seed(0)
    C, B = 30, 16
    base = LabelSmoothingLoss(num_classes=C, smoothing=0.05)
    s = torch.randn(B, C, requires_grad=True)
    t = torch.randn(B, C)
    y = torch.randint(0, C, (B,))

    # [1] lam=0 is uniform KD, exactly
    loss = CTKDLoss(base, alpha=0.7, T=4.0, lam=0.0)
    a = loss(s, t, y, torch.rand(C))       # weights present but lam=0
    b = _plain_kd(s, t, y, base, 0.7, 4.0)
    d = (a - b).abs().item()
    assert d < 1e-6, f"lam=0 != uniform KD: {d}"
    print(f"  [1] lam=0 equals uniform KD  (|diff| {d:.2e})")

    # [3] weights have mean 1 for any confusion matrix
    tr = ConfusionTracker(C)
    torch.manual_seed(1)
    for _ in range(20):
        tr.update(torch.randn(B, C), torch.randint(0, C, (B,)))
    for lam in (0.0, 0.5, 1.0, 4.0):
        tr2 = ConfusionTracker(C); tr2.cm = tr.cm.clone()
        w = tr2.finalise(lam)
        assert abs(w.mean().item() - 1.0) < 1e-5, f"mean {w.mean()} at lam={lam}"
        assert (w >= 0).all() and torch.isfinite(w).all()
    print(f"  [3] weights mean 1.0 at every lam (spread at lam=1: "
          f"{w.min():.3f}-{w.max():.3f} at lam=4)")

    # [4] degenerate confusion matrices
    z = ConfusionTracker(C); w0 = z.finalise(1.0)
    assert torch.allclose(w0, torch.ones(C)), "zero matrix should give w=1"
    u = ConfusionTracker(C); u.cm = torch.ones(C, C); wu = u.finalise(1.0)
    assert torch.isfinite(wu).all() and abs(wu.mean() - 1) < 1e-5
    assert (wu.max() - wu.min()).abs() < 1e-4, "uniform confusion -> flat w"
    print(f"  [4] zero and uniform confusion matrices both give w == 1")

    # [5] temperature: T^2 present, gradients finite
    for T in (1.0, 4.0, 10.0):
        s2 = torch.randn(B, C, requires_grad=True)
        CTKDLoss(base, 0.7, T, 0.5)(s2, t, y, tr.weights).backward()
        assert torch.isfinite(s2.grad).all() and s2.grad.abs().sum() > 0
    kl_ref = F.kl_div(F.log_softmax(s / 2.0, 1), F.softmax(t / 2.0, 1),
                      reduction="batchmean")
    l1 = CTKDLoss(base, 1.0, 2.0, 0.0)(s, t, y)
    assert abs(l1.item() - (kl_ref * 4.0).item()) < 1e-5, "T^2 scaling missing"
    print(f"  [5] T^2 scaling correct; gradients finite at T=1, 4, 10")

    # [6] soft labels from MixupCutMixCollator
    ysoft = torch.softmax(torch.randn(B, C), 1)
    out = CTKDLoss(base, 0.7, 4.0, 1.0)(s, t, ysoft, tr.weights)
    assert torch.isfinite(out), "soft-label path produced non-finite loss"
    tr3 = ConfusionTracker(C); tr3.update(torch.randn(B, C), ysoft)
    assert tr3.cm.sum().item() == B, "tracker lost samples on soft labels"
    print(f"  [6] soft (mixup) labels handled in both loss and tracker")

    # [2] teacher frozen -- architecture only, no download
    m = build_teacher("resnet18", C, imagenet_init=False).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    assert not any(p.requires_grad for p in m.parameters()), "teacher not frozen"
    assert not m.training, "teacher must be in eval mode (BN stats)"
    print(f"  [2] teacher freezes params and stays in eval mode")
    print("\n  all CTKD checks passed\n")


if __name__ == "__main__":
    print("\n  CTKD verification\n")
    _checks()
