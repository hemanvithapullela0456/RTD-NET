"""
rtdnet_v8.py  —  RTD-Net V8
===========================
A restructuring of V3/exp4, not an extension of it. V5-V7 added modules and
gained nothing (6-run seed matrix: exp7 - exp4 = -0.05, pooled sd 0.17), so V8
does the opposite: it removes parameters from two modules that were wasting
them and reinvests the budget in the backbone.

WHERE exp4's 5.004 M ACTUALLY WENT
──────────────────────────────────
    backbone (conv1-5, lem1-3)     647 K   12.9%   <- the feature extractor
    ectb1 + ectb2                1,058 K   21.2%
    sppf   (LiteASPP)            1,575 K   31.5%   <- 2 dense dilated 3x3
    lateral                        132 K    2.6%
    aph                            265 K    5.3%
    pool   (TwoScalePool)        1,311 K   26.2%   <- ONE Linear(2560, 512)
    fc                              15 K    0.3%

57.7 % of the model sits in `sppf` + `pool`. For a paper about feature
extraction, the actual feature extractor is 12.9 % of the parameters.

THE THREE CHANGES
─────────────────
 A. Dilations matched to the feature map (accuracy fix, zero param cost).
    LiteASPP uses dilations 2 and 4. At 640 px the /32 map is 20x20 and both
    fit. At 224 px it is 7x7, and a 3x3 kernel at dilation 4 spans 9 px --
    wider than the map, so for EVERY position at least one tap reads zero
    padding. That branch degenerates to a 1x1 conv plus padding noise.
    V8 caps dilation at (feat_hw - 1) // 2, giving (2, 3) at 224 px and
    leaving (2, 4) untouched at 640 px. This is a plain bug at 224 px and is
    likely part of the -0.42 that exp4 lost going from 640 px to 224 px.

 B. Depthwise-separable dilated branches (-1.04 M).
    The two dense dilated 3x3 convs (512->128) cost 590 K each. DW 3x3 + PW
    1x1 costs 70 K each for the same receptive field. The repo already
    validated this trick: `ablation_slim` change1 replaced conv5 with
    DSConvBNSiLU and LOST nothing (95.25 vs 95.55 baseline, inside noise).

 C. Cheap multi-scale head (-1.23 M).
    TwoScalePool is `Linear(in_ch * 5, in_ch)` = Linear(2560, 512) = 1.31 M,
    26 % of the model, applied to a pooled vector. V8 keeps the two-scale idea
    -- 1x1 global + 2x2 cells, which carries the coarse spatial layout that
    separates e.g. Bridge from River -- but projects the four cells with ONE
    shared Linear(512, 128) and concatenates. 66 K instead of 1.31 M.
    Pooling is GeM (learnable exponent) rather than plain average.

NET: ~2.73 M at base_ch=32, down from 5.004 M, with no capacity removed from
anywhere that learns representations.

TWO CONFIGURATIONS
──────────────────
    exp8  base_ch=32  ~2.7 M   Does the restructuring hold accuracy at half
                               the size? If yes, that alone beats exp4 as a
                               result for an efficiency paper.
    exp9  base_ch=44  ~5.1 M   Reinvests the savings by widening the whole
                               network back to exp4's budget. Against exp4 at
                               matched parameters this asks the real question:
                               is capacity worth more in the backbone than in
                               the head?

Either outcome is publishable. exp8 matching exp4 is an efficiency result;
exp9 beating exp4 is an accuracy result; both failing is evidence that AID
50/50 from scratch is saturated near 95 %, which is worth knowing before any
more architecture work.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Shared blocks are imported, not copied, so the only difference between V8 and
# exp4 is what is written in this file.
from rtdnet_v3 import (ConvBNSiLU, DSConvBNSiLU, RepLEM, ECTBPlus,
                       LateralFusion, APH)


# ─────────────────────────────────────────────────────────────────────────────
# A + B — LiteASPP with size-aware dilations and depthwise-separable branches
# ─────────────────────────────────────────────────────────────────────────────

class LiteASPPv2(nn.Module):
    def __init__(self, in_ch, out_ch, feat_hw: int = 7, ds: bool = True):
        super().__init__()
        mid = max(in_ch // 4, 1)

        # A 3x3 kernel at dilation d spans 2d+1 px. Anything wider than the
        # feature map reads zero padding at every position, so cap it.
        max_d = max(1, (feat_hw - 1) // 2)
        self.dilations = (min(2, max_d), min(4, max_d))

        def branch(d):
            if not ds:
                return nn.Sequential(
                    nn.Conv2d(in_ch, mid, 3, padding=d, dilation=d, bias=False),
                    nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
            return nn.Sequential(
                nn.Conv2d(in_ch, in_ch, 3, padding=d, dilation=d,
                          groups=in_ch, bias=False),          # depthwise
                nn.BatchNorm2d(in_ch), nn.SiLU(inplace=True),
                nn.Conv2d(in_ch, mid, 1, bias=False),         # pointwise
                nn.BatchNorm2d(mid), nn.SiLU(inplace=True))

        self.b0  = ConvBNSiLU(in_ch, mid, 1)
        self.b1  = branch(self.dilations[0])
        self.b2  = branch(self.dilations[1])
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.proj = ConvBNSiLU(mid * 4, out_ch, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        g = F.interpolate(self.gap(x), size=(h, w),
                          mode='bilinear', align_corners=False)
        return self.proj(torch.cat([self.b0(x), self.b1(x),
                                    self.b2(x), g], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# C — two-scale GeM head with a shared cell projection
# ─────────────────────────────────────────────────────────────────────────────

def _gem(x, out_hw, p, eps: float = 1e-6):
    # Numerically safe GeM. The textbook form mean(clamp(x,eps)^p)^(1/p) has an
    # infinite gradient wherever the mean underflows to 0 (d/dy y^(1/p) at 0),
    # which happens for any all-inactive cell once p grows: eps^p is ~1e-44 at
    # p = 7.4. With the learnable p drifting to 7.4 during the ImageNet
    # pretrain, EVERY fine-tune step produced non-finite gradients and the AMP
    # scaler silently skipped all of them (loss stuck at ln(30)). Computing in
    # float32, keeping p in [1, 6] and flooring the mean before the root keeps
    # the forward value identical wherever it was well-defined.
    pc = p.float().clamp(1.0, 6.0) if torch.is_tensor(p) else min(max(p, 1.0), 6.0)
    y  = F.adaptive_avg_pool2d(x.float().clamp(min=eps).pow(pc), out_hw)
    return y.clamp(min=eps ** 6.0).pow(1.0 / pc).to(x.dtype)


class CheapTwoScalePool(nn.Module):
    """1x1 global GeM + 2x2 GeM cells sharing one Linear(in_ch, cell_dim).

    Replaces Linear(in_ch * 5, in_ch): 66 K instead of 1.31 M at in_ch=512.
    """

    def __init__(self, in_ch, cell_dim=128, p_init=3.0):
        super().__init__()
        self.p         = nn.Parameter(torch.ones(1) * p_init)
        self.cell_proj = nn.Linear(in_ch, cell_dim)
        self.out_dim   = in_ch + 4 * cell_dim

    def forward(self, x):
        b = x.size(0)
        g1    = _gem(x, 1, self.p).flatten(1)                    # (B, C)
        cells = _gem(x, 2, self.p).flatten(2).transpose(1, 2)    # (B, 4, C)
        c     = self.cell_proj(cells).reshape(b, -1)             # (B, 4*cell_dim)
        return torch.cat([g1, c], dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# RTD-Net V8
# ─────────────────────────────────────────────────────────────────────────────

class RTDNetV8(nn.Module):
    """
    Forward is structurally identical to V3/exp4:
        conv1 conv2 lem1 conv3 lem2 conv4 lem3 conv5
          -> ectb1 -> ectb2 -> sppf -> lateral -> aph -> pool -> fc

    Only sppf and pool are re-implemented, plus the base_ch knob.
    """

    def __init__(self, num_classes=30, base_ch=32, num_heads=4, C=16,
                 dropout=0.3, feat_hw=7, cell_dim=128, ds_aspp=True,
                 branch_drop=0.0, asmp=None, asmp_dim=128, last_stride=2):
        super().__init__()
        b = base_ch

        # last_stride=1 keeps the head at /16 (14x14 at 224 px) instead of /32
        # (7x7). Stride is not a parameter, so the parameter count and every
        # tensor SHAPE are unchanged -- exp8 checkpoints load into this variant
        # untouched, and the comparison is purely about where the computation
        # happens.
        #
        # Why: two ECTB blocks, 38.6 % of the model, currently attend over 49
        # tokens. At /16 the same weights cover 196. The measured hint is
        # ASMP's own ablation -- /32+16 scored 96.00 against /32-only's 95.78,
        # +0.22 purely from adding 14x14 positions, in this exact pretrained
        # regime. The error structure agrees: palace<->church (172 errors on
        # NWPU) separates on local structure, which a /32 collapse destroys.
        # Cost is 0.358 -> 0.641 GFLOPs and +15 % CPU latency; still far under
        # LGLMNet's 1.08 at a comparable size.
        assert last_stride in (1, 2), f"bad last_stride: {last_stride}"
        self.last_stride = last_stride
        if last_stride == 1:
            feat_hw = feat_hw * 2      # the head now sees twice the map

        # branch_drop > 0 swaps in BS-LEM (branch-level stochastic masking over
        # the C block-diagonal paths; see gelem.py). At 0 this is RepLEM
        # verbatim, so exp8 stays bit-reproducible and its 95.05 +/- 0.17
        # result remains the p=0 control.
        self.branch_drop = branch_drop
        if branch_drop > 0:
            from gelem import BSRepLEM

            def lem(ci, co):
                return BSRepLEM(ci, co, C=C, branch_drop=branch_drop)
        else:
            def lem(ci, co):
                return RepLEM(ci, co, C=C)

        self.conv1 = ConvBNSiLU(3,   b,    3, stride=2)
        self.conv2 = ConvBNSiLU(b,   b*2,  3, stride=2)
        self.lem1  = lem(b*2, b*2)
        self.conv3 = ConvBNSiLU(b*2, b*4,  3, stride=2)
        self.lem2  = lem(b*4, b*4)
        self.conv4 = ConvBNSiLU(b*4, b*8,  3, stride=2)
        self.lem3  = lem(b*8, b*8)
        self.conv5 = DSConvBNSiLU(b*8, b*16, stride=last_stride)

        ectb_ch    = b * 16
        safe_heads = num_heads
        while ectb_ch // 2 % safe_heads != 0:
            safe_heads = max(1, safe_heads // 2)

        self.ectb1 = ECTBPlus(ectb_ch, ectb_ch, num_heads=safe_heads)
        self.ectb2 = ECTBPlus(ectb_ch, ectb_ch, num_heads=safe_heads)

        self.sppf    = LiteASPPv2(b*16, b*16, feat_hw=feat_hw, ds=ds_aspp)
        self.lateral = LateralFusion(b*8, b*16)
        self.aph     = APH(b*16, b*16)
        self.pool    = CheapTwoScalePool(b*16, cell_dim=cell_dim)

        # ASMP: keeps the rotation-invariant spatial geometry that pooling
        # otherwise destroys. None == exp8 byte-for-byte, so the existing
        # 96.15 +/- 0.31 stays the control.
        assert asmp in (None, '32', '32+16'), f"bad asmp: {asmp}"
        self.asmp = asmp
        self.asmp32 = self.asmp16 = None
        head_dim = self.pool.out_dim
        if asmp is not None:
            from asmp import ASMPool
            # reads the aph output: /32, b*16 channels
            self.asmp32 = ASMPool(b*16, out_dim=asmp_dim, feat_hw=feat_hw)
            head_dim += asmp_dim
            if asmp == '32+16':
                # reads the lem3 output: /16, b*8 channels. 4x the positions,
                # so far less noisy second moments -- and it is the tensor the
                # lateral skip already carries, so no extra forward cost.
                self.asmp16 = ASMPool(b*8, out_dim=asmp_dim,
                                      feat_hw=max(1, feat_hw * 2))
                head_dim += asmp_dim

        self.drop    = nn.Dropout(dropout)
        self.fc      = nn.Linear(head_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.lem1(x)
        x = self.conv3(x)
        x = self.lem2(x)
        x = self.conv4(x)
        skip = self.lem3(x)          # /16, b*8 ch
        x = self.conv5(skip)         # /32, b*16 ch
        x = self.ectb1(x)
        x = self.ectb2(x)
        x = self.sppf(x)
        x = self.lateral(skip, x)
        feat32 = self.aph(x)         # /32 map, kept rather than consumed
        v = self.pool(feat32)
        if self.asmp32 is not None:
            v = torch.cat([v, self.asmp32(feat32)], dim=1)
        if self.asmp16 is not None:
            v = torch.cat([v, self.asmp16(skip)], dim=1)
        return self.fc(self.drop(v))

    def reparameterize(self):
        n = 0
        for m in self.modules():
            if hasattr(m, 'reparameterize') and m is not self:
                m.reparameterize()
                n += 1
        if n:
            print(f'Rep3x3 branches fused ({n} blocks).')


class RTDNetV8Plain(RTDNetV8):
    """exp8's backbone (conv1..conv5 with the RepLEMs) and nothing after it:
    global average pooling straight into the classifier.

    A diagnostic, not a candidate. Everything RTD-specific after the backbone
    (ECTB x2, LiteASPPv2, lateral fusion, APH, GeM two-scale pooling) is where
    both training instabilities showed up -- the GeM p drift that froze an
    AID fine-tune, and the /16 head that needed tighter clipping. If this
    learns ImageNet-100 as well as exp8 or better, that stack is not earning
    its ~1.5 M parameters and is the block to replace.
    """

    def __init__(self, num_classes=30, base_ch=32, dropout=0.3, **kw):
        super().__init__(num_classes=num_classes, base_ch=base_ch,
                         dropout=dropout, **kw)
        for name in ('ectb1', 'ectb2', 'sppf', 'lateral', 'aph', 'pool'):
            delattr(self, name)
        self.fc = nn.Linear(base_ch * 16, num_classes)
        nn.init.normal_(self.fc.weight, 0, 0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.lem1(x)
        x = self.conv3(x)
        x = self.lem2(x)
        x = self.conv4(x)
        x = self.lem3(x)
        x = self.conv5(x)
        return self.fc(self.drop(F.adaptive_avg_pool2d(x, 1).flatten(1)))


class RTDNetV8Deep(RTDNetV8):
    """exp8 with capacity moved from the /32 head into the backbone.

    The ImageNet-100 diagnosis (runs/in100, 60 epochs, one recipe):
        mnv2 x1.0    2.35 M   81.24
        exp8         2.81 M   77.18
        exp8_plain   0.70 M   70.16
    MobileNetV2 is 4 points ahead with fewer parameters, and it has a plain
    pooling head -- so a heavy head is not what it takes. exp8 puts 73 % of its
    parameters after conv5, on a 7x7 map, and has three backbone blocks in
    total (one RepLEM per stage); MobileNetV2 has seventeen. The hypothesis is
    that exp8 is too shallow where scene structure lives (/8, /16).

    Change: RepLEM depth 1-2-4 at /4, /8, /16 instead of 1-1-1, paid for by
    dropping the second ECTB. Every block type is exp8's own, so a gain is
    attributable to allocation alone.
    """

    def __init__(self, num_classes=30, base_ch=32, C=16, depths=(1, 2, 4), **kw):
        super().__init__(num_classes=num_classes, base_ch=base_ch, C=C, **kw)
        b = base_ch
        self.lem1 = nn.Sequential(*[RepLEM(b*2, b*2, C=C) for _ in range(depths[0])])
        self.lem2 = nn.Sequential(*[RepLEM(b*4, b*4, C=C) for _ in range(depths[1])])
        self.lem3 = nn.Sequential(*[RepLEM(b*8, b*8, C=C) for _ in range(depths[2])])
        self.ectb2 = nn.Identity()
        self._init_weights()


class MNv2RTDHead(RTDNetV8):
    """MobileNetV2 x1.0 features with exp8's head stack on top.

    The other half of the diagnosis: does RTD-Net's head (ECTB x2, LiteASPPv2,
    lateral fusion, APH, GeM two-scale pooling) add anything once the backbone
    is strong? Compared against plain mnv2 (81.24). If it adds clearly, the
    head is a contribution worth keeping and the backbone is what to replace;
    if not, the head is not earning its parameters on any backbone.

    Not size-matched (~4.4 M): it is a diagnostic. 1x1 adapters map
    MobileNetV2's /16 (96 ch) and /32 (320 ch) outputs to the widths the head
    expects (b*8, b*16); MobileNetV2's own 1280-ch final conv is dropped.
    """

    def __init__(self, num_classes=30, base_ch=32, **kw):
        super().__init__(num_classes=num_classes, base_ch=base_ch, **kw)
        from torchvision.models import mobilenet_v2
        feats = mobilenet_v2(weights=None, width_mult=1.0).features
        for name in ('conv1', 'conv2', 'lem1', 'conv3', 'lem2', 'conv4',
                     'lem3', 'conv5'):
            delattr(self, name)
        b = base_ch
        self.to16 = feats[:14]       # stride 16, 96 ch
        self.to32 = feats[14:18]     # stride 32, 320 ch
        self.adapt16 = ConvBNSiLU(96, b*8, 1)
        self.adapt32 = ConvBNSiLU(320, b*16, 1)
        self._init_weights()

    def forward(self, x):
        f16 = self.to16(x)
        skip = self.adapt16(f16)
        x = self.adapt32(self.to32(f16))
        x = self.ectb1(x)
        x = self.ectb2(x)
        x = self.sppf(x)
        x = self.lateral(skip, x)
        return self.fc(self.drop(self.pool(self.aph(x))))


if __name__ == '__main__':
    for res in (224, 640):
        for bc in (32, 44):
            m = RTDNetV8(num_classes=30, base_ch=bc, feat_hw=res // 32)
            n = sum(p.numel() for p in m.parameters())
            y = m(torch.randn(2, 3, res, res))
            print(f'  res {res}  base_ch {bc}  params {n:,} ({n/1e6:.3f} M)  '
                  f'dilations {m.sppf.dilations}  out {tuple(y.shape)}')
