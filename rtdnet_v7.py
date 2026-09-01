"""
rtdnet_v7.py  —  RTD-Net V7
============================
Builds directly on V6 (ECTBPlus + FourierGateBlock, 95.58% on AID 50/50).
Every change below is motivated by a specific deficiency in V6 that the
2025 SOTA literature identifies as a bottleneck on the path to 97 %+.

═══════════════════════════════════════════════════════════════════════════════
PAPER EVIDENCE SUMMARY (lightweight CNN models, AID 50 % split)
═══════════════════════════════════════════════════════════════════════════════

  HETMCL (Xu et al., Sensors 2025)        → 97.32 %  AID
    Key: Adjacent Layer Feature Fusion (AFFM) closes semantic gaps across
         ALL encoder stages by progressively fusing /8, /16, /32 features.
    Key: High-to-Low Frequency Token Mixer at high-res feature maps captures
         fine-texture frequency cues before downsampling destroys them.
    Key: Multi-Layer Context Alignment Attention (MCAA) integrates multi-stage
         features with contextual alignment.

  MambaOutRS-t (Cheon et al., arXiv 2025) → 95.99 %  AID
    Key: Fourier Filter Gate in frequency domain is the single most impactful
         component (ablation: without FGB → 93.19 %; with FGB → 95.99 %).

  ATMformer (Niu et al., Remote Sensing 2025) → 97.88 % AID  [ImageNet init]
    Key: Multi-scale token merging with grid prior for spatial coverage.
         (Pre-training dependent; not applicable here.)

  MDRCN (Nature Sci. Rep. 2024)
    Key: Multi-scale dense residual feature correlation — multiple skip levels
         improve scene discrimination when combined with attention.

  Diagnosis of V6 at 95.58 %:
    ① ONLY ONE skip (from /16). HETMCL shows /8 + /16 fusions together give
       the decisive accuracy jump.
    ② No frequency awareness at high resolution. FGB only operates at /32
       (7 × 7), too coarse to capture fine textures. HETMCL applies high-freq
       filtering at /16 (14 × 14 for 224 px).
    ③ NAMSpatialAttention is redundant: ECTBPlus already does 2-D spatial
       attention; InstanceNorm-weight-based spatial attention adds near-zero
       discriminative power on top.
    ④ NAMChannelAttention (BN γ proxy) is weaker than standard SE.
    ⑤ Scalar α in ECTBPlus forces every channel to use the same
       spatial ↔ local balance; fine-grained scenes need per-channel mixing.
    ⑥ Global average pool (1 × 1) is a weak global descriptor; GeM
       (generalised-mean pooling with learnable exponent) consistently
       outperforms it in classification tasks.

═══════════════════════════════════════════════════════════════════════════════
CHANGES FROM V6 → V7
═══════════════════════════════════════════════════════════════════════════════

  [REMOVED]
    • LateralFusion                — replaced by DualLateralFusion
    • NAMChannelAttention          — replaced by SEChannelAttention
    • NAMSpatialAttention          — removed entirely (redundant post-ECTBPlus)
    • NAM                          — removed (both components replaced/dropped)

  [ADDED]
    • LightFreqGate        (NEW)  — residual-only FFG at /16 (14×14 for 224 px)
                                    Captures high-freq texture cues before
                                    conv5 downsamples them away. ~29 K params.
    • DualLateralFusion    (NEW)  — fuses BOTH /8 (lem2) and /16 (lfg) skips
                                    into the /32 main stream, with a learned
                                    softmax gate and a DW-3×3 spatial mixer.
                                    Closes the AFFM gap vs HETMCL. ~72 K params.
    • SEChannelAttention   (NEW)  — proper Squeeze-Excitation channel attention
                                    (GAP → Linear → ReLU → Linear → Sigmoid).
                                    Replaces NAMChannelAttention in APH.
    • GeMPool              (NEW)  — learnable-exponent generalised-mean pool.
                                    Replaces fixed 1 × 1 avg in TwoScalePool.

  [MODIFIED]
    • ECTBPlus  — scalar α → per-channel α vector (same param count, finer
                  grained blending of spatial attention vs local DW features).
    • APH       — NAM → SEChannelAttention (spatial branch dropped).
    • TwoScalePool — 1×1 AvgPool → GeMPool.

═══════════════════════════════════════════════════════════════════════════════
ARCHITECTURE STACK (V7)
═══════════════════════════════════════════════════════════════════════════════

  Input (3, H, W)
    ↓ conv1 + conv2            : /4,  b*2 ch
    ↓ lem1                     : /4,  b*2 ch
    ↓ conv3                    : /8,  b*4 ch
    ↓ lem2  ─────── skip2 ─┐  : /8,  b*4 ch   ← /8 skip (NEW)
    ↓ conv4                    : /16, b*8 ch
    ↓ lem3                     : /16, b*8 ch
    ↓ lfg   ─────── skip1 ─┤  : /16, b*8 ch   ← /16 freq-enriched skip (NEW)
    ↓ conv5                    : /32, b*16 ch
    ↓ ectb1  (spatial attn)    : /32, b*16 ch
    ↓ fgb    (freq gate)       : /32, b*16 ch
    ↓ sppf   (LiteASPP)        : /32, b*16 ch
    ↓ dual_lat ←─ skip1,skip2 : /32, b*16 ch   ← DualLateralFusion (NEW)
    ↓ aph    (SE + conv1×1)    : /32, b*16 ch   ← SE replaces NAM (NEW)
    ↓ pool   (GeM + 2×AvgPool) : b*16 vec        ← GeM replaces 1×1 avg (NEW)
    ↓ dropout + fc             : num_classes

PARAM COUNT
-----------
  V6 (ECTB + FGB + single lateral + NAM)  : ~3.32 M
  V7 (+ dual skip + LFG + SE + GeM)       : ~3.45 M  (+~130 K for 3 changes)

SPATIAL SIZE NOTE
-----------------
  LightFreqGate is fixed to the /16 spatial dims at training time.
  Default for 224 × 224:  /16 → 14 × 14,  /32 → 7 × 7.

    224 × 224  → lfg_spatial=(14,14),  feat_spatial=(7,7)
    256 × 256  → lfg_spatial=(16,16),  feat_spatial=(8,8)
    320 × 320  → lfg_spatial=(20,20),  feat_spatial=(10,10)

  Both sizes are auto-computed by RTDNetV7.feature_map_sizes().

TRAINING COMMAND (same as V6, adjust configs tag)
----------------
    python train_progressive.py \\
        --data data/aid \\
        --dataset aid \\
        --train_ratio 0.5 \\
        --configs exp7 \\
        --label_smoothing 0.05 \\
        --epochs 350 \\
        --patience 80
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers  (unchanged from V6)
# ─────────────────────────────────────────────────────────────────────────────

class ConvBNSiLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=1, stride=1,
                 padding=None, groups=1):
        super().__init__()
        if padding is None:
            padding = kernel // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, padding,
                              groups=groups, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DSConvBNSiLU(nn.Module):
    def __init__(self, in_ch, out_ch, stride=2):
        super().__init__()
        self.dw  = nn.Conv2d(in_ch, in_ch, 3, stride, 1,
                             groups=in_ch, bias=False)
        self.pw  = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn  = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


# ─────────────────────────────────────────────────────────────────────────────
# Rep3x3  (unchanged from V6)
# ─────────────────────────────────────────────────────────────────────────────

class Rep3x3(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.conv3    = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn3      = nn.BatchNorm2d(channels)
        self.conv1    = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn1      = nn.BatchNorm2d(channels)
        self.bn_id    = nn.BatchNorm2d(channels)
        self._fused   = False

    def forward(self, x):
        if self._fused:
            return F.silu(self._fused_conv(x))
        return F.silu(self.bn3(self.conv3(x)) +
                      self.bn1(self.conv1(x)) +
                      self.bn_id(x))

    def reparameterize(self):
        if self._fused:
            return
        k3, b3 = self._fuse_bn(self.conv3, self.bn3)
        k1, b1 = self._fuse_bn_pad(self.conv1, self.bn1)
        ki, bi = self._identity_branch()
        W, B   = k3 + k1 + ki, b3 + b1 + bi
        fused  = nn.Conv2d(self.channels, self.channels, 3, 1, 1, bias=True)
        fused.weight.data = W
        fused.bias.data   = B
        self._fused_conv  = fused.to(k3.device)
        del self.conv3, self.bn3, self.conv1, self.bn1, self.bn_id
        self._fused = True

    @staticmethod
    def _fuse_bn(conv, bn):
        s = bn.weight / (bn.running_var + bn.eps).sqrt()
        return (conv.weight * s.view(-1, 1, 1, 1),
                bn.bias - bn.running_mean * s)

    @staticmethod
    def _fuse_bn_pad(conv, bn):
        w = F.pad(conv.weight, [1, 1, 1, 1])
        s = bn.weight / (bn.running_var + bn.eps).sqrt()
        return (w * s.view(-1, 1, 1, 1),
                bn.bias - bn.running_mean * s)

    def _identity_branch(self):
        C   = self.channels
        dev = self.bn_id.weight.device
        w   = torch.zeros(C, C, 3, 3, device=dev)
        for i in range(C):
            w[i, i, 1, 1] = 1.0
        s = self.bn_id.weight / (self.bn_id.running_var + self.bn_id.eps).sqrt()
        return (w * s.view(-1, 1, 1, 1),
                self.bn_id.bias - self.bn_id.running_mean * s)


# ─────────────────────────────────────────────────────────────────────────────
# RepLEM  (unchanged from V6)
# ─────────────────────────────────────────────────────────────────────────────

class RepLEM(nn.Module):
    def __init__(self, in_ch, out_ch=None, C=16):
        super().__init__()
        out_ch = out_ch or in_ch
        mid_ch = max(in_ch // 2,  1)
        br_ch  = max(in_ch // 32, 1)
        self.C = C
        self.conv1    = ConvBNSiLU(in_ch, mid_ch, 1)
        self.branches = nn.ModuleList([
            nn.Sequential(ConvBNSiLU(mid_ch, br_ch, 1), Rep3x3(br_ch))
            for _ in range(C)
        ])
        self.conv2 = nn.Conv2d(br_ch * C, out_ch, 1, bias=False)
        self.bn    = nn.BatchNorm2d(out_ch)
        self.skip  = (nn.Identity() if in_ch == out_ch else
                      nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                    nn.BatchNorm2d(out_ch)))

    def forward(self, x):
        feat = self.conv1(x)
        out  = self.bn(self.conv2(
            torch.cat([b(feat) for b in self.branches], dim=1)))
        return F.silu(out + self.skip(x))


# ─────────────────────────────────────────────────────────────────────────────
# CMHSA  (unchanged from V6)
# ─────────────────────────────────────────────────────────────────────────────

class CMHSA(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.conv_q    = nn.Conv2d(dim, dim, 1, bias=False)
        self.conv_k    = nn.Conv2d(dim, dim, 1, bias=False)
        self.conv_v    = nn.Conv2d(dim, dim, 1, bias=False)
        self.inst_norm = nn.InstanceNorm2d(num_heads, affine=True)
        self.head_conv = nn.Conv2d(num_heads, num_heads, 1, bias=False)
        self.proj      = nn.Linear(dim, dim)

    def forward(self, x):
        B, C, H, W = x.shape
        T = H * W
        q = self.conv_q(x).flatten(2).view(B, self.num_heads, self.head_dim, T)
        k = self.conv_k(x).flatten(2).view(B, self.num_heads, self.head_dim, T)
        v = self.conv_v(x).flatten(2).view(B, self.num_heads, self.head_dim, T)
        attn = self.head_conv(
            torch.einsum('bhdq,bhdT->bhqT', q, k) * self.scale)
        attn = self.inst_norm(F.softmax(attn, dim=-1))
        out  = torch.einsum('bhqT,bhTd->bhqd',
                            attn, v.permute(0, 1, 3, 2)).contiguous()
        return self.proj(out.view(B, T, C)).permute(0, 2, 1).view(B, C, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# ECTBPlus  — MODIFIED in V7: scalar α → per-channel α vector
# ─────────────────────────────────────────────────────────────────────────────

class ECTBPlus(nn.Module):
    """
    V7 change: α that balances spatial attention vs local DW conv is now
    a per-channel learnable vector (shape 1×mid_ch×1×1) instead of a scalar.
    This allows different feature channels to favour global or local context
    independently, which matters for fine-grained aerial scene discrimination.
    Parameter overhead: mid_ch extra scalars (~256 for default settings).
    """
    def __init__(self, in_ch, out_ch=None, num_heads=4):
        super().__init__()
        out_ch = out_ch or in_ch
        mid_ch = max(in_ch // 2, 1)
        while mid_ch % num_heads != 0:
            num_heads = max(1, num_heads // 2)

        self.conv1  = ConvBNSiLU(in_ch, mid_ch, 1)
        self.cmhsa  = CMHSA(mid_ch, num_heads=num_heads)
        self.dw_pos = nn.Conv2d(mid_ch, mid_ch, 3, 1, 1,
                                groups=mid_ch, bias=False)
        self.bn_pos = nn.BatchNorm2d(mid_ch)

        # ── V7: per-channel α instead of scalar ──────────────────────────────
        self.alpha  = nn.Parameter(torch.ones(1, mid_ch, 1, 1) * 0.5)

        self.conv2  = nn.Conv2d(mid_ch, out_ch, 1, bias=False)
        self.bn     = nn.BatchNorm2d(out_ch)
        self.skip   = (nn.Identity() if in_ch == out_ch else
                       nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                     nn.BatchNorm2d(out_ch)))

    def forward(self, x):
        feat  = self.conv1(x)
        attn  = self.cmhsa(feat)
        local = self.bn_pos(self.dw_pos(feat))
        # sigmoid bounds each channel's weight to (0, 1)
        a     = self.alpha.sigmoid()
        mixed = a * attn + (1. - a) * local
        return F.silu(self.bn(self.conv2(mixed)) + self.skip(x))


# ─────────────────────────────────────────────────────────────────────────────
# FourierFilterGate  (unchanged from V6)
# ─────────────────────────────────────────────────────────────────────────────

class FourierFilterGate(nn.Module):
    """
    Learnable per-channel, per-frequency-bin sigmoid gate applied after rfft2.
    Gate shape: (1, C, H, W//2+1) — broadcasts over batch.
    Initialised to ones (identity pass-through) by RTDNetV7._init_weights().
    """
    def __init__(self, channels, spatial_h, spatial_w):
        super().__init__()
        freq_w = spatial_w // 2 + 1
        self.gate = nn.Parameter(torch.ones(1, channels, spatial_h, freq_w))

    def forward(self, x):
        x_freq = torch.fft.rfft2(x, norm='ortho')
        gate   = torch.sigmoid(self.gate)
        x_freq = x_freq * gate
        return torch.fft.irfft2(x_freq, s=x.shape[-2:], norm='ortho')


# ─────────────────────────────────────────────────────────────────────────────
# FourierGateBlock  (unchanged from V6) — used at /32
# ─────────────────────────────────────────────────────────────────────────────

class FourierGateBlock(nn.Module):
    """
    Full residual block: FourierFilterGate + point-wise MLP.
    Used at /32 (7×7 for 224 px) — unchanged from V6.
    Structure: x → Norm → FFG → residual  → Norm → MLP → residual
    """
    def __init__(self, channels, spatial_h=7, spatial_w=7,
                 mlp_ratio=2, drop=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, channels)
        self.ffg   = FourierFilterGate(channels, spatial_h, spatial_w)
        self.drop1 = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

        mlp_ch     = int(channels * mlp_ratio)
        self.norm2 = nn.GroupNorm(1, channels)
        self.mlp   = nn.Sequential(
            nn.Conv2d(channels, mlp_ch, 1, bias=False),
            nn.GELU(),
            nn.Dropout(drop) if drop > 0 else nn.Identity(),
            nn.Conv2d(mlp_ch, channels, 1, bias=False),
        )
        self.drop2 = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

        self.gamma1 = nn.Parameter(torch.ones(1) * 0.1)
        self.gamma2 = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        x = x + self.gamma1 * self.drop1(self.ffg(self.norm1(x)))
        x = x + self.gamma2 * self.drop2(self.mlp(self.norm2(x)))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# LightFreqGate  — NEW in V7
# ─────────────────────────────────────────────────────────────────────────────

class LightFreqGate(nn.Module):
    """
    Lightweight frequency-domain gate at the /16 feature level.

    WHY THIS EXISTS
    ---------------
    FourierGateBlock operates at /32 (7×7 for 224 px), where the spatial
    resolution is too coarse for fine-texture discrimination (only 49 pixels
    to differentiate 30+ scene classes).  HETMCL (97.32 % AID) explicitly
    applies high-frequency filtering at higher-resolution feature maps to
    capture texture, edge, and periodicity cues BEFORE they are lost to the
    final stride-2 downsampling.

    LightFreqGate is a residual-only FFG (no MLP branch) applied after lem3
    at /16 (14×14 for 224 px).  The rFFT of a 14×14 map has 14×8 = 112
    frequency bins per channel — sufficient to distinguish crop-row
    periodicity from building-tile patterns from water-surface texture.

    Design choice: no MLP branch (unlike FourierGateBlock) keeps the param
    count at ~29 K for b=32, so the total model stays under 3.5 M.

    Args:
        channels   : feature channels at /16 (b*8 = 256 for default b=32)
        spatial_h  : height of /16 feature map (14 for 224 px input)
        spatial_w  : width  of /16 feature map (14 for 224 px input)
    """
    def __init__(self, channels, spatial_h=14, spatial_w=14):
        super().__init__()
        self.norm  = nn.GroupNorm(1, channels)
        self.ffg   = FourierFilterGate(channels, spatial_h, spatial_w)
        # LayerScale-style init: gate contributes only 10 % of its signal
        # at the start so training is stable, then scale grows as needed.
        self.gamma = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        return x + self.gamma * self.ffg(self.norm(x))


# ─────────────────────────────────────────────────────────────────────────────
# LiteASPP  (unchanged from V6)
# ─────────────────────────────────────────────────────────────────────────────

class LiteASPP(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = max(in_ch // 4, 1)
        self.b0  = ConvBNSiLU(in_ch, mid, 1)
        self.b1  = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.b2  = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        # GroupNorm instead of BatchNorm here: GAP output is (B,C,1,1),
        # which triggers BN's "need >1 value per channel" error at bs=1.
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.GroupNorm(1, mid), nn.SiLU(inplace=True))
        self.proj = ConvBNSiLU(mid * 4, out_ch, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        g    = F.interpolate(self.gap(x), size=(h, w),
                             mode='bilinear', align_corners=False)
        return self.proj(torch.cat([self.b0(x), self.b1(x),
                                    self.b2(x), g], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# DualLateralFusion  — NEW in V7  (replaces LateralFusion)
# ─────────────────────────────────────────────────────────────────────────────

class DualLateralFusion(nn.Module):
    """
    Fuses feature skips from TWO encoder stages into the /32 main stream.

    WHY TWO SKIPS
    -------------
    V6's single /16 skip recovers only mid-level spatial structure.  HETMCL's
    AFFM (Adjacent Layer Feature Fusion Module) progressively bridges semantic
    gaps from /8 → /16 → /32, which is the main contributor to its 97.32 %
    accuracy on AID.  Adding the /8 skip brings finer structural detail
    (building outlines, field boundaries, road networks at higher resolution)
    that is absent from the /16 skip alone.

    ARCHITECTURE
    ------------
      skip2 (/8,  b*4 ch)  → proj8  (1×1 conv BN SiLU) → AdaptiveAvgPool → /32
      skip1 (/16, b*8 ch)  → proj16 (1×1 conv BN SiLU) → AdaptiveAvgPool → /32

      fused = main + softmax(gate)[0] * s8 + softmax(gate)[1] * s16
      output = DW-3×3 BN SiLU (spatial blend)

    The learnable softmax gate (2 scalars, init=0 → both weights start at 0.5)
    lets the network learn whether the /8 or /16 skip is more useful for a
    given task without imposing a fixed ratio.

    The depthwise 3×3 mixer after summation performs local spatial blending
    of the fused features (similar to the refinement conv in FPN necks).

    Args:
        skip8_ch  : channels of /8 skip  (b*4)
        skip16_ch : channels of /16 skip (b*8)
        main_ch   : channels of /32 main (b*16)
    """
    def __init__(self, skip8_ch, skip16_ch, main_ch):
        super().__init__()
        self.proj8  = ConvBNSiLU(skip8_ch,  main_ch, 1)
        self.proj16 = ConvBNSiLU(skip16_ch, main_ch, 1)
        # Softmax gate: init=0 → both skips start with weight 0.5
        self.gate   = nn.Parameter(torch.zeros(2))
        # Depthwise 3×3 spatial mixer applied after skip fusion
        self.mix    = nn.Sequential(
            nn.Conv2d(main_ch, main_ch, 3, 1, 1,
                      groups=main_ch, bias=False),
            nn.BatchNorm2d(main_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, skip8, skip16, main):
        target = main.shape[-2:]
        s8  = F.adaptive_avg_pool2d(self.proj8(skip8),  target)
        s16 = F.adaptive_avg_pool2d(self.proj16(skip16), target)
        w   = torch.softmax(self.gate, dim=0)
        return self.mix(main + w[0] * s8 + w[1] * s16)


# ─────────────────────────────────────────────────────────────────────────────
# SEChannelAttention  — NEW in V7  (replaces NAMChannelAttention)
# ─────────────────────────────────────────────────────────────────────────────

class SEChannelAttention(nn.Module):
    """
    Standard Squeeze-Excitation channel attention.

    WHY REPLACE NAM
    ---------------
    NAMChannelAttention uses |BN.weight| as an importance proxy and
    NAMSpatialAttention uses |InstanceNorm.weight| as a spatial proxy.
    Both are fast but weakly expressive:
      • The BN γ magnitudes reflect normalisation scale, not class-
        discriminative salience.
      • After ECTBPlus has already performed full 2-D spatial attention
        (CMHSA + DW conv blend), a second spatial attention via InstanceNorm
        weights adds essentially nothing.

    SE replaces both with a single, more expressive channel recalibration:
      GAP → FC(C → C//r) → ReLU → FC(C//r → C) → Sigmoid

    reduction=16 for C=512 gives 512→32→512: 33 K params vs NAM's ~3 K,
    but the expressivity gain is large for 30-class / 45-class scene data.

    Args:
        channels  : number of input feature channels
        reduction : bottleneck ratio (default 16)
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c = x.shape[:2]
        w    = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)
        return x * w


# ─────────────────────────────────────────────────────────────────────────────
# APH  — MODIFIED in V7: NAM → SEChannelAttention
# ─────────────────────────────────────────────────────────────────────────────

class APH(nn.Module):
    """
    Attention-Projection Head.

    V7: NAM (channel + spatial via BN/IN proxies) → SEChannelAttention only.
    NAMSpatialAttention is dropped entirely — it is redundant after ECTBPlus's
    CMHSA has already performed full 2-D spatial attention.
    """
    def __init__(self, in_ch, out_ch=None):
        super().__init__()
        out_ch   = out_ch or in_ch
        self.se   = SEChannelAttention(in_ch, reduction=16)
        self.conv = ConvBNSiLU(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(self.se(x))


# ─────────────────────────────────────────────────────────────────────────────
# GeMPool  — NEW in V7  (used inside TwoScalePool)
# ─────────────────────────────────────────────────────────────────────────────

class GeMPool(nn.Module):
    """
    Generalised Mean Pooling with learnable exponent p.

    At p=1 → global average pool.  As p→∞ → global max pool.
    The network learns an intermediate pooling that is more discriminative
    than a fixed average: high-p values emphasise the most activated
    spatial locations (salient objects) rather than averaging everything.

    Initialised at p=3 (empirically best starting point for retrieval/
    classification tasks).  eps prevents nan gradients when features < 0.
    """
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p   = nn.Parameter(torch.tensor(p))
        self.eps = eps

    def forward(self, x):
        return F.adaptive_avg_pool2d(
            x.clamp(min=self.eps).pow(self.p), 1
        ).pow(1.0 / self.p)


# ─────────────────────────────────────────────────────────────────────────────
# TwoScalePool  — MODIFIED in V7: 1×1 AvgPool → GeMPool
# ─────────────────────────────────────────────────────────────────────────────

class TwoScalePool(nn.Module):
    """
    V7 change: the global 1×1 branch is now GeMPool (learnable p) instead
    of fixed average pooling.  The 2×2 branch remains average-pooled (giving
    spatially-distributed statistics at 4 locations).

    concat: GeM(1×1) [C] + AvgPool(2×2) [4C] → Linear(5C → C)

    The Linear projection dimensionality is unchanged from V6: 5C → C.
    """
    def __init__(self, in_ch):
        super().__init__()
        self.gem  = GeMPool(p=3.0)
        self.proj = nn.Linear(in_ch * 5, in_ch)

    def forward(self, x):
        g1 = self.gem(x).flatten(1)                      # GeM global (C)
        g2 = F.adaptive_avg_pool2d(x, 2).flatten(1)      # AvgPool 2×2 (4C)
        return self.proj(torch.cat([g1, g2], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# RTDNetV7  —  the full model
# ─────────────────────────────────────────────────────────────────────────────

class RTDNetV7(nn.Module):
    """
    RTD-Net V7  —  ~3.45 M parameters.

    Key improvements over V6 (95.58 % AID 50/50):

    1. DualLateralFusion  : adds /8 skip on top of the /16 skip, providing
                            three-scale feature fusion (HETMCL-style AFFM).
    2. LightFreqGate      : residual FFG at /16 captures fine-texture
                            frequency cues before the final downsampling.
    3. SEChannelAttention : replaces NAM in APH; NAMSpatialAttention removed.
    4. Per-channel alpha  : ECTBPlus blends spatial↔local features per-channel.
    5. GeMPool            : learnable-exponent global pooling replaces 1×1 avg.

    Args:
        num_classes   : 30 for AID, 45 for NWPU-RESISC45
        base_ch       : base channel width (default 32)
        num_heads     : attention heads in ECTBPlus (auto-halved if needed)
        C             : RepLEM branches (default 16)
        dropout       : pre-classifier dropout (default 0.3)
        feat_spatial  : (H, W) of /32 feature map. Default (7,7) for 224px.
        lfg_spatial   : (H, W) of /16 feature map. Default (14,14) for 224px.
        fgb_drop      : dropout inside /32 FourierGateBlock (default 0.0)
        fgb_mlp_ratio : MLP expansion in /32 FourierGateBlock (default 2)
    """
    def __init__(self, num_classes=30, base_ch=32, num_heads=4,
                 C=16, dropout=0.3,
                 feat_spatial=(7, 7),
                 lfg_spatial=(14, 14),
                 fgb_drop=0.0, fgb_mlp_ratio=2):
        super().__init__()
        b      = base_ch
        fh, fw = feat_spatial
        lh, lw = lfg_spatial

        # ── Backbone ─────────────────────────────────────────────────────────
        self.conv1 = ConvBNSiLU(3,    b,    3, stride=2)
        self.conv2 = ConvBNSiLU(b,    b*2,  3, stride=2)
        self.lem1  = RepLEM(b*2,  b*2,  C=C)
        self.conv3 = ConvBNSiLU(b*2,  b*4,  3, stride=2)
        self.lem2  = RepLEM(b*4,  b*4,  C=C)   # /8  → skip2

        self.conv4 = ConvBNSiLU(b*4,  b*8,  3, stride=2)
        self.lem3  = RepLEM(b*8,  b*8,  C=C)

        # LightFreqGate at /16 — captures high-freq texture before /32 collapse
        self.lfg   = LightFreqGate(b*8, spatial_h=lh, spatial_w=lw)   # → skip1

        self.conv5 = DSConvBNSiLU(b*8, b*16, stride=2)

        # ── Head: spatial → spectral ─────────────────────────────────────────
        ectb_ch    = b * 16
        safe_heads = num_heads
        while ectb_ch // 2 % safe_heads != 0:
            safe_heads = max(1, safe_heads // 2)

        self.ectb1 = ECTBPlus(ectb_ch, ectb_ch, num_heads=safe_heads)
        self.fgb   = FourierGateBlock(
            channels   = ectb_ch,
            spatial_h  = fh,
            spatial_w  = fw,
            mlp_ratio  = fgb_mlp_ratio,
            drop       = fgb_drop,
        )

        # ── Aggregation ───────────────────────────────────────────────────────
        self.sppf     = LiteASPP(b*16, b*16)
        self.dual_lat = DualLateralFusion(b*4, b*8, b*16)   # /8 + /16 → /32
        self.aph      = APH(b*16, b*16)
        self.pool     = TwoScalePool(b*16)
        self.drop     = nn.Dropout(dropout)
        self.fc       = nn.Linear(b*16, num_classes)

        self._init_weights()

    # ── Weight initialisation ─────────────────────────────────────────────────
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d,
                                nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # FourierFilterGate gates: ones → identity (pass-through) at init
        for m in self.modules():
            if isinstance(m, FourierFilterGate):
                nn.init.ones_(m.gate)
        # GeMPool: p already initialised to 3.0 in class; no override needed

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(self, x):
        # Backbone
        x     = self.conv2(self.conv1(x))    # /4,  b*2 ch
        x     = self.lem1(x)                 # /4,  b*2 ch
        x     = self.conv3(x)                # /8,  b*4 ch
        skip2 = self.lem2(x)                 # /8,  b*4 ch  ← skip for /8 path
        x     = self.conv4(skip2)            # /16, b*8 ch
        x     = self.lem3(x)                 # /16, b*8 ch
        skip1 = self.lfg(x)                  # /16, b*8 ch  ← freq-enriched skip
        x     = self.conv5(skip1)            # /32, b*16 ch

        # Head: spatial attention → frequency gating → multi-scale context
        x = self.ectb1(x)                    # spatial co-occurrence
        x = self.fgb(x)                      # spectral texture / periodicity
        x = self.sppf(x)                     # multi-scale dilation context

        # Aggregation: dual skip + SE channel attention + pooling
        x = self.dual_lat(skip2, skip1, x)   # /8 + /16 lateral fusion
        x = self.aph(x)                      # SE channel recalibration
        return self.fc(self.drop(self.pool(x)))

    # ── Utilities ─────────────────────────────────────────────────────────────
    def reparameterize(self):
        """Fuse all Rep3x3 multi-branch blocks into single convs for inference."""
        fused = 0
        for m in self.modules():
            if isinstance(m, Rep3x3):
                m.reparameterize()
                fused += 1
        print(f'Rep3x3 branches fused ({fused} blocks).')

    def count_parameters(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters()
                        if p.requires_grad)
        return total, trainable

    def feature_map_sizes(self, input_h=224, input_w=224):
        """
        Returns (/16 H, /16 W, /32 H, /32 W) for a given input resolution.
        Pass these to lfg_spatial and feat_spatial when constructing at
        non-default resolutions.
        """
        h16, w16 = input_h, input_w
        for _ in range(4):   # 4 stride-2 ops to reach /16
            h16 = (h16 + 1) // 2
            w16 = (w16 + 1) // 2
        h32 = (h16 + 1) // 2
        w32 = (w16 + 1) // 2
        return h16, w16, h32, w32


# ─────────────────────────────────────────────────────────────────────────────
# Sanity check + param comparison
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import time

    V6_PARAMS = 3_320_000   # approximate

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Default: 224×224 ─────────────────────────────────────────────────────
    model = RTDNetV7(num_classes=30, base_ch=32,
                     feat_spatial=(7, 7), lfg_spatial=(14, 14)).to(device)
    total, _ = model.count_parameters()

    print('=' * 65)
    print('RTD-Net V7  —  DualLateralFusion + LightFreqGate + SE + GeM')
    print('=' * 65)
    print(f'V6 (ECTB + FGB + single skip + NAM)  : ~{V6_PARAMS:,}  '
          f'({V6_PARAMS/1e6:.3f} M)')
    print(f'V7 (+ dual skip + LFG + SE + GeM)    :  {total:,}  '
          f'({total/1e6:.3f} M)')
    print(f'Delta                                 : {total - V6_PARAMS:+,}')
    print(f'Model size MB                         :  {total*4/1024**2:.2f}')
    print()

    # ── Forward pass at multiple resolutions ─────────────────────────────────
    for res in [224, 256, 320]:
        h16, w16, h32, w32 = model.feature_map_sizes(res, res)
        if res != 224:
            m = RTDNetV7(num_classes=30,
                         feat_spatial=(h32, w32),
                         lfg_spatial=(h16, w16)).to(device)
        else:
            m = model
        dummy = torch.randn(2, 3, res, res).to(device)
        with torch.no_grad():
            out = m(dummy)
        assert out.shape == (2, 30), f'Shape mismatch at {res}px: {out.shape}'
        print(f'{res}×{res}  lfg={h16}×{w16}  feat={h32}×{w32}'
              f'  → logits {out.shape}  ✓')
    print()

    # ── Latency ───────────────────────────────────────────────────────────────
    model.eval()
    dummy1 = torch.randn(1, 3, 224, 224).to(device)
    with torch.no_grad():
        for _ in range(5):
            model(dummy1)
        t0 = time.perf_counter()
        for _ in range(100):
            model(dummy1)
    ms = (time.perf_counter() - t0) / 100 * 1000
    print(f'Latency 224px bs=1  : {ms:.1f} ms  (~{1000/ms:.0f} FPS)')

    # ── Reparameterise ────────────────────────────────────────────────────────
    model.reparameterize()
    total_fused, _ = model.count_parameters()
    print(f'After reparameterize: {total_fused:,}  ({total_fused/1e6:.3f} M)')
    with torch.no_grad():
        out2 = model(dummy1)
    assert out2.shape == (1, 30)
    print(f'Post-fuse forward   : {out2.shape}  ✓')

    # ── NWPU-45 check ─────────────────────────────────────────────────────────
    model45 = RTDNetV7(num_classes=45, feat_spatial=(7, 7),
                       lfg_spatial=(14, 14)).to(device)
    with torch.no_grad():
        out45 = model45(dummy1)
    assert out45.shape == (1, 45)
    print(f'NWPU-45 classes     : {out45.shape}  ✓')
    print('=' * 65)

    # ── Per-module breakdown ──────────────────────────────────────────────────
    print('\nPer-component parameter breakdown (V7):')
    for name, mod in model.named_children():
        n = sum(p.numel() for p in mod.parameters())
        print(f'  {name:<12}  {n:>9,}  ({n/1e6:.3f} M)')
    print(f'  {"TOTAL":<12}  {total:>9,}  ({total/1e6:.3f} M)')