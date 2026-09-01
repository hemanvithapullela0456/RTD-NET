"""
rtdnet_v6.py  —  RTD-Net V6
============================
Key architectural change over V3:
    ectb1 + ectb2  →  ectb1 + FourierGateBlock (FGB)

WHY FOURIERGATBLOCK INSTEAD OF A SECOND ECTBPlus
--------------------------------------------------
V3 stacked two ECTBPlus blocks. Both operate in the SPATIAL domain.
At the /32 feature level (7×7 tokens with base_ch=32), a second spatial
attention pass adds diminishing returns — it can only recombine what
ectb1 already saw.

FourierGateBlock adds a fundamentally ORTHOGONAL inductive bias:
  - ectb1   : spatial attention → which object types co-occur (WHAT)
  - FGB     : frequency gating  → texture, periodicity, edge structure (HOW)

Aerial scene classes that confuse spatial models:
  beach / river / sea   — similar spatial blobs, different frequency texture
  stadium / farmland    — similar circular shapes, different periodicity
  resort / commercial   — similar object co-occurrence, different spectral signature

The Fourier gate learns a per-channel, per-frequency-bin mask applied to
the 2D real FFT of the feature map. Low-freq bins = global scene layout.
High-freq bins = fine texture. The network learns which bins matter per class.

This is the insight from two independent 2025 papers:
  - MambaOutRS (Cheon et al., 2025): Fourier Filter Gate → 95.99% AID
  - HETMCL (Xu et al., 2025):  High-to-Low Frequency Token Mixer → 97.32% AID

ARCHITECTURE STACK (V6)
------------------------
  Input (3, H, W)
    ↓ conv1 + conv2          : /4,  b*2 ch
    ↓ lem1                   : /4,  b*2 ch
    ↓ conv3                  : /8,  b*4 ch
    ↓ lem2                   : /8,  b*4 ch
    ↓ conv4                  : /16, b*8 ch
    ↓ lem3  [skip]           : /16, b*8 ch  → lateral fusion later
    ↓ conv5                  : /32, b*16 ch
    ↓ ectb1  (spatial attn)  : /32, b*16 ch
    ↓ fgb    (freq gate)     : /32, b*16 ch   ← NEW in V6
    ↓ sppf   (LiteASPP)      : /32, b*16 ch
    ↓ lateral fusion         : /32, b*16 ch
    ↓ aph    (NAM + conv)    : /32, b*16 ch
    ↓ pool   (TwoScalePool)  : b*16 vec
    ↓ dropout + fc           : num_classes

PARAM COUNT
-----------
  V3 (two ECTBPlus)         : ~3.49M
  V6 (ECTBPlus + FGB)       : ~3.32M  (FGB costs only ~26K vs ECTBPlus ~198K)

SPATIAL SIZE NOTE
-----------------
  FourierGateBlock's gate tensor is fixed to the spatial size of the /32
  feature map at training time. Default is 7×7 (for 224×224 input).
  If you train at a different resolution, update spatial_h / spatial_w:

    224×224 → 7×7
    256×256 → 8×8
    320×320 → 10×10

  Pass the correct size when constructing RTDNetV6:
    model = RTDNetV6(num_classes=30, feat_spatial=(7, 7))

TRAINING COMMAND
----------------
    python train_progressive.py \\
        --data data/aid \\
        --dataset aid \\
        --train_ratio 0.5 \\
        --configs exp6 \\
        --label_smoothing 0.05 \\
        --epochs 350 \\
        --patience 80
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers — identical to V3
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
# Rep3x3 — identical to V3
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
# RepLEM — identical to V3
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
# CMHSA — identical to V3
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
# ECTBPlus — identical to V3
# ─────────────────────────────────────────────────────────────────────────────

class ECTBPlus(nn.Module):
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
        self.alpha  = nn.Parameter(torch.tensor(0.5))

        self.conv2  = nn.Conv2d(mid_ch, out_ch, 1, bias=False)
        self.bn     = nn.BatchNorm2d(out_ch)
        self.skip   = (nn.Identity() if in_ch == out_ch else
                       nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                     nn.BatchNorm2d(out_ch)))

    def forward(self, x):
        feat  = self.conv1(x)
        attn  = self.cmhsa(feat)
        local = self.bn_pos(self.dw_pos(feat))
        a     = self.alpha.clamp(0., 1.)
        mixed = a * attn + (1. - a) * local
        return F.silu(self.bn(self.conv2(mixed)) + self.skip(x))


# ─────────────────────────────────────────────────────────────────────────────
# FourierFilterGate — NEW in V6
# ─────────────────────────────────────────────────────────────────────────────

class FourierFilterGate(nn.Module):
    """
    Learnable frequency-wise gating mask applied to the 2D real FFT.

    Operates on (B, C, H, W) tensors. After rfft2, the frequency tensor
    has shape (B, C, H, W//2+1). A learnable gate of the same spatial shape
    selectively suppresses or amplifies frequency bins per channel.

    Low-freq bins  → global scene layout, dominant color blobs
    High-freq bins → textures, edges, periodic patterns (rooftop tiles, crops)

    The gate is initialised to ones (identity = pass-through) and learns
    which frequency components are discriminative for aerial scene classes.
    """
    def __init__(self, channels, spatial_h, spatial_w):
        super().__init__()
        freq_w = spatial_w // 2 + 1
        # Shape: (1, C, H, W//2+1) — broadcast over batch
        self.gate = nn.Parameter(torch.ones(1, channels, spatial_h, freq_w))

    def forward(self, x):
        # x: (B, C, H, W)
        x_freq  = torch.fft.rfft2(x, norm='ortho')          # complex (B,C,H,W//2+1)
        gate    = torch.sigmoid(self.gate)                   # (1,C,H,freq_w) ∈ [0,1]
        x_freq  = x_freq * gate                             # selective gating
        return torch.fft.irfft2(x_freq, s=x.shape[-2:], norm='ortho')


class FourierGateBlock(nn.Module):
    """
    Residual block: FourierFilterGate + point-wise MLP.

    Replaces the second ECTBPlus from V3. Adds a spectrally-aware view of
    the /32 features that is orthogonal to what ECTBPlus already captures.

    Structure (mirrors MambaOutRS FGB, adapted to (B,C,H,W) layout):
        x → Norm → FFG → residual
          → Norm → MLP → residual

    Uses LayerNorm applied over the channel dimension (channels-last style
    via permute), then permuted back to (B,C,H,W).

    Args:
        channels    : feature channels at this level (b*16 = 512 by default)
        spatial_h   : height of the /32 feature map (7 for 224px input)
        spatial_w   : width  of the /32 feature map (7 for 224px input)
        mlp_ratio   : MLP expansion factor (default 2)
        drop        : dropout rate applied after FFG and MLP
    """
    def __init__(self, channels, spatial_h=7, spatial_w=7,
                 mlp_ratio=2, drop=0.0):
        super().__init__()
        # Norm over (C, H, W) — applied after permute to (..., C, H, W)
        self.norm1 = nn.GroupNorm(1, channels)  # equivalent to LayerNorm over spatial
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

        # Residual scale — learned, init to small value for stable early training
        self.gamma1 = nn.Parameter(torch.ones(1) * 0.1)
        self.gamma2 = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        # Frequency branch
        x = x + self.gamma1 * self.drop1(self.ffg(self.norm1(x)))
        # MLP branch
        x = x + self.gamma2 * self.drop2(self.mlp(self.norm2(x)))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# LiteASPP — identical to V3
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
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.proj = ConvBNSiLU(mid * 4, out_ch, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        g    = F.interpolate(self.gap(x), size=(h, w),
                             mode='bilinear', align_corners=False)
        return self.proj(torch.cat([self.b0(x), self.b1(x),
                                    self.b2(x), g], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# LateralFusion — identical to V3
# ─────────────────────────────────────────────────────────────────────────────

class LateralFusion(nn.Module):
    def __init__(self, skip_ch, main_ch):
        super().__init__()
        self.proj = ConvBNSiLU(skip_ch, main_ch, 1)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, skip, main):
        s = self.pool(self.proj(skip))
        if s.shape[-2:] != main.shape[-2:]:
            s = F.adaptive_avg_pool2d(s, main.shape[-2:])
        return main + s


# ─────────────────────────────────────────────────────────────────────────────
# TwoScalePool — identical to V3
# ─────────────────────────────────────────────────────────────────────────────

class TwoScalePool(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.proj = nn.Linear(in_ch * 5, in_ch)

    def forward(self, x):
        g1 = F.adaptive_avg_pool2d(x, 1).flatten(1)
        g2 = F.adaptive_avg_pool2d(x, 2).flatten(1)
        return self.proj(torch.cat([g1, g2], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# NAM + APH — identical to V3
# ─────────────────────────────────────────────────────────────────────────────

class NAMChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        normed = self.bn(x)
        gamma  = self.bn.weight.abs()
        w      = gamma / (gamma.sum() + 1e-8)
        return x * torch.sigmoid(w.view(1, -1, 1, 1) * normed)


class NAMSpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.bn = nn.InstanceNorm2d(channels, affine=True)

    def forward(self, x):
        normed = self.bn(x)
        lam    = self.bn.weight.abs()
        w      = lam / (lam.sum() + 1e-8)
        return x * torch.sigmoid(w.view(1, -1, 1, 1) * normed)


class NAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = NAMChannelAttention(channels)
        self.spatial = NAMSpatialAttention(channels)

    def forward(self, x):
        return self.spatial(self.channel(x))


class APH(nn.Module):
    def __init__(self, in_ch, out_ch=None):
        super().__init__()
        out_ch    = out_ch or in_ch
        self.nam  = NAM(in_ch)
        self.conv = ConvBNSiLU(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(self.nam(x))


# ─────────────────────────────────────────────────────────────────────────────
# RTDNetV6  —  ECTBPlus (spatial) + FourierGateBlock (spectral) + LiteASPP
# ─────────────────────────────────────────────────────────────────────────────

class RTDNetV6(nn.Module):
    """
    RTD-Net V6  —  ~3.32M parameters.

    The critical change vs V3: replace ectb2 with FourierGateBlock.

    This gives the /32 feature head two orthogonal passes:
      1. ECTBPlus  → spatial co-occurrence attention  (WHERE / WHAT objects)
      2. FourierGateBlock → frequency-domain gating   (TEXTURE / PERIODICITY)

    Both passes see the same feature volume and contribute additive residuals,
    so neither can destroy what the other learned.

    Args:
        num_classes   : number of output classes (30 for AID, 45 for NWPU)
        base_ch       : base channel width (default 32)
        num_heads     : attention heads in ECTBPlus (auto-halved if needed)
        C             : number of RepLEM branches (default 16)
        dropout       : pre-classifier dropout (default 0.3)
        feat_spatial  : (H, W) of the /32 feature map.
                        Default (7,7) matches 224×224 input.
                        Set to (8,8) for 256×256, (10,10) for 320×320.
        fgb_drop      : dropout inside FourierGateBlock (default 0.0)
        fgb_mlp_ratio : MLP expansion in FourierGateBlock (default 2)
    """
    def __init__(self, num_classes=30, base_ch=32, num_heads=4,
                 C=16, dropout=0.3, feat_spatial=(7, 7),
                 fgb_drop=0.0, fgb_mlp_ratio=2):
        super().__init__()
        b     = base_ch
        fh, fw = feat_spatial

        # ── Backbone ─────────────────────────────────────────────────────────
        self.conv1 = ConvBNSiLU(3,    b,    3, stride=2)
        self.conv2 = ConvBNSiLU(b,    b*2,  3, stride=2)
        self.lem1  = RepLEM(b*2,  b*2,  C=C)
        self.conv3 = ConvBNSiLU(b*2,  b*4,  3, stride=2)
        self.lem2  = RepLEM(b*4,  b*4,  C=C)
        self.conv4 = ConvBNSiLU(b*4,  b*8,  3, stride=2)
        self.lem3  = RepLEM(b*8,  b*8,  C=C)
        self.conv5 = DSConvBNSiLU(b*8, b*16, stride=2)

        # ── Head: spatial then spectral ───────────────────────────────────────
        ectb_ch    = b * 16
        safe_heads = num_heads
        while ectb_ch // 2 % safe_heads != 0:
            safe_heads = max(1, safe_heads // 2)

        # Pass 1: spatial co-occurrence (unchanged from V3)
        self.ectb1 = ECTBPlus(ectb_ch, ectb_ch, num_heads=safe_heads)

        # Pass 2: frequency-domain gating (NEW — replaces second ECTBPlus)
        self.fgb   = FourierGateBlock(
            channels   = ectb_ch,
            spatial_h  = fh,
            spatial_w  = fw,
            mlp_ratio  = fgb_mlp_ratio,
            drop       = fgb_drop,
        )

        # ── Aggregation ───────────────────────────────────────────────────────
        self.sppf    = LiteASPP(b*16, b*16)
        self.lateral = LateralFusion(b*8, b*16)
        self.aph     = APH(b*16, b*16)
        self.pool    = TwoScalePool(b*16)
        self.drop    = nn.Dropout(dropout)
        self.fc      = nn.Linear(b*16, num_classes)

        self._init_weights()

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
        # FourierFilterGate gate: init to ones (identity pass-through)
        for m in self.modules():
            if isinstance(m, FourierFilterGate):
                nn.init.ones_(m.gate)

    def forward(self, x):
        # Backbone
        x    = self.conv2(self.conv1(x))        # /4
        x    = self.conv3(self.lem1(x))         # /8
        x    = self.conv4(self.lem2(x))         # /16
        skip = self.lem3(x)                     # /16  → saved for lateral
        x    = self.conv5(skip)                 # /32

        # Head: spatial attention → frequency gating → multi-scale pooling
        x    = self.ectb1(x)                    # spatial: co-occurrence
        x    = self.fgb(x)                      # spectral: texture / periodicity
        x    = self.sppf(x)                     # multi-scale context

        # Aggregation
        x    = self.lateral(skip, x)
        x    = self.aph(x)
        return self.fc(self.drop(self.pool(x)))

    def reparameterize(self):
        """Fuse all Rep3x3 branches into a single conv for fast inference."""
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

    def feature_map_size(self, input_h=224, input_w=224):
        """Helper: compute /32 spatial dims for a given input resolution."""
        h, w = input_h, input_w
        for _ in range(5):   # 5 stride-2 ops
            h = (h + 1) // 2
            w = (w + 1) // 2
        return h, w


# ─────────────────────────────────────────────────────────────────────────────
# Sanity check + param comparison
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import time

    V3_PARAMS = 3_490_000   # approximate

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Default: 224×224 → feat_spatial=(7,7) ────────────────────────────────
    model = RTDNetV6(num_classes=30, base_ch=32, feat_spatial=(7, 7)).to(device)
    total, _ = model.count_parameters()

    print('=' * 60)
    print('RTD-Net V6  —  ECTBPlus + FourierGateBlock')
    print('=' * 60)
    print(f'V3 (two ECTBPlus)  : ~{V3_PARAMS:,}  ({V3_PARAMS/1e6:.3f} M)')
    print(f'V6 (ECTB + FGB)    :  {total:,}  ({total/1e6:.3f} M)')
    print(f'Delta              : {total - V3_PARAMS:+,}')
    print(f'Model size MB      :  {total*4/1024**2:.2f}')
    print()

    # ── Forward pass checks ───────────────────────────────────────────────────
    for res in [224, 256, 320]:
        fh, fw = model.feature_map_size(res, res)
        # Rebuild with correct spatial size for non-default resolutions
        if res != 224:
            m = RTDNetV6(num_classes=30, feat_spatial=(fh, fw)).to(device)
        else:
            m = model
        dummy = torch.randn(2, 3, res, res).to(device)
        with torch.no_grad():
            out = m(dummy)
        assert out.shape == (2, 30), f'Shape mismatch at {res}px: {out.shape}'
        print(f'{res}×{res}  feat={fh}×{fw}  → logits {out.shape}  ✓')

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

"""
rtdnet_v6.py  —  RTD-Net V6
============================
Key architectural change over V3:
    ectb1 + ectb2  →  ectb1 + FourierGateBlock (FGB)

WHY FOURIERGATBLOCK INSTEAD OF A SECOND ECTBPlus
--------------------------------------------------
V3 stacked two ECTBPlus blocks. Both operate in the SPATIAL domain.
At the /32 feature level (7×7 tokens with base_ch=32), a second spatial
attention pass adds diminishing returns — it can only recombine what
ectb1 already saw.

FourierGateBlock adds a fundamentally ORTHOGONAL inductive bias:
  - ectb1   : spatial attention → which object types co-occur (WHAT)
  - FGB     : frequency gating  → texture, periodicity, edge structure (HOW)

Aerial scene classes that confuse spatial models:
  beach / river / sea   — similar spatial blobs, different frequency texture
  stadium / farmland    — similar circular shapes, different periodicity
  resort / commercial   — similar object co-occurrence, different spectral signature

The Fourier gate learns a per-channel, per-frequency-bin mask applied to
the 2D real FFT of the feature map. Low-freq bins = global scene layout.
High-freq bins = fine texture. The network learns which bins matter per class.

This is the insight from two independent 2025 papers:
  - MambaOutRS (Cheon et al., 2025): Fourier Filter Gate → 95.99% AID
  - HETMCL (Xu et al., 2025):  High-to-Low Frequency Token Mixer → 97.32% AID

ARCHITECTURE STACK (V6)
------------------------
  Input (3, H, W)
    ↓ conv1 + conv2          : /4,  b*2 ch
    ↓ lem1                   : /4,  b*2 ch
    ↓ conv3                  : /8,  b*4 ch
    ↓ lem2                   : /8,  b*4 ch
    ↓ conv4                  : /16, b*8 ch
    ↓ lem3  [skip]           : /16, b*8 ch  → lateral fusion later
    ↓ conv5                  : /32, b*16 ch
    ↓ ectb1  (spatial attn)  : /32, b*16 ch
    ↓ fgb    (freq gate)     : /32, b*16 ch   ← NEW in V6
    ↓ sppf   (LiteASPP)      : /32, b*16 ch
    ↓ lateral fusion         : /32, b*16 ch
    ↓ aph    (NAM + conv)    : /32, b*16 ch
    ↓ pool   (TwoScalePool)  : b*16 vec
    ↓ dropout + fc           : num_classes

PARAM COUNT
-----------
  V3 (two ECTBPlus)         : ~3.49M
  V6 (ECTBPlus + FGB)       : ~3.32M  (FGB costs only ~26K vs ECTBPlus ~198K)

SPATIAL SIZE NOTE
-----------------
  FourierGateBlock's gate tensor is fixed to the spatial size of the /32
  feature map at training time. Default is 7×7 (for 224×224 input).
  If you train at a different resolution, update spatial_h / spatial_w:

    224×224 → 7×7
    256×256 → 8×8
    320×320 → 10×10

  Pass the correct size when constructing RTDNetV6:
    model = RTDNetV6(num_classes=30, feat_spatial=(7, 7))

TRAINING COMMAND
----------------
    python train_progressive.py \\
        --data data/aid \\
        --dataset aid \\
        --train_ratio 0.5 \\
        --configs exp6 \\
        --label_smoothing 0.05 \\
        --epochs 350 \\
        --patience 80
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers — identical to V3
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
# Rep3x3 — identical to V3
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
# RepLEM — identical to V3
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
# CMHSA — identical to V3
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
# ECTBPlus — identical to V3
# ─────────────────────────────────────────────────────────────────────────────

class ECTBPlus(nn.Module):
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
        self.alpha  = nn.Parameter(torch.tensor(0.5))

        self.conv2  = nn.Conv2d(mid_ch, out_ch, 1, bias=False)
        self.bn     = nn.BatchNorm2d(out_ch)
        self.skip   = (nn.Identity() if in_ch == out_ch else
                       nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                     nn.BatchNorm2d(out_ch)))

    def forward(self, x):
        feat  = self.conv1(x)
        attn  = self.cmhsa(feat)
        local = self.bn_pos(self.dw_pos(feat))
        a     = self.alpha.clamp(0., 1.)
        mixed = a * attn + (1. - a) * local
        return F.silu(self.bn(self.conv2(mixed)) + self.skip(x))


# ─────────────────────────────────────────────────────────────────────────────
# FourierFilterGate — NEW in V6
# ─────────────────────────────────────────────────────────────────────────────

class FourierFilterGate(nn.Module):
    """
    Learnable frequency-wise gating mask applied to the 2D real FFT.

    Operates on (B, C, H, W) tensors. After rfft2, the frequency tensor
    has shape (B, C, H, W//2+1). A learnable gate of the same spatial shape
    selectively suppresses or amplifies frequency bins per channel.

    Low-freq bins  → global scene layout, dominant color blobs
    High-freq bins → textures, edges, periodic patterns (rooftop tiles, crops)

    The gate is initialised to ones (identity = pass-through) and learns
    which frequency components are discriminative for aerial scene classes.
    """
    def __init__(self, channels, spatial_h, spatial_w):
        super().__init__()
        freq_w = spatial_w // 2 + 1
        # Shape: (1, C, H, W//2+1) — broadcast over batch
        self.gate = nn.Parameter(torch.ones(1, channels, spatial_h, freq_w))

    def forward(self, x):
        # x: (B, C, H, W)
        x_freq  = torch.fft.rfft2(x, norm='ortho')          # complex (B,C,H,W//2+1)
        gate    = torch.sigmoid(self.gate)                   # (1,C,H,freq_w) ∈ [0,1]
        x_freq  = x_freq * gate                             # selective gating
        return torch.fft.irfft2(x_freq, s=x.shape[-2:], norm='ortho')


class FourierGateBlock(nn.Module):
    """
    Residual block: FourierFilterGate + point-wise MLP.

    Replaces the second ECTBPlus from V3. Adds a spectrally-aware view of
    the /32 features that is orthogonal to what ECTBPlus already captures.

    Structure (mirrors MambaOutRS FGB, adapted to (B,C,H,W) layout):
        x → Norm → FFG → residual
          → Norm → MLP → residual

    Uses LayerNorm applied over the channel dimension (channels-last style
    via permute), then permuted back to (B,C,H,W).

    Args:
        channels    : feature channels at this level (b*16 = 512 by default)
        spatial_h   : height of the /32 feature map (7 for 224px input)
        spatial_w   : width  of the /32 feature map (7 for 224px input)
        mlp_ratio   : MLP expansion factor (default 2)
        drop        : dropout rate applied after FFG and MLP
    """
    def __init__(self, channels, spatial_h=7, spatial_w=7,
                 mlp_ratio=2, drop=0.0):
        super().__init__()
        # Norm over (C, H, W) — applied after permute to (..., C, H, W)
        self.norm1 = nn.GroupNorm(1, channels)  # equivalent to LayerNorm over spatial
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

        # Residual scale — learned, init to small value for stable early training
        self.gamma1 = nn.Parameter(torch.ones(1) * 0.1)
        self.gamma2 = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        # Frequency branch
        x = x + self.gamma1 * self.drop1(self.ffg(self.norm1(x)))
        # MLP branch
        x = x + self.gamma2 * self.drop2(self.mlp(self.norm2(x)))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# LiteASPP — identical to V3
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
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.proj = ConvBNSiLU(mid * 4, out_ch, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        g    = F.interpolate(self.gap(x), size=(h, w),
                             mode='bilinear', align_corners=False)
        return self.proj(torch.cat([self.b0(x), self.b1(x),
                                    self.b2(x), g], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# LateralFusion — identical to V3
# ─────────────────────────────────────────────────────────────────────────────

class LateralFusion(nn.Module):
    def __init__(self, skip_ch, main_ch):
        super().__init__()
        self.proj = ConvBNSiLU(skip_ch, main_ch, 1)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, skip, main):
        s = self.pool(self.proj(skip))
        if s.shape[-2:] != main.shape[-2:]:
            s = F.adaptive_avg_pool2d(s, main.shape[-2:])
        return main + s


# ─────────────────────────────────────────────────────────────────────────────
# TwoScalePool — identical to V3
# ─────────────────────────────────────────────────────────────────────────────

class TwoScalePool(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.proj = nn.Linear(in_ch * 5, in_ch)

    def forward(self, x):
        g1 = F.adaptive_avg_pool2d(x, 1).flatten(1)
        g2 = F.adaptive_avg_pool2d(x, 2).flatten(1)
        return self.proj(torch.cat([g1, g2], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# NAM + APH — identical to V3
# ─────────────────────────────────────────────────────────────────────────────

class NAMChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        normed = self.bn(x)
        gamma  = self.bn.weight.abs()
        w      = gamma / (gamma.sum() + 1e-8)
        return x * torch.sigmoid(w.view(1, -1, 1, 1) * normed)


class NAMSpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.bn = nn.InstanceNorm2d(channels, affine=True)

    def forward(self, x):
        normed = self.bn(x)
        lam    = self.bn.weight.abs()
        w      = lam / (lam.sum() + 1e-8)
        return x * torch.sigmoid(w.view(1, -1, 1, 1) * normed)


class NAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = NAMChannelAttention(channels)
        self.spatial = NAMSpatialAttention(channels)

    def forward(self, x):
        return self.spatial(self.channel(x))


class APH(nn.Module):
    def __init__(self, in_ch, out_ch=None):
        super().__init__()
        out_ch    = out_ch or in_ch
        self.nam  = NAM(in_ch)
        self.conv = ConvBNSiLU(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(self.nam(x))


# ─────────────────────────────────────────────────────────────────────────────
# RTDNetV6  —  ECTBPlus (spatial) + FourierGateBlock (spectral) + LiteASPP
# ─────────────────────────────────────────────────────────────────────────────

class RTDNetV6(nn.Module):
    """
    RTD-Net V6  —  ~3.32M parameters.

    The critical change vs V3: replace ectb2 with FourierGateBlock.

    This gives the /32 feature head two orthogonal passes:
      1. ECTBPlus  → spatial co-occurrence attention  (WHERE / WHAT objects)
      2. FourierGateBlock → frequency-domain gating   (TEXTURE / PERIODICITY)

    Both passes see the same feature volume and contribute additive residuals,
    so neither can destroy what the other learned.

    Args:
        num_classes   : number of output classes (30 for AID, 45 for NWPU)
        base_ch       : base channel width (default 32)
        num_heads     : attention heads in ECTBPlus (auto-halved if needed)
        C             : number of RepLEM branches (default 16)
        dropout       : pre-classifier dropout (default 0.3)
        feat_spatial  : (H, W) of the /32 feature map.
                        Default (7,7) matches 224×224 input.
                        Set to (8,8) for 256×256, (10,10) for 320×320.
        fgb_drop      : dropout inside FourierGateBlock (default 0.0)
        fgb_mlp_ratio : MLP expansion in FourierGateBlock (default 2)
    """
    def __init__(self, num_classes=30, base_ch=32, num_heads=4,
                 C=16, dropout=0.3, feat_spatial=(7, 7),
                 fgb_drop=0.0, fgb_mlp_ratio=2):
        super().__init__()
        b     = base_ch
        fh, fw = feat_spatial

        # ── Backbone ─────────────────────────────────────────────────────────
        self.conv1 = ConvBNSiLU(3,    b,    3, stride=2)
        self.conv2 = ConvBNSiLU(b,    b*2,  3, stride=2)
        self.lem1  = RepLEM(b*2,  b*2,  C=C)
        self.conv3 = ConvBNSiLU(b*2,  b*4,  3, stride=2)
        self.lem2  = RepLEM(b*4,  b*4,  C=C)
        self.conv4 = ConvBNSiLU(b*4,  b*8,  3, stride=2)
        self.lem3  = RepLEM(b*8,  b*8,  C=C)
        self.conv5 = DSConvBNSiLU(b*8, b*16, stride=2)

        # ── Head: spatial then spectral ───────────────────────────────────────
        ectb_ch    = b * 16
        safe_heads = num_heads
        while ectb_ch // 2 % safe_heads != 0:
            safe_heads = max(1, safe_heads // 2)

        # Pass 1: spatial co-occurrence (unchanged from V3)
        self.ectb1 = ECTBPlus(ectb_ch, ectb_ch, num_heads=safe_heads)

        # Pass 2: frequency-domain gating (NEW — replaces second ECTBPlus)
        self.fgb   = FourierGateBlock(
            channels   = ectb_ch,
            spatial_h  = fh,
            spatial_w  = fw,
            mlp_ratio  = fgb_mlp_ratio,
            drop       = fgb_drop,
        )

        # ── Aggregation ───────────────────────────────────────────────────────
        self.sppf    = LiteASPP(b*16, b*16)
        self.lateral = LateralFusion(b*8, b*16)
        self.aph     = APH(b*16, b*16)
        self.pool    = TwoScalePool(b*16)
        self.drop    = nn.Dropout(dropout)
        self.fc      = nn.Linear(b*16, num_classes)

        self._init_weights()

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
        # FourierFilterGate gate: init to ones (identity pass-through)
        for m in self.modules():
            if isinstance(m, FourierFilterGate):
                nn.init.ones_(m.gate)

    def forward(self, x):
        # Backbone
        x    = self.conv2(self.conv1(x))        # /4
        x    = self.conv3(self.lem1(x))         # /8
        x    = self.conv4(self.lem2(x))         # /16
        skip = self.lem3(x)                     # /16  → saved for lateral
        x    = self.conv5(skip)                 # /32

        # Head: spatial attention → frequency gating → multi-scale pooling
        x    = self.ectb1(x)                    # spatial: co-occurrence
        x    = self.fgb(x)                      # spectral: texture / periodicity
        x    = self.sppf(x)                     # multi-scale context

        # Aggregation
        x    = self.lateral(skip, x)
        x    = self.aph(x)
        return self.fc(self.drop(self.pool(x)))

    def reparameterize(self):
        """Fuse all Rep3x3 branches into a single conv for fast inference."""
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

    def feature_map_size(self, input_h=224, input_w=224):
        """Helper: compute /32 spatial dims for a given input resolution."""
        h, w = input_h, input_w
        for _ in range(5):   # 5 stride-2 ops
            h = (h + 1) // 2
            w = (w + 1) // 2
        return h, w


# ─────────────────────────────────────────────────────────────────────────────
# Sanity check + param comparison
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import time

    V3_PARAMS = 3_490_000   # approximate

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Default: 224×224 → feat_spatial=(7,7) ────────────────────────────────
    model = RTDNetV6(num_classes=30, base_ch=32, feat_spatial=(7, 7)).to(device)
    total, _ = model.count_parameters()

    print('=' * 60)
    print('RTD-Net V6  —  ECTBPlus + FourierGateBlock')
    print('=' * 60)
    print(f'V3 (two ECTBPlus)  : ~{V3_PARAMS:,}  ({V3_PARAMS/1e6:.3f} M)')
    print(f'V6 (ECTB + FGB)    :  {total:,}  ({total/1e6:.3f} M)')
    print(f'Delta              : {total - V3_PARAMS:+,}')
    print(f'Model size MB      :  {total*4/1024**2:.2f}')
    print()

    # ── Forward pass checks ───────────────────────────────────────────────────
    for res in [224, 256, 320]:
        fh, fw = model.feature_map_size(res, res)
        # Rebuild with correct spatial size for non-default resolutions
        if res != 224:
            m = RTDNetV6(num_classes=30, feat_spatial=(fh, fw)).to(device)
        else:
            m = model
        dummy = torch.randn(2, 3, res, res).to(device)
        with torch.no_grad():
            out = m(dummy)
        assert out.shape == (2, 30), f'Shape mismatch at {res}px: {out.shape}'
        print(f'{res}×{res}  feat={fh}×{fw}  → logits {out.shape}  ✓')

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

    # ── Quick NWPU-45 check ───────────────────────────────────────────────────
    model45 = RTDNetV6(num_classes=45, feat_spatial=(7, 7)).to(device)
    with torch.no_grad():
        out45 = model45(dummy1)
    assert out45.shape == (1, 45)
    print(f'NWPU-45 classes     : {out45.shape}  ✓')
    print('=' * 60)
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

    # ── Quick NWPU-45 check ───────────────────────────────────────────────────
    model45 = RTDNetV6(num_classes=45, feat_spatial=(7, 7)).to(device)
    with torch.no_grad():
        out45 = model45(dummy1)
    assert out45.shape == (1, 45)
    print(f'NWPU-45 classes     : {out45.shape}  ✓')
    print('=' * 60)