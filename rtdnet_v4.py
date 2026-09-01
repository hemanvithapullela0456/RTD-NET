"""
rtdnet_v3_final.py  —  RTD-Net V3 (Final)
==========================================
Changes over rtdnet_v2.py:
    Two differentiated ECTB blocks instead of one:
        ectb1  = ECTBLocal   (local-biased,  alpha_init=0.3, BN, no FFN)
        ectb2  = ECTBGlobal  (global-biased, alpha_init=0.7, FFN + LayerNorm)

    LEM is UNCHANGED from V2 — three separate RepLEM blocks at b*2 / b*4 / b*8.

WHY DIFFERENTIATED ECTBs (TRS-inspired)
-----------------------------------------
Stacking two identical ECTBPlus blocks gives diminishing returns — the second
block sees already-attended features and tends to learn redundant patterns.

TRS (Zhang et al., 2021) solves this with a "CNN-like → Transformer-like"
progression where each stage has a distinct role:
    MHSA-Bottleneck      →  heavier on local conv, lighter on global attention
    Transformer Encoder  →  pure attention + FFN, LayerNorm

We apply the same principle:
    ECTBLocal   = MHSA-Bottleneck analogue  (alpha=0.3: DW conv dominates)
    ECTBGlobal  = Transformer encoder analogue (alpha=0.7: attention dominates
                  + FFN with 2x expansion + LayerNorm)

Three concrete differences that force differentiation:
    1. alpha initialisation  (0.3 vs 0.7)
    2. FFN block in ECTBGlobal (Linear -> GeLU -> Linear, ffn_expand x hidden)
    3. LayerNorm on FFN output vs BN throughout ECTBLocal

PARAM BUDGET
-------------
ECTBLocal  (b*16=512ch, mid=256, heads=4):  same as original ECTBPlus ~198K
ECTBGlobal (b*16=512ch, FFN 2x expand)  :  198K + 2x(512x1024) ~1.25M
Total model                              :  ~3.29M + 198K + 1.25M ~4.74M

If budget is tight, pass ffn_expand=1 to ECTBGlobal:
    FFN ~ 2x(512x512) ~525K  ->  total ~4.0M

FORWARD ORDER
--------------
conv5 -> ectb1 (local) -> ectb2 (global) -> sppf -> lateral -> aph -> pool -> fc

TRAINING COMMAND
-----------------
python train_progressive.py \\
    --data data/aid \\
    --dataset aid \\
    --train_ratio 0.5 \\
    --configs exp4 \\
    --label_smoothing 0.05 \\
    --epochs 350 \\
    --patience 80
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Shared helpers
# =============================================================================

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


# =============================================================================
# Rep3x3
# =============================================================================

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


# =============================================================================
# RepLEM  (unchanged from V2)
# =============================================================================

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


# =============================================================================
# CMHSA  (unchanged from V2)
# =============================================================================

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


# =============================================================================
# ECTBLocal  --  pass 1, CNN-like  (MHSA-Bottleneck analogue from TRS)
#
# alpha_init = 0.3  ->  DW positional conv dominates, attention refines
# Normalisation    : BatchNorm throughout (still in CNN territory)
# No FFN           : cheap, spatially aware, learns "what co-occurs where"
# =============================================================================

class ECTBLocal(nn.Module):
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
        # alpha=0.3 -> local DW path dominates
        self.alpha  = nn.Parameter(torch.tensor(0.3))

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


# =============================================================================
# ECTBGlobal  --  pass 2, Transformer-like  (Transformer encoder analogue)
#
# alpha_init = 0.7  ->  attention dominates, DW conv adds positional grounding
# FFN block  : LayerNorm -> Linear -> GeLU -> Dropout -> Linear -> Dropout
# LayerNorm  : on FFN output (sequence-level reasoning like TRS encoder)
#
# Three things that make this genuinely different from ECTBLocal:
#   1. alpha init 0.7 vs 0.3
#   2. FFN with residual connection
#   3. LayerNorm instead of BN on the FFN path
# =============================================================================

class ECTBGlobal(nn.Module):
    def __init__(self, in_ch, out_ch=None, num_heads=4, ffn_expand=2):
        super().__init__()
        out_ch = out_ch or in_ch
        mid_ch = max(in_ch // 2, 1)
        while mid_ch % num_heads != 0:
            num_heads = max(1, num_heads // 2)

        # --- Attention path (same structure as ECTBLocal) ---
        self.conv1  = ConvBNSiLU(in_ch, mid_ch, 1)
        self.cmhsa  = CMHSA(mid_ch, num_heads=num_heads)
        self.dw_pos = nn.Conv2d(mid_ch, mid_ch, 3, 1, 1,
                                groups=mid_ch, bias=False)
        self.bn_pos = nn.BatchNorm2d(mid_ch)
        # alpha=0.7 -> attention dominates
        self.alpha  = nn.Parameter(torch.tensor(0.7))

        self.conv2  = nn.Conv2d(mid_ch, out_ch, 1, bias=False)
        self.bn     = nn.BatchNorm2d(out_ch)
        self.skip   = (nn.Identity() if in_ch == out_ch else
                       nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                     nn.BatchNorm2d(out_ch)))

        # --- FFN block (the key differentiator vs ECTBLocal) ---
        # Mirrors TRS Transformer encoder: LN -> FC1 -> GeLU -> FC2 -> LN
        ffn_hidden   = out_ch * ffn_expand
        self.ffn_ln1 = nn.LayerNorm(out_ch)
        self.ffn_fc1 = nn.Linear(out_ch, ffn_hidden)
        self.ffn_act = nn.GELU()
        self.ffn_drop= nn.Dropout(0.1)
        self.ffn_fc2 = nn.Linear(ffn_hidden, out_ch)
        self.ffn_ln2 = nn.LayerNorm(out_ch)

    def forward(self, x):
        B, C, H, W = x.shape

        # --- Attention + local mix (identical to ECTBLocal) ---
        feat  = self.conv1(x)
        attn  = self.cmhsa(feat)
        local = self.bn_pos(self.dw_pos(feat))
        a     = self.alpha.clamp(0., 1.)
        mixed = a * attn + (1. - a) * local
        y     = F.silu(self.bn(self.conv2(mixed)) + self.skip(x))

        # --- FFN refinement ---
        # Flatten spatial dims for LN + Linear, then restore
        y_seq = y.permute(0, 2, 3, 1).reshape(B * H * W, C)    # (BHW, C)
        y_seq = y_seq + self.ffn_drop(
                    self.ffn_fc2(
                        self.ffn_drop(
                            self.ffn_act(
                                self.ffn_fc1(self.ffn_ln1(y_seq))))))
        y_seq = self.ffn_ln2(y_seq)
        y     = y_seq.reshape(B, H, W, C).permute(0, 3, 1, 2)  # (B, C, H, W)

        return y


# =============================================================================
# LiteASPP
# =============================================================================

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


# =============================================================================
# LateralFusion
# =============================================================================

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


# =============================================================================
# TwoScalePool
# =============================================================================

class TwoScalePool(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.proj = nn.Linear(in_ch * 5, in_ch)

    def forward(self, x):
        g1 = F.adaptive_avg_pool2d(x, 1).flatten(1)
        g2 = F.adaptive_avg_pool2d(x, 2).flatten(1)
        return self.proj(torch.cat([g1, g2], dim=1))


# =============================================================================
# NAM + APH
# =============================================================================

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


# =============================================================================
# RTDNetV3  --  final
# =============================================================================

class RTDNetV4(nn.Module):
    """
    RTD-Net V4 (Final)

    Architecture
    ------------
    Backbone  : conv1 -> conv2 -> lem1 -> conv3 -> lem2 -> conv4 -> lem3 -> conv5
    ECTB pair : ECTBLocal  (pass 1: local-biased, alpha=0.3, no FFN)
                ECTBGlobal (pass 2: global-biased, alpha=0.7, FFN + LayerNorm)
    Neck      : LiteASPP -> LateralFusion -> APH
    Head      : TwoScalePool -> Dropout -> Linear

    Parameter estimate (base_ch=32)
    --------------------------------
    ffn_expand=1  ->  ~4.0M
    ffn_expand=2  ->  ~4.7M  (default, recommended)
    """

    def __init__(self, num_classes=30, base_ch=32, num_heads=4,
                 C=16, dropout=0.3, ffn_expand=2):
        super().__init__()
        b = base_ch

        # Backbone
        self.conv1 = ConvBNSiLU(3,   b,    3, stride=2)
        self.conv2 = ConvBNSiLU(b,   b*2,  3, stride=2)
        self.lem1  = RepLEM(b*2, b*2, C=C)
        self.conv3 = ConvBNSiLU(b*2, b*4,  3, stride=2)
        self.lem2  = RepLEM(b*4, b*4, C=C)
        self.conv4 = ConvBNSiLU(b*4, b*8,  3, stride=2)
        self.lem3  = RepLEM(b*8, b*8, C=C)
        self.conv5 = DSConvBNSiLU(b*8, b*16, stride=2)

        # Resolve safe head count for ECTB mid_ch = ectb_ch // 2
        ectb_ch    = b * 16
        safe_heads = num_heads
        while (ectb_ch // 2) % safe_heads != 0:
            safe_heads = max(1, safe_heads // 2)

        # Differentiated ECTB pair
        self.ectb1 = ECTBLocal(ectb_ch, ectb_ch, num_heads=safe_heads)
        self.ectb2 = ECTBGlobal(ectb_ch, ectb_ch,
                                num_heads=safe_heads,
                                ffn_expand=ffn_expand)

        # Neck + head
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
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None: nn.init.ones_(m.weight)
                if m.bias   is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # Backbone
        x    = self.conv2(self.conv1(x))      # /4,  b*2
        x    = self.conv3(self.lem1(x))       # /8,  b*4
        x    = self.conv4(self.lem2(x))       # /16, b*8
        skip = self.lem3(x)                    # /16, b*8  saved for lateral
        x    = self.conv5(skip)                # /32, b*16

        # Differentiated ECTB pair
        x    = self.ectb1(x)                   # local pass  (CNN-like)
        x    = self.sppf(self.ectb2(x))        # global pass (Transformer-like) -> SPPF

        # Neck + head
        x    = self.lateral(skip, x)
        x    = self.aph(x)
        return self.fc(self.drop(self.pool(x)))

    def reparameterize(self):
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


# =============================================================================
# Sanity check
# =============================================================================

if __name__ == '__main__':
    import time

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('--- Parameter counts ---')
    for ffn_exp in [1, 2]:
        m = RTDNetV4(num_classes=30, base_ch=32, ffn_expand=ffn_exp).to(device)
        total, _ = m.count_parameters()
        print(f'  ffn_expand={ffn_exp}  ->  {total:,} params  ({total/1e6:.2f}M)')

    print('\n--- Shape checks ---')
    model = RTDNetV4(num_classes=30, base_ch=32, ffn_expand=2).to(device)
    for res in [224, 640]:
        dummy = torch.randn(2, 3, res, res).to(device)
        with torch.no_grad():
            out = model(dummy)
        assert out.shape == (2, 30), f'shape mismatch at {res}px'
        print(f'  {res}x{res} -> {out.shape}  OK')

    print('\n--- Latency (224px, bs=1) ---')
    model.eval()
    dummy1 = torch.randn(1, 3, 224, 224).to(device)
    with torch.no_grad():
        for _ in range(5): model(dummy1)
        t0 = time.perf_counter()
        for _ in range(100): model(dummy1)
    ms = (time.perf_counter() - t0) / 100 * 1000
    print(f'  {ms:.1f} ms  (~{1000/ms:.0f} FPS)')

    print('\n--- Reparameterize ---')
    model.reparameterize()
    total_fused, _ = model.count_parameters()
    print(f'  After fuse: {total_fused:,}  ({total_fused/1e6:.2f}M)')
    with torch.no_grad():
        out2 = model(dummy1)
    print(f'  Post-fuse forward: {out2.shape}  OK')

    print('\n--- Alpha values (role separation) ---')
    print(f'  ECTBLocal  alpha: {model.ectb1.alpha.item():.3f}  (init 0.3 -> local-biased)')
    print(f'  ECTBGlobal alpha: {model.ectb2.alpha.item():.3f}  (init 0.7 -> global-biased)')