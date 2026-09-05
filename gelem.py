"""
gelem.py  —  GE-LEM: Grouped-Equivalent Local Enhancement Module
=================================================================
An exact structural reformulation of RTD-Net's RepLEM. Same parameters, same
function (bit-comparable outputs), an order of magnitude fewer kernel
launches.

THE PROBLEM
───────────
RepLEM builds C = 16 parallel branches and runs them in a Python loop:

    feat = conv1(x)                                       # in_ch -> in_ch//2
    out  = bn(conv2(cat([b(feat) for b in self.branches])))
    return silu(out + skip(x))

each branch being  ConvBNSiLU(mid_ch -> br_ch, 1x1) -> Rep3x3(br_ch),
where br_ch = max(in_ch // 32, 1). For lem1 (in_ch = 64) that is br_ch = 2.

So the module issues 16 x (conv1x1 + BN + SiLU + conv3x3 + SiLU) ~= 80 kernel
launches over 2-channel tensors. There is essentially no arithmetic in any of
them -- the cost is dispatch and memory traffic, which FLOPs does not count.
Measured on exp8 @224px, 1 thread: lem1/lem2/lem3 together take 28.4 % of the
forward pass for 4.5 % of the parameters (lem1 alone is 46x its parameter
share).

THE REFORMULATION
─────────────────
The C branches are a block-diagonal computation, so they collapse exactly:

  1. C parallel Conv1x1(mid_ch -> br_ch) whose outputs are concatenated
     == ONE Conv1x1(mid_ch -> C*br_ch).  Each branch already sees every input
     channel, so this is a pure output-channel partition. Exact.
  2. C parallel BatchNorm(br_ch) == ONE BatchNorm(C*br_ch). BN is per-channel.
     Exact.
  3. SiLU is elementwise. Exact.
  4. C parallel Conv3x3(br_ch -> br_ch), each applied to its own channel
     block == ONE Conv3x3(C*br_ch -> C*br_ch, groups=C). PyTorch's grouped
     conv splits the input into `groups` contiguous blocks in exactly the
     concat order, and its weight layout (out, in/groups, kH, kW) is the
     branch weights stacked along dim 0. Exact.

Rep3x3.reparameterize() already collapses each branch's 3-branch 3x3/1x1/
identity structure into a single Conv2d(br, br, 3, padding=1, bias=True), so
step 4 applies directly to a fused RepLEM.

Result: ~80 launches -> 5. Identical parameter count, identical output.

`convert(replem)` performs the weight transfer, and `verify()` in __main__
asserts the outputs match to floating-point tolerance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtdnet_v3 import ConvBNSiLU, RepLEM


class GELEM(nn.Module):
    """Grouped-equivalent LEM. Drop-in replacement for RepLEM."""

    def __init__(self, in_ch, out_ch=None, C=16):
        super().__init__()
        out_ch = out_ch or in_ch
        mid_ch = max(in_ch // 2, 1)
        br_ch = max(in_ch // 32, 1)
        self.C, self.br_ch, self.tot = C, br_ch, C * br_ch

        self.conv1 = ConvBNSiLU(in_ch, mid_ch, 1)
        # step 1 + 2: all C branch 1x1 convs and BNs, merged
        self.br_pw = nn.Conv2d(mid_ch, self.tot, 1, bias=False)
        self.br_bn = nn.BatchNorm2d(self.tot)
        # step 4: all C branch 3x3 convs as one grouped conv
        self.br_dw = nn.Conv2d(self.tot, self.tot, 3, 1, 1,
                               groups=C, bias=True)
        self.conv2 = nn.Conv2d(self.tot, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.skip = (nn.Identity() if in_ch == out_ch else
                     nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                   nn.BatchNorm2d(out_ch)))

    def forward(self, x):
        feat = self.conv1(x)
        h = F.silu(self.br_bn(self.br_pw(feat)))
        h = F.silu(self.br_dw(h))
        return F.silu(self.bn(self.conv2(h)) + self.skip(x))


@torch.no_grad()
def convert(src: RepLEM) -> GELEM:
    """Build a GELEM carrying src's weights exactly. src must be fused."""
    for b in src.branches:
        if not b[1]._fused:
            b[1].reparameterize()

    in_ch = src.conv1.conv.in_channels
    out_ch = src.conv2.out_channels
    dst = GELEM(in_ch, out_ch, C=src.C)

    dst.conv1.load_state_dict(src.conv1.state_dict())

    # step 1: stack the per-branch 1x1 weights along output channels
    dst.br_pw.weight.copy_(torch.cat([b[0].conv.weight for b in src.branches],
                                     dim=0))
    # step 2: concatenate the per-branch BN statistics
    for attr in ("weight", "bias", "running_mean", "running_var"):
        getattr(dst.br_bn, attr).copy_(
            torch.cat([getattr(b[0].bn, attr) for b in src.branches], dim=0))
    dst.br_bn.eps = src.branches[0][0].bn.eps

    # step 4: stack the fused 3x3 kernels -> (C*br, br, 3, 3) block-diagonal
    dst.br_dw.weight.copy_(
        torch.cat([b[1]._fused_conv.weight for b in src.branches], dim=0))
    dst.br_dw.bias.copy_(
        torch.cat([b[1]._fused_conv.bias for b in src.branches], dim=0))

    dst.conv2.load_state_dict(src.conv2.state_dict())
    dst.bn.load_state_dict(src.bn.state_dict())
    if not isinstance(src.skip, nn.Identity):
        dst.skip.load_state_dict(src.skip.state_dict())
    return dst


class BSRepLEM(RepLEM):
    """RepLEM + branch-level stochastic masking (BS-LEM).

    The equivalence proof above shows RepLEM's C branches are exactly
    block-diagonal, i.e. C genuinely independent computational paths -- the
    module is structurally an ensemble. BS-LEM exploits that at TRAINING time
    by randomly dropping whole paths, which is structured regularisation
    aligned to the architecture's real independence structure rather than to
    arbitrary channels. Plain feature dropout is weak on convnets because
    spatial activations are correlated; masking independent paths is the same
    mechanism that makes DropPath / stochastic depth work.

    Implicitly ensembles over 2**C weight-sharing sub-networks. Inference cost
    is exactly zero: inverted-dropout scaling makes eval an identity, and the
    parameter count is unchanged.

    Deliberately subclasses RepLEM rather than GELEM. GELEM's `br_dw`
    corresponds to an ALREADY-FUSED Rep3x3, so training in that form would
    discard the reparameterisable multi-branch structure that helps
    optimisation. GE-LEM stays a post-training transform, so the two
    contributions compose: train with BS-LEM, deploy through convert().
    """

    def __init__(self, in_ch, out_ch=None, C=16, branch_drop=0.0):
        super().__init__(in_ch, out_ch, C)
        assert 0.0 <= branch_drop < 1.0, f"branch_drop must be in [0,1): {branch_drop}"
        self.branch_drop = branch_drop
        self.br_ch = max(in_ch // 32, 1)   # RepLEM computes this locally

    def forward(self, x):
        feat = self.conv1(x)
        h = torch.cat([b(feat) for b in self.branches], dim=1)
        if self.training and self.branch_drop > 0:
            # Per-sample mask over the C groups: every image in the batch sees
            # a different sub-network, which regularises harder than one mask
            # per batch. repeat_interleave expands the C group mask to the
            # C*br_ch concatenated channels, matching the concat order that
            # convert() relies on.
            keep = (torch.rand(x.size(0), self.C, 1, 1, device=x.device)
                    >= self.branch_drop).to(h.dtype)
            keep = keep / (1.0 - self.branch_drop)   # inverted dropout
            h = h * keep.repeat_interleave(self.br_ch, dim=1)
        return F.silu(self.bn(self.conv2(h)) + self.skip(x))


def _check_bslem():
    """Unit checks 1-6 from the plan.

    BatchNorm makes these easy to get wrong: a train-mode forward mutates
    running stats, and train mode normalises with BATCH stats while eval uses
    running stats. So every comparison below reloads a pristine state_dict
    first, and equivalence is only ever asserted between modules in the SAME
    mode.
    """
    import copy
    torch.manual_seed(0)
    in_ch, hw, C = 64, 28, 16
    x = torch.randn(4, in_ch, hw, hw)

    ref = RepLEM(in_ch, in_ch, C=C)
    pristine = copy.deepcopy(ref.state_dict())
    bs0 = BSRepLEM(in_ch, in_ch, C=C, branch_drop=0.0)
    bs2 = BSRepLEM(in_ch, in_ch, C=C, branch_drop=0.2)

    def sync():
        for m in (ref, bs0, bs2):
            m.load_state_dict(copy.deepcopy(pristine))

    # 4. parameter count unchanged
    p_ref = sum(p.numel() for p in ref.parameters())
    assert p_ref == sum(p.numel() for p in bs2.parameters()), "param mismatch"
    print(f"  [4] params unchanged: {p_ref:,}")

    # 1. p=0 is exact, in both modes (re-synced per mode so the train-mode
    #    forward's running-stat update cannot leak into the eval comparison)
    for mode in ("train", "eval"):
        sync()
        getattr(ref, mode)(); getattr(bs0, mode)()
        with torch.no_grad():
            d = (ref(x) - bs0(x)).abs().max().item()
        assert d == 0.0, f"p=0 not exact in {mode}: {d}"
    print("  [1] p=0 bitwise identical to RepLEM (train and eval)")

    # 2. eval is a no-op regardless of p -- the property that matters for
    #    inference
    sync()
    ref.eval(); bs2.eval()
    with torch.no_grad():
        d = (ref(x) - bs2(x)).abs().max().item()
    assert d == 0.0, f"eval not a no-op: {d}"
    print("  [2] eval independent of p (exact no-op)")

    # 3. inverted-dropout scaling preserves expectation. Tested on the mask
    #    itself rather than on module outputs: masking perturbs the batch
    #    statistics BN normalises with, so an output-level comparison would
    #    measure BN, not the scaling.
    torch.manual_seed(1)
    n, p = 20000, 0.2
    keep = (torch.rand(n, C, 1, 1) >= p).float() / (1.0 - p)
    mean = keep.mean().item()
    assert abs(mean - 1.0) < 0.01, f"E[keep] = {mean}, expected 1.0"
    frac0 = (keep == 0).float().mean().item()
    assert abs(frac0 - p) < 0.01, f"drop rate {frac0}, expected {p}"
    print(f"  [3] E[keep] = {mean:.4f} (target 1.0), "
          f"drop rate {frac0:.4f} (target {p})")

    # 6. mask granularity lines up with the C groups
    bs = BSRepLEM(in_ch, in_ch, C=C, branch_drop=0.5).train()
    feat = bs.conv1(x[:1])
    h = torch.cat([b(feat) for b in bs.branches], dim=1)
    keep = torch.ones(1, C, 1, 1)
    keep[0, 3] = 0.0
    masked = h * keep.repeat_interleave(bs.br_ch, dim=1)
    zeroed = (masked[0].flatten(1).abs().sum(1) == 0).sum().item()
    assert zeroed == bs.br_ch, f"expected {bs.br_ch} zero channels, got {zeroed}"
    lo, hi = 3 * bs.br_ch, 4 * bs.br_ch
    assert masked[0, lo:hi].abs().sum().item() == 0.0, "wrong block zeroed"
    print(f"  [6] dropping group 3 zeroes exactly channels {lo}:{hi} "
          f"({bs.br_ch} of {C*bs.br_ch})")

    # 5. GE-LEM conversion still works on a BS-LEM module
    bs2.eval()
    for b in bs2.branches:
        b[1].reparameterize()
    ge = convert(bs2).eval()
    with torch.no_grad():
        d = (bs2(x) - ge(x)).abs().max().item()
    assert d < 1e-4, f"convert() broke on BS-LEM: {d}"
    print(f"  [5] convert() on a BS-LEM module still exact (max diff {d:.2e})")
    print("\n  all BS-LEM checks passed\n")


if __name__ == "__main__":
    import time
    torch.set_num_threads(1)
    print("\n  BS-LEM unit checks\n")
    _check_bslem()
    torch.manual_seed(0)
    print("  GE-LEM equivalence and speed check (1 thread)\n")
    torch.set_num_threads(1)
    print(f"  {'in_ch':>7}{'HxW':>9}{'params src':>12}{'params dst':>12}"
          f"{'max |diff|':>13}{'RepLEM ms':>11}{'GELEM ms':>10}{'speedup':>9}")
    print("  " + "-" * 84)

    for in_ch, hw in ((64, 56), (128, 28), (256, 14)):
        src = RepLEM(in_ch, in_ch, C=16).eval()
        for b in src.branches:
            b[1].reparameterize()
        dst = convert(src).eval()

        x = torch.randn(1, in_ch, hw, hw)
        with torch.no_grad():
            a, b_ = src(x), dst(x)
            diff = (a - b_).abs().max().item()

            def bench(m, runs=60):
                for _ in range(8):
                    m(x)
                t0 = time.perf_counter()
                for _ in range(runs):
                    m(x)
                return (time.perf_counter() - t0) / runs * 1000

            t_src, t_dst = bench(src), bench(dst)

        ps = sum(p.numel() for p in src.parameters())
        pd = sum(p.numel() for p in dst.parameters())
        print(f"  {in_ch:>7}{f'{hw}x{hw}':>9}{ps:>12,}{pd:>12,}"
              f"{diff:>13.2e}{t_src:>11.3f}{t_dst:>10.3f}"
              f"{t_src/t_dst:>8.2f}x")
        assert diff < 1e-4, f"NOT equivalent: {diff}"
        assert ps == pd, f"param mismatch {ps} vs {pd}"

    print("\n  all equivalent (max diff < 1e-4) and parameter-identical\n")
