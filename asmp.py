"""
asmp.py  —  ASMP: Anisotropy-aware Spatial Moment Pooling
==========================================================
A parameter-free pooling operator that keeps the spatial GEOMETRY of each
channel's response instead of collapsing it to a scalar.

WHY
───
RTD-Net's errors on AID are geometric, not textural. From the confusion matrix
of runs/final/aid_split50_20260422_034919:

    11  Bridge -> Pond        a linear structure SPANNING water
    10  Center -> Square      arrangement of building mass
    10  River  -> Pond        ELONGATION -- identical water texture
     9  Stadium -> Playground scale and field geometry
     9  Resort -> Park        built-vs-open layout

The classes bleeding the most samples (Bridge 34, Square 32, School 29,
Center 26, River 26, Park 26) are all defined by how things are ARRANGED. A
river and a pond are the same water; a river is elongated.

At 224 px the /32 map is 7x7 -- 49 positions of rich features. The model
computes that geometry and then throws it away: CheapTwoScalePool reduces each
channel to a 1x1 GeM value plus four 2x2 cells. Elongation, extent and
orientation coherence never reach the classifier.

THE DESCRIPTORS
───────────────
Treat each channel's rectified response as a spatial distribution p_c over a
normalised grid (x, y) in [-1, 1]^2 centred on the image, then take its first
and second moments:

    mu = (E[x], E[y])                          first moments
    S  = [[Var x, Cov xy], [Cov xy, Var y]]     second central moments

and reduce them to three scalars per channel:

    r = ||mu||                                  radial offset of the response
    t = trace(S) = Sxx + Syy                    spatial spread
    a = sqrt((Sxx-Syy)^2 + 4 Sxy^2) / t         anisotropy, in [0, 1]

`a` is the River/Pond discriminator: an elongated response gives a -> 1, an
isotropic one a -> 0. `t` separates Stadium from Playground by extent. `r`
distinguishes central from peripheral firing.

DIHEDRAL INVARIANCE (the reason these three, and not the raw moments)
─────────────────────────────────────────────────────────────────────
Aerial imagery has no canonical orientation, and the training pipeline in
augmentations.py applies RandomHorizontalFlip + RandomVerticalFlip +
RandomRotation(90). Raw mu and Sxy are NOT invariant to those, so a descriptor
built from them would be inconsistent across augmented views of one image.
r, t and a are invariant, exactly:

  Rotation by 90 deg: mu -> R mu and S -> R S R^T, with R = [[0,-1],[1,0]], so
    S' = [[Syy, -Sxy], [-Sxy, Sxx]].
      ||mu'||          = ||mu||                              unchanged
      trace(S')        = Syy + Sxx = trace(S)                unchanged
      (S'xx - S'yy)^2  = (Syy - Sxx)^2 = (Sxx - Syy)^2       unchanged
      4 S'xy^2         = 4 Sxy^2                             unchanged (squared)

  Reflection: mux -> -mux (so ||mu|| unchanged), Sxx and Syy unchanged,
    Sxy -> -Sxy (unchanged, squared).

So the descriptor is consistent across the augmentation group BY
CONSTRUCTION rather than by learning. Because grid rotations are exact on a
symmetric coordinate grid, this is testable as a hard equality -- see
_check_invariance() below.

RELATION TO PRIOR WORK
──────────────────────
  Concentric Circle Pooling (RS 2018)   rotation-invariant pooling by ANNULAR
                                        BINS -- a fixed radial histogram, no
                                        per-feature shape information.
  SCCov / IDCCP / SDT2Net               covariance pooling: second-order in the
                                        CHANNEL dimension. ASMP is second-order
                                        in the SPATIAL dimension. Orthogonal.
  Spatial Moment Pooling (IQA), MoNet   higher moments of INTENSITY VALUES
                                        (E[X^i]), not moments of the spatial
                                        coordinate distribution.
  H-GCN / DFAGCN / RS-RADGNN            graphs over REGION PAIRS -- inter-region
                                        relations, not intra-feature geometry.

COST
────
The moment computation has no parameters and is a handful of reductions over a
7x7xC tensor. Only the projection Linear(3C -> d) carries weights. Deliberately
written as few tensor ops as possible: launch overhead, not arithmetic, is what
made RepLEM cost 28 % of the forward pass for 4.5 % of the parameters
(profile_modules.py), and this operates on similarly small tensors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6
ALL_DESCRIPTORS = ("r", "t", "a")


class ASMPool(nn.Module):
    """Anisotropy-aware spatial moment pooling.

    Returns a (B, out_dim) vector. `descriptors` selects which of r/t/a to
    use, so the ablation that isolates anisotropy is a constructor argument.
    """

    def __init__(self, in_ch, out_dim=128, descriptors=ALL_DESCRIPTORS,
                 feat_hw=7):
        super().__init__()
        bad = [d for d in descriptors if d not in ALL_DESCRIPTORS]
        assert not bad, f"unknown descriptors {bad}, expected from {ALL_DESCRIPTORS}"
        assert descriptors, "need at least one descriptor"
        self.descriptors = tuple(descriptors)
        self.in_ch = in_ch
        self.out_dim = out_dim
        self.proj = nn.Linear(len(self.descriptors) * in_ch, out_dim)
        self._build_grid(feat_hw, feat_hw)

    def _build_grid(self, h, w):
        # linspace is symmetric about 0, which is what makes the dihedral
        # invariance exact rather than approximate.
        ys = torch.linspace(-1.0, 1.0, h)
        xs = torch.linspace(-1.0, 1.0, w)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        for name, t in (("gx", gx), ("gy", gy), ("gx2", gx * gx),
                        ("gy2", gy * gy), ("gxy", gx * gy)):
            self.register_buffer(name, t.reshape(1, 1, -1), persistent=False)
        self._grid_hw = (h, w)

    def moments(self, x):
        """Return (r, t, a), each (B, C). Public so tests can inspect them."""
        b, c, h, w = x.shape
        if (h, w) != self._grid_hw:
            self._build_grid(h, w)
            for n in ("gx", "gy", "gx2", "gy2", "gxy"):
                setattr(self, n, getattr(self, n).to(x.device))

        # fp32 regardless of autocast: the raw-moment-minus-mean-squared form
        # below is cancellation-prone in fp16.
        p = F.relu(x.float()).reshape(b, c, -1)
        p = p / (p.sum(-1, keepdim=True) + EPS)

        mux = (p * self.gx).sum(-1)
        muy = (p * self.gy).sum(-1)
        sxx = (p * self.gx2).sum(-1) - mux * mux
        syy = (p * self.gy2).sum(-1) - muy * muy
        sxy = (p * self.gxy).sum(-1) - mux * muy

        t = (sxx + syy).clamp_min(0.0)
        r = torch.sqrt(mux * mux + muy * muy + EPS)

        # a = (lam1 - lam2) / (lam1 + lam2), which is in [0, 1] because both
        # eigenvalues of a covariance matrix are non-negative. Getting the
        # epsilons wrong here breaks that bound catastrophically: with EPS
        # INSIDE the sqrt, a single-hot-pixel response (t = 0, numerator = 0)
        # gives sqrt(1e-6)/1e-6 = 1000, and the training loss explodes to ~300.
        # Real 7x7 post-ReLU maps are sparse and peaked, so this is the common
        # case, not an edge case.
        # The identity sqrt((Sxx-Syy)^2 + 4 Sxy^2) = lam1 - lam2 <= t holds
        # only without that epsilon, so: no epsilon in the sqrt, floor the
        # numerator only enough to keep d/dx sqrt finite at 0, floor the
        # denominator at a real scale, and clamp as a hard guarantee.
        num = ((sxx - syy) ** 2 + 4.0 * sxy * sxy).clamp_min(1e-12)
        a = (torch.sqrt(num) / t.clamp_min(1e-4)).clamp(0.0, 1.0)
        return r, t, a

    def forward(self, x):
        r, t, a = self.moments(x)
        avail = {"r": r, "t": t, "a": a}
        feat = torch.cat([avail[d] for d in self.descriptors], dim=1)
        return self.proj(feat.to(self.proj.weight.dtype))


# ─────────────────────────────────────────────────────────────────────────────
# Verification
# ─────────────────────────────────────────────────────────────────────────────

def _blob(h, w, cy, cx, sy, sx):
    """Gaussian blob at (cy, cx) with per-axis widths, in grid coordinates."""
    ys = torch.linspace(-1, 1, h).view(-1, 1)
    xs = torch.linspace(-1, 1, w).view(1, -1)
    return torch.exp(-(((ys - cy) / sy) ** 2 + ((xs - cx) / sx) ** 2))


def _check_invariance():
    """[1] Exact dihedral invariance."""
    torch.manual_seed(0)
    m = ASMPool(8, out_dim=4, feat_hw=7).eval()
    x = torch.rand(3, 8, 7, 7)
    base = torch.cat(m.moments(x), dim=1)

    worst = 0.0
    cases = [("rot90", torch.rot90(x, 1, (-2, -1))),
             ("rot180", torch.rot90(x, 2, (-2, -1))),
             ("rot270", torch.rot90(x, 3, (-2, -1))),
             ("flip-x", x.flip(-1)),
             ("flip-y", x.flip(-2))]
    for name, xt in cases:
        d = (torch.cat(m.moments(xt), dim=1) - base).abs().max().item()
        worst = max(worst, d)
        print(f"      {name:<8} max |diff| = {d:.2e}")
    assert worst < 1e-5, f"not invariant: {worst}"
    print(f"  [1] dihedral invariance exact (worst {worst:.2e} over 5 transforms)")


def _check_anisotropy():
    """[2] Anisotropy is calibrated: elongated -> 1, isotropic -> 0."""
    m = ASMPool(1, out_dim=2, feat_hw=15).eval()
    bar = _blob(15, 15, 0.0, 0.0, 0.08, 0.9).view(1, 1, 15, 15)   # horizontal
    iso = _blob(15, 15, 0.0, 0.0, 0.45, 0.45).view(1, 1, 15, 15)
    a_bar = m.moments(bar)[2].item()
    a_iso = m.moments(iso)[2].item()
    print(f"  [2] anisotropy: horizontal bar {a_bar:.3f}  isotropic blob {a_iso:.3f}")
    assert a_bar > 0.8, f"bar should be anisotropic, got {a_bar}"
    assert a_iso < 0.1, f"blob should be isotropic, got {a_iso}"
    # and a vertical bar must match the horizontal one (rotation invariance)
    vert = _blob(15, 15, 0.0, 0.0, 0.9, 0.08).view(1, 1, 15, 15)
    assert abs(m.moments(vert)[2].item() - a_bar) < 1e-4, "orientation leaked"
    print(f"      vertical bar matches horizontal -> orientation not leaked")

    # DEGENERATE CASES -- these are what real sparse post-ReLU maps look like,
    # and the first version of this operator returned a = 1000 here.
    m7 = ASMPool(4, out_dim=2, feat_hw=7).eval()
    onehot = torch.zeros(1, 4, 7, 7)
    onehot[:, :, 3, 3] = 1.0
    r_d, t_d, a_d = m7.moments(onehot)
    print(f"      single-hot pixel: t={t_d.max():.2e}  a={a_d.max():.4f}")
    assert a_d.max().item() <= 1.0, f"a unbounded: {a_d.max().item()}"
    for name, xx in (("all zeros", torch.zeros(1, 4, 7, 7)),
                     ("sparse relu", torch.relu(torch.randn(1, 4, 7, 7) * 3 - 2)),
                     ("uniform", torch.ones(1, 4, 7, 7))):
        rr, tt, aa = m7.moments(xx)
        assert torch.isfinite(aa).all() and aa.max().item() <= 1.0,             f"{name}: a = {aa.max().item()}"
        assert torch.isfinite(rr).all() and torch.isfinite(tt).all(), name
    print(f"      zeros / sparse / uniform all finite with a <= 1")


def _check_radial():
    """[3] Radial offset: centred -> 0, corner -> large."""
    m = ASMPool(1, out_dim=2, feat_hw=15).eval()
    mid = _blob(15, 15, 0.0, 0.0, 0.2, 0.2).view(1, 1, 15, 15)
    cor = _blob(15, 15, 0.85, 0.85, 0.2, 0.2).view(1, 1, 15, 15)
    r_mid, r_cor = m.moments(mid)[0].item(), m.moments(cor)[0].item()
    print(f"  [3] radial offset: centred {r_mid:.3f}  corner {r_cor:.3f}")
    assert r_mid < 0.05 and r_cor > 0.7, f"radial wrong: {r_mid}, {r_cor}"


def _check_gradients():
    """[4] Finite, non-zero gradients reach the input."""
    m = ASMPool(6, out_dim=8, feat_hw=7)
    x = torch.rand(2, 6, 7, 7, requires_grad=True)
    m(x).square().mean().backward()
    g = x.grad
    assert g is not None and torch.isfinite(g).all(), "non-finite gradients"
    assert g.abs().sum().item() > 0, "zero gradients"
    print(f"  [4] gradients finite and non-zero (|g| mean {g.abs().mean():.2e})")


def _check_descriptor_subsets():
    """[5] Descriptor selection changes only the projection width."""
    for subset in (("a",), ("r", "t"), ALL_DESCRIPTORS):
        m = ASMPool(32, out_dim=16, descriptors=subset, feat_hw=7)
        y = m(torch.rand(2, 32, 7, 7))
        exp = len(subset) * 32 * 16 + 16
        got = sum(p.numel() for p in m.parameters())
        assert y.shape == (2, 16) and got == exp, f"{subset}: {got} vs {exp}"
    print(f"  [5] descriptor subsets wire correctly; moments are parameter-free")


def _check_cost():
    """Parameter and latency cost at the real /32 width."""
    import time
    torch.set_num_threads(1)
    m = ASMPool(512, out_dim=128, feat_hw=7).eval()
    x = torch.randn(1, 512, 7, 7)
    with torch.no_grad():
        for _ in range(10):
            m(x)
        t0 = time.perf_counter()
        for _ in range(200):
            m(x)
        ms = (time.perf_counter() - t0) / 200 * 1000
    n = sum(p.numel() for p in m.parameters())
    print(f"  [cost] C=512 d=128: {n:,} params ({n/2_736_561*100:.1f}% of exp8), "
          f"{ms:.3f} ms 1-thread")


if __name__ == "__main__":
    print("\n  ASMP verification\n")
    _check_invariance()
    _check_anisotropy()
    _check_radial()
    _check_gradients()
    _check_descriptor_subsets()
    print()
    _check_cost()
    print("\n  all ASMP checks passed\n")
