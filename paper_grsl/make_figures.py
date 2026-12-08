"""
make_figures.py -- regenerate every figure in the GRSL letter from logged results.

    python make_figures.py          # writes figures/*.pdf (vector) and *.png (preview)

All numbers are copied from runs/ (see HANDOFF.md). When the pending ImageNet
seeds finish, update IMAGENET below and rerun -- the paper picks the new PDFs up.

Colour follows the data-viz method: emphasis form = one accent hue (blue) for
what the figure is about, de-emphasis gray for context. No categorical palette.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

# reference light palette (references/palette.md)
ACCENT = "#2a78d6"        # series slot 1 / sequential 450
ACCENT_SOFT = "#cde2fb"   # sequential 100
GRAY = "#898781"          # muted ink, used for de-emphasised marks
GRAY_SOFT = "#f0efec"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
BASE = "#c3c2b7"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": BASE, "axes.linewidth": 0.6, "xtick.color": INK2,
    "ytick.color": INK2, "axes.labelcolor": INK2, "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})
COL = 3.5      # IEEE single-column width (in)
DCOL = 7.16    # IEEE double-column width (in)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Fig. 1 -- model pipeline; the two restructured modules in the accent hue
# ----------------------------------------------------------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(DCOL, 1.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 24)
    ax.axis("off")
    blocks = [  # (label, sublabel, changed?)
        ("Input", "224$\\times$224", False),
        ("Conv 1–2", "$1/4$", False),
        ("LEM 1", "$1/4$", False),
        ("Conv 3 +\nLEM 2", "$1/8$", False),
        ("Conv 4 +\nLEM 3", "$1/16$", False),
        ("Conv 5\n(DS)", "$1/32$", False),
        ("ECTB$\\times$2", "7$\\times$7", False),
        ("Pyramid\n(ASPP)", "DS, capped\ndilation", True),
        ("Lateral\nfusion", "", False),
        ("Attention\npool", "", False),
        ("GeM head", "1$\\times$1 + 2$\\times$2,\nshared proj.", True),
        ("FC", "classes", False),
    ]
    n = len(blocks)
    w, gap = 7.3, (100 - n * 7.3) / (n - 1)
    y0, h = 8.5, 9.0
    xs = []
    for i, (lab, sub, changed) in enumerate(blocks):
        x = i * (w + gap)
        xs.append(x)
        ax.add_patch(FancyBboxPatch(
            (x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.8",
            fc=ACCENT_SOFT if changed else GRAY_SOFT,
            ec=ACCENT if changed else BASE, lw=1.0 if changed else 0.6))
        ax.text(x + w / 2, y0 + h / 2, lab, ha="center", va="center",
                fontsize=5.4, color=INK, linespacing=1.05,
                fontweight="bold" if changed else "normal")
        if sub:
            ax.text(x + w / 2, y0 - 1.2, sub, ha="center", va="top",
                    fontsize=5.6, color=ACCENT if changed else INK2,
                    linespacing=1.0)
        if i:
            ax.annotate("", xy=(x - 0.15, y0 + h / 2),
                        xytext=(xs[i - 1] + w + 0.15, y0 + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.6,
                                        mutation_scale=5))
    # lateral skip from LEM 3 (index 4) to lateral fusion (index 8), routed
    # ABOVE the boxes: up, across, then down into the target
    xa, xb = xs[4] + w / 2, xs[8] + w / 2
    top = y0 + h + 2.2
    ax.plot([xa, xa, xb], [y0 + h, top, top], color=GRAY, lw=0.6,
            solid_joinstyle="miter")
    ax.annotate("", xy=(xb, y0 + h + 0.05), xytext=(xb, top),
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.6,
                                mutation_scale=5))
    ax.text((xa + xb) / 2, top + 0.5, "skip, $1/16\\rightarrow1/32$",
            ha="center", va="bottom", fontsize=5.6, color=INK2)
    ax.text(100, 0.3, "Blue: restructured modules (all 2.27 M parameters removed come "
            "from these two). Backbone unchanged.  2.74 M params, 0.368 GFLOPs.",
            ha="right", va="bottom", fontsize=5.8, color=INK2)
    save(fig, "fig1_architecture")


# ----------------------------------------------------------------------------
# Fig. 2 -- every change against the noise floor (emphasis: protocol in blue)
# ----------------------------------------------------------------------------
MECHANISMS = [  # (label, delta, seeds) -- architectural / objective
    ("Extra attention + fusion", -0.06, 3),
    ("Width 1.4$\\times$", +0.09, 1),
    ("Branch dropout (LEM)", -0.29, 3),
    ("Spatial moment pooling", -0.15, 1),
    ("Distillation, AID", +0.17, 1),
    ("Confusion-weighted distillation", +0.15, 1),
    ("Distillation, NWPU 10%", +0.16, 1),
    ("Head at 1/16", -0.13, 3),
]
BACKBONE = [  # whole-network swap, AID 50 % from scratch, mnv2 at 225 px
    ("MobileNetV2 instead", +0.79, 2),
]
PROTOCOL = [  # (label, delta, seeds) -- training protocol
    ("Aerial pretraining, AID 50%", +1.10, 3),
    ("Longer schedule, NWPU 20%", +2.30, 3),
    ("Longer schedule, NWPU 10%", +2.12, 3),
    ("Longer source training, AID 50%", +0.74, 3),
    ("Longer source training, NWPU 10%", +1.25, 3),
    ("ImageNet source, NWPU 10%", +2.83, 2),   # update when s2024 lands
]
NOISE_SD = 0.18


def fig_noise_floor():
    rows = [(l, d, s, False) for l, d, s in MECHANISMS + BACKBONE] + \
           [(l, d, s, True) for l, d, s in PROTOCOL]
    fig, ax = plt.subplots(figsize=(COL, 3.25))
    n = len(rows)
    ys = list(range(n))[::-1]
    ax.axvspan(-NOISE_SD, NOISE_SD, color=GRAY_SOFT, zorder=0, lw=0)
    ax.axvspan(-2 * NOISE_SD, 2 * NOISE_SD, color=GRAY_SOFT, alpha=0.45,
               zorder=0, lw=0)
    ax.axvline(0, color=BASE, lw=0.6, zorder=1)
    for y, (lab, d, seeds, proto) in zip(ys, rows):
        c = ACCENT if proto else GRAY
        ax.plot([0, d], [y, y], color=c, lw=2.0, solid_capstyle="round", zorder=2)
        ax.plot(d, y, "o", ms=4.6, color=c, mec="white", mew=0.8, zorder=3)
        ax.text(d + (0.07 if d >= 0 else -0.07), y, f"{d:+.2f}",
                va="center", ha="left" if d >= 0 else "right",
                fontsize=6.2, color=INK2)
        if seeds < 3:
            ax.text(-0.95, y, f"n={seeds}", va="center", ha="left", fontsize=5.5,
                    color=GRAY)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(INK if r[3] else INK2)
    sep = ys[len(MECHANISMS) + len(BACKBONE) - 1] - 0.5
    ax.axhline(sep, color=GRID, lw=0.8)
    ax.text(3.45, ys[0] + 0.15, "modules, objectives\nand backbone", ha="right",
            va="top", fontsize=6.2, color=GRAY, fontweight="bold")
    ax.text(3.45, ys[-3] + 0.1, "training\nprotocol", ha="right", va="center",
            fontsize=6.2, color=ACCENT, fontweight="bold")
    ax.text(0, n - 0.35, "noise floor ($\\pm$1, $\\pm$2 s.d.)", ha="center",
            va="bottom", fontsize=5.6, color=INK2)
    ax.set_xlim(-1.0, 3.5)
    ax.set_ylim(-0.7, n + 0.25)
    ax.set_xlabel("Change in top-1 accuracy (percentage points)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    save(fig, "fig2_noise_floor")


# ----------------------------------------------------------------------------
# Fig. 3 -- pretraining-source asymmetry (dumbbell, in-domain gray -> ImageNet blue)
# ----------------------------------------------------------------------------
IN_DOMAIN = {"AID 50%": 96.89, "AID 20%": 95.24, "NWPU 10%": 88.83, "NWPU 20%": 92.09}


def _imagenet_results():
    """Mean best-epoch top-1 and seed count per protocol, read straight from
    runs/imagenet/ft_<proto>_s<seed>/*/results.json -- so rerunning this
    script after more seeds finish updates the figures with no edits."""
    import json, glob, os
    root = Path(__file__).resolve().parent.parent / "runs" / "imagenet"
    out = {}
    for key, tag in (("AID 50%", "aid50"), ("AID 20%", "aid20"),
                     ("NWPU 10%", "nwpu10"), ("NWPU 20%", "nwpu20")):
        vals = []
        for rj in glob.glob(str(root / f"ft_{tag}_s*" / "*" / "results.json")):
            try:
                vals.append(json.load(open(rj))["results"][0]["best_val_acc"])
            except (OSError, ValueError, KeyError, IndexError):
                pass
        if vals:
            out[key] = (sum(vals) / len(vals), len(vals))
    return out


IMAGENET = _imagenet_results()
# the protocol row in Fig. 2 tracks the NWPU 10 % ImageNet gain
if "NWPU 10%" in IMAGENET:
    _m, _n = IMAGENET["NWPU 10%"]
    PROTOCOL[-1] = ("ImageNet source, NWPU 10%", round(_m - IN_DOMAIN["NWPU 10%"], 2), _n)
BIMOBILENET = {"NWPU 10%": 91.89, "NWPU 20%": 93.92}


def fig_source_asymmetry():
    order = ["AID 50%", "AID 20%", "NWPU 10%", "NWPU 20%"]
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    ys = list(range(len(order)))[::-1]
    for y, p in zip(ys, order):
        a = IN_DOMAIN[p]
        b, n = IMAGENET[p]
        ax.plot([a, b], [y, y], color=BASE, lw=2.0, solid_capstyle="round",
                zorder=1)
        ax.plot(a, y, "o", ms=6, color=GRAY, mec="white", mew=0.9, zorder=3)
        ax.plot(b, y, "o", ms=6, color=ACCENT, mec="white", mew=0.9, zorder=3)
        d = b - a
        right = max(a, b, BIMOBILENET.get(p, 0))
        ax.text(right + 0.35, y, f"{d:+.2f}" + ("" if n == 3 else f"  (n={n})"),
                va="center", fontsize=6.2, color=INK2)
        if p in BIMOBILENET:
            ax.plot(BIMOBILENET[p], y, marker="|", ms=9, mew=1.2, color=INK,
                    zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels(order)
    ax.set_xlim(88, 99.2)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Top-1 accuracy (%)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    # legend: always present for >= 2 series
    h = [plt.Line2D([], [], marker="o", ls="", ms=6, color=GRAY, mec="white",
                    label="Aerial source"),
         plt.Line2D([], [], marker="o", ls="", ms=6, color=ACCENT, mec="white",
                    label="ImageNet source"),
         plt.Line2D([], [], marker="|", ls="", ms=9, mew=1.2, color=INK,
                    label="BiMobileNet, 2.52 M")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False, fontsize=6.2, handletextpad=0.3, columnspacing=1.0)
    save(fig, "fig3_source_asymmetry")


if __name__ == "__main__":
    fig_architecture()
    fig_noise_floor()
    fig_source_asymmetry()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
