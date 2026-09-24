"""
analyze_confusion.py  —  did the mechanism do what we claimed?
==============================================================
train_progressive.py records only accuracy, so a run cannot tell you WHICH
errors it fixed. This rebuilds the exact validation split from a finished
run's settings, re-runs its best checkpoint, and reports the confusion pairs
that motivated the change.

Why it matters for ASMP specifically: ASMP was designed against a named
failure mode -- the geometric confusions in
runs/final/aid_split50_20260422_034919/confusion_matrix.json:

    11  Bridge -> Pond         a linear structure spanning water
    10  Center -> Square       arrangement of building mass
    10  River  -> Pond         elongation; identical water texture
     9  Stadium -> Playground  scale and field geometry
     9  Resort -> Park         built-vs-open layout

If accuracy improves but THOSE pairs do not, the stated mechanism is wrong
even though the number moved, and the explanation must not go in a paper.
That is the check this script exists to make possible.

Usage:
    python analyze_confusion.py runs/asmp/s1_asmp32_s42
    python analyze_confusion.py runs/asmp/s1_asmp32_s42 --vs runs/transfer/finetune_s42
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from train_progressive import build_model, get_dataloaders_strong

# The pairs ASMP is supposed to fix, from the diagnosis. (true, predicted)
TARGET_PAIRS = [
    ("Bridge", "Pond"), ("Center", "Square"), ("River", "Pond"),
    ("Stadium", "Playground"), ("Resort", "Park"), ("School", "Commercial"),
    ("Pond", "River"), ("Bridge", "Port"), ("Park", "School"),
]
# Confusions that are texture-ambiguous rather than geometric -- ASMP is not
# expected to help here, so they act as a negative control.
CONTROL_PAIRS = [("Desert", "BareLand"), ("BareLand", "Desert"),
                 ("MediumResidential", "DenseResidential")]


def load_run(run_dir):
    """Return (settings, checkpoint_path) for a finished run directory."""
    d = Path(run_dir)
    rjs = sorted(d.glob("*/results.json"))
    assert rjs, f"no results.json under {run_dir} -- run not finished?"
    payload = json.loads(rjs[0].read_text())
    st = payload["settings"]
    cfg = payload["results"][0]["config"]
    ck = rjs[0].parent / f"{cfg}_best.pt"
    assert ck.is_file(), f"missing checkpoint {ck}"
    return st, cfg, ck, payload["results"][0]


@torch.no_grad()
def confuse(run_dir, device):
    st, cfg, ck, res = load_run(run_dir)

    # Rebuild the identical validation split: same root, ratio and seed.
    _, val_loader, class_names = get_dataloaders_strong(
        root=st["data"], train_ratio=st["train_ratio"],
        image_size=st["img_size"], batch_size=st["batch_size"],
        num_workers=2, seed=st["seed"],
        num_classes=st.get("num_classes") or len(
            __import__("torchvision").datasets.ImageFolder(st["data"]).classes))

    model = build_model(cfg, len(class_names), st["base_ch"], st["num_heads"],
                        st["C"], st["dropout"], st["img_size"],
                        st.get("branch_drop", 0.0), st.get("asmp"),
                        st.get("asmp_dim", 128)).to(device).eval()
    sd = torch.load(ck, map_location=device)["model_state"]
    model.load_state_dict(sd)

    n = len(class_names)
    cm = torch.zeros(n, n, dtype=torch.long)
    for imgs, labels in val_loader:
        pred = model(imgs.to(device)).argmax(1).cpu()
        if labels.dim() == 2:
            labels = labels.argmax(1)
        for t, p in zip(labels.tolist(), pred.tolist()):
            cm[t, p] += 1
    return cm, class_names, res


def pair_counts(cm, names, pairs):
    idx = {c: i for i, c in enumerate(names)}
    out = {}
    for a, b in pairs:
        if a in idx and b in idx:
            out[(a, b)] = int(cm[idx[a], idx[b]])
    return out


def report(cm, names, res, label):
    total = int(cm.sum())
    acc = float(cm.diag().sum()) / total * 100
    print(f"\n  {label}")
    print(f"    top-1 {acc:.2f}%  ({int(cm.diag().sum())}/{total})   "
          f"reported best {res['best_val_acc']:.2f}%   "
          f"{res['params_M']:.4f} M")
    errs = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and cm[i, j] > 0:
                errs.append((int(cm[i, j]), names[i], names[j]))
    errs.sort(reverse=True)
    print(f"    worst 6: " + ", ".join(f"{a}->{b} {c}" for c, a, b in errs[:6]))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--vs", default=None,
                    help="baseline run to diff against (e.g. the exp8 control)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cm_a, names, res_a = confuse(a.run_dir, dev)
    acc_a = report(cm_a, names, res_a, Path(a.run_dir).name)

    if not a.vs:
        print("\n  geometric pairs (ASMP targets):")
        for (x, y), c in pair_counts(cm_a, names, TARGET_PAIRS).items():
            print(f"    {x:<20} -> {y:<16} {c}")
        print()
        return

    cm_b, names_b, res_b = confuse(a.vs, dev)
    assert names == names_b, "class order differs between runs"
    acc_b = report(cm_b, names_b, res_b, Path(a.vs).name + "  (baseline)")

    print(f"\n{'='*72}\n  DID THE MECHANISM DO THE WORK?\n{'='*72}")
    print(f"  overall: {acc_b:.2f} -> {acc_a:.2f}  ({acc_a-acc_b:+.2f} pts)\n")

    for title, pairs in (("GEOMETRIC pairs -- ASMP should help here", TARGET_PAIRS),
                         ("TEXTURE pairs -- negative control", CONTROL_PAIRS)):
        pa = pair_counts(cm_a, names, pairs)
        pb = pair_counts(cm_b, names, pairs)
        tot_a, tot_b = sum(pa.values()), sum(pb.values())
        print(f"  {title}")
        print(f"    {'pair':<40}{'base':>7}{'new':>7}{'delta':>8}")
        for k in pb:
            d = pa.get(k, 0) - pb[k]
            print(f"    {k[0]+' -> '+k[1]:<40}{pb[k]:>7}{pa.get(k,0):>7}{d:>+8}")
        print(f"    {'TOTAL':<40}{tot_b:>7}{tot_a:>7}{tot_a-tot_b:>+8}\n")

    pa = sum(pair_counts(cm_a, names, TARGET_PAIRS).values())
    pb = sum(pair_counts(cm_b, names, TARGET_PAIRS).values())
    ca = sum(pair_counts(cm_a, names, CONTROL_PAIRS).values())
    cb = sum(pair_counts(cm_b, names, CONTROL_PAIRS).values())
    print("  VERDICT")
    if acc_a <= acc_b:
        print("    accuracy did not improve -- mechanism question is moot.")
    elif pa < pb and (pb - pa) > (cb - ca):
        print("    geometric errors fell MORE than the texture control.")
        print("    Consistent with the stated mechanism; safe to claim it.")
    elif pa < pb:
        print("    geometric errors fell, but no more than the control did.")
        print("    Gain is real but the ASMP explanation is NOT established.")
    else:
        print("    geometric errors did NOT fall while accuracy rose.")
        print("    The stated mechanism is WRONG -- do not claim it in a paper.")
    print()


if __name__ == "__main__":
    main()
