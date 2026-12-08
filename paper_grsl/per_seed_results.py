"""Writes per_seed_results.csv: every run behind a number in the letter, with
best-epoch and last-epoch top-1, and prints mean +/- sd for both."""
import csv, glob, json, os, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
S = ("42", "1337", "2024")
G = [  # label, folder pattern
 ("Reference 5.0M, scratch, AID50", "seedmatrix/exp4_s{s}"),
 ("Extra attention+fusion, scratch, AID50", "seedmatrix/exp7_s{s}"),
 ("Compact 2.74M, scratch, AID50", "seedmatrix/exp8_s{s}"),
 ("Width 1.4x, scratch, AID50", "seedmatrix/exp9_s{s}"),
 ("Branch dropout 0.1, scratch, AID50", "seedmatrix/exp10_p0.1_s{s}"),
 ("MobileNetV2, scratch, AID50 (225px)", "rot/mnv2_aid50_s{s}"),
 ("NWPU-120ep init, AID50", "transfer/finetune_s{s}"),
 ("Moment pooling, AID50", "asmp/s1_asmp3216_s{s}"),
 ("Distillation, AID50", "ctkd/kd_uniform_s{s}"),
 ("Confusion-weighted distillation, AID50", "ctkd/ctkd_lam0.5_s{s}"),
 ("Distillation, NWPU10", "ctkd/kd_nwpu10_s{s}"),
 ("Head at 1/16, AID50", "arch/exp14_aid50_s{s}"),
 ("NWPU-400ep init, AID50", "p400/aid50_s{s}"),
 ("NWPU-800ep init, AID50", "p800/aid50_s{s}"),
 ("NWPU-120ep init, AID20", "benchmarks/aid20_s{s}"),
 ("NWPU-800ep init, AID20", "p800/aid20_s{s}"),
 ("AID-120ep init, 200ep, NWPU10", "benchmarks/nwpu10_s{s}"),
 ("AID-120ep init, 800ep, NWPU10", "sched/nwpu10_800ep_s{s}"),
 ("AID-400ep init, 800ep, NWPU10", "p400/nwpu10_s{s}"),
 ("AID-120ep init, 200ep, NWPU20", "benchmarks/nwpu20_s{s}"),
 ("AID-120ep init, 800ep, NWPU20", "sched/nwpu20_800ep_s{s}"),
 ("AID-400ep init, 800ep, NWPU20", "p400/nwpu20_s{s}"),
] + [(f"ImageNet init, {p.upper()}", f"imagenet/ft_{p}_s{{s}}") for p in ("aid50","aid20","nwpu10","nwpu20")] \
  + [(f"{src} init, {d}", f"gen/{d}_{src}_s{{s}}") for d in ("ucm","rsscn7","optimal31") for src in ("nwpu","aid","imagenet")]
rows = []
for label, pat in G:
    b, l = [], []
    for s in S:
        hits = sorted(glob.glob(str(RUNS / pat.format(s=s) / "*" / "results.json")))
        if not hits: continue
        r = json.load(open(hits[0]))["results"][0]
        h = json.load(open(os.path.join(os.path.dirname(hits[0]), f"{r['config']}_history.json")))["val_acc"]
        b.append(r["best_val_acc"]); l.append(h[-1])
        rows.append([label, s, r["best_val_acc"], r["best_epoch"], round(h[-1], 2), len(h)])
    f = lambda v: f"{st.mean(v):6.2f} +- {st.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:6.2f}        "
    print(f"{label:45s} n={len(b)}  best {f(b)}   last {f(l)}")
with open(HERE / "per_seed_results.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["condition","seed","best_top1","best_epoch","last_top1","epochs_run"]); w.writerows(rows)
