"""
profile_modules.py  —  where does exp8's CPU latency actually go?
=================================================================
exp8 is 0.368 GFLOPs but 21.8 ms single-thread, while MobileNetV2 is
0.326 GFLOPs and 13.7 ms. FLOPs are not predicting latency, so this measures
per-module wall-clock with forward hooks during a real forward pass.

The FLOPs/latency mismatch usually lives in memory-bound ops that FLOPs
undercounts: attention reshape/transpose/softmax, dilated convolutions
(cache-hostile), and depthwise convolutions at wide channel counts.

Usage:
    python profile_modules.py                 # exp8, 224 px, 1 thread
    python profile_modules.py --model exp4 --res 640 --threads 4
"""

import argparse
import time
from collections import defaultdict

import torch


def build(name, res, num_classes=30):
    if name == "exp8":
        from rtdnet_v8 import RTDNetV8
        return RTDNetV8(num_classes=num_classes, base_ch=32, feat_hw=res // 32)
    if name == "exp9":
        from rtdnet_v8 import RTDNetV8
        return RTDNetV8(num_classes=num_classes, base_ch=44, feat_hw=res // 32)
    if name == "exp4":
        from rtdnet_v3 import RTDNetV3
        return RTDNetV3(num_classes=num_classes, base_ch=32)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="exp8")
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--depth", type=int, default=2,
                    help="1 = top-level children only, 2 = one level deeper")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    model = build(a.model, a.res).eval()
    if hasattr(model, 'reparameterize'):
        model.reparameterize()   # deployed models are branch-fused

    # name -> module, for top-level children and (optionally) their children
    targets = {}
    for n, m in model.named_children():
        if sum(p.numel() for p in m.parameters()) == 0 and n != "pool":
            continue
        targets[n] = m
        if a.depth >= 2:
            for n2, m2 in m.named_children():
                targets[f"{n}.{n2}"] = m2

    acc = defaultdict(float)
    starts = {}
    handles = []

    def pre(name):
        def f(mod, inp):
            starts[name] = time.perf_counter()
        return f

    def post(name):
        def f(mod, inp, out):
            acc[name] += time.perf_counter() - starts[name]
        return f

    for n, m in targets.items():
        handles.append(m.register_forward_pre_hook(pre(n)))
        handles.append(m.register_forward_hook(post(n)))

    x = torch.randn(1, 3, a.res, a.res)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        acc.clear()
        t0 = time.perf_counter()
        for _ in range(a.runs):
            model(x)
        total = (time.perf_counter() - t0) / a.runs * 1000

    for h in handles:
        h.remove()

    per = {k: v / a.runs * 1000 for k, v in acc.items()}
    top = {k: v for k, v in per.items() if "." not in k}
    params = {n: sum(p.numel() for p in m.parameters())
              for n, m in targets.items()}
    tot_p = sum(p.numel() for p in model.parameters())

    print(f"\n  {a.model} @ {a.res}px, {a.threads} thread(s), "
          f"mean of {a.runs} runs")
    print(f"  full forward: {total:.2f} ms   params: {tot_p/1e6:.4f} M\n")
    print(f"  {'module':<18}{'ms':>8}{'% time':>9}{'params':>12}{'% params':>10}"
          f"{'  ms per % param':>16}")
    print("  " + "-" * 76)

    for n, ms in sorted(top.items(), key=lambda kv: -kv[1]):
        pc_t = 100 * ms / total
        pc_p = 100 * params[n] / tot_p
        # >1 means this module eats more runtime than its parameter share
        ratio = (pc_t / pc_p) if pc_p > 0.01 else float("nan")
        print(f"  {n:<18}{ms:>8.2f}{pc_t:>8.1f}%{params[n]:>12,}{pc_p:>9.1f}%"
              f"{ratio:>16.2f}x")

    print(f"\n  {'sum of children':<18}{sum(top.values()):>8.2f}"
          f"{100*sum(top.values())/total:>8.1f}%")

    if a.depth >= 2:
        sub = {k: v for k, v in per.items() if "." in k}
        print(f"\n  deepest offenders (submodules)")
        print("  " + "-" * 46)
        for n, ms in sorted(sub.items(), key=lambda kv: -kv[1])[:12]:
            print(f"  {n:<30}{ms:>8.2f} ms{100*ms/total:>8.1f}%")
    print()


if __name__ == "__main__":
    main()
