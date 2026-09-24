"""
bench_cpu.py  —  CPU latency benchmark as an embedded-deployment proxy
======================================================================
Desktop-GPU FPS at batch 1 is a bad efficiency metric for this model: we
measured 8.41 ms at 224 px vs 8.68 ms at 640 px (an 8x pixel reduction bought
3 %), because at batch 1 the model is kernel-launch-bound, not compute-bound.
Across identical runs the same model reported 82-113 FPS -- +/-16 % noise.

Single-thread CPU latency is the standard proxy when no edge board is
available: it is deterministic, compute-bound, and it is what embedded papers
report. 1 thread approximates a constrained SoC core; 4 threads approximates a
Jetson-class quad-core.

Also benchmarks torchvision's MobileNetV2 / MobileNetV3-Small /
EfficientNet-B0 at matched input size, because "why not just use MobileNet?"
is the first question a reviewer will ask.

Usage:
    python bench_cpu.py                 # 224 px, 1 and 4 threads
    python bench_cpu.py --res 640 --runs 30
"""

import argparse
import time

import torch
import torch.nn as nn

try:
    from thop import profile
    HAVE_THOP = True
except ImportError:
    HAVE_THOP = False


def build(name, res, num_classes=30):
    if name == "exp4":
        from rtdnet_v3 import RTDNetV3
        return RTDNetV3(num_classes=num_classes, base_ch=32)
    if name == "exp8":
        from rtdnet_v8 import RTDNetV8
        return RTDNetV8(num_classes=num_classes, base_ch=32, feat_hw=res // 32)
    if name == "exp9":
        from rtdnet_v8 import RTDNetV8
        return RTDNetV8(num_classes=num_classes, base_ch=44, feat_hw=res // 32)
    import torchvision.models as tvm
    m = {
        "mobilenet_v2":       lambda: tvm.mobilenet_v2(weights=None),
        "mobilenet_v3_small": lambda: tvm.mobilenet_v3_small(weights=None),
        "efficientnet_b0":    lambda: tvm.efficientnet_b0(weights=None),
        "shufflenet_v2_x1_0": lambda: tvm.shufflenet_v2_x1_0(weights=None),
    }[name]()
    # retarget the classifier so parameter counts are comparable
    if hasattr(m, "classifier"):
        if isinstance(m.classifier, nn.Sequential):
            for i in range(len(m.classifier) - 1, -1, -1):
                if isinstance(m.classifier[i], nn.Linear):
                    m.classifier[i] = nn.Linear(m.classifier[i].in_features,
                                                num_classes)
                    break
        elif isinstance(m.classifier, nn.Linear):
            m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    elif hasattr(m, "fc"):
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


@torch.no_grad()
def latency(model, res, threads, runs, warmup=5):
    torch.set_num_threads(threads)
    model.eval()
    x = torch.randn(1, 3, res, res)
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    # median + IQR: robust to scheduler noise in a way that mean is not
    return ts[len(ts) // 2], ts[len(ts) // 4], ts[3 * len(ts) // 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--runs", type=int, default=25)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--models", nargs="+", default=[
        "exp8", "exp4", "exp9", "mobilenet_v2", "mobilenet_v3_small",
        "shufflenet_v2_x1_0", "efficientnet_b0"])
    a = ap.parse_args()

    print(f"\n  CPU latency, {a.res}x{a.res}, batch 1, median of {a.runs} runs")
    print(f"  (IQR in brackets; lower is better)\n")
    hdr = f"  {'model':<20}{'params M':>10}{'GFLOPs':>9}"
    for t in a.threads:
        hdr += f"{f'{t}-thread ms':>18}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for name in a.models:
        try:
            m = build(name, a.res)
            # Deployed models are branch-fused; train_progressive.py calls this
            # before its own latency benchmark, so we must too.
            if hasattr(m, 'reparameterize'):
                m.reparameterize()
        except Exception as e:
            print(f"  {name:<20}  skipped ({type(e).__name__}: {e})")
            continue
        p = sum(x.numel() for x in m.parameters()) / 1e6
        g = ""
        if HAVE_THOP:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f, _ = profile(build(name, a.res),
                               inputs=(torch.randn(1, 3, a.res, a.res),),
                               verbose=False)
            g = f"{f/1e9:.3f}"
        row = f"  {name:<20}{p:>10.4f}{g:>9}"
        for t in a.threads:
            med, q1, q3 = latency(m, a.res, t, a.runs)
            row += f"{f'{med:.1f} [{q1:.0f}-{q3:.0f}]':>18}"
        print(row)
    print()


if __name__ == "__main__":
    main()
