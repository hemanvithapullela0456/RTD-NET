"""
c4net.py  --  rotation-equivariant MobileNetV2 (C4) for aerial scene classification
====================================================================================
WHY
An aerial scene has no canonical orientation: an airport rotated by 90 degrees
is still an airport. Standard CNNs learn that from rotation augmentation, by
spending parameters on separate filters for each orientation. Here the four
90-degree rotations are built into every layer instead, so one filter serves
all four orientations and the network is invariant by construction.

The ImageNet-100 diagnosis (runs/in100) found that MobileNetV2 out-learns
RTD-Net and that RTD-Net's head adds nothing even on MobileNetV2's backbone.
So this keeps MobileNetV2's macro-architecture and changes only what a layer
can represent. The question it answers: does built-in invariance beat
learned invariance (augmentation) at matched size? Training keeps the usual
flip + rotation augmentation for both, so the baseline is not handicapped.

HOW (p4 group convolution, Cohen & Welling 2016, in plain PyTorch)
Feature maps carry C channels x 4 orientations, laid out as channel c*4 + r.
Rotating the input by 90 degrees rotates every map AND shifts r -> r+1.
  * lifting conv (RGB -> C x 4): the kernel for orientation r is rot90(w, r)
  * depthwise conv: the kernel for (c, r) is rot90(k_c, r)
  * pointwise conv: weight[o, s, i, r] = w[o, i, (r - s) mod 4]
  * batch norm: statistics and affine shared over the 4 orientations
  * head: mean over orientations and space -> invariant vector -> FC
Each layer stores a quarter of the weights of an unconstrained layer of the
same total width, at the same FLOPs. width_mult=1.0 therefore matches
MobileNetV2's FLOPs with ~1/4 of its parameters; width_mult=2.0 roughly
matches its parameters at ~4x the FLOPs.

EXACTNESS
Stride-2 convolutions commute with 90-degree rotation only when the input
side is odd (the sampling grid then maps onto itself). At 225 px every
stride-2 layer sees an odd side (225, 113, 57, 29, 15), so invariance is
exact up to floating point; the self-test checks it. At 224 px it is
approximate.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

G = 4  # orientations


def _divisible(v, d=2, min_value=None):
    min_value = min_value or d
    n = max(min_value, int(v + d / 2) // d * d)
    return n + d if n < 0.9 * v else n


class P4Lift(nn.Module):
    """RGB (or any trivial-rep input) -> C x 4 orientation maps."""

    def __init__(self, cin, cout, k=3, stride=1):
        super().__init__()
        self.w = nn.Parameter(torch.empty(cout, cin, k, k))
        nn.init.kaiming_normal_(self.w, mode='fan_out', nonlinearity='relu')
        self.stride, self.pad = stride, k // 2

    def forward(self, x):
        w = torch.stack([torch.rot90(self.w, r, (2, 3)) for r in range(G)], 1)
        return F.conv2d(x, w.flatten(0, 1), None, self.stride, self.pad)


class P4Depthwise(nn.Module):
    def __init__(self, c, k=3, stride=1):
        super().__init__()
        self.w = nn.Parameter(torch.empty(c, 1, k, k))
        nn.init.kaiming_normal_(self.w, mode='fan_out', nonlinearity='relu')
        self.c, self.stride, self.pad = c, stride, k // 2

    def forward(self, x):
        w = torch.stack([torch.rot90(self.w, r, (2, 3)) for r in range(G)], 1)
        return F.conv2d(x, w.flatten(0, 1), None, self.stride, self.pad,
                        groups=self.c * G)


class P4Pointwise(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.w = nn.Parameter(torch.empty(cout, cin, G))
        # fan_out of the expanded layer is cout*G; match kaiming for that
        nn.init.normal_(self.w, 0.0, (2.0 / (cout * G)) ** 0.5)

    def forward(self, x):
        # roll by s gives out[..., r] = w[..., (r - s) % 4]
        w = torch.stack([torch.roll(self.w, s, -1) for s in range(G)], 1)
        return F.conv2d(x, w.flatten(0, 1).flatten(1)[..., None, None])


class P4BN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.bn = nn.BatchNorm3d(c)

    def forward(self, x):
        b, _, h, w = x.shape
        return self.bn(x.view(b, -1, G, h, w)).view(b, -1, h, w)


class C4InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride, t):
        super().__init__()
        hid = cin * t
        layers = []
        if t != 1:
            layers += [P4Pointwise(cin, hid), P4BN(hid), nn.ReLU6(inplace=True)]
        layers += [P4Depthwise(hid, 3, stride), P4BN(hid), nn.ReLU6(inplace=True),
                   P4Pointwise(hid, cout), P4BN(cout)]
        self.conv = nn.Sequential(*layers)
        self.res = stride == 1 and cin == cout

    def forward(self, x):
        y = self.conv(x)
        return x + y if self.res else y


class C4MobileNetV2(nn.Module):
    # torchvision's MobileNetV2 setting: t, c, n, s
    SETTING = [[1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2],
               [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]]

    def __init__(self, num_classes=30, width_mult=1.0, dropout=0.2):
        super().__init__()
        # channels per orientation: MobileNetV2's width / 4, so the total
        # width (C x 4) and the FLOPs match MobileNetV2 at width_mult=1
        def ch(c):
            return _divisible(c * width_mult / G, 2)

        cin = ch(32)
        layers = [P4Lift(3, cin, 3, 2), P4BN(cin), nn.ReLU6(inplace=True)]
        for t, c, n, s in self.SETTING:
            cout = ch(c)
            for i in range(n):
                layers.append(C4InvertedResidual(cin, cout, s if i == 0 else 1, t))
                cin = cout
        self.last = ch(1280)
        layers += [P4Pointwise(cin, self.last), P4BN(self.last),
                   nn.ReLU6(inplace=True)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(self.last, num_classes)
        nn.init.normal_(self.fc.weight, 0, 0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        f = self.features(x)
        b, _, h, w = f.shape
        v = f.view(b, -1, G, h, w).mean((2, 3, 4))   # invariant pooling
        return self.fc(self.drop(v))


if __name__ == '__main__':
    torch.manual_seed(0)
    for wm in (1.0, 2.0):
        m = C4MobileNetV2(30, wm)
        n = sum(p.numel() for p in m.parameters())
        m.train()
        for _ in range(3):
            m(torch.randn(4, 3, 97, 97))          # give BN real statistics
        m.eval()
        x = torch.randn(2, 3, 225, 225)
        with torch.no_grad():
            ys = [m(torch.rot90(x, r, (2, 3))) for r in range(4)]
            yf = m(torch.flip(x, (3,)))
        err = max((ys[r] - ys[0]).abs().max().item() for r in range(1, 4))
        print(f'width {wm}: params {n/1e6:.3f} M  out {tuple(ys[0].shape)}  '
              f'rot90 invariance err {err:.2e}  (flip, not built in: '
              f'{(yf - ys[0]).abs().max().item():.2e})')
