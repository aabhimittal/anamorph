"""Neural initializer: a small fully-convolutional net maps a target to an ILT-like starting mask.

The net predicts a residual on the target's logit (the identity is the default start), so an
untrained net reproduces the usual target init. Circular padding matches the periodic optics.
Its output, a soft mask in (0, 1), goes in as `optimize(..., init=...)`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class InitNet(torch.nn.Module):
    def __init__(self, ch: int = 16, dilations=(1, 2, 4, 8, 1), k: int = 5):
        super().__init__()
        chans = [1] + [ch] * len(dilations)
        self.convs = torch.nn.ModuleList(torch.nn.Conv2d(a, b, k, dilation=d) for a, b, d in zip(chans, chans[1:], dilations))
        self.dil, self.k = dilations, k
        self.out = torch.nn.Conv2d(ch, 1, 1)
        torch.nn.init.zeros_(self.out.weight)   # starts as the identity: sigmoid(gain * (2t - 1))
        torch.nn.init.zeros_(self.out.bias)

    def logits(self, t: torch.Tensor) -> torch.Tensor:
        x = t[:, None]
        for conv, d in zip(self.convs, self.dil):
            p = d * (self.k // 2)
            x = F.gelu(conv(F.pad(x, (p, p, p, p), mode="circular")))
        return 4.0 * (2 * t - 1) + self.out(x)[:, 0]

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(t))


def train(net: InitNet, targets: torch.Tensor, masks: torch.Tensor, epochs: int = 300, lr: float = 3e-3,
          seed: int = 0) -> list[float]:
    """targets, masks: (N, H, W) in {0, 1}. Full-batch BCE with random flips/transposes (the label of a
    flipped target is the flipped label only for a symmetric source; the High-NA dipole is x/y mirror
    symmetric, so flips are exact augmentations, transposes are not and are left out)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    hist = []
    for _ in range(epochs):
        dims = [d for d, f in zip((-1, -2), torch.rand(2, generator=g)) if f < 0.5]
        t, m = (x.flip(dims) if dims else x for x in (targets, masks))
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(net.logits(t.float()), m.float())
        loss.backward()
        opt.step()
        hist.append(loss.item())
    return hist
