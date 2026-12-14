"""Mask parameterizations: pixel (MOSAIC-style sigmoid) and level set.

pixel   : m = sigmoid(beta * theta)
levelset: m = sigmoid(-phi / eps), phi a signed distance (negative inside, pixels);
          reinit() restores phi to a true signed distance of its zero level set.
bspline : the same level set, but phi is a periodic cubic B-spline on a control grid of
          stride `stride` px: (H/s)(W/s) variables, smooth contours by construction.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


def signed_distance(binary: np.ndarray) -> np.ndarray:
    inside = binary > 0.5
    return distance_transform_edt(~inside) - distance_transform_edt(inside) + 0.5 * np.where(inside, -1, 1)


def _bspline_hat(n_fine: int, stride: int) -> torch.Tensor:
    """DFT (length n_fine) of the cubic B-spline beta3(x / stride) sampled on the fine grid, periodic."""
    x = torch.arange(n_fine, dtype=torch.float64)
    t = torch.minimum(x, n_fine - x).abs() / stride
    b = torch.where(t < 1, 2 / 3 - t ** 2 + t ** 3 / 2, torch.where(t < 2, (2 - t) ** 3 / 6, torch.zeros_like(t)))
    return torch.fft.fft(b)


class MaskParam(torch.nn.Module):
    def __init__(self, init: torch.Tensor, kind: str = "pixel", beta: float = 4.0, eps: float = 1.0, stride: int = 4):
        super().__init__()
        self.kind, self.beta, self.eps, self.stride = kind, beta, eps, stride
        init = init.to(torch.float64)
        if kind == "pixel":
            self.theta = torch.nn.Parameter((2 * init - 1) * 1.0)
        elif kind == "levelset":
            self.theta = torch.nn.Parameter(torch.from_numpy(signed_distance(init.numpy())))
        elif kind == "bspline":
            h, w = init.shape
            assert h % stride == 0 and w % stride == 0, f"bspline needs {stride} | {init.shape}"
            self._ky, self._kx = _bspline_hat(h, stride), _bspline_hat(w, stride)
            phi = torch.from_numpy(signed_distance(init.numpy()))[::stride, ::stride]
            # interpolation prefilter: the spline passes through phi at the control points
            pre = (4 + 2 * torch.cos(2 * torch.pi * torch.arange(h // stride) / (h // stride))) / 6
            prx = (4 + 2 * torch.cos(2 * torch.pi * torch.arange(w // stride) / (w // stride))) / 6
            self.theta = torch.nn.Parameter(torch.fft.ifft2(torch.fft.fft2(phi) / (pre[:, None] * prx[None, :])).real)
        else:
            raise ValueError(kind)

    def phi(self) -> torch.Tensor:
        """The fine-grid level-set function (bspline only)."""
        c = self.theta
        up = torch.zeros(c.shape[0] * self.stride, c.shape[1] * self.stride, dtype=c.dtype)
        up[::self.stride, ::self.stride] = c
        return torch.fft.ifft2(torch.fft.fft2(up) * self._ky[:, None] * self._kx[None, :]).real

    def forward(self) -> torch.Tensor:
        if self.kind == "pixel":
            return torch.sigmoid(self.beta * self.theta)
        return torch.sigmoid(-(self.phi() if self.kind == "bspline" else self.theta) / self.eps)

    @torch.no_grad()
    def reinit(self):
        if self.kind == "levelset":
            self.theta.copy_(torch.from_numpy(signed_distance((self.theta < 0).numpy().astype(float))))

    def binary(self) -> torch.Tensor:
        return (self.forward() > 0.5).to(torch.float64).detach()
