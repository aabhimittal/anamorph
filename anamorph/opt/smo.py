"""Source-mask optimization: a Litho whose illumination weights are learnable.

The Abbe image is linear in the source weights, I = sum_s w_s I_s / sum_s w_s C_s (clear-field
normalized, since dose is set on the clear field), so the source gets its gradient from the
same loss as the mask. SOCS cannot be used here: its kernels are an SVD of a fixed source.
Free-form domain: every source point with sigma <= the card's sigma_out (the sampling limit),
initialized on the card's own source. Weights are softmax(logits); Adam's per-parameter
normalization lets near-zero points still move.
"""
from __future__ import annotations

import math

import torch

from anamorph.card import Card
from anamorph.opt.ilt import Litho
from anamorph.optics.pupil import check_sampling, pupil_components, source_points
from anamorph.resist.grf_stochastic import GRFModel


class SourceLitho(Litho):
    def __init__(self, card: Card, shape, m3d=None, pfr_min: float = 0.2, off: float = -8.0):
        self.card, self.m3d, self.pfr_min = card, m3d, pfr_min
        check_sampling(card, card.pixel_nm, card.pixel_nm)
        self.resist = GRFModel(card, shape)
        pts, _ = source_points(card.replace(src_shape="conventional"))
        on = torch.cdist(pts, source_points(card)[0]).min(1).values < 1e-6  # cdist (mm path) is ~1e-8 off
        self.pts = pts
        self.logits = torch.where(on, 0.0, off).to(torch.float64).requires_grad_()
        # pupil-fill ratio is relative to the full sigma <= 1 pupil
        self.n_pupil = len(source_points(card.replace(src_shape="conventional", src_sigma_out=1.0))[0])
        # Fields are band-limited to |f| <= NA(1+sigma)/lambda, intensities to twice that: compute the
        # fields on a coarse M-grid holding those frequencies and Fourier-upsample only the summed image.
        fmax = card.na * (1 + card.source.sigma_out) / card.wavelength_nm
        self.shape, self.idx = tuple(shape), []
        for n in shape:
            m = min(n, 4 * math.ceil(fmax * n * card.pixel_nm) + 2)
            self.idx.append(torch.fft.fftfreq(m, 1 / m).round().long())   # signed frequency index
        fy, fx = torch.meshgrid(*[i.double() / (n * card.pixel_nm) for i, n in zip(self.idx, shape)], indexing="ij")
        fs = pts * card.na / card.wavelength_nm
        self.pupils, self.clear = [], []
        for focus in (0.0, card.pw_focus_nm) + ((-card.pw_focus_nm,) if m3d is not None else ()):
            p = pupil_components(fx[None] + fs[:, 0, None, None], fy[None] + fs[:, 1, None, None], card, focus)
            self.pupils.append(p.to(torch.complex64))                                    # (C, S, H, W)
            self.clear.append(pupil_components(fs[:, 0], fs[:, 1], card, focus).abs().pow(2).sum(0))  # (S,)

    def parameters(self):
        return [self.logits]

    def weights(self) -> torch.Tensor:
        return torch.softmax(self.logits, 0)

    def pfr(self) -> torch.Tensor:
        """Pupil-fill ratio: effective lit points (participation ratio) / points in the pupil."""
        w = self.weights()
        return 1.0 / (w * w).sum() / self.n_pupil

    def penalty(self) -> torch.Tensor:
        return 10.0 * (self.pfr_min - self.pfr()).clamp(min=0)

    def _image(self, spec, k, w):
        i_s = torch.fft.ifft2(spec * self.pupils[k]).abs().pow(2).sum(0).to(torch.float64)  # (S, M, M)
        img = torch.einsum("s,shw->hw", w, i_s) / (w @ self.clear[k])
        (my, mx), (ny, nx) = img.shape, self.shape
        iy, ix = (i % n for i, n in zip(self.idx, self.shape))
        up = torch.zeros(self.shape, dtype=torch.complex128).index_put((iy[:, None], ix[None, :]), torch.fft.fft2(img))
        return torch.fft.ifft2(up).real * (my * mx / (ny * nx))   # (M/N)^2 field scaling, times the upsample

    def _spec(self, m):
        iy, ix = (i % n for i, n in zip(self.idx, self.shape))
        return torch.fft.fft2(self.transmission(m).to(torch.complex64))[..., iy[:, None], ix[None, :]]

    def aerials(self, m):
        spec, w, d = self._spec(m), self.weights(), self.card.pw_dose
        i_nom = self._image(spec, 0, w)
        return i_nom, i_nom * (1 + d), self._image(spec, 1, w) * (1 - d)

    def neg_focus(self, m):
        return self._image(self._spec(m), 2, self.weights())
