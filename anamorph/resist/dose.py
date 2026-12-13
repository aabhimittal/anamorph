"""Dose-to-yield: the smallest exposure dose at which the clip meets a P_fail target.

Dose enters the model only through the photon count mu_ph (grf_stochastic.acid_scales):
the aerial image is clear-field normalized and the threshold is relative to it, so
dose changes the noise, not where the mean image prints. The compound-Poisson CGF
scales as K_D(theta) = D * K_1(theta / D), so the large-deviation rate, and hence
log P_fail, is close to affine in D. A bracketed secant search converges in a few steps.
"""
from __future__ import annotations

import copy
import math

import torch

from anamorph.resist.rice_pfail import log_pfail


def at_dose(model, dose: float):
    """The same resist model (kernels are dose-independent) at another dose."""
    m = copy.copy(model)
    m.card = model.card.replace(dose_mj_cm2=float(dose))
    return m


def clip_log10_pfail(model, aerial, gauges, tail: str = "saddlepoint") -> torch.Tensor:
    """log10 of the union bound sum_g P_fail,g."""
    return torch.logsumexp(log_pfail(model, aerial, gauges, tail), 0) / math.log(10)


@torch.no_grad()
def dose_to_yield(model, aerial, gauges, log10_target: float, tail: str = "saddlepoint",
                  d0: float | None = None, rtol: float = 1e-3, max_evals: int = 40) -> float:
    """Dose (mJ/cm^2) where log10 sum P_fail = log10_target. log10 P falls with dose."""
    f = lambda d: float(clip_log10_pfail(at_dose(model, d), aerial, gauges, tail)) - log10_target
    d = d0 or model.card.resist.dose_mj_cm2
    fd, n = f(d), 1
    lo, hi = (None, (d, fd)) if fd <= 0 else ((d, fd), None)
    while lo is None or hi is None:            # bracket by halving/doubling
        d = d / 2 if lo is None else d * 2
        fd, n = f(d), n + 1
        if fd <= 0:
            hi = (d, fd)
        else:
            lo = (d, fd)
        if hi is None and d > 1e6:
            return math.inf                    # a deterministic misprint: no dose meets the target
        if n > max_evals or d < 1e-3:
            raise ValueError("dose_to_yield: target not bracketed")
    (a, fa), (b, fb), last = lo, hi, 0     # fa > 0 >= fb
    while b - a > rtol * b and n < max_evals:  # Illinois regula falsi
        c = b - fb * (b - a) / (fb - fa)
        fc, n = f(c), n + 1
        if fc <= 0:
            b, fb = c, fc
            fa, last = (fa / 2 if last == -1 else fa), -1   # same end kept twice: halve it
        else:
            a, fa = c, fc
            fb, last = (fb / 2 if last == 1 else fb), 1
        if abs(fc) < 1e-4:                     # within 1e-4 decades: c is the answer on either side
            return c
    return b
