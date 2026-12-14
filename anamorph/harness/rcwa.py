"""Ground truth #3: rigorous mask near field by RCWA (Fourier modal method).

A patterned absorber layer on a Ru-capped Mo/Si multilayer, lit by a plane wave at the chief-ray
angle in the y-z plane (the 8x scan direction). Formulation and sign conventions follow
Rumpf, "Improved formulation of scattering matrices for semi-analytical methods" (PIER 2011).
That formulation is in the engineering convention (exp(+jwt): loss is eps' - j eps''), while the
optical constants here use the optics convention (n = n' + i k). Switching conventions conjugates
every complex amplitude, so materials go in as conj(n)^2 and near_field() conjugates its output.

The patterned layer gets a dense eigensolve. The homogeneous layers (cap, multilayer) decouple
per harmonic, so their scattering matrices are batched 2x2 blocks: the 80-layer stack costs
about as much as one layer. Superstrate and gap are vacuum, so the reflection-side S-matrix is
the identity.

The output, `near_field`, is the effective mask transmission seen by the imaging model: the
reflected co-polarized diffraction orders divided by the blank multilayer's zero order,
placed on the same wafer-pixel FFT grid that thin_mask() uses. Order (p, q) of the reticle
period (Mx*W, My*H) is FFT bin (q, p) of the W x H wafer grid.

shortcut: Laurent's rule (fine for EUV's ~0.1 permittivity contrast); one incidence angle (the chief
ray) and the mean of s and p for the scalar field; public, illustrative optical constants. Upgrade
the angle to per-source-cluster near fields when the M3D kernels become source-dependent.
"""
from __future__ import annotations

import dataclasses as dc
import math

import numpy as np


@dc.dataclass(frozen=True)
class Stack:
    """Illustrative EUV mask stack (public CXRO-style constants at 13.5 nm, not a vendor stack)."""
    wavelength_nm: float = 13.5
    absorber_n: complex = 0.950 + 0.031j     # TaBN-like
    absorber_nm: float = 60.0
    cap_n: complex = 0.886 + 0.0171j          # Ru
    cap_nm: float = 2.5
    mo_n: complex = 0.9238 + 0.00644j
    si_n: complex = 0.9990 + 0.00183j
    period_nm: float = 6.95
    gamma: float = 0.4                        # Mo fraction of the period
    pairs: int = 40
    cra_deg: float = 5.355                    # chief ray angle at the reticle (High-NA, y-z plane)

    def layers(self) -> list[tuple[complex, float]]:
        """Homogeneous layers below the absorber, top to bottom; the substrate is Si."""
        pair = [(self.si_n, self.period_nm * (1 - self.gamma)), (self.mo_n, self.period_nm * self.gamma)]
        return [(self.cap_n, self.cap_nm)] + pair * self.pairs


def _k_grid(shape, card_mag, stack: Stack, orders):
    """Normalized (by k0) tangential wavevectors of the retained harmonics, x-major order."""
    h, w = shape
    mx, my = card_mag
    lx, ly = mx * w, my * h                   # reticle periods (nm) at 1 nm wafer pixels
    lam = stack.wavelength_nm
    p, q = np.meshgrid(np.arange(-orders[0], orders[0] + 1), np.arange(-orders[1], orders[1] + 1), indexing="ij")
    p, q = p.ravel(), q.ravel()
    kx = 0.0 - lam * p / lx
    ky = math.sin(math.radians(stack.cra_deg)) - lam * q / ly
    return p, q, kx.astype(complex), ky.astype(complex)


def _eps(n: complex) -> complex:
    """Optics-convention index -> engineering-convention permittivity (absorption stays absorption)."""
    return np.conj(n) ** 2


def _kz(eps, kx, ky):
    return np.conj(np.sqrt(np.conj(eps) - kx ** 2 - ky ** 2 + 0j))


def _homog_blocks(eps, kx, ky):
    """Per-harmonic (n, 2, 2) W = I and V for a homogeneous medium (mu = 1)."""
    kz = _kz(eps, kx, ky)
    q = np.empty((len(kx), 2, 2), complex)
    q[:, 0, 0], q[:, 0, 1] = kx * ky, eps - kx ** 2
    q[:, 1, 0], q[:, 1, 1] = ky ** 2 - eps, -kx * ky
    return q / (1j * kz)[:, None, None], kz      # V = Q Lambda^-1, Lambda = j kz on both blocks


def _star(a, b):
    """Redheffer star product of S-matrices given as dicts of (..., m, m) arrays."""
    eye = np.broadcast_to(np.eye(a["11"].shape[-1]), a["11"].shape)
    d = a["12"] @ np.linalg.inv(eye - b["11"] @ a["22"])
    f = b["21"] @ np.linalg.inv(eye - a["22"] @ b["11"])
    return {"11": a["11"] + d @ b["11"] @ a["21"], "12": d @ b["12"],
            "21": f @ a["21"], "22": b["22"] + f @ a["22"] @ b["12"]}


def _layer_s(w, v, lam, w0, v0, k0d):
    """S-matrix of a layer with modes (w, v, eigenvalues lam) between gap media (w0, v0); batched."""
    wi = np.linalg.inv(w)
    vi_v0 = np.linalg.solve(v, v0)
    a, b = wi @ w0 + vi_v0, wi @ w0 - vi_v0
    x = np.exp(-lam * k0d)
    x = x[..., :, None] * np.eye(x.shape[-1])
    ai = np.linalg.inv(a)
    den = np.linalg.inv(a - x @ b @ ai @ x @ b)
    s11 = den @ (x @ b @ ai @ x @ a - b)
    s12 = den @ x @ (a - b @ ai @ b)
    return {"11": s11, "12": s12, "21": s12, "22": s11}


def _multilayer_r(kx, ky, stack: Stack, v0b):
    """Reflection (n, 2, 2) of cap + multilayer + Si substrate, seen from the vacuum gap above it."""
    k0 = 2 * math.pi / stack.wavelength_nm
    n = len(kx)
    eye = np.broadcast_to(np.eye(2, dtype=complex), (n, 2, 2))
    s = {"11": np.zeros((n, 2, 2), complex), "12": eye.copy(), "21": eye.copy(), "22": np.zeros((n, 2, 2), complex)}
    for idx, d in stack.layers():
        v, kz = _homog_blocks(_eps(idx), kx, ky)
        lam = np.stack([1j * kz, 1j * kz], -1)
        s = _star(s, _layer_s(eye, v, lam, eye, v0b, k0 * d))
    v_sub, _ = _homog_blocks(_eps(stack.si_n), kx, ky)       # transmission region: semi-infinite Si
    a = eye + np.linalg.solve(v0b, v_sub)
    b = eye - np.linalg.solve(v0b, v_sub)
    ai = np.linalg.inv(a)
    trn = {"11": b @ ai, "12": 0.5 * (a - b @ ai @ b), "21": 2 * ai, "22": -ai @ b}
    return _star(s, trn)["11"]


def _blocks_to_dense(blk):
    """(n, 2, 2) per-harmonic blocks -> (2n, 2n) in the [Ex(n); Ey(n)] layout."""
    n = blk.shape[0]
    out = np.zeros((2 * n, 2 * n), complex)
    i = np.arange(n)
    for r in range(2):
        for c in range(2):
            out[r * n + i, c * n + i] = blk[:, r, c]
    return out


def _convmat(eps_map, p, q):
    """Laurent convolution matrix E[i, j] = eps_hat(p_i - p_j, q_i - q_j); eps_map is (H, W) = (y, x)."""
    h, w = eps_map.shape
    f = np.fft.fft2(eps_map) / (h * w)
    return f[(q[:, None] - q[None, :]) % h, (p[:, None] - p[None, :]) % w]


def reflect(mask: np.ndarray, card_mag=(4, 8), stack: Stack = Stack(), orders=(10, 10),
            absorber_nm: float | None = None) -> dict:
    """Reflected tangential field per harmonic for s (x) and p (y) incidence.
    mask: (H, W) on wafer pixels, 1 = open multilayer, 0 = absorber. Returns order indices ip, iq and
    r[pol] (2n,) = [Ex(n); Ey(n)] for pol in ('s', 'p')."""
    k0 = 2 * math.pi / stack.wavelength_nm
    p, q, kx, ky = _k_grid(mask.shape, card_mag, stack, orders)
    n = len(kx)
    v0b, kz0 = _homog_blocks(1.0 + 0j, kx, ky)
    r_ml = _blocks_to_dense(_multilayer_r(kx, ky, stack, v0b))
    eps = np.where(np.asarray(mask) > 0.5, 1.0 + 0j, _eps(stack.absorber_n))
    e = _convmat(eps, p, q)
    ei = np.linalg.inv(e)
    kxm, kym = np.diag(kx), np.diag(ky)
    eye = np.eye(n)
    pm = np.block([[kxm @ ei @ kym, eye - kxm @ ei @ kxm], [kym @ ei @ kym - eye, -kym @ ei @ kxm]])
    qm = np.block([[kxm @ kym, e - kxm @ kxm], [kym @ kym - e, -kym @ kxm]])
    lam2, w = np.linalg.eig(pm @ qm)
    lam = np.sqrt(lam2 + 0j)
    v = qm @ w / lam
    w0, v0 = np.eye(2 * n), _blocks_to_dense(v0b)
    d = stack.absorber_nm if absorber_nm is None else absorber_nm
    sa = _layer_s(w, v, lam, w0, v0, k0 * d)
    r_tot = sa["11"] + sa["12"] @ r_ml @ np.linalg.solve(np.eye(2 * n) - sa["22"] @ r_ml, sa["21"])
    i0 = int(np.flatnonzero((p == 0) & (q == 0))[0])
    out = {"ip": p, "iq": q, "kz": kz0}
    for pol, comp in (("s", 0), ("p", 1)):          # s: E along x (normal to the y-z plane)
        src = np.zeros(2 * n, complex)
        src[comp * n + i0] = 1.0
        out[pol] = r_tot @ src
    return out


def near_field(mask: np.ndarray, card_mag=(4, 8), stack: Stack = Stack(), orders=(10, 10)) -> np.ndarray:
    """Effective complex mask transmission (H, W), band-limited to the retained orders,
    normalized so the blank multilayer is 1: the mean of the s and p co-polarized fields."""
    h, w = mask.shape
    blank = reflect(np.ones_like(mask), card_mag, stack, orders)
    r = reflect(mask, card_mag, stack, orders)
    n = len(r["ip"])
    i0 = int(np.flatnonzero((r["ip"] == 0) & (r["iq"] == 0))[0])
    spec = np.zeros((h, w), complex)
    co = 0.5 * (r["s"][:n] / blank["s"][i0] + r["p"][n:] / blank["p"][n + i0])
    spec[r["iq"] % h, r["ip"] % w] = co
    return np.conj(np.fft.ifft2(spec) * (h * w))   # back to the optics convention


def band(shape, orders=(10, 10)) -> np.ndarray:
    """Boolean FFT mask of the orders near_field() computes (compare models only there)."""
    h, w = shape
    b = np.zeros(shape, bool)
    q, p = np.meshgrid(np.arange(-orders[1], orders[1] + 1), np.arange(-orders[0], orders[0] + 1), indexing="ij")
    b[q % h, p % w] = True
    return b
