"""RCWA reference checks against independent physics: Parratt recursion, energy conservation,
the shift theorem and the thin-absorber (Kirchhoff) limit."""
import math

import numpy as np
import pytest

from anamorph.harness import rcwa
from anamorph.harness.rcwa import Stack

ST = Stack()


def parratt_r(stack: Stack, top: list, sin_t: float, pol: str) -> complex:
    """Independent reflectance of a homogeneous stack (top layers + cap/multilayer + Si substrate)."""
    k0 = 2 * math.pi / stack.wavelength_nm
    layers = [(1.0 + 0j, 0.0)] + top + stack.layers() + [(stack.si_n, 0.0)]
    eps = [n ** 2 for n, _ in layers]
    kz = [np.sqrt(e - sin_t ** 2 + 0j) for e in eps]
    kz = [k if k.imag >= 0 else -k for k in kz]
    x = 0j
    for j in range(len(layers) - 2, -1, -1):
        a, b = (kz[j], kz[j + 1]) if pol == "s" else (kz[j] / eps[j], kz[j + 1] / eps[j + 1])
        r = (a - b) / (a + b)
        ph = np.exp(2j * k0 * kz[j + 1] * layers[j + 1][1])
        x = (r + x * ph) / (1 + r * x * ph)
    return x


def zero_order(out, pol):
    n = len(out["ip"])
    i0 = int(np.flatnonzero((out["ip"] == 0) & (out["iq"] == 0))[0])
    return out[pol][i0] if pol == "s" else out[pol][n + i0]


@pytest.mark.parametrize("pol", ["s", "p"])
def test_blank_and_uniform_absorber_reflectance_match_parratt(pol):
    sin_t = math.sin(math.radians(ST.cra_deg))
    blank = rcwa.reflect(np.ones((8, 8)), stack=ST, orders=(1, 1))
    absorber = rcwa.reflect(np.zeros((8, 8)), stack=ST, orders=(1, 1))   # dense eigen path
    r_blank = parratt_r(ST, [], sin_t, pol)
    r_abs = parratt_r(ST, [(ST.absorber_n, ST.absorber_nm)], sin_t, pol)
    assert 0.6 < abs(r_blank) ** 2 < 0.75                      # a Mo/Si mirror near its 13.5 nm peak
    assert abs(zero_order(blank, pol)) ** 2 == pytest.approx(abs(r_blank) ** 2, rel=1e-6)
    assert abs(zero_order(absorber, pol)) ** 2 == pytest.approx(abs(r_abs) ** 2, rel=1e-6)


def test_lossless_grating_conserves_energy():
    """A lossless patterned layer between vacuum half-spaces: reflected + transmitted power = 1."""
    st = Stack(absorber_n=0.95 + 0j)
    rng = np.random.default_rng(0)
    m = (rng.random((16, 16)) > 0.5).astype(float)
    p, q, kx, ky = rcwa._k_grid(m.shape, (4, 8), st, (4, 4))
    n = len(kx)
    v0b, kz0 = rcwa._homog_blocks(1.0 + 0j, kx, ky)
    e = rcwa._convmat(np.where(m > 0.5, 1.0 + 0j, rcwa._eps(st.absorber_n)), p, q)
    ei = np.linalg.inv(e)
    kxm, kym, eye = np.diag(kx), np.diag(ky), np.eye(n)
    pm = np.block([[kxm @ ei @ kym, eye - kxm @ ei @ kxm], [kym @ ei @ kym - eye, -kym @ ei @ kxm]])
    qm = np.block([[kxm @ kym, e - kxm @ kxm], [kym @ kym - e, -kym @ kxm]])
    lam2, w = np.linalg.eig(pm @ qm)
    lam = np.sqrt(lam2 + 0j)
    s = rcwa._layer_s(w, qm @ w / lam, lam, np.eye(2 * n), rcwa._blocks_to_dense(v0b), 2 * math.pi / 13.5 * 60)
    i0 = int(np.flatnonzero((p == 0) & (q == 0))[0])

    def power(f):
        ex, ey = f[:n], f[n:]
        ez = -(kx * ex + ky * ey) / kz0
        return float(np.sum(np.real(kz0) * (abs(ex) ** 2 + abs(ey) ** 2 + abs(ez) ** 2)) / np.real(kz0[i0]))

    for comp in (0, 1):
        src = np.zeros(2 * n, complex)
        src[comp * n + i0] = 1.0
        ez_in = -(kx[i0] * src[i0] + ky[i0] * src[n + i0]) / kz0[i0]
        p_in = (abs(src[comp * n + i0]) ** 2 + abs(ez_in) ** 2)
        assert (power(s["11"] @ src) + power(s["21"] @ src)) / p_in == pytest.approx(1.0, abs=1e-9)


def test_near_field_obeys_the_shift_theorem():
    m = np.zeros((16, 16))
    m[4:10, 3:7] = 1
    a = rcwa.near_field(m, orders=(3, 3))
    b = rcwa.near_field(np.roll(m, (2, 3), (0, 1)), orders=(3, 3))
    assert np.allclose(np.roll(a, (2, 3), (0, 1)), b, atol=1e-9)


def test_thin_absorber_reaches_the_kirchhoff_limit():
    """As the absorber thins, topography vanishes: the near field approaches r + (1 - r) m (band-limited)."""
    m = np.zeros((32, 32))
    m[8:24, 12:20] = 1
    bd = rcwa.band(m.shape, (4, 4))
    def err(d):
        st = Stack(absorber_nm=d)
        r_abs = rcwa.near_field(np.zeros_like(m), stack=st, orders=(4, 4))[0, 0]
        kirch = np.fft.fft2(r_abs + (1 - r_abs) * m) * bd
        rig = np.fft.fft2(rcwa.near_field(m, stack=st, orders=(4, 4)))
        return np.abs(rig - kirch).max() / np.abs(kirch).max()
    e_thin, e_thick = err(2.0), err(60.0)
    assert e_thin < 0.02 and e_thick > 3 * e_thin, (e_thin, e_thick)


def test_near_field_phase_matches_parratt_in_the_optics_convention():
    """Complex, not just |r|^2: a uniform absorber's near field is r_abs / r_blank, where the RCWA
    blank keeps a vacuum layer of the absorber's thickness (same reference plane)."""
    sin_t = math.sin(math.radians(ST.cra_deg))
    ratio = np.mean([parratt_r(ST, [(ST.absorber_n, ST.absorber_nm)], sin_t, pol)
                     / parratt_r(ST, [(1.0 + 0j, ST.absorber_nm)], sin_t, pol) for pol in ("s", "p")])
    t = rcwa.near_field(np.zeros((8, 8)), orders=(1, 1))
    assert np.allclose(t, ratio, atol=1e-9) and 0.05 < abs(ratio) < 0.4
