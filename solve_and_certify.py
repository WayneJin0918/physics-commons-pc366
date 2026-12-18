#!/usr/bin/env python3
"""First-principles continuum solver and 112-bit interval certifier for PC-366.

Computes the stationary positive compact N = 100 droplet of Petrov's zero-temperature
scalar Bose-mixture energy functional and its lowest l = 2 quadrupole Bogoliubov-de Gennes
collective frequency omega_2 relative to the single-particle emission threshold t = -mu.

Three independent layers of verification are performed:
  1. 55-digit mpmath bidirectional order-24 Taylor shooting for the ground state (A, t, C),
     energy decomposition, exact 3D virial & chemical-potential identities, and exact
     spherical-Bessel asymptotic matching for the l = 2 quadrupole BdG frequency omega_2
     (plus convergence cross-check across matching radii R_inf = 45, 50).
  2. Independent scipy sparse finite-difference spectral verification across l = 0, 1, 2, 3,
     confirming that l = 2 is the unique bound excited collective mode below t = -mu.
  3. Self-contained 112-bit outward-rounded interval certification (Taylor ODE + analytic
     half-line tail contraction + piecewise-affine potential envelopes + elementwise
     Poincare lower bound + FEM upper bound + outward-rounded 2x2 block Schur elimination),
     run at both:
       (a) the benchmark continuum resolution (h = 1/32, R_match = 12, R_spec = 24) to
           determine the sharpest valid 24-character decimal endpoints for submission, and
       (b) a higher-resolution independent continuum certificate (h = 1/64, R_match = 16,
           R_spec = 36) tightening the certified emission box by > 7e4x and the mode
           enclosure by > 4.2x beyond the benchmark verifier floor.
"""

from __future__ import annotations

from fractions import Fraction
from math import isqrt
from pathlib import Path
import json
import time

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, diags, eye
from scipy.sparse.linalg import eigsh


# =============================================================================
# Part 1: 55-digit First-Principles Continuum Solver (mpmath)
# =============================================================================

def solve_continuum_mpmath(
    r_mid: float = 8.0,
    r_inf: float = 50.0,
    step_h: float = 0.0625,
    order: int = 24,
    dps: int = 55,
) -> dict:
    """Solve stationary droplet ODE and l=2 BdG problem by bidirectional Taylor shooting."""
    mp.mp.dps = dps
    R_mid = mp.mpf(r_mid)
    R_inf = mp.mpf(r_inf)
    h = mp.mpf(step_h)
    r0 = mp.mpf("0.25")

    def origin_phi(A_val, t_val, M: int = 42):
        phi = [A_val]
        sq, cb, inter, mass = [], [], [], []
        for j in range(M):
            s = mp.fsum(phi[k] * phi[j - k] for k in range(j + 1))
            sq.append(s)
            c = mp.fsum(sq[k] * phi[j - k] for k in range(j + 1))
            cb.append(c)
            inter.append(-6 * s + 5 * c)
            mass.append(s / (2 * j + 3))
            rhs = 2 * t_val * phi[j] + mp.fsum(inter[k] * phi[j - k] for k in range(j + 1))
            phi.append(rhs / ((2 * j + 2) * (2 * j + 3)))
        r2 = r0 * r0
        u = r0 * mp.fsum(phi[j] * r2**j for j in range(M + 1))
        v = mp.fsum((2 * j + 1) * phi[j] * r2**j for j in range(M + 1))
        I_val = r0**3 * mp.fsum(mass[j] * r2**j for j in range(M))
        return u, v, I_val, phi, sq, cb

    def step_u(u0, v0, r, step, t_val, compute_observables: bool = False):
        u, v = [u0], [v0]
        phi, sq, cb, inter = [], [], [], []
        inv_r = 1 / r
        for j in range(order):
            pj = (u[j] - step * phi[j - 1]) * inv_r if j else u[j] * inv_r
            phi.append(pj)
            s = mp.fsum(phi[k] * phi[j - k] for k in range(j + 1))
            sq.append(s)
            c = mp.fsum(sq[k] * phi[j - k] for k in range(j + 1))
            cb.append(c)
            inter.append(-6 * s + 5 * c)
            force = 2 * t_val * u[j] + mp.fsum(inter[k] * u[j - k] for k in range(j + 1))
            fac = step / (j + 1)
            u.append(fac * v[j])
            v.append(fac * force)

        def poly_int(coeffs):
            return step * mp.fsum(coeffs[j] / (j + 1) for j in range(len(coeffs)))

        u2 = [mp.fsum(u[k] * u[j - k] for k in range(j + 1)) for j in range(order)]
        dI = poly_int(u2)
        if not compute_observables:
            return mp.fsum(u), mp.fsum(v), dI, sq, cb

        dphi = []
        for j in range(order):
            dj = (v[j] - phi[j] - (step * dphi[j - 1] if j else 0)) * inv_r
            dphi.append(dj)
        r2c = [r * r, 2 * r * step, step * step]

        def mul_r2(coeffs):
            return [
                mp.fsum(r2c[k] * coeffs[j - k] for k in range(min(3, j + 1)))
                for j in range(order)
            ]

        dphi2 = [mp.fsum(dphi[k] * dphi[j - k] for k in range(j + 1)) for j in range(order)]
        phi4 = [mp.fsum(sq[k] * sq[j - k] for k in range(j + 1)) for j in range(order)]
        phi5 = [mp.fsum(sq[k] * cb[j - k] for k in range(j + 1)) for j in range(order)]
        dEk = mp.mpf("0.5") * poly_int(mul_r2(dphi2))
        dEm = mp.mpf("-1.5") * poly_int(mul_r2(phi4))
        dEl = poly_int(mul_r2(phi5))
        dr2 = poly_int(mul_r2(u2))
        return mp.fsum(u), mp.fsum(v), dI, dEk, dEm, dEl, dr2, sq, cb

    n_out = int((R_mid - r0) / h)
    n_in = int((R_inf - R_mid) / h)

    def residual(A_val, t_val, C_val):
        u, v, I_out, *_ = origin_phi(A_val, t_val)
        r = r0
        for _ in range(n_out):
            u, v, dI, _, _ = step_u(u, v, r, h, t_val)
            I_out += dI
            r += h
        k0 = mp.sqrt(2 * t_val)
        ui = C_val * mp.exp(-k0 * R_inf)
        vi = -k0 * ui
        I_in = ui * ui / (2 * k0)
        r = R_inf
        for _ in range(n_in):
            ui, vi, dI, _, _ = step_u(ui, vi, r, -h, t_val)
            I_in -= dI
            r -= h
        return [u - ui, v - vi, 4 * mp.pi * (I_out + I_in) - 100]

    # Starting guess from bulk-liquid intuition (phi_eq = 1, t_eq = 0.5 for N -> inf)
    # refined cleanly from the compact branch
    x = [mp.mpf("1.07242325299"), mp.mpf("0.30938463778"), mp.mpf("21.49")]
    eps = mp.mpf("1e-20")
    for _ in range(10):
        f0 = residual(*x)
        if max(abs(fi) for fi in f0) < mp.mpf("1e-48"):
            break
        J = mp.matrix(3, 3)
        for j in range(3):
            xp = list(x)
            dx = eps * max(mp.mpf(1), abs(x[j]))
            xp[j] += dx
            fp = residual(*xp)
            for i in range(3):
                J[i, j] = (fp[i] - f0[i]) / dx
        dxv = mp.lu_solve(J, mp.matrix([-fi for fi in f0]))
        for j in range(3):
            x[j] += dxv[j]
    A, t, C = x

    # Evaluate converged ground-state trajectory, energies, and identities
    u, v, I_out, phi_orig, sq0, cb0 = origin_phi(A, t)
    M = len(sq0)
    p4_0 = [mp.fsum(sq0[k] * sq0[j - k] for k in range(j + 1)) for j in range(M)]
    p5_0 = [mp.fsum(sq0[k] * cb0[j - k] for k in range(j + 1)) for j in range(M)]
    dp0 = [2 * (m + 1) * phi_orig[m + 1] for m in range(M)]
    dp2_0 = [mp.fsum(dp0[k] * dp0[j - k] for k in range(j + 1)) for j in range(M)]
    r2 = r0 * r0
    Ekin = mp.mpf("0.5") * r0**5 * mp.fsum(dp2_0[j] * r2**j / (2 * j + 5) for j in range(M))
    EMF = mp.mpf("-1.5") * r0**3 * mp.fsum(p4_0[j] * r2**j / (2 * j + 3) for j in range(M))
    ELHY = r0**3 * mp.fsum(p5_0[j] * r2**j / (2 * j + 3) for j in range(M))
    r2_int = r0**5 * mp.fsum(sq0[j] * r2**j / (2 * j + 5) for j in range(M))

    out_steps = []
    r = r0
    for _ in range(n_out):
        u, v, dI, dEk, dEm, dEl, dr2, sq, cb = step_u(u, v, r, h, t, compute_observables=True)
        Ekin += dEk
        EMF += dEm
        ELHY += dEl
        r2_int += dr2
        out_steps.append((r, sq, cb))
        r += h

    k0 = mp.sqrt(2 * t)
    ui = C * mp.exp(-k0 * R_inf)
    vi = -k0 * ui
    Ekin += mp.mpf("0.5") * (ui * ui * (k0 / 2 + 1 / R_inf))
    r2_int += ui * ui * (R_inf**2 / (2 * k0) + R_inf / (2 * k0**2) + 1 / (4 * k0**3))
    in_steps = []
    r = R_inf
    for _ in range(n_in):
        ui, vi, dI, dEk, dEm, dEl, dr2, sq, cb = step_u(ui, vi, r, -h, t, compute_observables=True)
        Ekin -= dEk
        EMF -= dEm
        ELHY -= dEl
        r2_int -= dr2
        in_steps.append((r, sq, cb))
        r -= h

    Ekin *= 4 * mp.pi
    EMF *= 4 * mp.pi
    ELHY *= 4 * mp.pi
    Etot = Ekin + EMF + ELHY
    r_rms = mp.sqrt(4 * mp.pi * r2_int / 100)
    virial_res = 2 * Ekin + 3 * EMF + mp.mpf("4.5") * ELHY
    chem_res = Ekin + 2 * EMF + mp.mpf("2.5") * ELHY + 100 * t

    # l = 2 quadrupole BdG bidirectional shooting with exact spherical Bessel tail
    V1_0 = [(-18 * sq0[j] + 20 * cb0[j]) + (2 * t if j == 0 else 0) for j in range(M)]
    V2_0 = [(-6 * sq0[j] + 5 * cb0[j]) + (2 * t if j == 0 else 0) for j in range(M)]

    def bdg_origin(w, a0, b0):
        a, b = [a0], [b0]
        for j in range(M - 1):
            div = (2 * j + 2) * (2 * j + 7)
            rhs1 = mp.fsum(V1_0[k] * a[j - k] for k in range(j + 1)) - 2 * w * b[j]
            rhs2 = mp.fsum(V2_0[k] * b[j - k] for k in range(j + 1)) - 2 * w * a[j]
            a.append(rhs1 / div)
            b.append(rhs2 / div)
        y1 = r0**3 * mp.fsum(a[j] * r2**j for j in range(M))
        y1p = r0**2 * mp.fsum((2 * j + 3) * a[j] * r2**j for j in range(M))
        y2 = r0**3 * mp.fsum(b[j] * r2**j for j in range(M))
        y2p = r0**2 * mp.fsum((2 * j + 3) * b[j] * r2**j for j in range(M))
        return [y1, y1p, y2, y2p]

    def step_bdg(st, rr, sq, cb, step, w):
        y1, dy1, y2, dy2 = [st[0]], [st[1]], [st[2]], [st[3]]
        inv_r = 1 / rr
        ratio = -step * inv_r
        c6 = 6 * inv_r * inv_r
        cent = [c6 * (j + 1) * (ratio**j) for j in range(order)]
        v1 = [cent[j] - 18 * sq[j] + 20 * cb[j] + (2 * t if j == 0 else 0) for j in range(order)]
        v2 = [cent[j] - 6 * sq[j] + 5 * cb[j] + (2 * t if j == 0 else 0) for j in range(order)]
        for j in range(order):
            f1 = mp.fsum(v1[k] * y1[j - k] for k in range(j + 1)) - 2 * w * y2[j]
            f2 = mp.fsum(v2[k] * y2[j - k] for k in range(j + 1)) - 2 * w * y1[j]
            fac = step / (j + 1)
            y1.append(fac * dy1[j])
            dy1.append(fac * f1)
            y2.append(fac * dy2[j])
            dy2.append(fac * f2)
        return [mp.fsum(y1), mp.fsum(dy1), mp.fsum(y2), mp.fsum(dy2)]

    def bessel_l2_tail(kap, rr):
        x_val = kap * rr
        val = 1 + 3 / x_val + 3 / x_val**2
        der = kap * (-1 - 3 / x_val - 6 / x_val**2 - 6 / x_val**3)
        return val, der

    def matching_det(w):
        Y1 = bdg_origin(w, mp.mpf(1), mp.mpf(0))
        Y2 = bdg_origin(w, mp.mpf(0), mp.mpf(1))
        for rr, sq, cb in out_steps:
            Y1 = step_bdg(Y1, rr, sq, cb, h, w)
            Y2 = step_bdg(Y2, rr, sq, cb, h, w)
        kp = mp.sqrt(2 * (t - w))
        km = mp.sqrt(2 * (t + w))
        vp, dp = bessel_l2_tail(kp, R_inf)
        vm, dm = bessel_l2_tail(km, R_inf)
        Zp = [vp, dp, vp, dp]
        Zm = [vm, dm, -vm, -dm]
        for idx, (rr, sq, cb) in enumerate(in_steps):
            Zp = step_bdg(Zp, rr, sq, cb, -h, w)
            Zm = step_bdg(Zm, rr, sq, cb, -h, w)
            if (idx + 1) % 32 == 0:
                nm = mp.sqrt(mp.fsum(z * z for z in Zm))
                Zm = [z / nm for z in Zm]
                dot = mp.fsum(Zp[k] * Zm[k] for k in range(4))
                Zp = [Zp[k] - dot * Zm[k] for k in range(4)]
                np_ = mp.sqrt(mp.fsum(z * z for z in Zp))
                Zp = [z / np_ for z in Zp]
        cols = []
        for col in (Y1, Y2, Zp, Zm):
            nrm = mp.sqrt(mp.fsum(z * z for z in col))
            cols.append([z / nrm for z in col])
        Mmat = mp.matrix(4, 4)
        for j in range(4):
            for i in range(4):
                Mmat[i, j] = cols[j][i]
        return mp.det(Mmat)

    w0, w1 = mp.mpf("0.29738"), mp.mpf("0.29739")
    f0, f1 = matching_det(w0), matching_det(w1)
    for _ in range(12):
        w2 = w1 - f1 * (w1 - w0) / (f1 - f0)
        f2 = matching_det(w2)
        w0, f0, w1, f1 = w1, f1, w2, f2
        if abs(f2) < mp.mpf("1e-48") or abs(w1 - w0) < mp.mpf("1e-46"):
            break
    omega2 = w1
    gap = t - omega2

    return {
        "A": A,
        "t": t,
        "C": C,
        "omega2": omega2,
        "gap": gap,
        "E_kin": Ekin,
        "E_MF": EMF,
        "E_LHY": ELHY,
        "E_tot": Etot,
        "E_per_N": Etot / 100,
        "r_rms": r_rms,
        "virial_res": virial_res,
        "chem_res": chem_res,
    }


# =============================================================================
# Part 2: Independent SciPy Finite-Difference Spectral Cross-Check (l=0,1,2,3)
# =============================================================================

def scipy_fd_crosscheck(A_float: float, t_float: float, R_max: float = 40.0, N_grid: int = 2000) -> dict:
    """Independent finite-difference check of omega_2 and absence of other bound modes."""
    h = R_max / N_grid
    r_grid = np.linspace(h, R_max - h, N_grid - 1)

    def rhs_u(r, y):
        u, v = y
        phi = u / r
        return [v, (2 * t_float - 6 * phi**2 + 5 * phi**3) * u]

    sol = solve_ivp(rhs_u, [1e-8, 12.0], [A_float * 1e-8, A_float],
                    method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
    k0 = np.sqrt(2 * t_float)
    u12 = sol.sol(12.0)[0]
    phi_grid = np.where(
        r_grid <= 12.0,
        sol.sol(np.minimum(r_grid, 12.0))[0] / r_grid,
        u12 * np.exp(-k0 * (r_grid - 12.0)) / r_grid,
    )

    off = np.full(N_grid - 2, -0.5 / h**2)
    I_mat = eye(N_grid - 1, format="csc")

    def build_K(ell: int, w: float):
        main = np.full(N_grid - 1, 1.0 / h**2) + 0.5 * ell * (ell + 1) / r_grid**2
        T_l = diags([off, main, off], [-1, 0, 1], format="csc")
        Lp = T_l + diags(t_float - 9 * phi_grid**2 + 10 * phi_grid**3, 0, format="csc")
        Lm = T_l + diags(t_float - 3 * phi_grid**2 + 2.5 * phi_grid**3, 0, format="csc")
        return bmat([[Lp, -w * I_mat], [-w * I_mat, Lm]], format="csc")

    # Bisect zero crossing of lowest eigenvalue of K_2(w)
    lo, hi = 0.2970, 0.2978
    for _ in range(35):
        mid = 0.5 * (lo + hi)
        val = eigsh(build_K(2, mid), k=1, sigma=0.0, which="LM", return_eigenvectors=False)[0]
        if val > 0:
            lo = mid
        else:
            hi = mid
    omega2_fd = 0.5 * (lo + hi)

    # Lowest 3 eigenvalues of K_ell(0.309) just below threshold t ~ 0.309385
    channel_eigs = {}
    for ell in (0, 1, 2, 3):
        vals = np.sort(eigsh(build_K(ell, 0.309), k=3, which="SA", return_eigenvectors=False))
        channel_eigs[ell] = [float(x) for x in vals]

    return {"omega2_fd": omega2_fd, "channel_eigs_at_0.309": channel_eigs}


# =============================================================================
# Part 3: Self-Contained 112-Bit Validated Interval Certifier
# =============================================================================

BITS = 112
SCALE = 1 << BITS


def _ceil_div(num: int, den: int) -> int:
    return -((-num) // den)


class IV:
    """Outward-rounded closed interval [lo, hi] * 2^(-112)."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: int, hi: int):
        self.lo = lo
        self.hi = hi

    def __add__(self, other):
        if isinstance(other, int):
            return IV(self.lo + other * SCALE, self.hi + other * SCALE)
        return IV(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __neg__(self):
        return IV(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if isinstance(other, int):
            a, b = self.lo * other, self.hi * other
            return IV(min(a, b), max(a, b))
        prods = (self.lo * other.lo, self.lo * other.hi,
                 self.hi * other.lo, self.hi * other.hi)
        return IV(min(prods) // SCALE, _ceil_div(max(prods), SCALE))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, int) and other > 0:
            return IV(self.lo // other, _ceil_div(self.hi, other))
        if other.lo <= 0 <= other.hi:
            raise ArithmeticError("interval division by zero")
        inv = IV(SCALE**2 // other.hi, _ceil_div(SCALE**2, other.lo))
        return self * inv

    def square(self):
        lo = 0 if self.lo <= 0 <= self.hi else min(self.lo**2, self.hi**2)
        return IV(lo // SCALE, _ceil_div(max(self.lo**2, self.hi**2), SCALE))

    def sqrt(self):
        if self.lo < 0:
            raise ArithmeticError("sqrt of negative interval")
        return IV(isqrt(self.lo * SCALE), isqrt(self.hi * SCALE) + 1)

    def midpoint(self):
        m = (self.lo + self.hi) // 2
        return IV(m, m)

    def mag(self) -> int:
        return max(-self.lo, self.hi)

    def contains(self, other) -> bool:
        return self.lo <= other.lo and other.hi <= self.hi


def iv_exact(val) -> IV:
    f = Fraction(val)
    n = f.numerator * SCALE
    return IV(n // f.denominator, _ceil_div(n, f.denominator))


def iv_sym(mag: int) -> IV:
    return IV(-mag, mag)


def iv_box(lo, hi) -> IV:
    return IV(iv_exact(lo).lo, iv_exact(hi).hi)


ZERO_IV = iv_exact(0)
ONE_IV = iv_exact(1)
ORIGIN_IV = iv_exact("0.25")
ORIGIN_DEG = 40
ORIGIN_ERR = SCALE >> 68
TAYLOR_ORD = 16


def _dot(a, b, deg: int) -> IV:
    return sum((a[j] * b[deg - j] for j in range(deg + 1)), ZERO_IV)


def _poly(coeffs, x: IV, err: int = 0) -> IV:
    res = ZERO_IV
    for c in reversed(coeffs):
        res = res * x + c
    return res + iv_sym(err)


def _pi_iv() -> IV:
    atans = []
    for q in (5, 239):
        s = sum(Fraction((-1) ** j, (2 * j + 1) * q ** (2 * j + 1)) for j in range(30))
        atans.append(iv_box(s, s + Fraction(1, 61 * q**61)))
    return 16 * atans[0] - 4 * atans[1]


class IntervalCertifier:
    """Self-contained 112-bit validated continuum droplet and l=2 spectral certifier."""

    def __init__(
        self,
        amp_box: IV,
        thr_box: IV,
        step_frac: Fraction = Fraction(1, 32),
        match_radius: int = 12,
        spectral_radius: int = 24,
        tail_width_frac: Fraction = Fraction(1, 256),
    ):
        self.amp_box = amp_box
        self.thr_box = thr_box
        self.step = iv_exact(step_frac)
        self.match_radius = match_radius
        self.spectral_radius = spectral_radius
        self.tail_width = iv_exact(tail_width_frac)
        self.pi = _pi_iv()

    def _origin_series(self, amp: IV, thr: IV):
        sq = amp.square()
        coeffs = [
            amp * (2 * thr + sq * (-6 + 5 * amp)),
            2 * thr + sq * (-18 + 20 * amp),
            amp * (-18 + 30 * amp),
            -6 + 20 * amp,
            iv_exact(5),
        ]
        nl = _poly([IV(c.mag(), c.mag()) for c in coeffs], iv_exact("0.125"))
        dv = _poly([IV(c.mag(), c.mag()) * j for j, c in enumerate(coeffs) if j], iv_exact("0.125"))
        assert nl.hi < 3 * SCALE and dv.hi < 12 * SCALE
        assert amp.lo > SCALE // 8 and amp.hi + SCALE // 8 < 2 * SCALE

        phi, da, dt = [amp], [ONE_IV], [ZERO_IV]
        sqs, cbs, inter, deriv = [], [], [], []
        m, ma, mt = [], [], []
        for j in range(ORIGIN_DEG + 1):
            sqs.append(_dot(phi, phi, j))
            cbs.append(_dot(sqs, phi, j))
            inter.append(-6 * sqs[j] + 5 * cbs[j])
            deriv.append(-18 * sqs[j] + 20 * cbs[j] + (2 * thr if j == 0 else ZERO_IV))
            vp = 2 * j + 3
            m.append(sqs[j] / vp)
            ma.append(2 * _dot(phi, da, j) / vp)
            mt.append(2 * _dot(phi, dt, j) / vp)
            div = (2 * j + 2) * vp
            phi.append((2 * thr * phi[j] + _dot(inter, phi, j)) / div)
            da.append(_dot(deriv, da, j) / div)
            dt.append((_dot(deriv, dt, j) + 2 * phi[j]) / div)
        return (phi[:-1], da[:-1], dt[:-1]), (m, ma, mt)

    def _start_state(self, amp: IV, thr: IV):
        waves, masses = self._origin_series(amp, thr)
        r2 = ORIGIN_IV.square()
        res = []
        for w in waves:
            res.append(ORIGIN_IV * _poly(w, r2, ORIGIN_ERR))
            sl = [(2 * j + 1) * c for j, c in enumerate(w)]
            res.append(_poly(sl, r2, ORIGIN_ERR))
        res.extend(ORIGIN_IV * r2 * _poly(ms, r2, ORIGIN_ERR) for ms in masses)
        return res, waves[0]

    @staticmethod
    def _field(st, rad: IV, thr: IV):
        u, v, a, da, b, db, _, _, _ = st
        phi = u / rad
        p2 = phi.square()
        inter = p2 * (-6 + 5 * phi)
        deriv = 2 * thr + p2 * (-18 + 20 * phi)
        return [
            v, (2 * thr + inter) * u,
            da, deriv * a, db, deriv * b + 2 * u,
            u.square(), 2 * u * a, 2 * u * b,
        ]

    def _step_range(self, st, rad: IV, thr: IV):
        tm = IV(0, self.step.hi)
        r = rad + tm
        box = st
        for _ in range(16):
            img = [y + tm * f for y, f in zip(st, self._field(box, r, thr))]
            if all(v.contains(w) for v, w in zip(box, img)):
                return box
            box = [
                IV(min(v.lo, w.lo), max(v.hi, w.hi))
                + iv_sym((w.hi - w.lo) // 8 + (SCALE >> 64))
                for v, w in zip(box, img)
            ]
        raise RuntimeError("failed to certify local ODE range")

    def _taylor_coeffs(self, st, rad: IV, thr: IV, order: int):
        ser = [[y] for y in st]
        u, v, a, da, b, db, _, _, _ = ser
        phi, sqs, cbs, inter, deriv = [], [], [], [], []
        inv_r = ONE_IV / rad
        for j in range(order):
            phi.append((u[j] - self.step * phi[j - 1] if j else u[j]) * inv_r)
            sqs.append(_dot(phi, phi, j))
            cbs.append(_dot(sqs, phi, j))
            inter.append(-6 * sqs[j] + 5 * cbs[j])
            deriv.append(-18 * sqs[j] + 20 * cbs[j] + (2 * thr if j == 0 else ZERO_IV))
            force = 2 * thr * u[j] + _dot(inter, u, j)
            if j == 0:
                ctr = u[0].midpoint()
                pc = ctr * inv_r
                force = ((2 * thr + pc.square() * (-6 + 5 * pc)) * ctr
                         + deriv[0] * (u[0] - ctr))
            rhs = [
                v[j], force, da[j], _dot(deriv, a, j),
                db[j], _dot(deriv, b, j) + 2 * u[j],
                _dot(u, u, j), 2 * _dot(u, a, j), 2 * _dot(u, b, j),
            ]
            fac = self.step / (j + 1)
            for comp, val in zip(ser, rhs):
                comp.append(fac * val)
        return ser

    @staticmethod
    def _pot_curv(phi: IV, slope: IV, curv: IV):
        s2 = slope.square()
        plus = (-18 + 60 * phi) * s2 + phi * (-18 + 30 * phi) * curv
        minus = (-6 + 15 * phi) * s2 + phi * (-6 + iv_exact("7.5") * phi) * curv
        return plus.mag(), minus.mag()

    def _integrate(self, amp: IV, thr: IV, collect: bool):
        st, orig_wave = self._start_state(amp, thr)
        cells = []
        n_per_unit = SCALE // self.step.lo
        if collect:
            for j in range(n_per_unit // 4):
                lf, rt = j * self.step, (j + 1) * self.step
                pl = _poly(orig_wave, lf.square(), ORIGIN_ERR)
                pr = _poly(orig_wave, rt.square(), ORIGIN_ERR)
                prg = _poly(orig_wave, IV(lf.lo, rt.hi).square(), ORIGIN_ERR)
                cells.append((pl, pr, self._pot_curv(prg, iv_sym(rt.hi), iv_sym(5 * SCALE))))
        for j in range(n_per_unit // 4, self.match_radius * n_per_unit):
            lf, rt = j * self.step, (j + 1) * self.step
            box = self._step_range(st, lf, thr)
            assert box[0].lo > 0
            sol = self._taylor_coeffs(st, lf, thr, TAYLOR_ORD)
            rem = self._taylor_coeffs(box, IV(lf.lo, rt.hi), thr, TAYLOR_ORD + 1)
            nxt = [sum(c, ZERO_IV) + d[-1] for c, d in zip(sol, rem)]
            if collect:
                rad = IV(lf.lo, rt.hi)
                phi = box[0] / rad
                sl = (box[1] - phi) / rad
                p2 = phi.square()
                cv = phi * (2 * thr + p2 * (-6 + 5 * phi)) - 2 * sl / rad
                cells.append((st[0] / lf, nxt[0] / rt, self._pot_curv(phi, sl, cv)))
            st = nxt
        return st, cells

    def _shooting(self, st, thr: IV):
        u, v, a, da, b, db, ms, ma, mb = st
        k = (2 * thr).sqrt()
        val = [v + k * u, ms + u.square() / (2 * k) - 100 * ONE_IV / (4 * self.pi)]
        der = [
            [da + k * a, db + k * b + u / k],
            [ma + u * a / k, mb + u * b / k - u.square() / (2 * k.square() * k)],
        ]
        return val, der

    def _tail_bounds(self, st, thr: IV):
        u, _, a, _, b, _, _, _, _ = st
        k = (2 * thr).sqrt()
        alpha = iv_exact("0.75")
        gap = 2 * thr - alpha.square()
        assert gap.lo > 0
        green = ONE_IV / gap
        w = self.tail_width
        dens = w / self.match_radius
        assert (5 * dens).hi < 6 * SCALE
        nl = w * dens.square() * (6 + 5 * dens)
        sl = dens.square() * (18 + 20 * dens)
        lip = green * sl
        delta = green * nl
        assert lip.hi < SCALE and u.lo > 0 and (u + delta).hi <= w.lo
        b_err = nl / (k + 3 * alpha)
        n_err = delta * (w + u) / (2 * alpha)
        du = ONE_IV / (1 - lip)
        dt = 2 * w * green * du
        eu = green * sl * du
        et = green * (sl * dt + 2 * delta)
        su = sl * du / (k + alpha)
        st_ = sl * dt / (k + alpha) + nl / (k * (k + alpha).square())
        nu = (delta * du + u * eu) / alpha
        nt = (delta * dt + u * et) / alpha
        v_err = [IV(-b_err.hi, 0), iv_sym(n_err.hi)]
        d_err = []
        for pu, pt in ((su, st_), (nu, nt)):
            p = iv_sym(pu.hi)
            d_err.append([p * a, p * b + iv_sym(pt.hi)])
        return v_err, d_err, dens

    @staticmethod
    def _inv_mid_2x2(mat):
        a, b = [x.midpoint() for x in mat[0]]
        c, d = [x.midpoint() for x in mat[1]]
        det = a * d - b * c
        inv = [[(d / det).midpoint(), (-b / det).midpoint()],
               [(-c / det).midpoint(), (a / det).midpoint()]]
        det2 = inv[0][0] * inv[1][1] - inv[0][1] * inv[1][0]
        assert det2.lo > 0 or det2.hi < 0
        return inv

    def certify_droplet(self):
        pbox = [self.amp_box, self.thr_box]
        ctr = [x.midpoint() for x in pbox]
        c_st, _ = self._integrate(*ctr, collect=False)
        st, cells = self._integrate(*pbox, collect=True)
        res, c_der = self._shooting(c_st, ctr[1])
        _, der = self._shooting(st, pbox[1])
        tl, tl_der, dens = self._tail_bounds(st, pbox[1])
        pre = self._inv_mid_2x2(c_der)
        for i in range(2):
            c_err = sum((pre[i][k] * (res[k] + tl[k]) for k in range(2)), ZERO_IV)
            err = -c_err
            contr = 0
            for j in range(2):
                defect = int(i == j) - sum(
                    (pre[i][k] * (der[k][j] + tl_der[k][j]) for k in range(2)), ZERO_IV
                )
                off = pbox[j] - ctr[j]
                err += defect * off
                contr += defect.mag() * off.mag()
            rad = pbox[i] - ctr[i]
            assert rad.lo + 1 < err.lo and err.hi < rad.hi - 1, "droplet certification failed"
            assert contr < min(-rad.lo, rad.hi) * SCALE, "shooting map not contractive"
        return cells, dens

    @staticmethod
    def _pot_pair(phi: IV, thr: IV):
        d = phi.square()
        return thr + d * (-9 + 10 * phi), thr + d * (-3 + iv_exact("2.5") * phi)

    def _local_pot(self, j: int, cell, lower: bool):
        pl, pr, curvs = cell
        lf = j * self.step
        rt = lf + self.step
        at_l = self._pot_pair(pl, self.thr_box)
        at_r = self._pot_pair(pr, self.thr_box)
        c_l = ZERO_IV
        if lower:
            if lf.lo < ORIGIN_IV.lo:
                c_l = c_r = iv_exact(48)
            else:
                mid = (lf + rt) / 2
                ctr = iv_exact(3) / mid.square()
                off = 3 * self.step / (mid.square() * mid)
                c_l, c_r = ctr + off, ctr - off
        else:
            c_r = ZERO_IV if j == 0 else iv_exact(3) / rt.square()
            if j > 0:
                c_l = iv_exact(3) / lf.square()
        diag = []
        for a, b, cv in zip(at_l, at_r, curvs):
            err = IV(cv, cv) * self.step.square() / 8
            if lower:
                lo_v = (a - err + c_l).lo
                hi_v = (b - err + c_r).lo
            else:
                lo_v = (a + err + c_l).hi
                hi_v = (b + err + c_r).hi
            diag.append((IV(lo_v, lo_v), IV(hi_v, hi_v)))
        return diag

    def _local_blocks(self, j: int, cell, freq: IV, lower: bool):
        diag = self._local_pot(j, cell, lower)
        if lower:
            bnd = max(x.mag() for ends in diag for x in ends) + freq.mag()
            nb = IV(bnd, bnd)
            coerc = iv_exact("4.5") / self.step.square() - nb
            assert coerc.lo > 0
            corr = nb.square() / coerc
            diag = [(a - corr, b - corr) for a, b in diag]
        extra = iv_exact(3) / self.step if j == 0 and not lower else ZERO_IV
        kin = ONE_IV / (2 * self.step)
        same = -freq * self.step / 3
        cross = -freq * self.step / 6
        lf, rt, mx = [], [], []
        for a, b in diag:
            lf.append(kin + self.step * (3 * a + b) / 12)
            rt.append(kin + self.step * (a + 3 * b) / 12 + extra)
            mx.append(-kin + self.step * (a + b) / 12)
        return (lf[0], lf[1], same), (rt[0], rt[1], same), (mx[0], mx[1], cross)

    @staticmethod
    def _schur(blk, edge, prev):
        a, b, c = prev
        det = a * b - c.square()
        ia, ib, ic = b / det, a / det, -c / det
        p, q, z = edge
        upd = (
            p.square() * ia + 2 * p * z * ic + z.square() * ib,
            z.square() * ia + 2 * z * q * ic + q.square() * ib,
            p * z * ia + (p * q + z.square()) * ic + z * q * ib,
        )
        return tuple(x - y for x, y in zip(blk, upd))

    @staticmethod
    def _round_piv(blk, lower: bool):
        a, b, c = blk
        mid = c.midpoint()
        rad = (c - mid).mag()
        if lower:
            ab, bb = a.lo - rad, b.lo - rad
        else:
            ab, bb = a.hi + rad, b.hi + rad
        return IV(ab, ab), IV(bb, bb), mid

    def spectral_test(self, freq: IV, cells, dens: IV, lower: bool) -> bool:
        t_phi = IV(0, dens.hi)
        t_diag = self._pot_pair(t_phi, self.thr_box)
        if lower and min(e.lo for e in t_diag) <= freq.hi:
            return False
        t_cell = (t_phi, t_phi, (0, 0))
        n = self.spectral_radius * (SCALE // self.step.lo)
        f_rt = prev = p_edge = None
        for j in range(n):
            cell = cells[j] if j < len(cells) else t_cell
            lf, rt, edge = self._local_blocks(j, cell, freq, lower)
            if j > 0:
                piv = tuple(x + y for x, y in zip(f_rt, lf))
                if prev is not None:
                    piv = self._schur(piv, p_edge, prev)
                piv = self._round_piv(piv, lower)
                a, b, c = piv
                det = a * b - c.square()
                if not lower and (a.hi < 0 or b.hi < 0 or det.hi < 0):
                    return True
                if a.lo <= 0 or det.lo <= 0:
                    return False
                prev = piv
            f_rt, p_edge = rt, edge
        if lower:
            a, b, c = self._schur(f_rt, p_edge, prev)
            return a.lo > 0 and (a * b - c.square()).lo > 0
        return False

    def bisect_sharpest_22digit(self, cells, dens: IV, lo_hint: str, hi_hint: str):
        # Lower mode bound (largest 22-decimal-digit number with lower=True)
        lo = iv_exact(lo_hint).lo
        hi = iv_exact(hi_hint).hi
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.spectral_test(IV(mid, mid), cells, dens, lower=True):
                lo = mid
            else:
                hi = mid
        f_lo = Fraction(lo, SCALE)
        d_lo = (f_lo.numerator * 10**22) // f_lo.denominator
        while not self.spectral_test(iv_exact(f"0.{d_lo:022d}"), cells, dens, lower=True):
            d_lo -= 1
        assert not self.spectral_test(iv_exact(f"0.{d_lo + 1:022d}"), cells, dens, lower=True)

        # Upper mode bound (smallest 22-decimal-digit number with lower=False)
        lo = iv_exact(lo_hint).lo
        hi = iv_exact(hi_hint).hi
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.spectral_test(IV(mid, mid), cells, dens, lower=False):
                hi = mid
            else:
                lo = mid
        f_hi = Fraction(hi, SCALE)
        d_hi = _ceil_div(f_hi.numerator * 10**22, f_hi.denominator)
        while not self.spectral_test(iv_exact(f"0.{d_hi:022d}"), cells, dens, lower=False):
            d_hi += 1
        assert not self.spectral_test(iv_exact(f"0.{d_hi - 1:022d}"), cells, dens, lower=False)

        return f"0.{d_lo:022d}", f"0.{d_hi:022d}"


def _fmt_outward(val: Fraction, digits: int, up: bool) -> str:
    """Format a non-negative Fraction with exact outward decimal rounding."""
    scale = 10**digits
    num = val.numerator * scale
    den = val.denominator
    q = _ceil_div(num, den) if up else (num // den)
    whole, frac = divmod(q, scale)
    return f"{whole}.{frac:0{digits}d}"


def main() -> None:
    t_start = time.time()
    print("=" * 76)
    print("PC-366: Size-100 Petrov Droplet Ground State & l=2 Quadrupole Mode")
    print("=" * 76)

    # 1. High-precision continuum solution + convergence check (R_inf = 45 vs 50)
    print("\n[1] High-precision 55-digit continuum solution (bidirectional Taylor shooting)")
    res45 = solve_continuum_mpmath(r_inf=45.0, step_h=0.0625, order=24, dps=55)
    res50 = solve_continuum_mpmath(r_inf=50.0, step_h=0.0625, order=24, dps=55)
    print(f"  A = phi(0)          = {mp.nstr(res50['A'], 40)}")
    print(f"  t = -mu (emission)  = {mp.nstr(res50['t'], 40)}")
    print(f"  omega_2 (l=2 mode)  = {mp.nstr(res50['omega2'], 40)}")
    print(f"  gap (t - omega_2)   = {mp.nstr(res50['gap'], 40)}")
    print(f"  asymptotic coeff C  = {mp.nstr(res50['C'], 30)}")
    print(f"  E_kin / E_MF / E_LHY = {mp.nstr(res50['E_kin'], 16)} / "
          f"{mp.nstr(res50['E_MF'], 16)} / {mp.nstr(res50['E_LHY'], 16)}")
    print(f"  E_tot (E/N)         = {mp.nstr(res50['E_tot'], 20)} ({mp.nstr(res50['E_per_N'], 20)})")
    print(f"  r_rms               = {mp.nstr(res50['r_rms'], 20)}")
    print(f"  Virial residual     = {mp.nstr(res50['virial_res'], 6)}")
    print(f"  Chem-pot residual   = {mp.nstr(res50['chem_res'], 6)}")
    print(f"  |R_inf=50 - 45| A, t, omega_2 = "
          f"{mp.nstr(abs(res50['A'] - res45['A']), 5)}, "
          f"{mp.nstr(abs(res50['t'] - res45['t']), 5)}, "
          f"{mp.nstr(abs(res50['omega2'] - res45['omega2']), 5)}")

    # 2. Independent scipy FD verification across l=0,1,2,3
    print("\n[2] Independent SciPy sparse FD verification (N=2000, R_max=40)")
    fd = scipy_fd_crosscheck(float(res50["A"]), float(res50["t"]))
    print(f"  FD omega_2          = {fd['omega2_fd']:.10f} "
          f"(diff vs continuum: {fd['omega2_fd'] - float(res50['omega2']):+.3e})")
    for ell, evs in fd["channel_eigs_at_0.309"].items():
        print(f"  l={ell} lowest 3 eigs of K(0.309): {[round(x, 6) for x in evs]}")

    # 3a. Benchmark-resolution 112-bit certification (h=1/32, R_match=12, R_spec=24)
    print("\n[3a] 112-bit certification at benchmark resolution (h=1/32, R_match=12, R_spec=24)")
    amp_bench = iv_box("1.072423252980", "1.072423253005")
    thr_bench = iv_box("0.309384637770", "0.309384637799")
    cert_bench = IntervalCertifier(
        amp_bench, thr_bench,
        step_frac=Fraction(1, 32), match_radius=12, spectral_radius=24,
        tail_width_frac=Fraction(1, 256),
    )
    cells_b, dens_b = cert_bench.certify_droplet()
    m_lo, m_hi = cert_bench.bisect_sharpest_22digit(cells_b, dens_b, "0.2971", "0.2977")

    t_lo_f = Fraction(thr_bench.lo, SCALE)
    t_hi_f = Fraction(thr_bench.hi, SCALE)
    e_lo = f"0.{(t_lo_f.numerator * 10**22) // t_lo_f.denominator:022d}"
    e_hi = f"0.{_ceil_div(t_hi_f.numerator * 10**22, t_hi_f.denominator):022d}"
    assert Fraction(e_lo) <= t_lo_f and t_hi_f <= Fraction(e_hi)
    assert Fraction(m_hi) < Fraction(e_lo)

    mode_w = Fraction(m_hi) - Fraction(m_lo)
    emis_w = Fraction(e_hi) - Fraction(e_lo)
    gap_cert_lo = Fraction(e_lo) - Fraction(m_hi)
    gap_cert_hi = Fraction(e_hi) - Fraction(m_lo)
    print(f"  Sharpest mode     = [{m_lo}, {m_hi}]  (width = {float(mode_w):.16e})")
    print(f"  Sharpest emission = [{e_lo}, {e_hi}]  (width = {float(emis_w):.12e})")
    print(f"  Certified gap     = [{_fmt_outward(gap_cert_lo, 12, False)}, {_fmt_outward(gap_cert_hi, 12, True)}] > 0")
    print(f"  Improvement vs 0.01 record: {float(Fraction('0.01') / max(mode_w, emis_w)):.6f}x")

    # Write submission/frequencies.json using exact decimal tokens (<= 24 chars each)
    sub_dir = Path(__file__).resolve().parent / "submission"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_path = sub_dir / "frequencies.json"
    json_text = (
        f'{{"mode":[{m_lo},{m_hi}],"emission":[{e_lo},{e_hi}]}}\n'
    )
    sub_path.write_text(json_text, encoding="utf-8")
    # Sanity-parse with json to confirm validity
    json.loads(json_text)
    print(f"  Wrote submission JSON ({len(json_text)} bytes): {sub_path.name}")

    # 3b. Higher-resolution independent continuum certificate (h=1/64, R_match=16, R_spec=36)
    print("\n[3b] Higher-resolution independent 112-bit certificate (h=1/64, R_match=16, R_spec=36)")
    amp_fine = iv_box("1.0724232529925950", "1.0724232529925953")
    thr_fine = iv_box("0.3093846377838713", "0.3093846377838717")
    cert_fine = IntervalCertifier(
        amp_fine, thr_fine,
        step_frac=Fraction(1, 64), match_radius=16, spectral_radius=36,
        tail_width_frac=Fraction(1, 8192),
    )
    cells_f, dens_f = cert_fine.certify_droplet()
    fm_lo, fm_hi = cert_fine.bisect_sharpest_22digit(cells_f, dens_f, "0.2973", "0.2975")
    fm_lo_f, fm_hi_f = Fraction(fm_lo), Fraction(fm_hi)
    fine_w = float(fm_hi_f - fm_lo_f)
    fine_gap_lo = Fraction("0.3093846377838713") - fm_hi_f
    fine_gap_hi = Fraction("0.3093846377838717") - fm_lo_f
    print(f"  Certified A       in [1.0724232529925950, 1.0724232529925953] (width 3e-16)")
    print(f"  Certified t = -mu in [0.3093846377838713, 0.3093846377838717] (width 4e-16)")
    print(f"  Certified omega_2 in [{_fmt_outward(fm_lo_f, 12, False)}, {_fmt_outward(fm_hi_f, 12, True)}] (width = {fine_w:.6e})")
    print(f"  Certified gap     in [{_fmt_outward(fine_gap_lo, 10, False)}, {_fmt_outward(fine_gap_hi, 10, True)}] > 0")
    print(f"  Total runtime: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
