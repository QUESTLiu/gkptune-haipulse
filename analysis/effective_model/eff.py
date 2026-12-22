"""Cheap effective model of the full ion Hamiltonian (closed, one ion, one motional mode).

Full model (analysis/exact_ham/exact.py), in the frame that rotates with the tones
(omega_L = nu - delta):

    H(t) = delta n + sum_k A_k(t) sigma_+ (x) M(t) e^{-i k omega_L t} + h.c.,
    M(t) = e^{i omega_L t n} exp(i eta (a + a^dag)) e^{-i omega_L t n}
         = sum_s M^(s) e^{i s omega_L t},

M^(s) = the part of M that raises n by s (exact Laguerre / Debye-Waller elements). For a constant
envelope H(t) is periodic, H = sum_j V_j e^{-i j omega_L t} with

    V_j = sum_k [A_k sigma_+ M^(k-j) + A_k^* sigma_- (M^(k+j))^dag].

V_0 is the resonant part (the nonlinear sideband Hamiltonian, exact in eta). V_{j != 0} are the
fast terms (carrier, opposite sideband, higher sidebands). Effective model = the van Vleck
(canonical Schrieffer-Wolff) block-diagonalisation of the Floquet (Sambe) matrix

    Q[m, m'] = V_{m' - m} + delta_{m m'} (delta n + m omega_L),   |m| <= Mmax,

onto the m = 0 block, done EXACTLY (eigenvectors of Q, des Cloizeaux orthonormalisation), so it
holds all orders in A / omega_L and in eta: carrier AC Stark shifts (with their n dependence =
Debye-Waller), opposite-sideband Stark / Bloch-Siegert terms, two-phonon cross terms, ... .
It is a 2c x 2c Hermitian matrix H_eff(A) with the same size as the simple model.

Cheap use: H_eff depends on the tone amplitudes only through r_k = |A_k| up to a diagonal phase
(time-shift and spin-z symmetry, exact): for tones k = +-1,

    H_eff(A_+, A_-) = R H_eff(r_+, r_-) R^dag,   R = exp(-i alpha sigma_z / 2) exp(-i beta n),
    alpha = -(phi_+ + phi_-) / 2,  beta = -(phi_+ - phi_-) / 2.

So H_eff(r_+, r_-) is tabulated once per told (eta, delta) and fitted by a polynomial in
(r_+, r_-) (``EffFit``); per slot the cost is a polynomial sum + phases + expm, as in the simple
model. Slowly varying envelopes: U ~ T exp(-i int H_eff(A(t)) dt) when A(0) = A(T) = 0 (no
micromotion kick at the ends). Optional first-order kick operator for envelopes that jump
(staircases): S(t) = sum_{j != 0} i V_j e^{-i j omega_L t} / (j omega_L), U_full ~
e^{-i S(t1)} U_eff e^{i S(t0)} per constant piece.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis/exact_ham"))
import exact  # noqa: E402


def sb_part(M: np.ndarray, s: int) -> np.ndarray:
    """Elements of M that raise n by s."""
    c = M.shape[0]
    if abs(s) >= c:
        return np.zeros_like(M)
    return np.diag(np.diagonal(M, -s), -s)


class Sambe:
    """Floquet (Sambe) matrix for tones ks at told eta, delta (omega_L = nu - delta).

    comp=True: frame of the lab Stark compensation. The lab turns every tone phase with the
    predicted Stark phase Phi(t), Phi' = rate(A) = sum_k Omega_k^2 / (2 k omega_L), and undoes
    Phi(T) with a software Z. In the frame exp(i Phi sz / 2) this is the plain drive A plus a
    qubit term + rate(A) sz / 2 (exact, all orders), which is added to every Sambe sector. The
    gate (with the software Z) is the propagator in that frame."""

    def __init__(self, c, eta, delta, ks=(1, -1), nu=exact.NU_ETH, Mmax=6, comp=False):
        self.comp = bool(comp)
        self.c, self.eta, self.delta, self.nu = int(c), float(eta), float(delta), float(nu)
        self.ks, self.Mmax = tuple(ks), int(Mmax)
        self.om = self.nu - self.delta
        c = self.c
        M = exact.coupling_M(c, self.eta)
        self.M = M
        self.ms = np.arange(-self.Mmax, self.Mmax + 1)
        nm = len(self.ms)
        self.d = 2 * c
        D = self.d * nm
        nn = np.r_[np.arange(c), np.arange(c)].astype(float)
        self.nn = nn
        self.Q0 = np.zeros((D, D), np.complex128)
        for i, m in enumerate(self.ms):
            sl = slice(i * self.d, (i + 1) * self.d)
            self.Q0[sl, sl] = np.diag(self.delta * nn + m * self.om)
        # B_k: Sambe matrix of the sigma_+ terms of tone k (unit amplitude);
        # Q = Q0 + sum A_k B_k + h.c.
        self.B = []
        for k in self.ks:
            B = np.zeros((D, D), np.complex128)
            for i, m in enumerate(self.ms):
                for i2, m2 in enumerate(self.ms):
                    j = m2 - m
                    Ms = sb_part(M, k - j)
                    if not Ms.any():
                        continue
                    B[i * self.d : i * self.d + c, i2 * self.d + c : (i2 + 1) * self.d] = Ms
            self.B.append(B)
        i0 = int(np.where(self.ms == 0)[0][0])
        self.P = np.arange(i0 * self.d, (i0 + 1) * self.d)
        self.sz = np.r_[np.ones(c), -np.ones(c)]

    def rate(self, A):
        """Stark-compensation phase rate sum_k (2 |A_k|)^2 / (2 k omega_L) (0 if comp is off)."""
        if not self.comp:
            return 0.0
        return float(sum(2 * abs(a) ** 2 / (k * self.om) for a, k in zip(A, self.ks, strict=True)))

    def Q(self, A):
        Q = self.Q0.copy()
        for a, B in zip(A, self.B, strict=True):
            X = a * B
            Q += X + X.conj().T
        if self.comp:
            Q[np.diag_indices_from(Q)] += 0.5 * self.rate(A) * np.tile(self.sz, len(self.ms))
        return Q

    def heff(self, A, return_info=False):
        """Exact van Vleck effective Hamiltonian (2c x 2c), constant amplitudes A (one per tone)."""
        w, V = np.linalg.eigh(self.Q(A))
        XP = V[self.P, :]
        wt = np.sum(np.abs(XP) ** 2, axis=0)
        sel = np.argsort(-wt)[: self.d]
        X = XP[:, sel]
        U, s, Vh = np.linalg.svd(X)
        Xt = U @ Vh
        H = (Xt * w[sel][None, :]) @ Xt.conj().T
        H = 0.5 * (H + H.conj().T)
        if return_info:
            rest = np.delete(wt, sel)
            return H, dict(min_sel=float(wt[sel].min()), max_rest=float(rest.max()))
        return H

    def h1(self, A):
        """Resonant part only (V_0 + delta n): 'fast terms off' (+ the comp term if comp)."""
        c = self.c
        H = np.diag(self.delta * self.nn + 0.5 * self.rate(A) * self.sz).astype(np.complex128)
        for a, k in zip(A, self.ks, strict=True):
            Op = a * sb_part(self.M, k)
            H[:c, c:] += Op
            H[c:, :c] += Op.conj().T
        return H

    def Vj(self, A, j):
        c = self.c
        V = np.zeros((self.d, self.d), np.complex128)
        for a, k in zip(A, self.ks, strict=True):
            V[:c, c:] += a * sb_part(self.M, k - j)
            V[c:, :c] += np.conj(a) * sb_part(self.M, k + j).conj().T
        return V

    def h2(self, A, jmax=None):
        """Second-order van Vleck with exact energy denominators (E = delta n + j omega_L)."""
        H = self.h1(A)
        E = self.delta * self.nn  # comp term is 2nd order itself: not in the denominators here
        jmax = 2 * self.Mmax if jmax is None else jmax
        for j in range(-jmax, jmax + 1):
            if j == 0:
                continue
            Vp = self.Vj(A, j)  # <a,0|Q|c,j> = (V_j)_{ac}
            Vm = self.Vj(A, -j)  # <c,j|Q|b,0> = (V_-j)_{cb}
            Ec = E + j * self.om
            Dl = 1.0 / (E[:, None] - Ec[None, :])  # (a, c)
            L = Vp * Dl  # V_ac / (E_a - E_c)
            R = Vm * Dl.T  # V_cb / (E_b - E_c)
            H += 0.5 * (L @ Vm + Vp @ R)
        return 0.5 * (H + H.conj().T)

    def kick(self, A, t, jmax=None):
        """First-order micromotion (kick) operator S(t) = sum_{j!=0} i V_j e^{-ij om t} / (j om)."""
        jmax = 2 * self.Mmax if jmax is None else jmax
        S = np.zeros((self.d, self.d), np.complex128)
        for j in range(-jmax, jmax + 1):
            if j:
                S += 1j * self.Vj(A, j) * np.exp(-1j * j * self.om * t) / (j * self.om)
        return S


def sym_phases(A, c):
    """Diagonal of R = exp(-i alpha sz / 2) exp(-i beta n) for tones (+1, -1)."""
    ph_p, ph_m = np.angle(A[0]), np.angle(A[1])
    al = -(ph_p + ph_m) / 2
    be = -(ph_p - ph_m) / 2
    n = np.arange(c)
    return np.r_[np.exp(-0.5j * al - 1j * be * n), np.exp(0.5j * al - 1j * be * n)]


class EffFit:
    """Polynomial surrogate of Sambe.heff (tones +1, -1), smooth in A (no |A| or angle):

        H_eff(A)_e = delta n + L_e(A) * sum_{i,j} C_ij,e p^i q^j,   p = |A_+|^2, q = |A_-|^2,

    for each matrix element e = (row, col) with spin charge s (+1 for sigma_+) and motional
    charge m = n_row - n_col. Phase covariance (time shift + spin z) fixes the leading monomial
    L_e = A_+^u A_-^v (negative power = conjugate), u = (s + m)/2, v = (s - m)/2; elements with
    s + m odd vanish. C is fitted on a Chebyshev grid of real r_k in [0, R] (exact Floquet);
    total degree |u| + 2i + |v| + 2j <= deg. balanced=True (CD: |A_+| = |A_-|): 1-D grid,
    powers of p_bar = (p + q) / 2 only."""

    def __init__(self, sb: Sambe, R: float, deg: int = 10, ngrid: int = 21, balanced=False):
        self.sb, self.R, self.deg, self.balanced = sb, float(R), int(deg), balanced
        c, d = sb.c, sb.d
        self.H0 = np.diag(sb.delta * sb.nn).astype(np.complex128)
        x = 0.5 * (1 - np.cos(np.pi * (np.arange(ngrid) + 0.5) / ngrid))  # Chebyshev on [0, 1]
        if balanced:
            xs = np.stack([x, x], 1)
        else:
            X, Y = np.meshgrid(x, x, indexing="ij")
            xs = np.stack([X.ravel(), Y.ravel()], 1)
        pts = xs * self.R
        Hs = np.array([sb.heff(p.astype(complex)) - self.H0 for p in pts])  # (P, d, d)
        self.pts = pts
        sp = np.r_[np.ones(c), np.zeros(c)].astype(int)
        nn = np.r_[np.arange(c), np.arange(c)]
        s = sp[:, None] - sp[None, :]
        m = nn[:, None] - nn[None, :]
        self.allowed = np.mod(s + m, 2) == 0
        self.U = np.where(self.allowed, (s + m) // 2, 0)
        self.V = np.where(self.allowed, (s - m) // 2, 0)
        au, av = np.abs(self.U), np.abs(self.V)
        if balanced:
            self.mons = [(i, 0) for i in range(deg // 2 + 1)]
        else:
            self.mons = [(i, j) for i in range(deg // 2 + 1) for j in range(deg // 2 + 1 - i)]
        self.C = np.zeros((len(self.mons), d, d), np.complex128)
        keys = {(a, b) for a, b in zip(au[self.allowed], av[self.allowed], strict=True)}
        for ka, kb in sorted(keys):
            mask = self.allowed & (au == ka) & (av == kb)
            if balanced:
                g = ka + kb
                idx = [n for n, (i, _) in enumerate(self.mons) if g + 2 * i <= deg]
                cols = [xs[:, 0] ** (g + 2 * self.mons[n][0]) for n in idx]
                scl = [self.R ** (g + 2 * self.mons[n][0]) for n in idx]
            else:
                idx = [n for n, (i, j) in enumerate(self.mons) if ka + kb + 2 * (i + j) <= deg]
                x0, x1 = xs[:, 0], xs[:, 1]
                cols = [x0 ** (ka + 2 * self.mons[n][0]) * x1 ** (kb + 2 * self.mons[n][1])
                        for n in idx]  # fmt: skip
                scl = [self.R ** (ka + kb + 2 * sum(self.mons[n])) for n in idx]
            if not idx:
                continue
            sol, *_ = np.linalg.lstsq(np.stack(cols, 1), Hs[:, mask], rcond=None)
            for t, n in enumerate(idx):
                self.C[n][mask] = sol[t] / scl[t]
        self.fit_err = float(np.max(np.abs(np.array([self.heff(p.astype(complex)) for p in pts])
                                           - self.H0 - Hs)))  # fmt: skip

    def lead(self, A):
        """L_e(A) for all elements (d, d)."""
        A = np.asarray(A, complex)
        nmax = int(max(np.abs(self.U).max(), np.abs(self.V).max()))
        n = np.arange(-nmax, nmax + 1)

        def pw(z):
            return np.where(n >= 0, z ** np.abs(n), np.conj(z) ** np.abs(n))

        Lp, Lm = pw(A[0]), pw(A[1])
        return np.where(self.allowed, Lp[self.U + nmax] * Lm[self.V + nmax], 0.0)

    def heff(self, A):
        A = np.asarray(A, complex)
        p, q = abs(A[0]) ** 2, abs(A[1]) ** 2
        if self.balanced:
            p = q = 0.5 * (p + q)
        w = (
            np.array([p**i * q**j for i, j in self.mons])
            if not self.balanced
            else np.array([p**i for i, _ in self.mons])
        )
        return self.H0 + self.lead(A) * np.einsum("n,nij->ij", w, self.C)


def propagate(Hfun, A_slots, dt, d):
    """prod_s exp(-i H(A_s) dt), slot s = 0 first."""
    U = np.eye(d, dtype=np.complex128)
    for A in A_slots:
        U = exact.expmh(Hfun(A), dt) @ U
    return U


def propagate_kick(sb: Sambe, Hfun, A_slots, dt, jmax=None, sign=1.0):
    """Effective propagator with first-order kicks at every slot edge (for staircases):
    U_full(t1, t0) ~ e^{-i S(t1)} U_eff e^{+i S(t0)} per constant piece, so each edge t gets
    exp(+i (S_new(t) - S_old(t)))."""
    d = sb.d
    U = np.eye(d, dtype=np.complex128)
    z = np.zeros(len(sb.ks), complex)
    Aprev = z
    for s, A in enumerate(A_slots):
        dS = sb.kick(A, s * dt, jmax) - sb.kick(Aprev, s * dt, jmax)
        U = exact.expmh(Hfun(A), dt) @ exact.expmh(_herm(dS), -sign) @ U
        Aprev = A
    t = len(A_slots) * dt
    dS = sb.kick(z, t, jmax) - sb.kick(Aprev, t, jmax)
    return exact.expmh(_herm(dS), -sign) @ U


def _herm(S):
    return 0.5 * (S + S.conj().T)


def overlap_F(a, b, K):
    """|Tr(P a^dag b P)| / 2K for column arrays (2c, 2K)."""
    return float(abs(np.sum(a.conj() * b)) / (2 * K))


__all__ = ["Sambe", "EffFit", "propagate", "propagate_kick", "overlap_F", "sym_phases", "math"]


class H2Model:
    """Second-order effective model, closed form per told (eta, delta):

        H_eff(A) = delta n + sum_k (A_k S_k + h.c.) + sum_{k,l} A_k^* A_l G_kl,

    S_k = sigma_+ M^(k) (exact sideband elements), G_kl from Sambe.h2 by polarisation (exact energy
    denominators delta n + j omega_L). Same cost per slot as the simple model."""

    def __init__(self, sb: Sambe):
        self.sb = sb
        nk = len(sb.ks)
        self.H0 = np.diag(sb.delta * sb.nn).astype(np.complex128)
        E = np.eye(nk, dtype=complex)
        self.S = []
        for k in sb.ks:  # sigma_+ half of the resonant term of tone k
            X = np.zeros((sb.d, sb.d), complex)
            X[: sb.c, sb.c :] = sb_part(sb.M, k)
            self.S.append(X)
        q = lambda A: sb.h2(A) - sb.h1(A)  # noqa: E731
        self.G = np.zeros((nk, nk, sb.d, sb.d), complex)
        for k in range(nk):
            for m in range(nk):
                x, y = E[k], E[m]
                self.G[k, m] = 0.25 * ((q(x + y) - q(x - y)) - 1j * (q(x + 1j * y) - q(x - 1j * y)))
        if sb.comp:  # + rate(A) sz / 2 = sum_k |A_k|^2 sz / (k omega_L)
            for k, kk in enumerate(sb.ks):
                self.G[k, k] += np.diag(sb.sz / (kk * sb.om))

    def heff(self, A):
        A = np.asarray(A, complex)
        H = self.H0.copy()
        for k, a in enumerate(A):
            X = a * self.S[k]
            H += X + X.conj().T
        H += np.einsum("k,l,klij->ij", A.conj(), A, self.G)
        return H


class ResFit:
    """H2Model + polynomial fit of the higher-order residual (exact Sambe.heff - H2Model)
    in r_k = |A_k|,
    smooth monomial form of EffFit (tones +1, -1)."""

    def __init__(self, sb: Sambe, R, deg=12, ngrid=17, balanced=False):
        self.h2m = H2Model(sb)
        self.sb, self.balanced = sb, balanced
        sb_res = _ResSambe(sb, self.h2m)
        self.fit = EffFit(sb_res, R, deg=deg, ngrid=ngrid, balanced=balanced)
        self.fit_err = self.fit.fit_err

    def heff(self, A):
        return self.h2m.heff(A) + (self.fit.heff(A) - self.fit.H0)


class _ResSambe:
    """Duck-typed Sambe whose heff is the residual exact - H2Model (delta n removed)."""

    def __init__(self, sb, h2m):
        self.sb, self.h2m = sb, h2m
        self.c, self.d, self.nn = sb.c, sb.d, sb.nn
        self.delta = 0.0

    def heff(self, A):
        return self.sb.heff(A) - self.h2m.heff(A)


class DerivTerm:
    """Leading correction for a time-dependent envelope (tone phase/amplitude change):

        H_d = (i/2) sum_{j != 0} [V_j(A_dot), V_-j(A)] / (j omega_L)^2
            = sum_{k,l} A_dot_k A_l^* D1_kl + A_dot_k^* A_l D2_kl.

    A tone whose phase turns at rate phi_dot has its frequency shifted by phi_dot, so every
    second-order denominator j omega_L moves; H_d is that shift to first order (checked on a
    detuned two-level system). It matters for the lab Stark compensation, which turns the tone
    phase at the Stark rate (~0.1-0.5 rad/us)."""

    def __init__(self, sb: Sambe, jmax=None):
        jmax = 2 * sb.Mmax if jmax is None else jmax
        c, d, nk = sb.c, sb.d, len(sb.ks)
        self.D1 = np.zeros((nk, nk, d, d), complex)
        self.D2 = np.zeros((nk, nk, d, d), complex)
        z = np.zeros((d, d), complex)

        def Pm(k, j):
            X = z.copy()
            X[:c, c:] = sb_part(sb.M, k - j)
            return X

        def Qm(k, j):
            X = z.copy()
            X[c:, :c] = sb_part(sb.M, k + j).conj().T
            return X

        for j in range(-jmax, jmax + 1):
            if j == 0:
                continue
            w = 0.5j / (j * sb.om) ** 2
            for k in range(nk):
                for m in range(nk):
                    kk, mm = sb.ks[k], sb.ks[m]
                    P1, Q2 = Pm(kk, j), Qm(mm, -j)
                    Q1, P2 = Qm(kk, j), Pm(mm, -j)
                    self.D1[k, m] += w * (P1 @ Q2 - Q2 @ P1)
                    self.D2[k, m] += w * (Q1 @ P2 - P2 @ Q1)

    def h(self, A, Adot):
        A, Ad = np.asarray(A, complex), np.asarray(Adot, complex)
        return np.einsum("k,m,kmij->ij", Ad, A.conj(), self.D1) + np.einsum(
            "k,m,kmij->ij", Ad.conj(), A, self.D2
        )


def propagate_d(Hfun, dterm: DerivTerm, A_slots, Adot_slots, dt, d):
    """prod_s exp(-i (H(A_s) + H_d(A_s, A_dot_s)) dt)."""
    U = np.eye(d, dtype=np.complex128)
    for A, Ad in zip(A_slots, Adot_slots, strict=True):
        H = Hfun(A) + dterm.h(A, Ad)
        U = exact.expmh(0.5 * (H + H.conj().T), dt) @ U
    return U
