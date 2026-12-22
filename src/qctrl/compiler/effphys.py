"""Physics core of the effective model (one addressed ion, target mode + spectators).

Moved here from analysis/effective_model/eff.py (Phase A: all-order van Vleck / Floquet model of
one ion and one mode), analysis/multimode_fno/effmm.py (spectator second-order closed form) and
analysis/multimode_fno/effmm_close.py (near-mode helpers). The analysis copies stay unchanged as
the research record (running certificates use them); tests/test_compiler.py checks that this
copy gives the same numbers.

Changes against the analysis code (same results, checked by the tests):
  * tones (+K, -K) for any K (K = 1: CD, CR; K = 2: CS second sidebands); the analysis code had
    K = 1 only. EffFit's leading monomials follow the phase covariance of the tone pair.
  * Sambe.heff splits the Floquet matrix into its two parity sectors ((-1)^(n + m) sz^K is
    conserved) and, for real amplitudes, works in the real gauge |n> -> i^n |n> (the coupling
    exp(i eta (a + a^dag)) is i^|s| x real): about 10x faster, identical up to rounding.

Frame: target mode rotating with the tones omega_L = nu - delta,
    H(t) = delta n + sum_k A_k(t) sigma_+ (x) M(t) e^{-i k omega_L t} + h.c.,
M(t) = e^{i omega_L t n} exp(i eta (a + a^dag)) e^{-i omega_L t n}. Qubit = first tensor factor,
index 0 = up. Hermitian matrices in the (q, n) layout of size 2c.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.linalg import expm


# --------------------------------------------------------------------------- small helpers
def lowering(c: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, c, dtype=np.float64)), 1).astype(np.complex128)


def coupling_M(c: int, eta: float) -> np.ndarray:
    """exp(i eta (a + a^dag)) on c levels."""
    a = lowering(c)
    return expm(1j * eta * (a + a.T))


def expmh(H: np.ndarray, t: float) -> np.ndarray:
    """exp(-i t H) for Hermitian H."""
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * t * w)[None, :]) @ V.conj().T


def sb_part(M: np.ndarray, s: int) -> np.ndarray:
    """Elements of M that raise n by s."""
    c = M.shape[0]
    if abs(s) >= c:
        return np.zeros_like(M)
    return np.diag(np.diagonal(M, -s), -s)


def spec_mats(eta, cs, cbig=14):
    """Accurate elements of exp(i eta (a + a^dag)) on the first cs levels."""
    return coupling_M(cbig, eta)[:cs, :cs]


# --------------------------------------------------------------------------- Floquet model
class Sambe:
    """Floquet (Sambe) matrix for tones ks at told eta, delta (omega_L = nu - delta).

    comp=True (CR): frame of the lab Stark compensation (tone phases follow the predicted Stark
    phase, undone by a software Z): adds rate(A) sz / 2 to every sector, exact."""

    def __init__(self, c, eta, delta, ks=(1, -1), nu=2 * np.pi * 1.7, Mmax=6, comp=False):
        self.comp = bool(comp)
        self.c, self.eta, self.delta, self.nu = int(c), float(eta), float(delta), float(nu)
        self.ks, self.Mmax = tuple(ks), int(Mmax)
        if len({abs(k) % 2 for k in self.ks}) != 1:
            raise ValueError("tones must all have the same parity")
        self.om = self.nu - self.delta
        c = self.c
        M = coupling_M(c, self.eta)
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
        # parity sectors: (-1)^(n + m) * sz^(k mod 2) is conserved
        n_all = np.tile(nn, nm).astype(int)
        m_all = np.repeat(self.ms, self.d)
        sz_all = np.tile(self.sz, nm)
        par = (-1.0) ** (n_all + m_all)
        if abs(self.ks[0]) % 2 == 1:
            par = par * sz_all
        self._blocks = []
        pset = {int(p): i for i, p in enumerate(self.P)}
        for sg in (1.0, -1.0):
            idx = np.where(par == sg)[0]
            pin = np.array([j for j, g in enumerate(idx) if int(g) in pset], int)
            ppos = np.array([pset[int(idx[j])] for j in pin], int)
            self._blocks.append((idx, pin, ppos))
        self._g = (1j) ** (n_all % 4)  # gauge i^n
        self._gP = self._g[self.P]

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

    def heff(self, A):
        """Exact van Vleck effective Hamiltonian (2c x 2c), constant amplitudes A (one per tone)."""
        A = np.asarray(A, complex)
        Q = self.Q(A)
        real = bool(np.all(A.imag == 0))
        if real:
            Q = (np.conj(self._g)[:, None] * Q * self._g[None, :]).real
        H = np.zeros((self.d, self.d), Q.dtype)
        for idx, pin, ppos in self._blocks:
            w, V = np.linalg.eigh(Q[np.ix_(idx, idx)])
            XP = V[pin, :]
            wt = np.sum(np.abs(XP) ** 2, axis=0)
            sel = np.argsort(-wt)[: len(pin)]
            X = XP[:, sel]
            U, _, Vh = np.linalg.svd(X)
            Xt = U @ Vh
            H[np.ix_(ppos, ppos)] = (Xt * w[sel][None, :]) @ Xt.conj().T
        if real:
            H = self._gP[:, None] * H * np.conj(self._gP)[None, :]
        H = np.asarray(H, np.complex128)
        return 0.5 * (H + H.conj().T)

    def h1(self, A):
        """Resonant part only (V_0 + delta n) (+ the comp term if comp)."""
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
        E = self.delta * self.nn
        jmax = 2 * self.Mmax if jmax is None else jmax
        for j in range(-jmax, jmax + 1):
            if j == 0:
                continue
            Vp = self.Vj(A, j)
            Vm = self.Vj(A, -j)
            Ec = E + j * self.om
            Dl = 1.0 / (E[:, None] - Ec[None, :])
            L = Vp * Dl
            R = Vm * Dl.T
            H += 0.5 * (L @ Vm + Vp @ R)
        return 0.5 * (H + H.conj().T)


class EffFit:
    """Polynomial surrogate of Sambe.heff for a tone pair (+K, -K), smooth in A:

        H_eff(A)_e = delta n + L_e(A) * sum_{i,j} C_ij,e p^i q^j,   p = |A_+|^2, q = |A_-|^2,

    element e with spin charge s and motional charge m; the phase covariance (time shift + spin z)
    fixes the leading monomial L_e = A_+^u A_-^v, u = (s + m/K)/2, v = (s - m/K)/2 (elements with
    m not a multiple of K or s + m/K odd vanish). C fitted on a Chebyshev grid of real r_k in
    [0, R]. balanced=True (|A_+| = |A_-|, CD and CS): 1-D grid, powers of (p + q)/2 only."""

    def __init__(self, sb, R: float, deg: int = 10, ngrid: int = 21, balanced=False):
        self.sb, self.R, self.deg, self.balanced = sb, float(R), int(deg), balanced
        c, d = sb.c, sb.d
        K = int(abs(sb.sb.ks[0])) if hasattr(sb, "sb") else int(abs(sb.ks[0]))
        self.H0 = np.diag(sb.delta * sb.nn).astype(np.complex128)
        x = 0.5 * (1 - np.cos(np.pi * (np.arange(ngrid) + 0.5) / ngrid))
        if balanced:
            xs = np.stack([x, x], 1)
        else:
            X, Y = np.meshgrid(x, x, indexing="ij")
            xs = np.stack([X.ravel(), Y.ravel()], 1)
        pts = xs * self.R
        Hs = np.array([sb.heff(p.astype(complex)) - self.H0 for p in pts])
        self.pts = pts
        sp = np.r_[np.ones(c), np.zeros(c)].astype(int)
        nn = np.r_[np.arange(c), np.arange(c)]
        s = sp[:, None] - sp[None, :]
        m = nn[:, None] - nn[None, :]
        mk = np.where(m % K == 0, m // K, 0)
        self.allowed = (m % K == 0) & (np.mod(s + mk, 2) == 0)
        self.U = np.where(self.allowed, (s + mk) // 2, 0)
        self.V = np.where(self.allowed, (s - mk) // 2, 0)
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


class H2Model:
    """Second-order effective model, closed form: delta n + sum_k (A_k S_k + h.c.)
    + sum_{k,l} A_k^* A_l G_kl (S_k = sigma_+ M^(k), G by polarisation of Sambe.h2)."""

    def __init__(self, sb: Sambe):
        self.sb = sb
        nk = len(sb.ks)
        self.H0 = np.diag(sb.delta * sb.nn).astype(np.complex128)
        E = np.eye(nk, dtype=complex)
        self.S = []
        for k in sb.ks:
            X = np.zeros((sb.d, sb.d), complex)
            X[: sb.c, sb.c :] = sb_part(sb.M, k)
            self.S.append(X)

        def q(A):
            return sb.h2(A) - sb.h1(A)

        self.G = np.zeros((nk, nk, sb.d, sb.d), complex)
        for k in range(nk):
            for m in range(nk):
                x, y = E[k], E[m]
                self.G[k, m] = 0.25 * ((q(x + y) - q(x - y)) - 1j * (q(x + 1j * y) - q(x - 1j * y)))
        if sb.comp:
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


class _ResSambe:
    """Duck-typed Sambe whose heff is the residual exact - H2Model (delta n removed)."""

    def __init__(self, sb, h2m):
        self.sb, self.h2m = sb, h2m
        self.c, self.d, self.nn = sb.c, sb.d, sb.nn
        self.delta = 0.0

    def heff(self, A):
        return self.sb.heff(A) - self.h2m.heff(A)


class ResFit:
    """H2Model + polynomial fit of the higher-order residual (exact Sambe.heff - H2Model)."""

    def __init__(self, sb: Sambe, R, deg=12, ngrid=17, balanced=False):
        self.h2m = H2Model(sb)
        self.sb, self.balanced = sb, balanced
        self.fit = EffFit(_ResSambe(sb, self.h2m), R, deg=deg, ngrid=ngrid, balanced=balanced)
        self.fit_err = self.fit.fit_err

    def heff(self, A):
        return self.h2m.heff(A) + (self.fit.heff(A) - self.fit.H0)


class DerivTerm:
    """Leading correction for a time-dependent envelope:
    H_d = sum_{k,l} A_dot_k A_l^* D1_kl + A_dot_k^* A_l D2_kl."""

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


# --------------------------------------------------------------------------- spectators
def spec_G(Mp, delta, omL, eta_k, nu_k, nins=(0, 1), smax=4, ks=(1, -1), skip_resonant=False,
           Mk=None):  # fmt: skip
    """Second-order spectator term (closed form, van Vleck, exact denominators):
    {n_k: G (2, 2, 2c, 2c)} with H2 block = sum_kl A_k^* A_l G_kl for spectator input n_k.
    skip_resonant=True leaves out the m = r parts (near modes: those terms are explicit).
    Mk = spectator elements (default: spec_mats(eta_k, 4), as effmm.spec_G_fast)."""
    c = Mp.shape[0]
    if Mk is None:
        Mk = spec_mats(eta_k, 4)
    kmax = max(abs(k) for k in ks)
    out = {}
    n_idx = np.arange(c)
    for nk in nins:
        G = np.zeros((2, 2, 2 * c, 2 * c), complex)
        for r in (1, -1):
            if nk - r < 0:
                continue
            wk_up = abs(Mk[nk, nk - r]) ** 2
            wk_dn = abs(Mk[nk - r, nk]) ** 2
            for m in range(-smax - kmax, smax + kmax + 1):
                if skip_resonant and m == r:
                    continue
                w = m * omL - r * nu_k
                for a1, j1 in enumerate(ks):
                    for a2, j2 in enumerate(ks):
                        s1, s2 = j1 - m, j2 - m
                        if abs(s1) <= smax and abs(s2) <= smax:
                            na = n_idx
                            nc = na - s1
                            nb = na + s2 - s1
                            ok = (nc >= 0) & (nc < c) & (nb >= 0) & (nb < c)
                            na, nb, nc = na[ok], nb[ok], nc[ok]
                            val = (Mp[na, nc] * np.conj(Mp[nb, nc]) * 0.5
                                   * (1 / (delta * s1 - w) + 1 / (delta * s2 - w)))  # fmt: skip
                            G[a2, a1][na, nb] += wk_up * val
                        t1, t2 = j1 + m, j2 + m
                        if abs(t1) <= smax and abs(t2) <= smax:
                            na = n_idx
                            nc = na + t1
                            nb = nc - t2
                            ok = (nc >= 0) & (nc < c) & (nb >= 0) & (nb < c)
                            na, nb, nc = na[ok], nb[ok], nc[ok]
                            val = (np.conj(Mp[nc, na]) * Mp[nc, nb] * 0.5
                                   * (1 / (-delta * t1 - w) + 1 / (-delta * t2 - w)))  # fmt: skip
                            G[a1, a2][c + na, c + nb] += wk_dn * val
        out[nk] = G
    return out


def near_configs(nnear, L, cs=None):
    """Near-mode occupation tuples: total <= L (and each < cs if given), ground first."""
    if nnear == 0:
        return [()]
    cfg = [
        t
        for t in itertools.product(range(L + 1), repeat=nnear)
        if sum(t) <= L and (cs is None or max(t) < cs)
    ]
    cfg.sort(key=lambda t: (sum(t), [-x for x in t]))
    return cfg
