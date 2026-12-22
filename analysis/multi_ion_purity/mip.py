"""Full multi-ion, multi-mode trapped-ion model (closed): gate quality, purity and leakage.

Chain: N 40Ca+ ions, axial modes (or radial, variant), lowest axial = COM at nu = 2 pi x 1.7 MHz
(ETH single-ion value, as analysis/exact_ham and analysis/exact_2mode). Mode vectors b_ik and
frequencies nu_k from the harmonic chain (Coulomb Hessian). Lamb-Dicke factor of ion i in mode k:
eta_ik = eta_1 b_ik sqrt(nu / nu_k), eta_1 = s_eta x 0.05 (told eta).

Laser: one beam on the TARGET ion (ion 0, chain end) with all tones of our gate (step 1's
ToneMap); spill-over onto the NEIGHBOUR ion (ion 1) with real amplitude fraction eps (same tones,
same phase). Ions two sites away get nothing (Gaussian beam: ~eps^4). Exact model (spin rotating
frames, optical RWA only, modes in the lab frame; index 0 = |up>):

    H(t) = sum_k nu_k n_k
           + sum_{i in {0, 1}} e_i f(t) sigma_i^+ prod_k exp(i eta_ik (a_k + a_k^dag)) + h.c.,
    e_0 = 1, e_1 = eps,   f(t) = sum_tones A_j(t) exp(-i j omega_L t),   omega_L = nu_g - delta.

g = gate mode (default COM), all other modes are spectators. Every carrier, sideband, higher
Lamb-Dicke and cross-mode term is kept. The tone amplitudes use the gate-mode eta_{0g}
(told-eta exact rescale, as exact_2mode), so with fast terms dropped and eta small the target
part is our simple model on the gate mode.

Integrator: 4th-order Yoshida composition of Strang steps, A = sum nu_k n_k (diagonal) and
B = B_0 + B_1. B_0 and B_1 commute (different spins, M_i are functions of the commuting mode
positions), and each is exact: (f s+ M + h.c.)^2 = |f|^2 (M unitary). Staircase envelopes (the
model's slots), substeps aligned with slots.

State: psi[P, spin0, spin1, n_g, spectators (flattened), column]; columns = environment input
(spin1 in {up, down}, spectator Fock product state) x (spin0 q, n_g < K).
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis/exact_ham"))
import exact  # noqa: E402  (sets x64)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

jax.config.update("jax_enable_x64", True)

NU = exact.NU_ETH
YOSHIDA = exact.YOSHIDA
_W0, _W1 = exact._W0, exact._W1


# --------------------------------------------------------------------------- chain
def axial_chain(N: int):
    """(nu_k / nu ascending, b (N ions, N modes)) for an axial Coulomb chain."""
    if N == 1:
        return np.array([1.0]), np.ones((1, 1)), np.ones((1, 1))

    def force(u):
        f = u.copy()
        for i in range(N):
            for j in range(N):
                if i != j:
                    f[i] -= np.sign(u[i] - u[j]) / (u[i] - u[j]) ** 2
        return f

    from scipy.optimize import fsolve

    u = fsolve(force, np.linspace(-1, 1, N) * N**0.6)
    A = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                A[i, j] = -2 / abs(u[i] - u[j]) ** 3
        A[i, i] = 1 - A[i].sum()
    w, b = np.linalg.eigh(A)
    return np.sqrt(w), b, A


def radial_chain(N: int, nu_r_over_nu_z: float):
    """Radial modes (frequencies / nu_z, descending: COM first)."""
    _, _, A = axial_chain(N)
    Br = (nu_r_over_nu_z**2 + 0.5) * np.eye(N) - 0.5 * A  # = r^2 + 1/2 - A/2 (A has 1 on diag)
    w, b = np.linalg.eigh(Br)
    o = np.argsort(-w)
    return np.sqrt(w[o]), b[:, o]


def chain(N: int, kind: str = "axial", nu_r_mhz: float | None = None):
    """(nu_k rad/us, b, label). Gate COM = index 0. Mode vector signs: b[0, k] >= 0."""
    if kind == "axial":
        w, b, _ = axial_chain(N)
        nus = w * NU
    else:
        r = nu_r_mhz / (NU / (2 * math.pi))
        w, b = radial_chain(N, r)
        nus = w * NU
    b = b * np.where(b[0] < 0, -1.0, 1.0)[None, :]
    return nus, b


# --------------------------------------------------------------------------- gate
class GateN:
    """(gate, point) in an N-ion chain: model gate (step 1), eta matrix, tone map."""

    def __init__(self, g, p, c_g, K, N=3, kind="axial", gate_mode=0, nu_r_mhz=None):
        self.G = exact.Gate(g, p, c_g, K)
        self.g, self.p, self.K, self.c_g, self.N = g, p, K, c_g, N
        self.nus, self.b = chain(N, kind, nu_r_mhz)
        self.nu_ref = NU if kind == "axial" else self.nus[0]
        eta1 = self.G.eta * math.sqrt(NU / self.nu_ref)  # single ion at nu_ref (radial: same k)
        self.eta = eta1 * self.b * np.sqrt(self.nu_ref / self.nus)[None, :]  # (ions, modes)
        self.gm = gate_mode
        self.spec = [k for k in range(N) if k != gate_mode]
        self.eta_g = float(self.eta[0, gate_mode])
        self.nu_g = float(self.nus[gate_mode])
        self.tm = exact.ToneMap(self.G)
        self.ks = list(self.tm.ks)
        self.m = np.array([exact.ld_coef(k, self.eta_g) for k in self.ks])
        self.Cmat = self.G.s_drive * self.tm.coef / self.m[None, :]

    def amps(self, u):
        return np.asarray(u, np.float64) @ self.Cmat

    def peak_rabi(self, u):
        return float(2 * np.max(np.abs(self.amps(u))))


def slot_integrals(w, T, n=200):
    dt = T / n
    t0 = np.arange(n) * dt
    if abs(w) < 1e-12:
        return np.full(n, dt, dtype=complex)
    return np.exp(1j * w * t0) * (np.exp(1j * w * dt) - 1.0) / (1j * w)


def lin_pulse(gt: GateN, u_formula):
    """Linear-solve multi-mode pulse (simple model, co-rotating terms only): least-norm 200-slot
    pulse with the same gate-mode first-order integral as the formula pulse and ZERO first-order
    integral for every spectator term of the target ion's drive.
      CD: u = c1 + i c2; gate row I(delta); spectator rows I(nu_k - omega_L) (displacement).
      CS: beta = c2 + i c1; gate row I(-2 delta); rows I(-(nu_k + nu_l - 2 omega_L)) for every
          pair (k, l) except (g, g) (spectator squeezing and two-mode squeezing).
    (Generalises analysis/exact_2mode/pulses2.twotone to N - 1 spectators.)"""
    G = gt.G
    T, n = G.T, G.N
    wL = gt.nu_g - G.delta
    u_formula = np.asarray(u_formula, np.float64)
    if gt.g == "CD":
        z = u_formula[:, 0] + 1j * u_formula[:, 1]
        rows = [slot_integrals(G.delta, T, n)] + [
            slot_integrals(gt.nus[k] - wL, T, n) for k in gt.spec
        ]
    elif gt.g == "CS":
        z = u_formula[:, 1] + 1j * u_formula[:, 0]
        rows = [slot_integrals(-2 * G.delta, T, n)]
        modes = range(gt.N)
        for k, j in itertools.combinations_with_replacement(modes, 2):
            if k == gt.gm and j == gt.gm:
                continue
            rows.append(slot_integrals(-(gt.nus[k] + gt.nus[j] - 2 * wL), T, n))
    else:
        raise ValueError("lin pulse only for CD, CS")
    Mx = np.stack(rows)
    y = np.zeros(len(rows), complex)
    y[0] = rows[0] @ z
    om = Mx.conj().T @ np.linalg.solve(Mx @ Mx.conj().T, y)
    if gt.g == "CD":
        return np.stack([om.real, om.imag], 1)
    return np.stack([om.imag, om.real], 1)


# --------------------------------------------------------------------------- simulator
def thermal(nbar, M):
    if nbar == 0:
        p = np.zeros(M)
        p[0] = 1.0
        return p
    q = nbar / (1 + nbar)
    p = (1 - q) * q ** np.arange(M)
    return p / p.sum()


class SimN:
    """Batch propagation for one GateN.

    c_s: spectator cutoff (same for all); eps: neighbour spill amplitude fraction;
    M_th: spectator Fock inputs per mode (1 = ground only); nb_in: neighbour inputs."""

    def __init__(
        self, gt: GateN, c_s=5, h=0.02, eps=0.0, M_th=1, eta_s_scale=1.0, nb_phase=0.0, dense=None
    ):
        G = gt.G
        self.gt, self.G = gt, G
        self.c_g, self.K = G.c, G.K
        self.c_s, self.ns = int(c_s), len(gt.spec)
        self.D = self.c_s**self.ns
        self.eps = float(eps)
        self.nb_f = self.eps * np.exp(1j * nb_phase)
        self.Nn = 2 if eps > 0 else 1
        self.M_th = int(M_th)
        assert self.c_s >= self.M_th
        self.omega_L = gt.nu_g - G.delta
        eta = gt.eta.copy()
        eta[:, gt.spec] *= eta_s_scale
        self.eta = eta

        def Ms(i):  # spectator part: dense Kronecker (<= 2 spectators) or per-mode tuple
            mats = [exact.coupling_M(self.c_s, eta[i, k]) for k in gt.spec]
            if self.ns > 2 or dense is False:
                return tuple(jnp.asarray(m) for m in mats)
            out = np.ones((1, 1), complex)
            for m in mats:
                out = np.kron(out, m)
            return jnp.asarray(out)

        self.Mt = (jnp.asarray(exact.coupling_M(self.c_g, eta[0, gt.gm])), Ms(0))
        self.Mn = (jnp.asarray(exact.coupling_M(self.c_g, eta[1, gt.gm])), Ms(1))
        self.nsub = max(1, int(math.ceil(G.dt / h - 1e-9)))
        self.h = G.dt / self.nsub
        self.nsteps = self.nsub * G.N
        ng = np.arange(self.c_g, dtype=np.float64)
        nspec = np.zeros(self.D)
        idx = np.array(list(itertools.product(range(self.c_s), repeat=self.ns))).reshape(
            self.D, self.ns
        )
        self.spec_idx = idx
        for j, k in enumerate(gt.spec):
            nspec = nspec + gt.nus[k] * idx[:, j]
        E = gt.nu_g * ng[:, None] + nspec[None, :]
        self.phA = jnp.asarray(np.exp(-0.5j * np.array(YOSHIDA)[:, None, None] * E[None] * self.h))
        offs = np.array([_W1 / 2, _W1 + _W0 / 2, _W1 + _W0 + _W1 / 2]) * self.h
        tstep = np.arange(self.nsteps) * self.h
        self.tb = (tstep[:, None] + offs[None, :]).reshape(-1)
        self.slot_of_b = np.repeat(np.arange(self.nsteps) // self.nsub, 3)
        ks = np.array(gt.ks, np.float64)
        self.ph_k = np.exp(-1j * np.outer(self.tb, ks) * self.omega_L)
        # environment inputs: (neighbour spin, spectator multi-index), with weight function
        nb_states = [0, 1] if self.Nn == 2 else [0]
        sp_in = list(itertools.product(range(self.M_th), repeat=self.ns))
        self.env_in = [(s, m) for s in nb_states for m in sp_in]
        K = self.K
        C = len(self.env_in) * 2 * K
        psi0 = np.zeros((2, self.Nn, self.c_g, self.D, C), np.complex128)
        for e, (s, m) in enumerate(self.env_in):
            d = int(np.ravel_multi_index(m, (self.c_s,) * self.ns)) if self.ns else 0
            for q in range(2):
                for n in range(K):
                    psi0[q, s, n, d, e * 2 * K + q * K + n] = 1.0
        self.psi0 = jnp.asarray(psi0)
        self.frame = jnp.asarray(
            np.exp(1j * self.omega_L * G.T * ng)[:, None] * np.exp(1j * G.T * nspec)[None]
        )
        self.tgt = G.tgt.reshape(2, self.c_g, 2, K)
        self._prop = jax.jit(self._prop_impl)

    # ---- controls
    def fB(self, u, stark=False):
        A = np.asarray(u, np.float64)[self.slot_of_b] @ self.gt.Cmat
        f = np.sum(A * self.ph_k, axis=1)
        if not stark:
            return f, 0.0
        ks = np.array(self.gt.ks, np.float64)
        rate = np.sum((2 * np.abs(A)) ** 2 / (2 * ks[None, :] * self.omega_L), axis=1)
        r3 = rate.reshape(-1, 3).mean(1)
        cum = np.r_[0.0, np.cumsum(r3 * self.h)]
        tstep = np.arange(self.nsteps) * self.h
        tb3 = self.tb.reshape(-1, 3)
        Phi = (cum[:-1, None] + r3[:, None] * (tb3 - tstep[:, None])).reshape(-1)
        return f * np.exp(1j * Phi), float(cum[-1])

    # ---- propagation
    def _prop_impl(self, fB):
        P = fB.shape[0]
        psi = jnp.broadcast_to(self.psi0, (P,) + self.psi0.shape)
        w = jnp.asarray(np.array(YOSHIDA) * self.h)
        phA = self.phA
        (Tg, TS), (Ng, NS) = self.Mt, self.Mn

        def herm(x):
            return tuple(m.conj().T for m in x) if isinstance(x, tuple) else x.conj().T

        Tgh, TSh, Ngh, NSh = (herm(x) for x in (Tg, TS, Ng, NS))
        ns, cs = self.ns, self.c_s
        nbf = self.nb_f
        two = self.Nn == 2

        def apM(A1, A2, x):  # x (..., G, D, C) -> (A1 (x) A2) x
            x = jnp.einsum("ij,...jdc->...idc", A1, x)
            if not isinstance(A2, tuple):
                return jnp.einsum("kd,...idc->...ikc", A2, x)
            sh = x.shape
            y = x.reshape(sh[:-2] + (cs,) * ns + sh[-1:])
            base = len(sh) - 2
            for j, Mj in enumerate(A2):
                y = jnp.moveaxis(jnp.tensordot(Mj, y, axes=([1], [base + j])), 0, base + j)
            return y.reshape(sh)

        def Bstep(up, dn, wj, f, M1, M2, M1h, M2h):
            af = jnp.abs(f)
            co = jnp.cos(wj * af)
            sn = wj * jnp.sinc(wj * af / jnp.pi)
            sh = (-1,) + (1,) * (up.ndim - 1)
            co, sn, fr = co.reshape(sh), sn.reshape(sh), f.reshape(sh)
            up2 = co * up - 1j * sn * fr * apM(M1, M2, dn)
            dn2 = co * dn - 1j * sn * jnp.conj(fr) * apM(M1h, M2h, up)
            return up2, dn2

        def sub(psi, j, f):
            psi = phA[j][None, None, None, :, :, None] * psi
            up, dn = Bstep(psi[:, 0], psi[:, 1], w[j], f, Tg, TS, Tgh, TSh)
            psi = jnp.stack([up, dn], axis=1)
            if two:
                up, dn = Bstep(psi[:, :, 0], psi[:, :, 1], w[j], nbf * f, Ng, NS, Ngh, NSh)
                psi = jnp.stack([up, dn], axis=2)
            return phA[j][None, None, None, :, :, None] * psi

        def body(psi, f3):
            psi = sub(psi, 0, f3[0])
            psi = sub(psi, 1, f3[1])
            psi = sub(psi, 2, f3[2])
            return psi, None

        f3 = fB.reshape(P, -1, 3).transpose(1, 2, 0)
        psi, _ = jax.lax.scan(body, psi, f3)
        return self.frame[None, None, None, :, :, None] * psi

    def run(self, us, stark=False):
        """us: list of (200, 2) pulses -> outputs (P, 2, Nn, c_g, D, C) (numpy), PhiT list."""
        fs, PT = [], []
        for u in us:
            f, pt = self.fB(u, stark)
            fs.append(f)
            PT.append(pt)
        out = np.array(self._prop(jnp.asarray(np.stack(fs))))
        if stark:  # known final Stark phase undone in software on the target qubit
            for i, pt in enumerate(PT):
                out[i] *= np.exp(-0.5j * pt * np.array([1.0, -1.0]))[:, None, None, None, None]
        return out, PT

    # ---- metrics
    def env_weights(self, nbar):
        p1 = thermal(nbar, self.M_th)
        w = []
        for _s, m in self.env_in:
            ws = 1.0 / self.Nn
            for mi in m:
                ws *= p1[mi]
            w.append(ws)
        return np.array(w)

    def overlaps(self, o):
        """o (2, Nn, c_g, D, C) -> S (Nn*D [env out], E_in, 2 [q_row], 2 [q_col], K)."""
        K = self.K
        E = len(self.env_in)
        oo = o.reshape(2, self.Nn, self.c_g, self.D, E, 2, K)
        S = np.einsum("qnak,qsndeak->sdeqak", self.tgt.conj(), oo)
        return S.reshape(self.Nn * self.D, E, 2, 2, K)

    @staticmethod
    def F_from_S(S, w, nk, ph=None):
        Sk = S[..., :nk].sum(-1)
        if ph is None:
            ov = Sk.sum((-1, -2))
        else:
            sgn = np.array([1.0, -1.0])
            wz = np.exp(-0.5j * (sgn[:, None] * ph[0] + sgn[None, :] * ph[1]))
            ov = np.sum(wz * Sk, axis=(-1, -2))
        return float(np.sqrt(np.sum(w[None, :] * np.abs(ov) ** 2)) / (2 * nk))

    def F_z(self, S, w, nk):
        best = None
        for a0 in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            for b0 in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                r = minimize(
                    lambda ph: -self.F_from_S(S, w, nk, ph),
                    [a0, b0],
                    method="Nelder-Mead",
                    options={"xatol": 1e-9, "fatol": 1e-13},
                )
                if best is None or r.fun < best.fun:
                    best = r
        return -best.fun, best.x

    def ground_envs(self):
        """Indices e of env inputs with spectators in the ground state (one per neighbour spin)."""
        return [e for e, (s, m) in enumerate(self.env_in) if all(mi == 0 for mi in m)]

    def psi_cols(self, o, e, nk):
        """Output states for env input e and target inputs (q, n < nk): (cols, 2, Nn, c_g, D)."""
        K = self.K
        E = len(self.env_in)
        oo = o.reshape(2, self.Nn, self.c_g, self.D, E, 2, K)[..., e, :, :nk]
        oo = oo.reshape(2, self.Nn, self.c_g, self.D, 2 * nk)
        return np.moveaxis(oo, -1, 0)

    @staticmethod
    def avg_purity(Psi, dS):
        """Haar-average output purity of the reduced channel over pure inputs in span{|i>}:
        E_psi Tr[rho_S^2] = (Tr R^2 + Tr Q^2) / (d (d + 1)), R = sum_i Psi_i Psi_i^dag (dS x dS),
        Q = sum_i Psi_i^dag Psi_i (dE x dE), Psi_i = output of input i as a dS x dE matrix.
        Tr R^2 = sum_ij |Psi_i^dag Psi_j|_F^2 and Tr Q^2 = sum_ij |Psi_i Psi_j^dag|_F^2 are used
        when they are smaller (memory). Psi (d, dS, dE)."""
        d, dS, dE = Psi.shape
        if dS * dS <= d * d * dE * dE:
            R = np.einsum("isk,itk->st", Psi, Psi.conj())
            trR2 = np.sum(np.abs(R) ** 2)
        else:
            G = np.einsum("isk,jsl->ijkl", Psi.conj(), Psi)
            trR2 = np.sum(np.abs(G) ** 2)
        if dE * dE <= d * d * dS * dS:
            Q = np.einsum("isk,isl->kl", Psi.conj(), Psi)
            trQ2 = np.sum(np.abs(Q) ** 2)
        else:
            H = np.einsum("isk,jtk->ijst", Psi, Psi.conj())
            trQ2 = np.sum(np.abs(H) ** 2)
        return float((trR2 + trQ2) / (d * (d + 1)))

    def metrics(self, o, nk_list=(None, 4)):
        """Purity, spectator leakage, neighbour errors (n_bar 0 environment)."""
        out = {}
        ges = self.ground_envs()
        Nn, cg, D = self.Nn, self.c_g, self.D
        for nk in nk_list:
            nkk = self.K if nk is None else nk
            tag = "K" if nk is None else f"n{nk}"
            imp_all, imp_modes, imp_nb = [], [], []
            for e in ges:
                Ps = self.psi_cols(o, e, nkk)  # (d, 2, Nn, cg, D)
                d = Ps.shape[0]
                # S = (spin0, n_g); E = (spin1, spectators)
                X = np.moveaxis(Ps, 2, 3).reshape(d, 2 * cg, Nn * D)
                imp_all.append(1 - self.avg_purity(X, 2 * cg))
                # E = spectators only (S keeps spin1)
                X = Ps.reshape(d, 2 * Nn * cg, D)
                imp_modes.append(1 - self.avg_purity(X, 2 * Nn * cg))
                # E = spin1 only
                X = np.moveaxis(Ps, 2, 4).reshape(d, 2 * cg * D, Nn)
                imp_nb.append(1 - self.avg_purity(X, 2 * cg * D))
            out[f"imp_all_{tag}"] = float(np.mean(imp_all))
            out[f"imp_modes_{tag}"] = float(np.mean(imp_modes))
            out[f"imp_nb_{tag}"] = float(np.mean(imp_nb))
        # spectator leakage, per spectator mode (average over target inputs q, n < K and nb in)
        sh = (self.c_s,) * self.ns
        nphon, amax, imp_k = [], [], []
        for j in range(self.ns):
            nk_, ak_, ik_ = [], [], []
            for e in ges:
                Ps = self.psi_cols(o, e, self.K)
                d = Ps.shape[0]
                X = Ps.reshape((d, 2, Nn, cg) + sh)
                X = np.moveaxis(X, 4 + j, -1).reshape(d, -1, self.c_s)  # (d, rest, c_s)
                rho = np.einsum("irk,irl->ikl", X, X.conj())  # (d, c_s, c_s)
                nn = np.arange(self.c_s)
                nk_.append(np.real(np.einsum("ikk,k->i", rho, nn)))
                a = np.diag(np.sqrt(np.arange(1, self.c_s)), 1)
                ak_.append(np.abs(np.einsum("ikl,lk->i", rho, a)))
                ik_.append(1 - np.real(np.einsum("ikl,ilk->i", rho, rho)))
            nphon.append(float(np.mean(nk_)))
            amax.append(float(np.max(ak_)))
            imp_k.append(float(np.mean(ik_)))
        out["spec_nu_MHz"] = [float(self.gt.nus[k] / (2 * np.pi)) for k in self.gt.spec]
        out["spec_phonons"] = nphon
        out["spec_alpha_max"] = amax
        out["spec_imp"] = imp_k
        if self.Nn == 2:
            flips = []
            Pd = self.psi_cols(o, ges[0], self.K)  # nb in |up> (index 0)
            Pu = self.psi_cols(o, ges[1], self.K)  # nb in |down> (index 1)
            for s, Ps in ((0, Pd), (1, Pu)):
                flips.append(float(np.mean(np.sum(np.abs(Ps[:, :, 1 - s]) ** 2, axis=(1, 2, 3)))))
            Pp = (Pd + Pu) / np.sqrt(2)
            rho01 = np.mean(np.sum(Pp[:, :, 0] * Pp[:, :, 1].conj(), axis=(1, 2, 3)))
            out["nb_flip"] = float(np.mean(flips))
            out["nb_flip_up_down"] = flips
            out["nb_phase"] = float(np.angle(2 * rho01))
            out["nb_coherence"] = float(abs(2 * rho01))
        return out

    def score(self, outs, nbars=(0.0,), PhiT=None, z=True, metrics=True):
        res = []
        for o in outs:
            S = self.overlaps(o)
            r = {}
            for nb in nbars:
                w = self.env_weights(nb)
                d = dict(F=self.F_from_S(S, w, self.K), F4=self.F_from_S(S, w, 4))
                if z:
                    d["F_z"], ph = self.F_z(S, w, self.K)
                    d["F4_z"] = self.F_from_S(S, w, 4, ph)
                r[str(nb)] = d
            if metrics:
                r["metrics"] = self.metrics(o)
            res.append(r)
        return res
