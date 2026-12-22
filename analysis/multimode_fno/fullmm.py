"""Full model, one addressed ion in an N-ion chain, M modes (closed, told hw = true hw).

    H(t) = sum_k nu_k n_k + f(t) sigma_+ prod_k exp(i eta_k (a_k + a_k^dag)) + h.c.,
    f(t) = e^{i Phi(t)} sum_j A_j(t) e^{-i j omega_L t},     omega_L = nu_p - delta,

eta_k = the addressed ion's Lamb-Dicke row. Every carrier, sideband, higher Lamb-Dicke and
cross-mode term is kept (optical RWA only), as analysis/multi_ion_purity/mip.py (same Yoshida
integrator, generalised to any mode list and a smooth envelope). Tones j = +1, -1 (CR: two real
amplitudes, Phase B layout).

Lab Stark compensation (CR): Phi' = D0^2 sum_j Omega_j^2 / (2 j omega_L), D0^2 = prod_{k != p}
exp(-eta_k^2) (the told spectator Debye-Waller factor of the carrier in the ground state); the known
final phase is undone by a software Z, exp(-i Phi(T) sigma_z / 2). Same as Phase B for N = 1.

Columns: environment inputs e (spectators in the ground state, then one phonon in each spectator)
x (qubit, n_p < K). Output in the frame of the tones (target) and of each spectator (nu_k).
Score per input e: F_e = |sum <target (x) e | out>| / 2K, target = e^{-i delta T n_p} CR(theta)
(new CR target, frame target) and identity on the spectators. F = mean_e F_e (spectators left
untouched for 0 or 1 phonon), F_gs = F_0 (spectators in the ground state).
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_W0 = 1.0 - 2.0 * _W1
YOSHIDA = (_W1, _W0, _W1)
KS = (1.0, -1.0)


def coupling_M(c, eta):
    a = np.diag(np.sqrt(np.arange(1, c, dtype=float)), 1).astype(complex)
    return expm(1j * eta * (a + a.T))


def cr_target_cols(theta, delta, T, c, K):
    """(2, c, K): target images of |q, n> (n < K), model frame (e^{-i delta T n} CR(theta))."""
    n = np.arange(c)
    out = np.zeros((2, c, K), complex)
    for q, sg in ((0, 1.0), (1, -1.0)):
        ph = np.exp(-1j * sg * theta * (n + 0.5)) * np.exp(-1j * delta * T * n)
        out[q, np.arange(K), np.arange(K)] = ph[:K]
    return out


class FullMM:
    """Batch of smooth pulses for one trap. Afun(t) -> (len(t), 2) complex tone amplitudes."""

    def __init__(self, trap, T, c_p=30, c_s=3, K=15, h=0.01, n_env=None, comp=True):
        self.tr, self.T = trap, float(T)
        self.c_p, self.c_s, self.K = int(c_p), int(c_s), int(K)
        self.comp = comp
        spec = trap.spec
        self.ns = len(spec)
        self.D = self.c_s**self.ns
        eta = trap.eta[trap.i0]
        self.Mp = jnp.asarray(coupling_M(self.c_p, eta[trap.p]))
        self.Ms = tuple(jnp.asarray(coupling_M(self.c_s, eta[k])) for k in spec)
        self.D0sq = float(np.exp(-np.sum(eta[spec] ** 2))) if self.ns else 1.0
        self.nsteps = int(math.ceil(self.T / h - 1e-9))
        self.h = self.T / self.nsteps
        self.omega_L = trap.omega_L
        ng = np.arange(self.c_p, dtype=float)
        idx = np.array(list(itertools.product(range(self.c_s), repeat=self.ns))).reshape(
            self.D, self.ns
        )
        nspec = np.zeros(self.D)
        for j, k in enumerate(spec):
            nspec = nspec + trap.nus[k] * idx[:, j]
        E = trap.nu_p * ng[:, None] + nspec[None, :]
        self.phA = jnp.asarray(np.exp(-0.5j * np.array(YOSHIDA)[:, None, None] * E[None] * self.h))
        offs = np.array([_W1 / 2, _W1 + _W0 / 2, _W1 + _W0 + _W1 / 2]) * self.h
        tstep = np.arange(self.nsteps) * self.h
        self.tb = (tstep[:, None] + offs[None, :]).reshape(-1)
        self.ph_k = np.exp(-1j * np.outer(self.tb, KS) * self.omega_L)
        # environment inputs: ground, then one phonon in spectator j (j < n_env)
        n_env = self.ns if n_env is None else min(n_env, self.ns)
        envs = [tuple([0] * self.ns)]
        for j in range(n_env):
            m = [0] * self.ns
            m[j] = 1
            envs.append(tuple(m))
        self.envs = envs
        C = len(envs) * 2 * self.K
        psi0 = np.zeros((2, self.c_p, self.D, C), complex)
        for e, m in enumerate(envs):
            d = int(np.ravel_multi_index(m, (self.c_s,) * self.ns)) if self.ns else 0
            for q in range(2):
                for n in range(self.K):
                    psi0[q, n, d, e * 2 * self.K + q * self.K + n] = 1.0
        self.psi0 = jnp.asarray(psi0)
        self.env_d = [
            int(np.ravel_multi_index(m, (self.c_s,) * self.ns)) if self.ns else 0 for m in envs
        ]
        self.frame = jnp.asarray(
            np.exp(1j * self.omega_L * self.T * ng)[:, None] * np.exp(1j * self.T * nspec)[None]
        )
        self._prop = jax.jit(self._prop_impl)

    def fB(self, Afun):
        A = np.asarray(Afun(self.tb), complex)  # (3 nsteps, 2)
        f = np.sum(A * self.ph_k, axis=1)
        if not self.comp:
            return f, 0.0
        rate = self.D0sq * np.sum((2 * np.abs(A)) ** 2 / (2 * np.array(KS)[None] * self.omega_L), 1)
        # integrate the rate on the B-time grid (trapezoid, fine grid h / 3)
        tg = np.r_[0.0, self.tb, self.T]
        rg = np.r_[rate[0] * 0, rate, 0.0]
        cum = np.r_[0.0, np.cumsum(0.5 * (rg[1:] + rg[:-1]) * np.diff(tg))]
        return f * np.exp(1j * cum[1:-1]), float(cum[-1])

    def _prop_impl(self, fB):
        P = fB.shape[0]
        psi = jnp.broadcast_to(self.psi0, (P,) + self.psi0.shape)
        w = jnp.asarray(np.array(YOSHIDA) * self.h)
        phA = self.phA
        Mp, Ms = self.Mp, self.Ms
        Mph = Mp.conj().T
        Msh = tuple(m.conj().T for m in Ms)
        ns, cs = self.ns, self.c_s

        def apM(A1, A2, x):  # x (P, c_p, D, C)
            x = jnp.einsum("ij,pjdc->pidc", A1, x)
            if ns == 0:
                return x
            sh = x.shape
            y = x.reshape(sh[:2] + (cs,) * ns + sh[-1:])
            for j, Mj in enumerate(A2):
                y = jnp.moveaxis(jnp.tensordot(Mj, y, axes=([1], [2 + j])), 0, 2 + j)
            return y.reshape(sh)

        def sub(psi, j, f):
            psi = phA[j][None, None, :, :, None] * psi
            up, dn = psi[:, 0], psi[:, 1]
            af = jnp.abs(f)
            co = jnp.cos(w[j] * af)[:, None, None, None]
            sn = (w[j] * jnp.sinc(w[j] * af / jnp.pi))[:, None, None, None]
            fr = f[:, None, None, None]
            up2 = co * up - 1j * sn * fr * apM(Mp, Ms, dn)
            dn2 = co * dn - 1j * sn * jnp.conj(fr) * apM(Mph, Msh, up)
            psi = jnp.stack([up2, dn2], axis=1)
            return phA[j][None, None, :, :, None] * psi

        def body(psi, f3):
            psi = sub(psi, 0, f3[0])
            psi = sub(psi, 1, f3[1])
            psi = sub(psi, 2, f3[2])
            return psi, None

        f3 = fB.reshape(P, -1, 3).transpose(1, 2, 0)
        psi, _ = jax.lax.scan(body, psi, f3)
        return self.frame[None, None, :, :, None] * psi

    def run(self, Afuns):
        fs, PT = [], []
        for Af in Afuns:
            f, pt = self.fB(Af)
            fs.append(f)
            PT.append(pt)
        out = np.array(self._prop(jnp.asarray(np.stack(fs))))
        sz = np.array([1.0, -1.0])
        for i, pt in enumerate(PT):
            out[i] *= np.exp(-0.5j * pt * sz)[:, None, None, None]
        return out, PT

    def scores(self, out, theta):
        """out (P, 2, c_p, D, C) -> list of dict(F, F_gs, F_e list, F4)."""
        K = self.K
        tgt = cr_target_cols(theta, self.tr.delta, self.T, self.c_p, K)
        res = []
        for o in out:
            Fe, F4e = [], []
            for e, d in enumerate(self.env_d):
                blk = o[:, :, d, e * 2 * K : (e + 1) * 2 * K].reshape(2, self.c_p, 2, K)
                ov = np.stack(
                    [np.einsum("nk,nk->k", tgt[r].conj(), blk[r, :, r, :]) for r in (0, 1)]
                )
                Fe.append(float(abs(ov.sum()) / (2 * K)))
                F4e.append(float(abs(ov[:, :4].sum()) / 8))
            res.append(dict(F=float(np.mean(Fe)), F_gs=Fe[0], F_e=Fe, F4=float(np.mean(F4e))))
        return res
