"""fullmm.FullMM with a Fock cutoff PER spectator (close modes need more levels than far ones).

Same physics, integrator, Stark compensation, frames and score as fullmm.FullMM (closed, told hw =
true hw). Only change: spectator j has cutoff cs[j] (fullmm uses one c_s for all). With all cs
equal it is FullMM (checked in tests/test_multimode_close.py).
"""

from __future__ import annotations

import itertools
import math

import fullmm
import jax
import jax.numpy as jnp
import numpy as np
from fullmm import _W0, _W1, KS, YOSHIDA, coupling_M

jax.config.update("jax_enable_x64", True)


class FullMMClose(fullmm.FullMM):
    def __init__(self, trap, T, c_p=30, cs=3, K=15, h=0.01, n_env=None, comp=True):
        self.tr, self.T = trap, float(T)
        spec = trap.spec
        self.ns = len(spec)
        cs = [int(cs)] * self.ns if np.isscalar(cs) else [int(x) for x in cs]
        assert len(cs) == self.ns
        self.cs_list = tuple(cs)
        self.c_p, self.K = int(c_p), int(K)
        self.c_s = max(cs) if cs else 1
        self.comp = comp
        self.D = int(np.prod(cs)) if cs else 1
        eta = trap.eta[trap.i0]
        self.Mp = jnp.asarray(coupling_M(self.c_p, eta[trap.p]))
        self.Ms = tuple(jnp.asarray(coupling_M(cs[j], eta[k])) for j, k in enumerate(spec))
        self.D0sq = float(np.exp(-np.sum(eta[spec] ** 2))) if self.ns else 1.0
        self.nsteps = int(math.ceil(self.T / h - 1e-9))
        self.h = self.T / self.nsteps
        self.omega_L = trap.omega_L
        ng = np.arange(self.c_p, dtype=float)
        shape = tuple(cs)
        idx = np.array(list(itertools.product(*[range(x) for x in cs]))).reshape(self.D, self.ns)
        nspec = np.zeros(self.D)
        for j, k in enumerate(spec):
            nspec = nspec + trap.nus[k] * idx[:, j]
        E = trap.nu_p * ng[:, None] + nspec[None, :]
        self.phA = jnp.asarray(np.exp(-0.5j * np.array(YOSHIDA)[:, None, None] * E[None] * self.h))
        offs = np.array([_W1 / 2, _W1 + _W0 / 2, _W1 + _W0 + _W1 / 2]) * self.h
        tstep = np.arange(self.nsteps) * self.h
        self.tb = (tstep[:, None] + offs[None, :]).reshape(-1)
        self.ph_k = np.exp(-1j * np.outer(self.tb, KS) * self.omega_L)
        n_env = self.ns if n_env is None else min(n_env, self.ns)
        envs = [tuple([0] * self.ns)]
        for j in range(n_env):
            m = [0] * self.ns
            m[j] = 1
            envs.append(tuple(m))
        self.envs = envs
        C = len(envs) * 2 * self.K
        rav = (lambda m: int(np.ravel_multi_index(m, shape))) if self.ns else (lambda m: 0)
        psi0 = np.zeros((2, self.c_p, self.D, C), complex)
        for e, m in enumerate(envs):
            dd = rav(m)
            for q in range(2):
                for n in range(self.K):
                    psi0[q, n, dd, e * 2 * self.K + q * self.K + n] = 1.0
        self.psi0 = jnp.asarray(psi0)
        self.env_d = [rav(m) for m in envs]
        self.frame = jnp.asarray(
            np.exp(1j * self.omega_L * self.T * ng)[:, None] * np.exp(1j * self.T * nspec)[None]
        )
        self._prop = jax.jit(self._prop_impl)

    def _prop_impl(self, fB):
        P = fB.shape[0]
        psi = jnp.broadcast_to(self.psi0, (P,) + self.psi0.shape)
        w = jnp.asarray(np.array(YOSHIDA) * self.h)
        phA = self.phA
        Mp, Ms = self.Mp, self.Ms
        Mph = Mp.conj().T
        Msh = tuple(m.conj().T for m in Ms)
        ns, shape = self.ns, self.cs_list

        def apM(A1, A2, x):
            x = jnp.einsum("ij,pjdc->pidc", A1, x)
            if ns == 0:
                return x
            sh = x.shape
            y = x.reshape(sh[:2] + shape + sh[-1:])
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
