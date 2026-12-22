"""Batched JAX version of the multi-mode effective model (effmm.EffMM) for GRAPE and training.

Per sample: a trap (addressed-ion eta row, mode frequencies, delta) and a pulse in the Phase B
basis (24 B-splines x window, CR cap map). Target-mode part: build_table_mm.py table over told
(eta_p, delta, nu_p), Lagrange-interpolated (as effsim.EffSim over (eta, delta)). Spectator part:
closed form of effmm.spec_G_fast, vectorised (any trap, no table). Spectator configurations
E = 1 + NSPEC (ground, one phonon in spectator j); padded spectators have eta 0 and are masked
out of the mean. Parity sectors sigma_z (-1)^n_p as Phase B (every term conserves it).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis/effective_model"))
import effsim  # noqa: E402

NSPEC = 4
KS = (1, -1)
SMAX = 4
NFAR = 1e3  # padded spectator frequency offset (rad/us), its eta is 0 anyway


def _expm_herm_i(eta, c):
    """exp(i eta (a + a^dag)) for a batch of eta (...,) -> (..., c, c) (eigh of the fixed X)."""
    a = np.diag(np.sqrt(np.arange(1, c, dtype=float)), 1)
    w, V = np.linalg.eigh(a + a.T)
    V = jnp.asarray(V, complex)
    ph = jnp.exp(1j * eta[..., None] * jnp.asarray(w))
    return jnp.einsum("ij,...j,kj->...ik", V, ph, V.conj())


def _spec_index_lists(c):
    """Static index sets of the closed form, one entry per (r, m, a1, a2, block)."""
    out = []
    n_idx = np.arange(c)
    for r in (1, -1):
        for m in range(-SMAX - 1, SMAX + 2):
            for a1, j1 in enumerate(KS):
                for a2, j2 in enumerate(KS):
                    s1, s2 = j1 - m, j2 - m
                    if abs(s1) <= SMAX and abs(s2) <= SMAX:
                        nc = n_idx - s1
                        nb = n_idx + s2 - s1
                        ok = (nc >= 0) & (nc < c) & (nb >= 0) & (nb < c)
                        out.append(dict(up=True, r=r, m=m, g=(a2, a1), na=n_idx[ok], nb=nb[ok],
                                        nc=nc[ok], d1=s1, d2=s2))  # fmt: skip
                    t1, t2 = j1 + m, j2 + m
                    if abs(t1) <= SMAX and abs(t2) <= SMAX:
                        nc = n_idx + t1
                        nb = nc - t2
                        ok = (nc >= 0) & (nc < c) & (nb >= 0) & (nb < c)
                        out.append(dict(up=False, r=r, m=m, g=(a1, a2), na=n_idx[ok], nb=nb[ok],
                                        nc=nc[ok], d1=-t1, d2=-t2))  # fmt: skip
    for L in out:
        for k in ("na", "nb", "nc"):
            L[k] = np.asarray(L[k], np.int32)
    return out


class MMSim:
    """Batched multi-mode effective model (CR, two real tones, cap h = cap / 2)."""

    def __init__(self, table_path, K=15, N=200, kb=24, cap=1.7):
        z = np.load(table_path, allow_pickle=True)
        self.info = json.loads(str(z["info"]))
        c = self.c = int(self.info["c"])
        self.K, self.N, self.cap, self.h = int(K), int(N), float(cap), 0.5 * float(cap)
        assert self.h <= float(self.info["R"]) + 1e-9
        self.deg = int(self.info["deg"])
        self.bal = False
        self.gate = "CR"
        self.etas, self.dels, self.nus = (jnp.asarray(z[k]) for k in ("etas", "dels", "nus"))
        nn = np.r_[np.arange(c), np.arange(c)]
        sz = np.r_[np.ones(c), -np.ones(c)]
        par = sz * (-1.0) ** nn
        self.idx = [np.where(par > 0)[0], np.where(par < 0)[0]]
        self.nn, self.sz = nn, sz

        def sec(X):
            X = np.asarray(X)
            return np.stack([X[..., i[:, None], i[None, :]] for i in self.idx], -3)

        self.S = jnp.asarray(sec(z["S"]))
        self.G = jnp.asarray(sec(z["G"]))
        self.D1 = jnp.asarray(sec(z["D1"]))
        self.D2 = jnp.asarray(sec(z["D2"]))
        self.C = jnp.asarray(sec(z["C"]))
        U, Vv, al = z["U"], z["V"], z["allowed"]
        keep = al & (np.abs(U) + np.abs(Vv) <= self.deg)
        U = np.where(keep, U, 0) + self.deg
        Vv = np.where(keep, Vv, 0) + self.deg
        self.U = jnp.asarray(np.stack([U[i[:, None], i[None, :]] for i in self.idx]))
        self.V = jnp.asarray(np.stack([Vv[i[:, None], i[None, :]] for i in self.idx]))
        self.keep = jnp.asarray(np.stack([keep[i[:, None], i[None, :]] for i in self.idx]))
        mons = np.asarray(z["mons"])
        self.mi, self.mj = jnp.asarray(mons[:, 0]), jnp.asarray(mons[:, 1])
        self.nsec = jnp.asarray(np.stack([nn[i] for i in self.idx]).astype(float))
        self.szsec = jnp.asarray(np.stack([sz[i] for i in self.idx]))
        cols, cols4 = [], []
        for i in self.idx:
            cols.append(np.where(nn[i] < K)[0])
            cols4.append(np.where(nn[i] < 4)[0])
        self.cols = jnp.asarray(np.stack(cols))
        self.cols4 = jnp.asarray(np.stack(cols4))
        self.basis = effsim.Basis(kb)
        x = (np.arange(N) + 0.5) / N
        Bw, dBw = self.basis.mats(x)
        self.Bw, self.dBw = jnp.asarray(Bw), jnp.asarray(dBw)
        # dense index -> (sector, position)
        pos = np.zeros(2 * c, int)
        secof = np.zeros(2 * c, int)
        for s, i in enumerate(self.idx):
            pos[i] = np.arange(c)
            secof[i] = s
        self.pos, self.secof = pos, secof
        self.lists = _spec_index_lists(c)
        # config table: n_k for config e (E = 1 + NSPEC)
        E = 1 + NSPEC
        nk = np.zeros((E, NSPEC), int)
        for j in range(NSPEC):
            nk[1 + j, j] = 1
        self.nk = jnp.asarray(nk)

    # ---------------------------------------------------------------- hardware / trap
    def hw_mats(self, eta_p, delta, nu_p):
        we = effsim.lagrange_w(self.etas, eta_p)
        wd = effsim.lagrange_w(self.dels, delta)
        wn = effsim.lagrange_w(1.0 / self.nus, 1.0 / nu_p)
        w = we[:, :, None, None] * wd[:, None, :, None] * wn[:, None, None, :]

        def it(X):
            return jnp.einsum("bijk,ijk...->b...", w.astype(X.dtype), X)

        return dict(S=it(self.S), G=it(self.G), D1=it(self.D1), D2=it(self.D2), C=it(self.C),
                    delta=delta)  # fmt: skip

    def spec_terms(self, eta_p, delta, nu_p, eta_s, nu_s, nspec):
        """-> Gs (B, E, 2, 2, 2sec, c, c) spectator matrices per config, mis (B, E), D (B, E),
        valid (B, E). eta_s, nu_s (B, NSPEC) (padded: eta 0)."""
        c = self.c
        B = eta_p.shape[0]
        omL = nu_p - delta
        Mp = _expm_herm_i(eta_p, c)  # (B, c, c), truncated at c like eff.Sambe
        Mk = _expm_herm_i(eta_s, 14)[..., :4, :4]  # (B, NS, 4, 4) accurate elements
        dk = jnp.real(jnp.stack([Mk[..., 0, 0], Mk[..., 1, 1]], -1))  # (B, NS, 2)
        # per spectator, per input n (0, 1): dense G (B, NS, 2, 2, 2, 2c, 2c)
        G = jnp.zeros((B, NSPEC, 2, 2, 2, 2 * c, 2 * c), complex)
        for nin in (0, 1):
            for L in self.lists:
                r = L["r"]
                if nin - r < 0:
                    continue
                if L["up"]:
                    wk = jnp.abs(Mk[..., nin, nin - r]) ** 2  # (B, NS)
                    vals = Mp[:, L["na"], L["nc"]] * jnp.conj(Mp[:, L["nb"], L["nc"]])
                    ra, rb = L["na"], L["nb"]
                else:
                    wk = jnp.abs(Mk[..., nin - r, nin]) ** 2
                    vals = jnp.conj(Mp[:, L["nc"], L["na"]]) * Mp[:, L["nc"], L["nb"]]
                    ra, rb = (c + L["na"]).astype(np.int32), (c + L["nb"]).astype(np.int32)
                w = L["m"] * omL[:, None] - r * nu_s  # (B, NS)
                den = 0.5 * (
                    1 / (delta[:, None] * L["d1"] - w) + 1 / (delta[:, None] * L["d2"] - w)
                )
                v = (wk * den)[..., None] * vals[:, None, :]  # (B, NS, L)
                g1, g2 = L["g"]
                G = G.at[:, :, nin, g1, g2, ra, rb].add(v)
        # configs
        nk = self.nk  # (E, NS)
        dsel = jnp.where(nk[None] == 1, dk[:, None, :, 1], dk[:, None, :, 0])  # (B, E, NS)
        D = jnp.prod(dsel, -1)
        D0sq = jnp.prod(dk[..., 0] ** 2, -1)  # (B,)
        other = (D[..., None] ** 2) / dsel**2  # prod_{l != k} d_l^2  (B, E, NS)
        Gsel = jnp.where(nk[None, :, :, None, None, None, None] == 1, G[:, None, :, 1],
                         G[:, None, :, 0])  # (B, E, NS, 2, 2, 2c, 2c)  # fmt: skip
        Gs = jnp.einsum("bek,bekxyij->bexyij", other.astype(complex), Gsel)
        # dense -> sectors
        Gsec = jnp.stack([Gs[..., i[:, None], i[None, :]] for i in self.idx], -3)
        mis = D0sq[:, None] - D**2
        has = jnp.arange(NSPEC)[None, :] < nspec[:, None]  # (B, NS)
        valid = jnp.concatenate([jnp.ones((B, 1), bool), has], 1)
        return Gsec, mis, D, valid

    # ---------------------------------------------------------------- physics
    def heff_batch(self, m, A, Ad):
        """Target part: A, Ad (B, n, 2) (already x D) -> H (B, n, 2, c, c)."""
        B, n = A.shape[:2]
        c = self.c
        cc = 2 * c * c
        H = m["delta"][:, None, None] * self.nsec[None]
        H = jax.vmap(jax.vmap(jnp.diag))(H).astype(complex)[:, None]
        lin = jnp.matmul(A, m["S"].reshape(B, 2, cc)).reshape(B, n, 2, c, c)
        H = H + lin + jnp.conj(jnp.swapaxes(lin, -1, -2))
        AA = (jnp.conj(A)[..., :, None] * A[..., None, :]).reshape(B, n, 4)
        H = H + jnp.matmul(AA, m["G"].reshape(B, 4, cc)).reshape(B, n, 2, c, c)
        p = jnp.real(A[..., 0] * jnp.conj(A[..., 0]))
        q = jnp.real(A[..., 1] * jnp.conj(A[..., 1]))
        w = (p[..., None] ** self.mi * q[..., None] ** self.mj).astype(complex)
        nm = w.shape[-1]
        Cw = jnp.matmul(w, m["C"].reshape(B, nm, cc)).reshape(B, n, 2, c, c)
        pw = jax.vmap(jax.vmap(self._pw))
        L = jnp.where(self.keep, pw(A[..., 0])[..., self.U] * pw(A[..., 1])[..., self.V], 0.0)
        H = H + L * Cw
        DA = (Ad[..., :, None] * jnp.conj(A)[..., None, :]).reshape(B, n, 4)
        DB = (jnp.conj(Ad)[..., :, None] * A[..., None, :]).reshape(B, n, 4)
        Hd = jnp.matmul(DA, m["D1"].reshape(B, 4, cc)) + jnp.matmul(DB, m["D2"].reshape(B, 4, cc))
        H = H + 0.5 * Hd.reshape(B, n, 2, c, c)
        H = H + 0.5 * jnp.conj(jnp.swapaxes(Hd.reshape(B, n, 2, c, c), -1, -2))
        return H

    def _pw(self, z):
        deg = self.deg
        pos = jnp.cumprod(jnp.concatenate([jnp.ones(1, z.dtype), jnp.full(deg, z)]))
        neg = jnp.cumprod(jnp.concatenate([jnp.ones(1, z.dtype), jnp.full(deg, jnp.conj(z))]))
        return jnp.concatenate([neg[::-1], pos[1:]])

    def pulse(self, coef, T):
        u = jnp.einsum("nj,bjc->bnc", self.Bw, coef)
        ud = jnp.einsum("nj,bjc->bnc", self.dBw, coef) / T[:, None, None]
        A, Ad = jax.jvp(lambda v: effsim.cap_map("CR", v, self.h), (u,), (ud,))
        return A, Ad

    def propagate(self, coef, T, trap, n_sq=6, order=12, nblk=4):
        """coef (B, kb, 2), T (B,), trap = trap_arrays(...) -> U (B, E, 2, c, c),
        valid (B, E)."""
        eta_p, delta, nu_p = trap["eta_p"], trap["delta"], trap["nu_p"]
        m = self.hw_mats(eta_p, delta, nu_p)
        Gs, mis, D, valid = self.spec_terms(
            eta_p, delta, nu_p, trap["eta_s"], trap["nu_s"], trap["nspec"]
        )
        omL = nu_p - delta
        A, Ad = self.pulse(coef, T)
        B, Nn = A.shape[:2]
        E = D.shape[1]
        # flatten (B, E)
        rep = lambda X: jnp.repeat(X, E, axis=0)  # noqa: E731
        mE = {k: rep(v) for k, v in m.items()}
        DE = D.reshape(-1)
        AE = rep(A) * DE[:, None, None]
        AdE = rep(Ad) * DE[:, None, None]
        GsE = Gs.reshape((B * E,) + Gs.shape[2:])
        misE = mis.reshape(-1)
        omE = rep(omL)
        dt = rep(T / self.N)
        szo = self.szsec[None] / omE[:, None, None]  # (BE, 2, c)
        Ab = jnp.moveaxis(AE.reshape(B * E, nblk, Nn // nblk, 2), 1, 0)
        Adb = jnp.moveaxis(AdE.reshape(B * E, nblk, Nn // nblk, 2), 1, 0)
        A0 = jnp.moveaxis(rep(A).reshape(B * E, nblk, Nn // nblk, 2), 1, 0)

        @jax.checkpoint
        def block(x):
            a, ad, a0 = x
            H = self.heff_batch(mE, a, ad)
            AA = jnp.conj(a0)[..., :, None] * a0[..., None, :]  # (BE, n, 2, 2) bare amplitudes
            H = H + jnp.einsum("bnxy,bxysij->bnsij", AA, GsE)
            imb = jnp.abs(a0[..., 0]) ** 2 - jnp.abs(a0[..., 1]) ** 2  # (BE, n)
            dg = (misE[:, None] * imb)[..., None, None] * szo[:, None]  # (BE, n, 2, c)
            H = H + jax.vmap(jax.vmap(jax.vmap(jnp.diag)))(dg.astype(complex))
            H = 0.5 * (H + jnp.conj(jnp.swapaxes(H, -1, -2)))
            X = (-1j * dt / 2.0**n_sq)[:, None, None, None, None] * H
            return effsim.prod_tree(effsim.expm_taylor(X, n_sq, order))

        Ublk = jax.lax.map(block, (Ab, Adb, A0))
        U = effsim.prod_tree(jnp.moveaxis(Ublk, 0, 1))
        return U.reshape((B, E) + U.shape[1:]), valid

    def target(self, theta, T, delta):
        """(B, 2, c, K) CR target columns per sector (numpy)."""
        c = self.c
        n = np.arange(c)
        out = []
        cols = np.asarray(self.cols)
        for th, Tt, dl in zip(np.atleast_1d(theta), np.atleast_1d(T), np.atleast_1d(delta),
                              strict=True):  # fmt: skip
            ph = np.r_[np.exp(-1j * th * (n + 0.5)), np.exp(1j * th * (n + 0.5))]
            ph = ph * np.exp(-1j * dl * Tt * self.nn)
            Ut = np.diag(ph)
            out.append(
                np.stack([Ut[i[:, None], i[cols[s]][None, :]] for s, i in enumerate(self.idx)])
            )
        return np.array(out)

    def score(self, U, valid, tgt):
        """U (B, E, 2, c, c), tgt (B, 2, c, K) -> F (B,) mean over valid configs, F_e (B, E), F4."""
        B, E = U.shape[:2]
        ix = jnp.broadcast_to(self.cols[None, None, :, None, :], (B, E, 2, self.c, self.K))
        out = jnp.take_along_axis(U, ix, -1)
        ov = jnp.sum(jnp.conj(tgt)[:, None] * out, axis=-2)  # (B, E, 2, K)
        Fe = jnp.abs(jnp.sum(ov, axis=(2, 3))) / (2 * self.K)
        sel = jnp.asarray(np.isin(np.asarray(self.cols), np.asarray(self.cols4)))
        F4e = jnp.abs(jnp.sum(jnp.where(sel[None, None], ov, 0.0), axis=(2, 3))) / 8
        vf = valid.astype(Fe.dtype)
        F = jnp.sum(Fe * vf, 1) / jnp.sum(vf, 1)
        F4 = jnp.sum(F4e * vf, 1) / jnp.sum(vf, 1)
        return F, Fe, F4


def trap_arrays(traps):
    """List of trap.Trap -> dict of jnp arrays (padded spectators)."""
    B = len(traps)
    eta_s = np.zeros((B, NSPEC))
    nu_s = np.zeros((B, NSPEC))
    for b, tr in enumerate(traps):
        es, ns = tr.eta_s(), tr.nu_s()
        assert len(es) <= NSPEC
        eta_s[b, : len(es)] = es
        nu_s[b, : len(es)] = ns
        nu_s[b, len(es) :] = tr.nu_p + NFAR
    return dict(eta_p=jnp.asarray([t.eta_p for t in traps]),
                delta=jnp.asarray([t.delta for t in traps]),
                nu_p=jnp.asarray([t.nu_p for t in traps]),
                eta_s=jnp.asarray(eta_s), nu_s=jnp.asarray(nu_s),
                nspec=jnp.asarray([len(t.spec) for t in traps]))  # fmt: skip
