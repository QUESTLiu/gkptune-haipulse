"""Batched multi-mode effective model for CS (tones +-2 omega_L), for training the unified net.

Same physics as the compiler's EffModel(gate "CS") (src/qctrl/compiler/effmodel.py) with far
spectators only (Phase 0 domain, spectators >= 0.3 MHz from the tones):
  H_e(A) = H_p(D_e A) [target mode, all orders: H2Model + residual fit + derivative term]
         + A^dag Gq_e A [far spectators, 2nd order closed form, tones +-2]
per spectator input e (ground, one phonon in spectator j); D_e = spectator Debye-Waller product.
Propagation in the frame rotating with delta n_p (the CS tones turn at 2 delta), frame undone at
the end; target exp(sx (r/2)(a^2 - a^dag 2)) in the tone frame e^{-i delta T n}.
Target-mode part from a table over told (eta_p, delta, nu_p) (build_table_cs.py, compiler
effphys), Lagrange-interpolated as effmm_jax.MMSim.

Conserved label (n + 2 [spin down]) mod 4 (the tones change n by 2 and flip the spin): 4 sectors
of size c / 2 (c multiple of 4); checked on the table at load (off-sector elements < 1e-9).
Pulse: net output u (2 real channels) -> z = h w / sqrt(1 + |w|^2), w = u_0 + i u_1; tones
A_+2 = e^{-2 i delta t} z, A_-2 = conj(A_+2) (compiler amps_np layout, plus the cap).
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
for p in (HERE, ROOT / "analysis/multimode_fno", ROOT / "analysis/effective_model", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import effmm_jax as EJ  # noqa: E402
import effsim  # noqa: E402

KS = (2, -2)
SMAX = 4
NSPEC = EJ.NSPEC


def spec_lists(c, ks=KS, smax=SMAX):
    """Static index sets of the closed-form spectator term (compiler effphys.spec_G)."""
    out = []
    n_idx = np.arange(c)
    kmax = max(abs(k) for k in ks)
    for r in (1, -1):
        for m in range(-smax - kmax, smax + kmax + 1):
            for a1, j1 in enumerate(ks):
                for a2, j2 in enumerate(ks):
                    s1, s2 = j1 - m, j2 - m
                    if abs(s1) <= smax and abs(s2) <= smax:
                        nc = n_idx - s1
                        nb = n_idx + s2 - s1
                        ok = (nc >= 0) & (nc < c) & (nb >= 0) & (nb < c)
                        out.append(
                            dict(
                                up=True,
                                r=r,
                                m=m,
                                g=(a2, a1),
                                na=n_idx[ok],
                                nb=nb[ok],
                                nc=nc[ok],
                                d1=s1,
                                d2=s2,
                            )
                        )
                    t1, t2 = j1 + m, j2 + m
                    if abs(t1) <= smax and abs(t2) <= smax:
                        nc = n_idx + t1
                        nb = nc - t2
                        ok = (nc >= 0) & (nc < c) & (nb >= 0) & (nb < c)
                        out.append(
                            dict(
                                up=False,
                                r=r,
                                m=m,
                                g=(a1, a2),
                                na=n_idx[ok],
                                nb=nb[ok],
                                nc=nc[ok],
                                d1=-t1,
                                d2=-t2,
                            )
                        )
    return out


def cs_cap(u, h):
    w = u[..., 0] + 1j * u[..., 1]
    return h * w / jnp.sqrt(1.0 + jnp.real(w * jnp.conj(w)))


class CSSim:
    """Batched CS effective model; API as effmm_jax.MMSim (propagate, score, target)."""

    gate = "CS"

    def __init__(self, table_path, K=15, N=200, kb=24, cap=1.7):
        z = np.load(table_path, allow_pickle=True)
        self.info = json.loads(str(z["info"]))
        c = self.c = int(self.info["c"])
        assert c % 4 == 0
        self.K, self.N, self.h = int(K), int(N), 0.5 * float(cap)
        assert self.h <= float(self.info["R"]) + 1e-9
        self.deg = int(self.info["deg"])
        self.etas, self.dels, self.nus = (jnp.asarray(z[k]) for k in ("etas", "dels", "nus"))
        nn = np.r_[np.arange(c), np.arange(c)]
        down = np.r_[np.zeros(c, int), np.ones(c, int)]
        lab = (nn + 2 * down) % 4
        self.idx = [np.where(lab == q)[0] for q in range(4)]
        self.nn = nn
        ns = c // 2

        def sec(X):
            X = np.asarray(X)
            off = 0.0
            for a in range(4):
                for b in range(4):
                    if a != b:
                        off = max(
                            off,
                            float(np.abs(X[..., self.idx[a][:, None], self.idx[b][None, :]]).max()),
                        )
            assert off < 1e-6, f"CS sector broken {off}"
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
        self.mi = jnp.asarray(mons[:, 0])
        self.nsec = jnp.asarray(np.stack([nn[i] for i in self.idx]).astype(float))  # (4, ns)
        # score columns: n < K, per sector (ragged -> mask)
        self.colmask = np.stack([nn[i] < K for i in self.idx])  # (4, ns)
        self.ns = ns
        self.basis = effsim.Basis(kb)
        x = (np.arange(N) + 0.5) / N
        Bw, dBw = self.basis.mats(x)
        self.Bw, self.dBw = jnp.asarray(Bw), jnp.asarray(dBw)
        self.lists = spec_lists(c)
        E = 1 + NSPEC
        nk = np.zeros((E, NSPEC), int)
        for j in range(NSPEC):
            nk[1 + j, j] = 1
        self.nk = jnp.asarray(nk)

    def hw_mats(self, eta_p, delta, nu_p):
        we = effsim.lagrange_w(self.etas, eta_p)
        wd = effsim.lagrange_w(self.dels, delta)
        wn = effsim.lagrange_w(1.0 / self.nus, 1.0 / nu_p)
        w = we[:, :, None, None] * wd[:, None, :, None] * wn[:, None, None, :]

        def it(X):
            return jnp.einsum("bijk,ijk...->b...", w.astype(X.dtype), X)

        return dict(
            S=it(self.S), G=it(self.G), D1=it(self.D1), D2=it(self.D2), C=it(self.C), delta=delta
        )

    def spec_terms(self, eta_p, delta, nu_p, eta_s, nu_s, nspec):
        """As MMSim.spec_terms with tones +-2 and the CS sectors."""
        c = self.c
        B = eta_p.shape[0]
        omL = nu_p - delta
        Mp = EJ._expm_herm_i(eta_p, c)
        Mk = EJ._expm_herm_i(eta_s, 14)[..., :4, :4]
        dk = jnp.real(jnp.stack([Mk[..., 0, 0], Mk[..., 1, 1]], -1))
        G = jnp.zeros((B, NSPEC, 2, 2, 2, 2 * c, 2 * c), complex)
        for nin in (0, 1):
            for L in self.lists:
                r = L["r"]
                if nin - r < 0:
                    continue
                if L["up"]:
                    wk = jnp.abs(Mk[..., nin, nin - r]) ** 2
                    vals = Mp[:, L["na"], L["nc"]] * jnp.conj(Mp[:, L["nb"], L["nc"]])
                    ra, rb = L["na"], L["nb"]
                else:
                    wk = jnp.abs(Mk[..., nin - r, nin]) ** 2
                    vals = jnp.conj(Mp[:, L["nc"], L["na"]]) * Mp[:, L["nc"], L["nb"]]
                    ra, rb = (c + L["na"]).astype(np.int32), (c + L["nb"]).astype(np.int32)
                w = L["m"] * omL[:, None] - r * nu_s
                den = 0.5 * (
                    1 / (delta[:, None] * L["d1"] - w) + 1 / (delta[:, None] * L["d2"] - w)
                )
                v = (wk * den)[..., None] * vals[:, None, :]
                g1, g2 = L["g"]
                G = G.at[:, :, nin, g1, g2, ra, rb].add(v)
        nk = self.nk
        dsel = jnp.where(nk[None] == 1, dk[:, None, :, 1], dk[:, None, :, 0])
        D = jnp.prod(dsel, -1)
        other = (D[..., None] ** 2) / dsel**2
        Gsel = jnp.where(
            nk[None, :, :, None, None, None, None] == 1, G[:, None, :, 1], G[:, None, :, 0]
        )
        Gs = jnp.einsum("bek,bekxyij->bexyij", other.astype(complex), Gsel)
        Gsec = jnp.stack([Gs[..., i[:, None], i[None, :]] for i in self.idx], -3)
        has = jnp.arange(NSPEC)[None, :] < nspec[:, None]
        valid = jnp.concatenate([jnp.ones((B, 1), bool), has], 1)
        return Gsec, D, valid

    def _pw(self, z):
        deg = self.deg
        pos = jnp.cumprod(jnp.concatenate([jnp.ones(1, z.dtype), jnp.full(deg, z)]))
        neg = jnp.cumprod(jnp.concatenate([jnp.ones(1, z.dtype), jnp.full(deg, jnp.conj(z))]))
        return jnp.concatenate([neg[::-1], pos[1:]])

    def heff_batch(self, m, A, Ad):
        """A, Ad (B, n, 2) (already x D) -> H (B, n, 4, ns, ns) without the delta n term."""
        B, n = A.shape[:2]
        ns = self.ns
        cc = 4 * ns * ns
        lin = jnp.matmul(A, m["S"].reshape(B, 2, cc)).reshape(B, n, 4, ns, ns)
        H = lin + jnp.conj(jnp.swapaxes(lin, -1, -2))
        AA = (jnp.conj(A)[..., :, None] * A[..., None, :]).reshape(B, n, 4)
        H = H + jnp.matmul(AA, m["G"].reshape(B, 4, cc)).reshape(B, n, 4, ns, ns)
        pbar = 0.5 * jnp.real(A[..., 0] * jnp.conj(A[..., 0]) + A[..., 1] * jnp.conj(A[..., 1]))
        w = (pbar[..., None] ** self.mi).astype(complex)
        nm = w.shape[-1]
        Cw = jnp.matmul(w, m["C"].reshape(B, nm, cc)).reshape(B, n, 4, ns, ns)
        pw = jax.vmap(jax.vmap(self._pw))
        L = jnp.where(self.keep, pw(A[..., 0])[..., self.U] * pw(A[..., 1])[..., self.V], 0.0)
        H = H + L * Cw
        DA = (Ad[..., :, None] * jnp.conj(A)[..., None, :]).reshape(B, n, 4)
        DB = (jnp.conj(Ad)[..., :, None] * A[..., None, :]).reshape(B, n, 4)
        Hd = jnp.matmul(DA, m["D1"].reshape(B, 4, cc)) + jnp.matmul(DB, m["D2"].reshape(B, 4, cc))
        Hd = Hd.reshape(B, n, 4, ns, ns)
        return H + 0.5 * (Hd + jnp.conj(jnp.swapaxes(Hd, -1, -2)))

    def pulse(self, coef, T, delta):
        """coef (B, kb, 2) -> A, Ad (B, N, 2) tone amplitudes +-2 at slot midpoints."""
        u = jnp.einsum("nj,bjc->bnc", self.Bw, coef)
        ud = jnp.einsum("nj,bjc->bnc", self.dBw, coef) / T[:, None, None]
        z, dz = jax.jvp(lambda q: cs_cap(q, self.h), (u,), (ud,))
        t = (jnp.arange(self.N) + 0.5)[None, :] / self.N * T[:, None]
        ph = jnp.exp(-2j * delta[:, None] * t)
        w = ph * z
        dw = ph * (dz - 2j * delta[:, None] * z)
        return jnp.stack([w, jnp.conj(w)], -1), jnp.stack([dw, jnp.conj(dw)], -1), t

    def propagate(self, coef, T, trap, n_sq=6, order=12, nblk=4):
        eta_p, delta, nu_p = trap["eta_p"], trap["delta"], trap["nu_p"]
        m = self.hw_mats(eta_p, delta, nu_p)
        Gs, D, valid = self.spec_terms(
            eta_p, delta, nu_p, trap["eta_s"], trap["nu_s"], trap["nspec"]
        )
        A, Ad, t = self.pulse(coef, T, delta)
        B, Nn = A.shape[:2]
        E = D.shape[1]

        def rep(X):
            return jnp.repeat(X, E, axis=0)

        mE = {k: rep(v) for k, v in m.items()}
        DE = D.reshape(-1)
        AE = rep(A) * DE[:, None, None]
        AdE = rep(Ad) * DE[:, None, None]
        A0 = rep(A)
        GsE = Gs.reshape((B * E,) + Gs.shape[2:])
        dE = rep(delta)
        dt = rep(T / self.N)
        tE = rep(t)
        nsec = self.nsec  # (4, ns)
        k = Nn // nblk
        Ab = jnp.moveaxis(AE.reshape(B * E, nblk, k, 2), 1, 0)
        Adb = jnp.moveaxis(AdE.reshape(B * E, nblk, k, 2), 1, 0)
        A0b = jnp.moveaxis(A0.reshape(B * E, nblk, k, 2), 1, 0)
        tb = jnp.moveaxis(tE.reshape(B * E, nblk, k), 1, 0)

        @jax.checkpoint
        def block(x):
            a, ad, a0, tt = x
            H = self.heff_batch(mE, a, ad)
            AA = jnp.conj(a0)[..., :, None] * a0[..., None, :]
            H = H + jnp.einsum("bnxy,bxysij->bnsij", AA, GsE)
            # rotating frame: delta n removed (H0 = delta n cancels), phases e^{i delta n t}
            ph = jnp.exp(1j * dE[:, None, None, None] * nsec[None, None] * tt[:, :, None, None])
            H = ph[..., :, None] * H * jnp.conj(ph)[..., None, :]
            H = 0.5 * (H + jnp.conj(jnp.swapaxes(H, -1, -2)))
            X = (-1j * dt / 2.0**n_sq)[:, None, None, None, None] * H
            return effsim.prod_tree(effsim.expm_taylor(X, n_sq, order))

        Ublk = jax.lax.map(block, (Ab, Adb, A0b, tb))
        U = effsim.prod_tree(jnp.moveaxis(Ublk, 0, 1))  # (BE, 4, ns, ns)
        endph = jnp.exp(-1j * dE[:, None, None] * nsec[None] * rep(T)[:, None, None])
        U = endph[..., :, None] * U
        return U.reshape((B, E) + U.shape[1:]), valid

    def target(self, r, T, delta):
        """(B, 4, ns, ns) CS target per sector (numpy), columns masked in score."""
        from qctrl.compiler.effmodel import target_matrix

        out = []
        for rr, Tt, dl in zip(
            np.atleast_1d(r), np.atleast_1d(T), np.atleast_1d(delta), strict=True
        ):
            Ut = target_matrix("CS", float(rr), float(dl), float(Tt), self.c)
            out.append(np.stack([Ut[i[:, None], i[None, :]] for i in self.idx]))
        return np.array(out)

    def score(self, U, valid, tgt):
        """U (B, E, 4, ns, ns), tgt (B, 4, ns, ns) -> F, F_e, F4 (mean over valid inputs)."""
        cm = jnp.asarray(self.colmask)  # (4, ns)
        ov = jnp.sum(jnp.conj(tgt)[:, None] * U, axis=-2)  # (B, E, 4, ns) per column
        Fe = jnp.abs(jnp.sum(jnp.where(cm[None, None], ov, 0.0), axis=(2, 3))) / (2 * self.K)
        c4 = jnp.asarray(np.stack([self.nn[i] < 4 for i in self.idx]))
        F4e = jnp.abs(jnp.sum(jnp.where(c4[None, None], ov, 0.0), axis=(2, 3))) / 8
        vf = valid.astype(Fe.dtype)
        F = jnp.sum(Fe * vf, 1) / jnp.sum(vf, 1)
        F4 = jnp.sum(F4e * vf, 1) / jnp.sum(vf, 1)
        return F, Fe, F4
