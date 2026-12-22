"""Effective N x M model of one addressed ion in a chain (closed, told hw): verify + refine.

Port of analysis/multimode_fno/effmm_close.EffMMClose (which reduces to effmm.EffMM when no
spectator is near), generalised from CR to the three gates:

  gate  tones (k)   lab Stark compensation   fit grid     target (tone frame, e^{-i delta T n})
  CR    +1, -1      yes (software Z)         2-D          CR(theta) = exp(-i theta sz (n + 1/2))
  CD    +1, -1      no                       balanced     exp(sx x (a^dag - a))
  CS    +2, -2      no                       balanced     exp(sx (r/2) (a^2 - a^dag 2))

Per far-spectator input e (ground, one phonon in each far spectator) the Hamiltonian is a
(2 c S) x (2 c S) matrix: target mode all orders (Phase A van Vleck model, Debye-Waller scaled by
the spectators), far spectators to second order (closed form), near spectators (closer than thr
to the tones) explicit with near-phonon cutoff L. Score = trace F on qubit x {n_p < K}, target
x identity on the spectators, mean over the spectator inputs.

Frame: CS tones turn at 2 delta (w = e^{-2 i delta t} u), so a piecewise-constant pulse on 200
slots is far off (F error up to 2e-2). For CS the propagation runs in the frame rotating with
delta n_p, where the van Vleck model is static for a constant envelope (phase covariance; exact),
and the frame is undone at the end (rot = delta). CD and CR use rot = 0.

Validated against the full multi-mode model for CR only. For CD and CS the same machinery is used with the other tone pair; its
check against full-model numbers is in the compiler's 5-trap check (see the report).
"""

from __future__ import annotations

import numpy as np

from . import effphys as P

TWO_PI = 2 * np.pi
THR = TWO_PI * 0.3  # rad/us: spectators closer than this to the tones are explicit

GATE_TONES = {
    "CR": dict(ks=(1, -1), comp=True, balanced=False),
    "CD": dict(ks=(1, -1), comp=False, balanced=True),
    "CS": dict(ks=(2, -2), comp=False, balanced=True),
}

_RF_CACHE: dict = {}


def resfit_for(gate, c, eta_p, delta, nu_p, R=0.9, deg=12, ngrid=17, Mmax=4):
    """Target-mode Phase A model (cached per process; the slow part of a model build)."""
    g = GATE_TONES[gate]
    key = (gate, int(c), float(eta_p), float(delta), float(nu_p), float(R), deg, ngrid, Mmax)
    if key not in _RF_CACHE:
        sb = P.Sambe(c, eta_p, delta, ks=g["ks"], nu=nu_p, Mmax=Mmax, comp=g["comp"])
        _RF_CACHE[key] = P.ResFit(sb, R, deg=deg, ngrid=ngrid, balanced=g["balanced"])
    return _RF_CACHE[key]


def target_matrix(gate, param, delta, T, c):
    """(2c, 2c) target in the model frame, layout (q, n), q = 0 up."""
    from scipy.linalg import expm

    n = np.arange(c)
    if gate == "CR":
        ph = [np.exp(-1j * sg * param * (n + 0.5)) for sg in (1.0, -1.0)]
        Ut = np.diag(np.r_[ph[0], ph[1]])
    else:
        a = np.diag(np.sqrt(np.arange(1, c)), 1)
        G = 0.5 * param * (a @ a - a.T @ a.T) if gate == "CS" else param * (a.T - a)
        D = expm(G)
        Dh = D.conj().T
        Ut = 0.5 * np.block([[D + Dh, D - Dh], [D - Dh, D + Dh]])
    nn = np.r_[n, n]
    return np.exp(-1j * delta * T * nn)[:, None] * Ut


class EffModel:
    """Effective model of one trap and gate (numpy reference + arrays for JAX)."""

    def __init__(self, trap, gate, c=30, K=15, R=0.9, deg=12, ngrid=17, Mmax=4, smax=4,
                 thr=THR, L=2, rmax=2, near=None):  # fmt: skip
        if gate not in GATE_TONES:
            raise ValueError(f"unknown gate {gate}")
        g = GATE_TONES[gate]
        self.gate, self.ks, self.comp = gate, g["ks"], g["comp"]
        self.tr, self.c, self.K = trap, int(c), int(K)
        eta = trap.eta[trap.i0]
        self.rf = resfit_for(gate, c, trap.eta_p, trap.delta, trap.nu_p, R, deg, ngrid, Mmax)
        self.sb = self.rf.sb
        self.dterm = P.DerivTerm(self.sb)
        det = trap.det_s()
        spec = list(trap.spec)
        if near is None:
            near = [k for k, dd in zip(spec, det, strict=True) if abs(dd) < thr]
        self.near = list(near)
        self.far = [k for k in spec if k not in self.near]
        self.spec = spec
        self.L, self.rmax = int(L), int(rmax)
        self.cfg = P.near_configs(len(self.near), self.L)
        self.S = len(self.cfg)
        self.d = 2 * c * self.S
        cbig = self.L + 3
        self.dfar = [np.real(np.diag(P.spec_mats(eta[k], 3))) for k in self.far]
        self.Mnear = [P.spec_mats(eta[k], cbig, cbig=max(14, cbig + 10)) for k in self.near]
        self.dnear = [np.real(np.diag(M)) for M in self.Mnear]
        self.D0sq = float(np.prod([d[0] ** 2 for d in self.dfar]) *
                          np.prod([d[0] ** 2 for d in self.dnear]))  # fmt: skip
        self.fenv = [tuple([0] * len(self.far))]
        for j in range(len(self.far)):
            m = [0] * len(self.far)
            m[j] = 1
            self.fenv.append(tuple(m))
        self.dnu = np.array([np.prod([self.dnear[k][t[k]] for k in range(len(self.near))])
                             for t in self.cfg])  # fmt: skip
        Mp = self.sb.M
        self.Gfar = [P.spec_G(Mp, trap.delta, trap.omega_L, eta[k], trap.nus[k], smax=smax,
                              ks=self.ks) for k in self.far]  # fmt: skip
        nins = range(self.L + 1)
        cb2 = max(nins) + 3
        self.Gnear = [P.spec_G(Mp, trap.delta, trap.omega_L, eta[k], trap.nus[k], nins=nins,
                               smax=smax, ks=self.ks, skip_resonant=True,
                               Mk=P.spec_mats(eta[k], cb2, cbig=max(14, cb2 + 10)))
                      for k in self.near]  # fmt: skip
        self.Dnear = np.array([trap.nus[k] - trap.omega_L for k in self.near])
        self.sz = self.sb.sz
        self.rot = float(trap.delta) if gate == "CS" else 0.0
        self.np_d = np.repeat(np.tile(np.arange(c), 2), self.S).astype(float)  # n_p, layout
        self._build_static()

    def _embed_block(self, blocks):
        c, S = self.c, self.S
        b = np.asarray(blocks).reshape(S, 2, c, 2, c)
        return np.einsum("vabxy,vw->abvxyw", b, np.eye(S)).reshape(self.d, self.d)

    def _build_static(self):
        c, S, d = self.c, self.S, self.d
        nn = len(self.near)
        en = np.array([sum(self.Dnear[k] * t[k] for k in range(nn)) for t in self.cfg])
        self.Enear = np.tile(en, 2 * c)
        Mp = self.sb.M
        cfg_index = {t: i for i, t in enumerate(self.cfg)}
        X = np.zeros((2, d, d), complex)
        for a, j in enumerate(self.ks):
            for k in range(nn):
                Mk = self.Mnear[k]
                for r in range(-self.rmax, self.rmax + 1):
                    if r == 0:
                        continue
                    Ms = P.sb_part(Mp, j - r)
                    if not Ms.any():
                        continue
                    for i2, t2 in enumerate(self.cfg):
                        t1 = list(t2)
                        t1[k] += r
                        if t1[k] < 0:
                            continue
                        i1 = cfg_index.get(tuple(t1))
                        if i1 is None:
                            continue
                        amp = Mk[t1[k], t2[k]] * np.prod(
                            [self.dnear[q][t2[q]] for q in range(nn) if q != k]
                        )
                        rows = (0 * c + np.arange(c)) * S + i1
                        cols = (1 * c + np.arange(c)) * S + i2
                        X[a][np.ix_(rows, cols)] += amp * Ms
        self.Xnear = X
        self.Gq = []
        for fe in self.fenv:
            dfe = [self.dfar[j][fe[j]] for j in range(len(self.far))]
            blocks = np.zeros((S, 2, 2, 2 * c, 2 * c), complex)
            for v, t in enumerate(self.cfg):
                dn = [self.dnear[k][t[k]] for k in range(nn)]
                alld = dfe + dn
                for j in range(len(self.far)):
                    other = np.prod([alld[i] ** 2 for i in range(len(alld)) if i != j])
                    blocks[v] += other * self.Gfar[j][fe[j]]
                for k in range(nn):
                    i = len(self.far) + k
                    other = np.prod([alld[q] ** 2 for q in range(len(alld)) if q != i])
                    blocks[v] += other * self.Gnear[k][t[k]]
                if self.comp:  # lab compensation uses D0^2; mismatch per configuration
                    s2 = float(np.prod(dfe) ** 2 * np.prod(dn) ** 2)
                    mis = (self.D0sq - s2) / self.tr.omega_L
                    blocks[v, 0, 0] += np.diag(mis * self.sz)
                    blocks[v, 1, 1] += np.diag(-mis * self.sz)
            G = np.zeros((2, 2, d, d), complex)
            for a in range(2):
                for b in range(2):
                    G[a, b] = self._embed_block(blocks[:, a, b])
            self.Gq.append(G)
        self.Dfar = np.array([np.prod([self.dfar[j][fe[j]] for j in range(len(self.far))])
                              for fe in self.fenv])  # fmt: skip
        self.scale = self.Dfar[:, None] * self.dnu[None, :]

    # ------------------------------------------------------------------ numpy reference
    def heff(self, A, Ad, e):
        sc = self.scale[e]
        blocks = [self.rf.heff(A * s) + self.dterm.h(A * s, Ad * s) for s in sc]
        H = self._embed_block(blocks)
        H = H + np.diag(self.Enear)
        lin = self.Dfar[e] * np.einsum("j,jab->ab", A, self.Xnear)
        H = H + lin + lin.conj().T
        H = H + np.einsum("k,l,klij->ij", A.conj(), A, self.Gq[e])
        return 0.5 * (H + H.conj().T)

    def propagate(self, A, Ad, T, e=0):
        """A, Ad (n_slots, 2) at slot midpoints -> U (d, d), near modes in their own frame."""
        n = len(A)
        dt = T / n
        U = np.eye(self.d, dtype=complex)
        rot, npd = self.rot, self.np_d
        for s in range(n):
            H = self.heff(A[s], Ad[s], e)
            if rot:
                ph = np.exp(1j * rot * npd * (s + 0.5) * dt)
                H = ph[:, None] * (H - rot * np.diag(npd)) * np.conj(ph)[None, :]
            U = P.expmh(H, dt) @ U
        if rot:
            U = np.exp(-1j * rot * npd * T)[:, None] * U
        return np.exp(1j * T * self.Enear)[:, None] * U

    def env_list(self):
        """Inputs in trap.spec order -> (far input index, near config index); ground first."""
        out = [(0, 0)]
        cfg_index = {t: i for i, t in enumerate(self.cfg)}
        for k in self.spec:
            if k in self.far:
                out.append((1 + self.far.index(k), 0))
            else:
                t = [0] * len(self.near)
                t[self.near.index(k)] = 1
                out.append((0, cfg_index[tuple(t)]))
        return out

    def target_cols(self, param, T):
        """(2c, 2K): target images of |q, n>, n < K."""
        Ut = target_matrix(self.gate, param, self.tr.delta, T, self.c)
        cols = np.r_[np.arange(self.K), self.c + np.arange(self.K)]
        return Ut[:, cols]

    def scores(self, A, Ad, T, param):
        """Verified score: dict(F (mean over inputs), F_gs, F_e)."""
        need = sorted({fe for fe, _ in self.env_list()})
        Us = {fe: self.propagate(A, Ad, T, fe) for fe in need}
        tgt = self.target_cols(param, T)
        c, K, S = self.c, self.K, self.S
        Fe = []
        for fe, v in self.env_list():
            U = Us[fe].reshape(2, c, S, 2, c, S)
            blk = U[:, :, v, :, :K, v].reshape(2 * c, 2 * K)
            Fe.append(float(abs(np.sum(tgt.conj() * blk)) / (2 * K)))
        return dict(F=float(np.mean(Fe)), F_gs=Fe[0], F_e=Fe)

    def arrays(self):
        rf, fit, dt = self.rf, self.rf.fit, self.dterm
        return dict(
            H0=rf.h2m.H0, Slin=np.array(rf.h2m.S), G=rf.h2m.G, C=fit.C, U=fit.U, V=fit.V,
            allowed=fit.allowed, mons=np.array(fit.mons), balanced=fit.balanced, D1=dt.D1,
            D2=dt.D2, Enear=self.Enear, Xnear=self.Xnear, Gq=np.array(self.Gq), Dfar=self.Dfar,
            scale=self.scale, c=self.c, S=self.S, d=self.d,
        )  # fmt: skip


# --------------------------------------------------------------------------- JAX (refine)
def jax_loss(model, T, param, amp_fn, n_slots=200, dtype="complex64", chunk=25):
    """Differentiable 1 - F(coef) in the model. amp_fn(coef, Bw, dBw, T, t) -> (A, Ad) (n, 2)
    complex JAX arrays. Returns (jit value_and_grad, jit loss)."""
    import jax
    import jax.numpy as jnp

    from .jaxutil import expm_taylor, prod_tree

    ar = model.arrays()
    cdt = jnp.complex128 if dtype == "complex128" else jnp.complex64
    c, S, d = ar["c"], ar["S"], ar["d"]
    H0 = jnp.asarray(ar["H0"], cdt)
    Sop = jnp.asarray(ar["Slin"], cdt)
    Gop = jnp.asarray(ar["G"], cdt)
    C = jnp.asarray(ar["C"], cdt)
    D1, D2 = jnp.asarray(ar["D1"], cdt), jnp.asarray(ar["D2"], cdt)
    mons = ar["mons"]
    mi, mj = jnp.asarray(mons[:, 0]), jnp.asarray(mons[:, 1])
    U_, V_, al = ar["U"], ar["V"], ar["allowed"]
    balanced = bool(ar["balanced"])
    nmax = int(max(np.abs(U_).max(), np.abs(V_).max()))
    Ui = jnp.asarray(np.where(al, U_, 0) + nmax)
    Vi = jnp.asarray(np.where(al, V_, 0) + nmax)
    alj = jnp.asarray(al)
    Enear = jnp.asarray(ar["Enear"], cdt)
    Xn = jnp.asarray(ar["Xnear"], cdt)
    Gq = jnp.asarray(ar["Gq"], cdt)
    Dfar = jnp.asarray(ar["Dfar"])
    scale = jnp.asarray(ar["scale"])
    eyeS = jnp.eye(S, dtype=cdt)
    npow = jnp.arange(-nmax, nmax + 1)

    def pw(z):
        return jnp.where(npow >= 0, z ** jnp.abs(npow), jnp.conj(z) ** jnp.abs(npow))

    def h2c(A, Ad):
        H = H0 + jnp.einsum("k,kij->ij", A, Sop)
        H = H + jnp.conj(jnp.einsum("k,kij->ij", A, Sop)).T
        H = H + jnp.einsum("k,l,klij->ij", jnp.conj(A), A, Gop)
        p = jnp.real(A[0] * jnp.conj(A[0]))
        q = jnp.real(A[1] * jnp.conj(A[1]))
        if balanced:
            p = q = 0.5 * (p + q)
            w = (p**mi).astype(cdt)
        else:
            w = (p**mi * q**mj).astype(cdt)
        Lm = jnp.where(alj, pw(A[0])[Ui] * pw(A[1])[Vi], 0.0)
        H = H + Lm * jnp.einsum("n,nij->ij", w, C)
        H = H + jnp.einsum("k,m,kmij->ij", Ad, jnp.conj(A), D1)
        H = H + jnp.einsum("k,m,kmij->ij", jnp.conj(Ad), A, D2)
        return H

    def heff(A, Ad, e):
        sc = scale[e].astype(cdt)
        blocks = jax.vmap(h2c)(sc[:, None] * A[None], sc[:, None] * Ad[None])
        b = blocks.reshape(S, 2, c, 2, c)
        H = jnp.einsum("vabxy,vw->abvxyw", b, eyeS).reshape(d, d)
        H = H + jnp.diag(Enear)
        lin = Dfar[e].astype(cdt) * jnp.einsum("j,jab->ab", A, Xn)
        H = H + lin + jnp.conj(lin).T
        H = H + jnp.einsum("k,l,klij->ij", jnp.conj(A), A, Gq[e])
        return 0.5 * (H + jnp.conj(H).T)

    from .basis import Basis

    basis = Basis(24)
    x = (np.arange(n_slots) + 0.5) / n_slots
    Bw, dBw = (jnp.asarray(m) for m in basis.mats(x))
    tmid = jnp.asarray(x * T)
    dt = T / n_slots
    K = model.K
    envs = model.env_list()
    fes = sorted({fe for fe, _ in envs})
    tgt = jnp.asarray(model.target_cols(param, T), cdt)
    if n_slots % chunk:
        chunk = n_slots
    nb = n_slots // chunk
    rot = float(model.rot)
    npd = jnp.asarray(model.np_d)
    tb = tmid.reshape(nb, chunk)
    endph = jnp.exp(-1j * rot * npd * T).astype(cdt)

    def heff_rot(u, v, t, e):
        H = heff(u, v, e)
        if rot:
            ph = jnp.exp(1j * rot * npd * t).astype(cdt)
            H = ph[:, None] * (H - rot * jnp.diag(npd).astype(cdt)) * jnp.conj(ph)[None, :]
        return H

    def U_of(A, Ad, e):
        Ab, Adb = A.reshape(nb, chunk, 2), Ad.reshape(nb, chunk, 2)

        @jax.checkpoint
        def blk(xx):
            a, ad, tt = xx
            H = jax.vmap(lambda u, v, t: heff_rot(u, v, t, e))(a, ad, tt)
            E = expm_taylor((-1j * dt / 2.0**6) * H, 6, 12)
            return prod_tree(E[None])[0]

        Ub = jax.lax.map(blk, (Ab, Adb, tb))
        U = prod_tree(Ub[None])[0]
        return endph[:, None] * U if rot else U

    def loss(coef):
        A, Ad = amp_fn(coef, Bw, dBw, T, tmid)
        A, Ad = A.astype(cdt), Ad.astype(cdt)
        Us = {fe: U_of(A, Ad, fe).reshape(2, c, S, 2, c, S) for fe in fes}
        Fs = []
        for fe, v in envs:
            blk = Us[fe][:, :, v, :, :K, v].reshape(2 * c, 2 * K)
            Fs.append(jnp.abs(jnp.sum(jnp.conj(tgt) * blk)) / (2 * K))
        return 1.0 - jnp.mean(jnp.stack(Fs))

    return jax.jit(jax.value_and_grad(loss)), jax.jit(loss)
