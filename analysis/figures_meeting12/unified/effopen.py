"""Open (noisy) version of the effective N x M model (compiler EffModel), for fig 3.

Same per-slot Hamiltonian as qctrl.compiler.effmodel.jax_loss (copied: target mode all orders, far
spectators to second order, spectators in the ground state = input e 0), plus noise on the target
mode and the spin, as engine/lindblad_propagator.propagate_lindblad_inputs (same conventions):
  motional dephasing gamma (Hz): coherence |n><m| decays as exp(-2 pi gamma (n - m)^2 t)
  heating n_dot (quanta / s): jumps sqrt(n_dot) a and sqrt(n_dot) a^dag (first-order step per slot)
  spin T2 (us): qubit coherences decay as exp(-t / T2)
Trotter per slot: unitary, dephasing, heating. Channel on the scored inputs qubit x {n < K};
F = sqrt(|sum conj(U_t[a, i]) L[a, b, i, j] U_t[b, j]|) / 2K (trace F; = closed F_gs with no noise).
Noise on the spectator modes is NOT modelled. Only traps without near spectators (S = 1).
CS: the slot unitaries are in the frame rotating with delta n_p (as jax_loss); the noise channels
commute with that frame.
"""

from __future__ import annotations

import numpy as np

ETH = dict(gamma_hz=9.7, heat_per_s=10.0, t2_us=1700.0)


def noise_vec(k=1.0, eth=ETH):
    """(gamma_ang rad/us, heating rate per us, 1 / T2 per us) scaled by k."""
    return np.array(
        [2 * np.pi * eth["gamma_hz"] * 1e-6 * k, eth["heat_per_s"] * 1e-6 * k, k / eth["t2_us"]]
    )


def open_loss(model, T, param, amp_fn, n_slots=200, dtype="complex64", chunk=25, remat_step=False):
    """loss(coef, nz) = 1 - F_open, nz = noise_vec(k). jit-able, differentiable in coef.
    remat_step: also recompute each slot in the backward pass (less memory, for big cutoffs)."""
    import jax
    import jax.numpy as jnp

    from qctrl.compiler.basis import Basis
    from qctrl.compiler.jaxutil import expm_taylor

    if model.S != 1:
        raise ValueError("open model: traps with near spectators are not supported")
    ar = model.arrays()
    cdt = jnp.complex128 if dtype == "complex128" else jnp.complex64
    rdt = jnp.float64 if dtype == "complex128" else jnp.float32
    c, d = ar["c"], ar["d"]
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
    npow = jnp.arange(-nmax, nmax + 1)
    e = 0

    def pw(z):
        return jnp.where(npow >= 0, z ** jnp.abs(npow), jnp.conj(z) ** jnp.abs(npow))

    def h2c(A, Ad):
        Hh = H0 + jnp.einsum("k,kij->ij", A, Sop)
        Hh = Hh + jnp.conj(jnp.einsum("k,kij->ij", A, Sop)).T
        Hh = Hh + jnp.einsum("k,l,klij->ij", jnp.conj(A), A, Gop)
        p = jnp.real(A[0] * jnp.conj(A[0]))
        q = jnp.real(A[1] * jnp.conj(A[1]))
        if balanced:
            p = q = 0.5 * (p + q)
            w = (p**mi).astype(cdt)
        else:
            w = (p**mi * q**mj).astype(cdt)
        Lm = jnp.where(alj, pw(A[0])[Ui] * pw(A[1])[Vi], 0.0)
        Hh = Hh + Lm * jnp.einsum("n,nij->ij", w, C)
        Hh = Hh + jnp.einsum("k,m,kmij->ij", Ad, jnp.conj(A), D1)
        Hh = Hh + jnp.einsum("k,m,kmij->ij", jnp.conj(Ad), A, D2)
        return Hh

    def heff(A, Ad):
        sc = scale[e].astype(cdt)
        Hh = h2c(sc[0] * A, sc[0] * Ad)  # S = 1
        Hh = Hh + jnp.diag(Enear)
        lin = Dfar[e].astype(cdt) * jnp.einsum("j,jab->ab", A, Xn)
        Hh = Hh + lin + jnp.conj(lin).T
        Hh = Hh + jnp.einsum("k,l,klij->ij", jnp.conj(A), A, Gq[e])
        return 0.5 * (Hh + jnp.conj(Hh).T)

    basis = Basis(24)
    xs = (np.arange(n_slots) + 0.5) / n_slots
    Bw, dBw = (jnp.asarray(m) for m in basis.mats(xs))
    tmid = jnp.asarray(xs * T)
    dt = T / n_slots
    K = model.K
    tgt = jnp.asarray(model.target_cols(param, T), cdt)  # (d, 2K)
    rot = float(model.rot)
    npd = jnp.asarray(model.np_d)
    endph = jnp.exp(-1j * rot * npd * T).astype(cdt)
    if n_slots % chunk:
        chunk = n_slots
    nb = n_slots // chunk
    # inputs |q, n>, n < K: joint index q c + n (S = 1)
    idx = np.r_[np.arange(K), c + np.arange(K)]
    m = 2 * K
    E0 = np.eye(d)[:, idx]
    L0 = jnp.asarray(np.einsum("ai,bj->abij", E0, E0), cdt)
    nn = np.tile(np.arange(c), 2).astype(float)
    qq = np.repeat([0, 1], c)
    dn2 = jnp.asarray((nn[:, None] - nn[None, :]) ** 2, rdt)
    dq = jnp.asarray((qq[:, None] != qq[None, :]).astype(float), rdt)
    s = np.sqrt(np.arange(1, c, dtype=float))
    ss = jnp.asarray(s[:, None] * s[None, :], cdt)
    nv = np.arange(c, dtype=float)
    kd = nv + np.where(nv < c - 1, nv + 1, 0.0)
    kd = np.concatenate([kd, kd])
    anti = jnp.asarray(kd[:, None] + kd[None, :], cdt)

    def heat(Lc, rate):
        L6 = Lc.reshape(2, c, 2, c, m, m)
        low = (
            jnp.zeros_like(L6)
            .at[:, : c - 1, :, : c - 1]
            .set(ss[None, :, None, :, None, None] * L6[:, 1:, :, 1:])
        )
        up = (
            jnp.zeros_like(L6)
            .at[:, 1:, :, 1:]
            .set(ss[None, :, None, :, None, None] * L6[:, : c - 1, :, : c - 1])
        )
        return Lc + rate * ((low + up).reshape(Lc.shape) - 0.5 * anti[:, :, None, None] * Lc)

    def heff_rot(u, v, t):
        Hh = heff(u, v)
        if rot:
            ph = jnp.exp(1j * rot * npd * t).astype(cdt)
            Hh = ph[:, None] * (Hh - rot * jnp.diag(npd).astype(cdt)) * jnp.conj(ph)[None, :]
        return Hh

    def loss(coef, nz):
        A, Ad = amp_fn(coef, Bw, dBw, T, tmid)
        A, Ad = A.astype(cdt), Ad.astype(cdt)
        Dm = jnp.exp(-nz[0] * dn2 * dt - nz[2] * dq * dt).astype(cdt)
        rate = (nz[1] * dt).astype(cdt)
        Ab, Adb, tb = A.reshape(nb, chunk, 2), Ad.reshape(nb, chunk, 2), tmid.reshape(nb, chunk)

        @jax.checkpoint
        def blk(Lc, xx):
            a, ad, tt = xx
            Hs = jax.vmap(heff_rot)(a, ad, tt)
            Us = expm_taylor((-1j * dt / 2.0**6) * Hs, 6, 12)

            def one(Lk, U):
                Lk = jnp.einsum("ac,cdij,bd->abij", U, Lk, jnp.conj(U)) * Dm[:, :, None, None]
                return heat(Lk, rate), None

            if remat_step:
                one = jax.checkpoint(one)

            Lc, _ = jax.lax.scan(one, Lc, Us)
            return Lc, None

        Lf, _ = jax.lax.scan(blk, L0, (Ab, Adb, tb))
        if rot:
            Lf = endph[:, None, None, None] * Lf * jnp.conj(endph)[None, :, None, None]
        ov = jnp.einsum("ai,abij,bj->", jnp.conj(tgt), Lf, tgt)
        return 1.0 - jnp.sqrt(jnp.abs(ov)) / (2 * K)

    return loss


def lbfgs(loss1, c0, iters, snaps=()):
    """optax L-BFGS (zoom line search) on loss1(coef); best iterate; snapshots (coef, time, F)."""
    import time

    import jax
    import jax.numpy as jnp
    import optax

    opt = optax.lbfgs()
    vag = optax.value_and_grad_from_state(loss1)

    @jax.jit
    def step(p, st):
        v, g = vag(p, state=st)
        up, st = opt.update(g, st, p, value=v, grad=g, value_fn=loss1)
        return optax.apply_updates(p, up), st, v

    p = jnp.asarray(c0, jnp.float32)
    st = opt.init(p)
    jax.block_until_ready(step(p, st))  # compile (not timed)
    best, bestp, out, hist = np.inf, p, {}, []
    t0 = time.perf_counter()
    for i in range(iters + 1):
        if i == iters:
            v = float(jax.jit(loss1)(p))
        else:
            pn, st, v = step(p, st)
            v = float(v)
        if np.isfinite(v) and v < best:
            best, bestp = v, p
        hist.append((i, time.perf_counter() - t0, 1 - best))
        if i in snaps:
            out[i] = (np.asarray(bestp, float), time.perf_counter() - t0, 1 - best)
        if i == iters:
            break
        p = pn
    return np.asarray(bestp, float), 1 - best, out, hist
