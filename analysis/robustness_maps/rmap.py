"""Shared physics of the robustness maps (closed, told hw + hidden hardware error).

A pulse is made for the TOLD hardware (s_eta, s_omega, s_delta). The truth differs:
  true drive = told drive * (1 + e_drive),   drive = s_eta^k s_omega (k = 2 for CS, else 1)
  true delta = told delta * (1 + e_delta)
(docs/physics.md: hardware errors scale the drive, delta scales H_d.) A hidden eta error
e_eta gives e_drive = (1 + e_eta)^k - 1, a hidden Omega error e_drive = e_Omega.

Two frames (same unitary, two targets):
  true frame  target exp(-i delta_true T n) U_gate  (the pulse's own error; the leftover mode
              turn (delta_true - delta_told) T is assumed known, e.g. tracked afterwards)
  told frame  target exp(-i delta_told T n) U_gate  (software tracks the told delta: the lab
              situation when the delta error is not known)

Scorer: float64 (inside jax.enable_x64), accurate expm, sigma_x-block solver for CD / CS,
full solver for CR, trace F on qubit x {n < K} and on {n < 4}. Optimiser (refine and GRAPE,
robust or not): float32 L-BFGS on -mean F over an error ensemble (true frame), pulse
= H amp_T tanh(z), H = 2 (same box as the nets and the reference GRAPE).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from qctrl.physics import build_target, subspace_target, trace_fidelity  # noqa: E402
from qctrl.physics.block_propagate import make_block_solver  # noqa: E402
from qctrl.physics.propagate import propagate  # noqa: E402
from scripts.train_fno_end2end_lindblad import _target_kwargs  # noqa: E402
from scripts.train_fno_t_cond_v2 import GATE_T_REF, _build_env_ham, nominal_eta  # noqa: E402

H, AMP_CAP, K_LOW = 2.0, 200.0, 4
DRIVE_EXP = {"CD": 1, "CR": 1, "CS": 2}
# physics gate, optimisation cutoff, score cutoff, check cutoff, K
SPEC = {
    "CD": dict(g="CD", c_opt=60, c=60, c_chk=80, K=15),  # c20 not converged for CD (NOTE)
    "CDbig": dict(g="CD", c_opt=80, c=80, c_chk=100, K=45),
    "CR": dict(g="CR", c_opt=20, c=20, c_chk=30, K=15),
    "CS": dict(g="CS", c_opt=60, c=60, c_chk=80, K=15),
}
# robust GRAPE ensemble: relative drive x relative delta (true frame), objective = mean F
ROBUST_ENS = [(1.0 + e, 1.0 + d) for e in (-0.02, 0.0, 0.02) for d in (-0.005, 0.0, 0.005)]


def told_drive(g, p):
    return p["s_eta"] ** DRIVE_EXP[g] * p["s_omega"]


def amp_T(g, T_frac, c=20):
    _, cfg, *_ = _build_env_ham(g, GATE_T_REF[g] * T_frac, c, nominal_eta())
    return min(float(cfg.amp_bound), AMP_CAP)


class MapScorer:
    """F(pulse, e_drive[], e_delta[]) in float64 for one gate / point / cutoff."""

    def __init__(self, g, p, c, K):
        self.g, self.c, self.K = g, int(c), int(K)
        self.T = GATE_T_REF[g] * p["T_frac"]
        self.drive0, self.delta0s = told_drive(g, p), float(p["s_delta"])
        with jax.enable_x64(True):
            _, cfg, Hd, H1, H2, dt = _build_env_ham(g, self.T, self.c, nominal_eta())
            for a in (Hd, H1, H2):
                if a.dtype != jnp.complex128:
                    raise TypeError(f"MapScorer: H is {a.dtype}")
            self.dt = float(dt)
            Ut = build_target(
                cfg.target_name,
                cutoff=self.c,
                dtype=jnp.complex128,
                **_target_kwargs(cfg.target_name, p["x"], 0.0),
            )
            tK, tL = subspace_target(Ut, self.c, self.K), subspace_target(Ut, self.c, K_LOW)
            w = float(cfg.delta_rad_per_us) * self.T
            nn = jnp.concatenate([jnp.arange(self.c)] * 2).astype(jnp.float64)
            made = make_block_solver(Hd, H1, H2, self.c) if g in ("CD", "CS") else None
            solve = made[0] if made is not None else None

            def U_of(pulse, drive, drift):
                if solve is not None:
                    return solve(pulse, dt, drive, drift)
                return propagate(drift * Hd, drive * H1, drive * H2, pulse, dt)

            def one(pulse, drive, drift, s_frame_told):
                U = U_of(pulse, drive, drift)
                ph_t = jnp.exp(-1j * w * drift * nn)[:, None]
                ph_o = jnp.exp(-1j * w * s_frame_told * nn)[:, None]
                return jnp.stack(
                    [
                        trace_fidelity(U, ph_t * tK),  # true frame, n < K
                        trace_fidelity(U, ph_t * tL),  # true frame, n < 4
                        trace_fidelity(U, ph_o * tK),  # told frame, n < K
                        trace_fidelity(U, ph_o * tL),
                    ]
                )

            @jax.jit
            def many(pulse, drives, drifts, s_told):
                # lax.map, not vmap: under vmap the expm's lax.cond squarings all run
                return jax.lax.map(
                    lambda dd: one(pulse, dd[0], dd[1], s_told), jnp.stack([drives, drifts], 1)
                )

            self._many = many

    def __call__(self, pulse, e_drive, e_delta):
        """(n, 4) float64: F true frame K, K_low, told frame K, K_low."""
        e_drive = np.asarray(e_drive, np.float64)
        e_delta = np.asarray(e_delta, np.float64)
        with jax.enable_x64(True):
            out = self._many(
                jnp.asarray(pulse, jnp.float64),
                jnp.asarray(self.drive0 * (1.0 + e_drive)),
                jnp.asarray(self.delta0s * (1.0 + e_delta)),
                jnp.float64(self.delta0s),
            )
        if out.dtype != jnp.float64:
            raise TypeError(f"MapScorer: {out.dtype}")
        out = np.asarray(out)
        if out.max() > 1.0 + 1e-10:
            raise ValueError(f"MapScorer: F {out.max()} > 1")
        return out


class Optimiser:
    """float32 L-BFGS on -mean_k F(pulse; drive0 r_k, delta0 q_k) (true frame), n < K.

    run(u0, ens, n_steps) -> list of physical pulses after each step (index 0 = start)."""

    def __init__(self, g, p, c, K, record_every=1):
        self.g, self.c, self.K = g, int(c), int(K)
        self.T = GATE_T_REF[g] * p["T_frac"]
        self.drive0, self.delta0s = told_drive(g, p), float(p["s_delta"])
        _, cfg, Hd, H1, H2, dt = _build_env_ham(g, self.T, self.c, nominal_eta())
        self.amp = min(float(cfg.amp_bound), AMP_CAP)
        Hd, H1, H2 = (jnp.asarray(np.asarray(h), jnp.complex64) for h in (Hd, H1, H2))
        dt = jnp.float32(dt)
        Ut = build_target(
            cfg.target_name,
            cutoff=self.c,
            dtype=jnp.complex64,
            **_target_kwargs(cfg.target_name, p["x"], 0.0),
        )
        tK = subspace_target(Ut, self.c, self.K)
        w = float(cfg.delta_rad_per_us) * self.T
        nn = jnp.concatenate([jnp.arange(self.c)] * 2).astype(jnp.float32)
        made = make_block_solver(Hd, H1, H2, self.c) if g in ("CD", "CS") else None
        solve = made[0] if made is not None else None
        amp = jnp.float32(self.amp)

        def U_of(pulse, drive, drift):
            if solve is not None:
                return solve(pulse, dt, drive, drift)
            return propagate(drift * Hd, drive * H1, drive * H2, pulse, dt)

        def loss(z, drives, drifts):
            pulse = H * amp * jnp.tanh(z)

            def f(dr, df):
                ph = jnp.exp(-1j * w * df * nn).astype(jnp.complex64)[:, None]
                return trace_fidelity(U_of(pulse, dr, df), ph * tK)

            # lax.map, not vmap (see MapScorer)
            return -jnp.mean(
                jax.lax.map(lambda dd: f(dd[0], dd[1]), jnp.stack([drives, drifts], 1))
            )

        opt = optax.lbfgs()
        vg = optax.value_and_grad_from_state(loss)
        self._loss = jax.jit(loss)

        def make_run(n_steps):
            @jax.jit
            def run(z0, drives, drifts):
                kw = dict(drives=drives, drifts=drifts)

                def step(carry, _):
                    z, st = carry
                    v, gr = vg(z, state=st, **kw)
                    up, st = opt.update(gr, st, z, value=v, grad=gr, value_fn=loss, **kw)
                    zn = optax.apply_updates(z, up)
                    return (zn, st), (zn, v)

                (_, _), (zs, vs) = jax.lax.scan(step, (z0, opt.init(z0)), None, length=n_steps)
                return jnp.concatenate([z0[None], zs]), vs

            return run

        self._make_run, self._runs = make_run, {}

    def z_of(self, u):
        return jnp.arctanh(jnp.clip(jnp.asarray(u / (H * self.amp), jnp.float32), -0.9999, 0.9999))

    def u_of(self, z):
        return np.asarray(H * self.amp * np.tanh(np.asarray(z, np.float64)), np.float64)

    def ens_arrays(self, ens):
        r = jnp.asarray([self.drive0 * a for a, _ in ens], jnp.float32)
        q = jnp.asarray([self.delta0s * b for _, b in ens], jnp.float32)
        return r, q

    def run(self, u0, ens, n_steps):
        """(zs (n_steps+1, n, 2) as physical pulses, loss per step)."""
        if n_steps not in self._runs:
            self._runs[n_steps] = self._make_run(n_steps)
        r, q = self.ens_arrays(ens)
        zs, vs = jax.block_until_ready(self._runs[n_steps](self.z_of(u0), r, q))
        return np.asarray(zs), np.asarray(vs)

    def mean_F(self, u, ens):
        r, q = self.ens_arrays(ens)
        return -float(self._loss(self.z_of(u), r, q))


def drive_err_of_eta(e_eta, g):
    return (1.0 + np.asarray(e_eta)) ** DRIVE_EXP[g] - 1.0


def width(e, F, thr):
    """Contiguous error interval around 0 with F >= thr, edges by linear interpolation.
    (lo, hi) in the units of e; (nan, nan) if F(0) < thr; an edge at the grid end is
    returned as the grid end (open)."""
    e, F = np.asarray(e, np.float64), np.asarray(F, np.float64)
    o = np.argsort(e)
    e, F = e[o], F[o]
    i0 = int(np.argmin(np.abs(e)))
    if F[i0] < thr:
        return float("nan"), float("nan")
    hi, lo = e[-1], e[0]
    for i in range(i0, len(e) - 1):
        if F[i + 1] < thr:
            hi = e[i] + (e[i + 1] - e[i]) * (F[i] - thr) / (F[i] - F[i + 1])
            break
    for i in range(i0, 0, -1):
        if F[i - 1] < thr:
            lo = e[i] - (e[i] - e[i - 1]) * (F[i] - thr) / (F[i] - F[i - 1])
            break
    return float(lo), float(hi)
