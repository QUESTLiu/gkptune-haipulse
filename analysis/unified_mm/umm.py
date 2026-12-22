"""Unified multi-mode compiler (Task B): one net for CD, CR (later CS) on multi-ion traps.

Gate views of the batched multi-mode effective model (analysis/multimode_fno/effmm_jax.MMSim).
The target-mode table (build_table_mm.py) is a fit of the all-order Floquet model for the two
tones +-omega_L with GENERAL complex amplitudes (A_+, A_-) in the lab Stark-compensation frame.
So the same table serves:
  CR  two real tones (Phase B CR layout), cap map h u / sqrt(1 + u^2) per tone
  CD  balanced tones A_+ = z, A_- = -conj(z) (Phase B CDbig layout), z = h w / sqrt(1 + |w|^2),
      w = u_0 + i u_1. Balanced: the Stark-compensation rate sum_k |A_k|^2 / (k omega_L) and the
      spectator mismatch term (|A_+|^2 - |A_-|^2) are both exactly 0, so the comp frame = the
      plain frame used by the full-model CD scorer (fullmm, comp=False).
CS needs tones +-2 omega_L: a new table (not built yet).

Net inputs per time point: Phase B time features (t, sin/cos pi k t, k 1..4), scaled gate
parameter, log T_frac, told eta_p / 0.05, told delta / delta0 (13) + trap features constant in
time (49, train_mm.trap_feats, includes the gate one-hot CR / CD / CS). Gate parameter scaling
per gate (X_RANGE): CR theta 0.1-0.5 (as Phase B / CR_mm_v1, so CR inputs are unchanged), CD x
0.05-1.3 (the final CD range incl. big CD, fixed now so later versions keep the same scaling).

uni_v4: told Omega / Omega_0 = s_om is a REAL input. A point P with
5 columns [x, T_frac, s_eta, s_delta, s_om] gets one more feature channel (s_om - 1) / 0.15, the
LAST channel (63 inputs; a 4-column P gives the old 62). The simulator drives the ion with
s_om x (net output) (drive_view); nothing divides the pulse by s_om. Cap: the net's output map is
unchanged (command per tone <= 1.7, the old cap), and the physical Rabi frequency per tone is
limited to 1.7 as well (hard limiter in the simulator + a penalty in the loss). So the physical
drive is <= 1.7 * min(1, s_om): a weak Omega cannot be made up beyond the command range, a strong
Omega must be met with a smaller command (the effective-model table is only valid up to R 0.9).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / "analysis/multimode_fno", ROOT / "analysis/effective_model", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import trap as TR  # noqa: E402

GATES = ("CR", "CD", "CS")
X_RANGE = {"CR": (0.10, 0.50), "CD": (0.05, 1.30), "CS": (0.05, 1.00)}
T_NATIVE = {"CR": 300.0, "CD": 100.0, "CS": 1300.0}
T_RANGE = (0.70, 2.00)
# T input scaling per gate (log T_frac mapped to [-1, 1] over this range). CR, CD: the trained
# 0.7-2x. CS: the T_best band (r 0.05-0.5, eta_p 0.85-1.15 x 0.05, x [0.8, 1.2]) ~ 0.016-0.44x.
T_FEAT = {"CR": (0.70, 2.00), "CD": (0.70, 2.00), "CS": (0.012, 0.45)}


class Band:
    """T band around T_best per point: T_best = shortest T at which the formula
    pulse (multi-mode linear solve, + ~2 % calibration) still fits under the cap Omega_k <= 1.7
    (tbest.py: for CD and CS F >= 0.99 holds down to that cap limit, so T_best is the cap limit).
    The linear-solve peak scales as 1 / T, so T_best = T_ref * peak(T_ref) * margin / cap,
    computed per point (depends on x and on the trap: eta_p, spectators). Sampled T_frac =
    T_best * [lo, hi] (log-uniform; corners at the ends)."""

    def __init__(self, lo=0.8, hi=1.2, cal_margin=1.03, cap=1.7, floor_us=10.0):
        self.lo, self.hi, self.m, self.cap = float(lo), float(hi), float(cal_margin), float(cap)
        # T floor: the effective model is valid (|F_eff - F_full| <~ 1e-3) only for T >~ 10 us
        # (cd_full_check.py T scan: up to 4e-2 below 3 us, 5e-3 at 3-8 us, <= 1e-3 above 10 us)
        self.floor_us = float(floor_us)

    def tbest(self, gate, x, traps, s_om=None):
        sys.path.insert(0, str(ROOT / "src"))
        from qctrl.compiler.api import amps_np
        from qctrl.compiler.basis import Basis
        from qctrl.compiler.linear import solve_cd, solve_cs

        basis = Basis(24)
        out = []
        for xx, tr in zip(np.atleast_1d(x), traps, strict=True):
            T = T_NATIVE[gate]
            if gate == "CS":
                c = solve_cs(basis, T, tr, float(xx))
            else:
                c = solve_cd(basis, T, tr.eta_p, tr.delta, float(xx), tr.det_s() if tr.spec else ())
            _, A, _ = amps_np(gate, c, T, 400, tr.delta, 0.85, basis)
            out.append(T * 2 * np.abs(A).max() * self.m / self.cap / T_NATIVE[gate])
        out = np.array(out)
        if s_om is not None:  # physical drive limit 1.7 min(1, s_om) (command range fixed)
            out = out / np.minimum(1.0, np.asarray(s_om, float))
        return out

    def sample_wide(self, rng, gate, x, traps, corner=None, s_om=None, lo_f=0.85, hi=2.0,
                    band_share=0.0, band_hi=1.2):  # fmt: skip
        """uni_v5 wide T: T_frac log-uniform in [max(lo_f T_best, floor), hi] (hi in units of the
        native T); a share band_share in the old band [lo_f, band_hi] x T_best; corners at the
        two ends of the wide range."""
        t = self.tbest(gate, x, traps, s_om)
        lo = np.maximum(t * lo_f, self.floor_us / T_NATIVE[gate])
        hi_a = np.maximum(np.full(np.shape(x), float(hi)), lo)
        u = rng.random(np.shape(x))
        wide = np.exp(np.log(lo) + u * (np.log(hi_a) - np.log(lo)))
        bh = np.minimum(np.maximum(t * band_hi, lo), hi_a)
        bnd = np.exp(np.log(lo) + rng.random(np.shape(x)) * (np.log(bh) - np.log(lo)))
        f = np.where(rng.random(np.shape(x)) < band_share, bnd, wide)
        if corner is not None:
            f = np.where(corner, np.where(rng.random(np.shape(x)) < 0.5, lo, hi_a), f)
        return f

    def sample(self, rng, gate, x, traps, corner=None, s_om=None):
        t = self.tbest(gate, x, traps, s_om)
        f = np.exp(rng.uniform(np.log(self.lo), np.log(self.hi), np.shape(x)))
        if corner is not None:
            f = np.where(corner, np.where(rng.random(np.shape(x)) < 0.5, self.lo, self.hi), f)
        return np.maximum(t * f, self.floor_us / T_NATIVE[gate])


ETA_PCT, DEL_PCT, OM_PCT = 0.15, 0.05, 0.15
C_TRAP = 5 + 1 + 25 + 15 + 3


def trap_feats(traps, gate):
    out = np.zeros((len(traps), C_TRAP))
    for b, tr in enumerate(traps):
        f = tr.features()
        nu = np.where(f["present"] > 0, f["nu"] - tr.nu_p / TR.TWO_PI, 0.0)
        g = np.zeros(3)
        g[GATES.index(gate)] = 1
        out[b] = np.concatenate(
            [
                nu,
                [tr.nu_p / TR.TWO_PI - 2.1],
                (f["eta"] / TR.ETA0).ravel(),
                f["ion_mask"],
                f["mode_mask"],
                f["present"],
                g,
            ]
        )
    return out


def set_t_feat(over):
    """Override T input ranges, e.g. {"CD": (0.09, 0.6)} (stored in the checkpoint cfg)."""
    for g, v in (over or {}).items():
        T_FEAT[g] = tuple(float(q) for q in v)


def point_feats(P, N, gate):
    T_RANGE = T_FEAT[gate]  # noqa: N806
    """P (B, 4) [x, T_frac, s_eta, s_delta] -> (B, N, 13) (= train_eff.features with the
    per-gate x range)."""
    P = np.asarray(P, float)
    t = (np.arange(N) + 0.5) / N
    k = np.arange(1, 5)
    tf = np.concatenate(
        [t[:, None], np.sin(np.pi * np.outer(t, k)), np.cos(np.pi * np.outer(t, k))], 1
    )
    lo, hi = X_RANGE[gate]
    sc = np.stack(
        [
            2 * (P[:, 0] - lo) / (hi - lo) - 1,
            2 * (np.log(P[:, 1]) - np.log(T_RANGE[0])) / np.log(T_RANGE[1] / T_RANGE[0]) - 1,
            (P[:, 2] - 1) / ETA_PCT,
            (P[:, 3] - 1) / DEL_PCT,
        ],
        1,
    )
    B = len(P)
    return np.concatenate(
        [np.broadcast_to(tf, (B, N, tf.shape[1])), np.broadcast_to(sc[:, None, :], (B, N, 4))], -1
    )


def features(P, traps, N, gate):
    """(B, N, 62) for a 4-column P; (B, N, 63) with the told-Omega channel last for 5 columns."""
    P = np.asarray(P, float)
    base = point_feats(P[:, :4], N, gate)
    tf = trap_feats(traps, gate)
    parts = [base, np.broadcast_to(tf[:, None, :], (len(P), N, C_TRAP))]
    if P.shape[1] > 4:
        om = (P[:, 4] - 1) / OM_PCT
        parts.append(np.broadcast_to(om[:, None, None], (len(P), N, 1)))
    return np.concatenate(parts, -1).astype(np.float64)


def P_of(x, tfrac, traps, s_om=None):
    cols = [
        np.asarray(x, float),
        np.asarray(tfrac, float),
        [t.eta_p / TR.ETA0 for t in traps],
        [t.delta / TR.DELTA0 for t in traps],
    ]
    if s_om is not None:
        cols.append(np.broadcast_to(np.asarray(s_om, float), (len(traps),)))
    return np.stack(cols, 1)


def widen_lift(params, n_new=1):
    """Append n_new ZERO input columns to the lift conv (warm start with new input channels:
    the output is unchanged for any value of the new inputs)."""
    import jax.numpy as jnp

    w = params["lift"]["w"]
    out = dict(params)
    out["lift"] = dict(
        params["lift"], w=jnp.concatenate([w, jnp.zeros((w.shape[0], n_new), w.dtype)], 1)
    )
    return out


def _limit(A, h):
    """Per-tone hard limiter |A_k| <= h (identity below h; safe gradient at A = 0)."""
    import jax.numpy as jnp

    r2 = jnp.real(A * jnp.conj(A))
    big = r2 > h * h
    r = jnp.sqrt(jnp.where(big, r2, h * h))
    return A * jnp.where(big, h / r, 1.0)


def cmd_amps(sim, coef, T, trap):
    """Command tone amplitudes (B, N, 2) = the net's pulse before the drive scale."""
    if type(sim).__name__ == "CSSim":
        return sim.pulse(coef, T, trap["delta"])[0]
    return sim.pulse(coef, T)[0]


def drive_view(sim, s_om):
    """Shallow copy of a simulator whose ion feels the drive s_om x command (told Omega / Omega_0,
    (B,)), then the per-tone physical limit |A_k| <= sim.h (cap 1.7 rad/us per tone). At s_om = 1
    the command is below h (cap map), so the view is exactly the old simulator."""
    import jax

    v = copy.copy(sim)
    orig = sim.pulse

    def pulse(*args):
        out = orig(*args)
        A, Ad = out[0], out[1]
        s = s_om[:, None, None]

        def phys(q):
            return _limit(s * q, sim.h)

        A2, Ad2 = jax.jvp(phys, (A,), (Ad,))
        return (A2, Ad2) + tuple(out[2:])

    v.pulse = pulse
    return v


def cd_cap(u, h):
    """u (..., 2) real -> balanced tones (A_+, A_-) = (z, -conj z)."""
    import jax.numpy as jnp

    w = u[..., 0] + 1j * u[..., 1]
    z = h * w / jnp.sqrt(1.0 + jnp.real(w * jnp.conj(w)))
    return jnp.stack([z, -jnp.conj(z)], -1)


def cd_cap_np(u, h):
    u = np.asarray(u, float)
    w = u[..., 0] + 1j * u[..., 1]
    z = h * w / np.sqrt(1 + np.abs(w) ** 2)
    return np.stack([z, -np.conj(z)], -1)


def cd_inv_cap_np(z, h, clip=0.97):
    """z (...) complex -> w (..., 2) real with h w / sqrt(1 + |w|^2) = z (|z| clipped)."""
    r = np.minimum(np.abs(z), clip * h) / h
    ph = np.where(np.abs(z) > 0, z / np.maximum(np.abs(z), 1e-300), 0)
    w = ph * r / np.sqrt(1 - r**2)
    return np.stack([w.real, w.imag], -1)


def gate_view(base, gate):
    """Shallow copy of an effmm_jax.MMSim (shares the table arrays) acting as `gate`."""
    import jax

    v = copy.copy(base)
    v.gate = gate
    if gate == "CR":
        return v
    if gate != "CD":
        raise NotImplementedError(f"{gate}: use cssim.CSSim for CS")

    def pulse(coef, T):
        u = jax.numpy.einsum("nj,bjc->bnc", v.Bw, coef)
        ud = jax.numpy.einsum("nj,bjc->bnc", v.dBw, coef) / T[:, None, None]
        return jax.jvp(lambda q: cd_cap(q, v.h), (u,), (ud,))

    def target(x, T, delta):
        """(B, 2, c, K) CD target exp(sigma_x x (a^dag - a)) in the frame exp(-i delta T n)."""
        from scipy.linalg import expm

        c = v.c
        a = np.diag(np.sqrt(np.arange(1, c)), 1)
        cols = np.asarray(v.cols)
        out = []
        for xx, Tt, dl in zip(
            np.atleast_1d(x), np.atleast_1d(T), np.atleast_1d(delta), strict=True
        ):
            D = expm(xx * (a.T - a))
            Dh = D.conj().T
            Ut = 0.5 * np.block([[D + Dh, D - Dh], [D - Dh, D + Dh]])
            Ut = np.exp(-1j * dl * Tt * v.nn)[:, None] * Ut
            out.append(np.stack([Ut[i[:, None], i[cols[s]][None, :]] for s, i in enumerate(v.idx)]))
        return np.array(out)

    v.pulse = pulse
    v.target = target
    return v


def u_cont(gate, coef, T, h, kb=24):
    """Continuous tone amplitudes A(t) (n, 2) of a coefficient set (for the full-model judge)."""
    import effsim

    basis = effsim.Basis(kb)
    uf = basis.u_of_t(coef, T)
    if gate == "CR":
        return lambda t: effsim.cap_map_np("CR", uf(t), h)
    return lambda t: cd_cap_np(uf(t), h)


def split_heads(params, gates, n_blocks=0):
    """Shared trunk (lift + first blocks) + one head per gate = the last n_blocks FNO blocks +
    (proj1, proj2); every head is a copy of the given net's, so each gate's output is unchanged
    at step 0."""
    import jax

    nb = len(params["blocks"])
    head = {k: params[k] for k in ("proj1", "proj2")}
    head["hblocks"] = list(params["blocks"][nb - n_blocks :]) if n_blocks else []
    out = {k: v for k, v in params.items() if k not in ("proj1", "proj2", "blocks")}
    out["blocks"] = list(params["blocks"][: nb - n_blocks])
    out["heads"] = {g: jax.tree_util.tree_map(lambda x: x, head) for g in gates}
    return out


def gate_params(params, gate):
    """Plain fno_jax params for one gate (identity if the net has no per-gate heads)."""
    if "heads" not in params:
        return params
    h = params["heads"][gate]
    p = {k: v for k, v in params.items() if k not in ("heads", "blocks")}
    p["blocks"] = list(params["blocks"]) + list(h["hblocks"])
    p["proj1"], p["proj2"] = h["proj1"], h["proj2"]
    return p
