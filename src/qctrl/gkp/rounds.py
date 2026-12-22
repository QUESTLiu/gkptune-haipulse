"""Many GKP error-correction rounds: ideal (q, p) syndromes + nearest-lattice decoder,
finite-energy envelope after each round, and drift-dependent CD gate errors.

Numpy only, no pulses (independent of the FNO).  Units: GKP q, p (``[q, p] = i``), code
peaks every sqrt(pi), logical shift sqrt(pi), stabilizer 2 sqrt(pi).

One round (pure-state Monte-Carlo trajectories, columns of a cutoff x T array)
-------------------------------------------------------------------------------
1. noise: random shift q += u, p += v, u, v ~ N(0, sigma^2).
2. q syndrome (``_syndrome_step_split``):
   R(phi/2) -> modular Kraus measuring ``r q mod sqrt(pi)`` (resolution sigma_m)
   -> R(phi/2) -> back-action kick p += eps * (+-1) -> correction q -= r * s.
3. p syndrome: same, in the frame turned by a quarter turn (p -> q).
4. envelope (optional): c <- E c / ||E c||, E = exp(-Delta_E^2 n).
5. readout of the binned Pauli (ideal homodyne + nearest-lattice decision).

Envelope choice
---------------
``E_Delta = exp(-Delta^2 n)`` is the operator that maps the ideal code onto the
finite-energy code (``|mu_Delta> ~ E_Delta |mu_ideal>``, Royer/Singh/Girvin PRL 125,
260509 (2020); Tzitrin et al. PRA 101, 032315 (2020)).  The ideal modular measurement
of step 2 projects towards the *ideal* (infinite-energy) lattice and never removes
energy (step-2 finding: <n> grows ~+6 per round).  Dissipative schemes (sBs) stabilise
the finite-energy code space E_Delta (ideal code); we idealise that by applying E_Delta
once per round as a *filter*: a single Kraus operator ``K = E_Delta`` with
``K^dag K = exp(-2 Delta^2 n) <= 1``, followed by renormalisation, i.e. we keep the
"success" branch (heralded / post-selected limit).  It is not trace preserving and is
a best-case model of energy removal: sBs reaches the same fixed point only up to
O(Delta^2) and with extra noise.  E_Delta also acts like a small Gaussian shift
(Tzitrin et al.: E_Delta is a coherent Gaussian superposition of displacements; its
twirl is a Gaussian shift channel), so it adds a little logical error per round; that
cost is included.

Drift -> gate-error mapping (pulses compiled for nominal calibration)
---------------------------------------------------------------------
Each syndrome is imprinted by one sigma_x-conditional displacement (CD) of per-branch
size beta = sqrt(pi/2) in CD alpha units (= a shift of +-sqrt(pi) in q units along
the conjugate quadrature; the two branches differ by the stabilizer
2 sqrt(pi)), so a round has 2 CD gates, each of native time T_g = 100 us.  The
correction shift is done with the same drive.  With true calibration (eta, Omega, delta)
and pulses for (eta0, Omega0, delta0):

(a) drive scale ``r = (eta/eta0)^k (Omega/Omega0)``, k = 1 for the CD:
    * the CD imprints ``r q`` instead of q: the measured quantity is ``r q mod sqrt(pi)``;
    * branch back-action: the conjugate quadrature is kicked by ``+-(r-1) sqrt(pi)``
      (random sign per trajectory; the +-sqrt(pi) part is a logical Pauli tracked in
      software).  Random sign = Pauli-twirled approximation of the coherent branch
      superposition;
    * correction applied as ``-r s`` instead of ``-s`` (residual ``-(r-1) s``).
(b) detuning ``delta = delta0 (1 + e)``: the frame tracks delta0 only, so during each
    CD the mode turns by an extra ``phi = e * delta0 * T_g`` (delta0 = 2 pi x 10 kHz,
    T_g = 100 us: phi = 2 pi e).  Applied as R(phi) = exp(-i phi n) (same sign as the
    free evolution exp(-i delta T n); turns phase space clockwise), split half before
    and half after the (instantaneous) syndrome imprint, i.e. the imprint sits at mid-gate.

"Recompiled" pulses (true values known) have r = 1 and e = 0: no gate error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .ec import measure_q_modular, nearest_lattice, quarter_turn, shift_p, shift_q
from .states import SQRT_PI, binned_paulis, gkp_state

DELTA0 = 2 * np.pi * 10e3  # nominal detuning (rad/s), docs/physics.md
T_CD = 100e-6  # native CD gate time (s)


# --------------------------------------------------------------------------- drift
def drift_static(n_rounds: int, n_traj: int, dr: float = 0.0, de: float = 0.0):
    """Constant offsets: r = 1 + dr, e = de for every round and trajectory.
    Returns (r, e), each (n_rounds, n_traj)."""
    shape = (n_rounds, n_traj)
    return np.full(shape, 1.0 + dr), np.full(shape, float(de))


def drift_sine(
    n_rounds: int,
    n_traj: int,
    amp_r: float = 0.0,
    amp_e: float = 0.0,
    period: float = 40.0,
    rng: np.random.Generator | None = None,
):
    """Slow sinusoidal drift with a random phase per trajectory:
    r_n = 1 + amp_r sin(2 pi n / period + th), e_n = amp_e sin(2 pi n / period + th')."""
    rng = rng or np.random.default_rng(0)
    n = np.arange(n_rounds)[:, None]
    th_r, th_e = rng.uniform(0, 2 * np.pi, (2, 1, n_traj))
    w = 2 * np.pi / period
    return 1.0 + amp_r * np.sin(w * n + th_r), amp_e * np.sin(w * n + th_e)


def drift_random_walk(
    n_rounds: int,
    n_traj: int,
    step_r: float = 0.0,
    step_e: float = 0.0,
    rng: np.random.Generator | None = None,
):
    """Gaussian random walk from the nominal point: r_n = 1 + sum_k N(0, step_r^2), same
    for e.  After n rounds the rms offset is step * sqrt(n)."""
    rng = rng or np.random.default_rng(0)
    dr = np.cumsum(rng.normal(0.0, step_r, (n_rounds, n_traj)), axis=0)
    de = np.cumsum(rng.normal(0.0, step_e, (n_rounds, n_traj)), axis=0)
    return 1.0 + dr, de


def rotation_angle(e, delta0: float = DELTA0, t_gate: float = T_CD):
    """Extra mode turn per CD gate from a fractional detuning error e: phi = e delta0 T_g."""
    return np.asarray(e) * delta0 * t_gate


# --------------------------------------------------------------------------- pieces
def rotate(c: np.ndarray, phi) -> np.ndarray:
    """R(phi) = exp(-i phi n) per column (phi scalar or shape (T,))."""
    n = np.arange(c.shape[0])[:, None]
    return np.exp(-1j * n * np.atleast_1d(phi)[None, :]) * c


def envelope(c: np.ndarray, delta_e: float) -> np.ndarray:
    """Filter E = exp(-delta_e^2 n) and renormalize each column."""
    c = np.exp(-(delta_e**2) * np.arange(c.shape[0]))[:, None] * c
    return c / np.linalg.norm(c, axis=0)[None, :]


@dataclass
class RoundsResult:
    p_err: np.ndarray  # (R,) mean (1 - <P_bin>)/2 after each round
    p_err_se: np.ndarray
    nbar: np.ndarray  # (R,) mean photon number after each round
    tail: np.ndarray  # (R,) worst population in the top 10 Fock levels
    s_q: np.ndarray  # (R, T) q syndromes in [-sqrt(pi)/2, sqrt(pi)/2) (empty if no EC)
    s_p: np.ndarray
    min_kept: float  # worst norm kept by a truncated Kraus projection
    settings: dict = field(default_factory=dict)


def run_rounds(
    delta: float = 0.3,
    sigma: float = 0.2,
    n_rounds: int = 30,
    n_traj: int = 500,
    basis: str = "Z",
    cutoff: int = 100,
    sigma_m: float = 0.2,
    use_envelope: bool = True,
    delta_env: float | None = None,
    correct: bool = True,
    drift: tuple[np.ndarray, np.ndarray] | None = None,
    gate_errors: str = "rpkc",
    t_gate: float = T_CD,
    seed: int = 0,
    dx: float = 0.02,
) -> RoundsResult:
    """Memory experiment: prepare |0_L> (basis Z) or |+_L> (X), run ``n_rounds`` rounds,
    read the binned Pauli after each round.

    ``drift`` = (r, e) arrays of shape (n_rounds, n_traj) (see ``drift_*``); None = no
    drift.  ``gate_errors`` selects which drift effects act (fixed pulses):
    "r" readout scale r q, "k" branch kick, "c" correction scale, "p" rotation phi.
    "rpkc" (default) or "all" = all; "" = perfectly recompiled pulses (no gate error).
    """
    if gate_errors == "all":
        gate_errors = "rpkc"
    rng = np.random.default_rng(seed)
    delta_env = delta if delta_env is None else delta_env
    lab = {"Z": "0", "X": "+"}[basis]
    c = np.repeat(gkp_state(lab, delta, cutoff)[:, None], n_traj, axis=1)
    pb = binned_paulis(cutoff)[basis]
    nvec = np.arange(cutoff)
    if drift is None:
        drift = drift_static(n_rounds, n_traj)
    r_all, e_all = drift
    one = np.ones(n_traj)
    out = dict(p=[], se=[], nbar=[], tail=[], sq=[], sp=[])
    min_kept = 1.0
    for k in range(n_rounds):
        rk = r_all[k] if "r" in gate_errors else one
        rc = r_all[k] if "c" in gate_errors else one
        rkick = r_all[k] if "k" in gate_errors else None
        phi = None
        if "p" in gate_errors and np.any(e_all[k] != 0.0):
            phi = rotation_angle(e_all[k], t_gate=t_gate)
        c, sq, sp, kept = ec_round(
            c, rng, sigma, sigma_m, dx, rk, rc, phi, rkick, correct,
            delta_env if use_envelope else None,
        )  # fmt: skip
        if correct:
            out["sq"].append(sq)
            out["sp"].append(sp)
            min_kept = min(min_kept, kept)
        val = np.real(np.sum(c.conj() * (pb @ c), axis=0))
        e = 0.5 * (1.0 - val)
        out["p"].append(e.mean())
        out["se"].append(e.std(ddof=1) / math.sqrt(n_traj) if n_traj > 1 else 0.0)
        pops = np.abs(c) ** 2
        out["nbar"].append(float((nvec @ pops).mean()))
        out["tail"].append(float(pops[-10:].sum(axis=0).max()))
    return RoundsResult(
        p_err=np.array(out["p"]),
        p_err_se=np.array(out["se"]),
        nbar=np.array(out["nbar"]),
        tail=np.array(out["tail"]),
        s_q=np.array(out["sq"]),
        s_p=np.array(out["sp"]),
        min_kept=min_kept,
        settings=dict(
            delta=delta,
            sigma=sigma,
            n_rounds=n_rounds,
            n_traj=n_traj,
            basis=basis,
            cutoff=cutoff,
            sigma_m=sigma_m,
            use_envelope=use_envelope,
            delta_env=delta_env if use_envelope else None,
            correct=correct,
            gate_errors=gate_errors,
            t_gate=t_gate,
            seed=seed,
            dx=dx,
        ),
    )


def ec_round(
    c, rng, sigma, sigma_m, dx, r_read, r_corr, phi, r_kick, correct=True, delta_env=None,
    gain=1.0, sigma_rot=0.0, phi_idle=None,
):  # fmt: skip
    """One full EC round on all columns: Gaussian shift noise, q then p syndrome with
    gate errors (see ``_syndrome_step_split``), envelope filter (``delta_env`` None = off),
    renormalise.  Returns (c, s_q, s_p, min_kept); s_q, s_p are None if not ``correct``.

    Extra idle noise (defaults off, old behaviour unchanged):
    ``sigma_rot`` std of a random mode rotation exp(-i theta n) per round (Markovian
    motional dephasing, see ``noise.py``); ``phi_idle`` (scalar or (T,)) a deterministic
    extra rotation per round (frame error outside the gates).  Both act right after the
    shift noise.  ``gain``: the correction shift is ``-gain * r * s`` (gain 1 = full
    nearest-lattice correction; gain < 1 = damped correction, still nearest-lattice)."""
    n_traj = c.shape[1]
    c = shift_p(shift_q(c, rng.normal(0.0, sigma, n_traj)), rng.normal(0.0, sigma, n_traj))
    if sigma_rot > 0.0:
        c = rotate(c, rng.normal(0.0, sigma_rot, n_traj))
    if phi_idle is not None:
        c = rotate(c, np.broadcast_to(np.asarray(phi_idle, float), (n_traj,)))
    s_out, min_kept = {}, 1.0
    if correct:
        for quad in ("q", "p"):
            if quad == "p":
                c = quarter_turn(c, +1)
            c, m, kept = _syndrome_step_split(
                c, rng, sigma_m, dx, r_read, r_corr, phi, r_kick, gain
            )
            if quad == "p":
                c = quarter_turn(c, -1)
            s_out[quad] = nearest_lattice(m)[0]
            min_kept = min(min_kept, float(kept.min()))
    if delta_env is not None:
        c = envelope(c, delta_env)
    c = c / np.linalg.norm(c, axis=0)[None, :]
    return c, s_out.get("q"), s_out.get("p"), min_kept


def _syndrome_step_split(c, rng, sigma_m, dx, r_read, r_corr, phi, r_kick, gain=1.0):
    """One CD-based syndrome of q (the frame is already turned for p).  Separate drive
    scales for readout / kick / correction so each effect can be switched on alone
    (``r_kick`` None = no kick, ``phi`` None = no rotation).  Returns (c, m, kept)."""
    if phi is not None:
        c = rotate(c, 0.5 * phi)
    c, m, kept = measure_q_modular(c, rng, sigma_m, dx, scale=r_read)
    if phi is not None:
        c = rotate(c, 0.5 * phi)
    if r_kick is not None and np.any(r_kick != 1.0):
        sign = rng.choice((-1.0, 1.0), size=c.shape[1])
        c = shift_p(c, sign * (r_kick - 1.0) * SQRT_PI)
    s, _ = nearest_lattice(m)
    c = shift_q(c, -gain * r_corr * s)
    return c, m, kept


# --------------------------------------------------------------------------- analysis
def fit_per_round(p_err, r_min: int = 1, se=None, p_max: float | None = None):
    """Fit P_r = (1 - A (1 - 2 p)^r) / 2 over rounds r >= r_min (r counted from 1).

    ``p_max``: use only rounds with P_r < p_max (near 0.5 the log is dominated by noise
    and the fit is biased low); falls back to the first 3 usable rounds if fewer remain.

    Linear least squares on log(1 - 2 P_r) (weighted by 1/se of that log if se given).
    Returns (p, A).  A < 1 absorbs the round-0 (preparation + readout) error.
    """
    p_err = np.asarray(p_err, dtype=np.float64)
    r = np.arange(1, p_err.size + 1)
    sel = r >= r_min
    if p_max is not None:
        ok = sel & (p_err < p_max)
        sel = ok if ok.sum() >= 3 else (sel & (r < r_min + 3))
    y = np.log(np.clip(1.0 - 2.0 * p_err[sel], 1e-12, None))
    w = None
    if se is not None:
        w = (1.0 - 2.0 * p_err[sel]) / np.maximum(2.0 * np.asarray(se)[sel], 1e-12)
    slope, icpt = np.polyfit(r[sel], y, 1, w=w)
    return 0.5 * (1.0 - math.exp(slope)), math.exp(icpt)


def syndrome_stats(s_q: np.ndarray, s_p: np.ndarray, burn: int = 3) -> dict[str, float]:
    """Simple statistics of syndrome histories (R, T) after ``burn`` rounds:
    means, std, same-round q-p correlation, lag-1 autocorrelations, cross lag-1."""
    q, p = s_q[burn:], s_p[burn:]

    def corr(a, b):
        a = a - a.mean()
        b = b - b.mean()
        return float(np.sum(a * b) / math.sqrt(np.sum(a * a) * np.sum(b * b)))

    return dict(
        mean_q=float(q.mean()),
        mean_p=float(p.mean()),
        std_q=float(q.std()),
        std_p=float(p.std()),
        corr_qp=corr(q, p),  # s_q(n), s_p(n)
        corr_pq1=corr(p[:-1], q[1:]),  # s_p(n), s_q(n+1)
        ac_q1=corr(q[:-1], q[1:]),
        ac_p1=corr(p[:-1], p[1:]),
        n=int(q.size),
    )
