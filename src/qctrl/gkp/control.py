"""Closed-loop GKP memory under calibration drift (M3): syndrome-based estimation of the
drive ratio r = (eta Omega)/(eta0 Omega0) and the fractional detuning error e
(delta = delta0 (1 + e)), and an IDEAL recompiler.

Independent of the FNO: "recompile for (r_hat, e_hat)" means the CD gates are the ideal
gates for the estimated calibration, so the gate error is set by true minus estimate:

* drive: pulses are divided by r_hat, the gate acts with the ratio r_eff = r / r_hat
  (readout scale, branch kick and correction scale of ``rounds.py`` all use r_eff);
* detuning: the frame and the pulse track delta0 (1 + e_hat), the extra mode turn per CD
  is phi = (e - e_hat) delta0 T_g.

Everything is per trajectory: each column of the state array is one independent
experiment (one device) with its own drift and its own controller state.

Controllers (all vectorised over trajectories, see ``Controller``)
-----------------------------------------------------------------
* ``FixedController``    nominal pulses forever (r_hat = 1, e_hat = 0).
* ``OracleController``   perfect knowledge of the true r, e every round (upper bound).
* ``PeriodicController`` perfect re-estimate every N rounds, held in between (stands in for
                         periodically recalibrated GRAPE).
* ``DitherController``   lock-in / spread minimisation from the syndromes only.
* ``BayesController``    grid posterior with a Gaussian syndrome-variance model.

Logical error per round
-----------------------
Pauli-frame tracking per trajectory: z_k = <P_bin> after round k (soft value of the
binned Pauli, per trajectory).  The flip probability of round k is
``p_k = (1 - sum_t sgn(z_{k-1,t}) z_{k,t} / sum_t |z_{k-1,t}|) / 2``.  For a stationary
Pauli channel E[z_k | state] = (1 - 2 p) z_{k-1}, so p_k is unbiased and it does not
saturate at 0.5 over long runs (unlike fitting P_r).  Its mean over many rounds is the
logical error per round.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .rounds import ec_round, rotation_angle
from .states import binned_paulis, gkp_state


# --------------------------------------------------------------------------- controllers
class Controller:
    """Interface.  ``trial(k, r_true, e_true)`` returns the (r_hat, e_hat) used to compile
    the gates of round k (arrays (T,)); the true values are passed only so that the
    oracle / periodic baselines can use them.  ``update(k, s_q, s_p)`` receives the two
    syndromes of round k.  ``estimate`` is the current central estimate (for tracking
    error), ``trial`` may differ from it by a dither."""

    name = "controller"

    def reset(self, n_traj: int, rng: np.random.Generator, init=None) -> None:
        """``init`` = (r0, e0) arrays: calibrated start (estimate = truth at round 0);
        None = uncalibrated start at the nominal point (1, 0)."""
        self.r_c = np.ones(n_traj) if init is None else np.array(init[0], float)
        self.e_c = np.zeros(n_traj) if init is None else np.array(init[1], float)
        self.calibrated = init is not None
        self.rng = rng

    def trial(self, k, r_true, e_true):
        return self.r_c, self.e_c

    def update(self, k, s_q, s_p) -> None:
        pass

    @property
    def estimate(self):
        return self.r_c, self.e_c


class FixedController(Controller):
    """Nominal pulses forever (ignores any initial calibration)."""

    name = "fixed"

    def reset(self, n_traj, rng, init=None):
        super().reset(n_traj, rng, None)


class OracleController(Controller):
    name = "oracle"

    def trial(self, k, r_true, e_true):
        self.r_c, self.e_c = np.array(r_true, float), np.array(e_true, float)
        return self.r_c, self.e_c


class PeriodicController(Controller):
    """Perfect recalibration at rounds N, 2N, ... (and 0 if the start is calibrated); held
    in between.  ``period=None``: calibrate once (only the start).  Optimistic stand-in
    for periodically recalibrated GRAPE: free (no lost rounds) and exact."""

    def __init__(self, period: int | None):
        self.period = period
        self.name = "once" if period is None else f"periodic{period}"

    def trial(self, k, r_true, e_true):
        if self.period is not None and k > 0 and k % self.period == 0:
            self.r_c, self.e_c = np.array(r_true, float), np.array(e_true, float)
        return self.r_c, self.e_c


def spread(s_q, s_p):
    """Per-round spread statistic S = (s_q^2 + s_p^2) / 2 (syndromes wrapped to
    [-sqrt(pi)/2, sqrt(pi)/2))."""
    return 0.5 * (np.asarray(s_q) ** 2 + np.asarray(s_p) ** 2)


class DitherController(Controller):
    """Lock-in spread minimisation (simultaneous random dither on r and e).

    Round k uses trial r_hat = r_c (1 + a_k d_r), e_hat = e_c + b_k d_e with independent
    random signs a_k, b_k = +-1 per round and trajectory.  The STATIC spread (same gate
    error every round) obeys the bowl S ~ S0 + B_r (r/r_hat - 1)^2 + B_e (e - e_hat)^2.
    The syndrome of round k feels the trials of rounds k and k-1 about equally (the
    correction of round k-1 uses r_hat_{k-1}, half of its turn acts after the imprint), so
    S_k ~ S0 + (B_e / 2) [(x - b_k d_e)^2 + (x - b_{k-1} d_e)^2] with x = e - e_c and
    cov(S_k, b_k) = cov(S_{k+1}, b_k) = -B_e d_e x.  After each block of M rounds:

        g_e = cov_block(S_k, b_k) + lag * cov_block(S_{k+1}, b_k)
        x_e = -g_e / (B_e d_e (1 + lag)),   e_c <- e_c + k_e * clip(x_e, +-x_max_e)
        x_r = (same with a, B_r, d_r),      r_c <- r_c (1 + k_r * clip(x_r, +-x_max_r))

    (lag = 1 uses both responses, lag = 0 only the same-round one).
    B_r, B_e are the measured response curvatures (model calibration, see analysis/gkp_m3).
    """

    name = "dither"

    def __init__(
        self,
        d_r: float = 0.02,
        d_e: float = 0.004,
        block: int = 10,
        gain_r: float = 0.5,
        gain_e: float = 0.5,
        curv_r: float = 10.0,
        curv_e: float = 300.0,
        lag: float = 0.0,
        x_max_r: float = 0.15,
        x_max_e: float = 0.03,
        dither_r: bool = True,
        dither_e: bool = True,
    ):
        self.d_r, self.d_e, self.block = d_r, d_e, int(block)
        self.gain_r, self.gain_e = gain_r, gain_e
        self.curv_r, self.curv_e, self.lag = curv_r, curv_e, lag
        self.x_max_r, self.x_max_e = x_max_r, x_max_e
        self.dither_r, self.dither_e = dither_r, dither_e

    def reset(self, n_traj, rng, init=None):
        super().reset(n_traj, rng, init)
        self._a, self._b, self._S = [], [], []
        self._a_prev = self._b_prev = None

    def trial(self, k, r_true, e_true):
        t = self.r_c.size
        a = self.rng.choice((-1.0, 1.0), t) if self.dither_r else np.zeros(t)
        b = self.rng.choice((-1.0, 1.0), t) if self.dither_e else np.zeros(t)
        self._a.append(a)
        self._b.append(b)
        return self.r_c * (1.0 + a * self.d_r), self.e_c + b * self.d_e

    def update(self, k, s_q, s_p):
        self._S.append(spread(s_q, s_p))
        if len(self._S) < self.block:
            return
        S, a, b = np.array(self._S), np.array(self._a), np.array(self._b)
        S = S - S.mean(axis=0, keepdims=True)
        ga = (S * a).mean(axis=0)
        gb = (S * b).mean(axis=0)
        if self.lag and S.shape[0] > 1:
            ga = ga + self.lag * (S[1:] * a[:-1]).mean(axis=0)
            gb = gb + self.lag * (S[1:] * b[:-1]).mean(axis=0)
        norm = 1.0 + self.lag
        if self.dither_e:
            x_e = -gb / (self.curv_e * self.d_e * norm)
            self.e_c = self.e_c + self.gain_e * np.clip(x_e, -self.x_max_e, self.x_max_e)
        if self.dither_r:
            x_r = -ga / (self.curv_r * self.d_r * norm)
            self.r_c = self.r_c * (1.0 + self.gain_r * np.clip(x_r, -self.x_max_r, self.x_max_r))
        self._a, self._b, self._S = [], [], []


class BayesController(Controller):
    """Grid posterior over (r, e) with exponential forgetting and the same random dither.

    Likelihood of one round: s_q, s_p ~ N(0, V_k) independently, with
    V_k = [V(r/r_hat_k - 1, e - e_hat_k) + V(r/r_hat_{k-1} - 1, e - e_hat_{k-1})] / 2 (the
    syndrome of round k also feels the trial of round k-1) and V a calibrated static
    spread model ``var_model(dr, de)`` (vectorised).  log-posterior
    <- forget * log-posterior + log-likelihood (forget < 1 lets it follow drift).  The
    central estimate is the posterior mean.

    Trial choice (``mode``):
    * "dither":   centre +- (d_r, d_e) with random signs (same as ``DitherController``);
    * "thompson": a random draw from the current posterior (Thompson sampling, jittered
      within the grid cell).  The probe width then follows the uncertainty: wide when
      lost (fast acquisition from large offsets), narrow when locked (low dither cost).
      A draw is kept for ``hold`` rounds (the syndrome of a round also feels the previous
      round's setting, so holding gives cleaner information).
    """

    name = "bayes"

    def __init__(
        self,
        var_model,
        r_grid=None,
        e_grid=None,
        d_r: float = 0.02,
        d_e: float = 0.004,
        forget: float = 0.97,
        prior_r: float = 0.01,
        prior_e: float = 0.002,
        mode: str = "dither",
        hold: int = 1,
    ):
        self.hold = int(hold)
        if mode not in ("dither", "thompson"):
            raise ValueError(mode)
        self.mode = mode
        self.name = "bayes" if mode == "dither" else "thompson"
        self.prior_r, self.prior_e = prior_r, prior_e
        self.var_model = var_model
        self.r_grid = np.linspace(0.9, 1.1, 41) if r_grid is None else np.asarray(r_grid)
        self.e_grid = np.linspace(-0.03, 0.03, 61) if e_grid is None else np.asarray(e_grid)
        self.d_r, self.d_e, self.forget = d_r, d_e, forget

    def reset(self, n_traj, rng, init=None):
        super().reset(n_traj, rng, init)
        self.logp = np.zeros((n_traj, self.r_grid.size, self.e_grid.size))
        if init is not None:  # calibration prior (std prior_r, prior_e) around the truth
            gr = (self.r_grid[None, :] - self.r_c[:, None]) / self.prior_r
            ge = (self.e_grid[None, :] - self.e_c[:, None]) / self.prior_e
            self.logp = -0.5 * (gr[:, :, None] ** 2 + ge[:, None, :] ** 2)
        self._trial = None
        self._redraw = None
        self._v_prev = None
        self._started = False
        self._posterior()

    def _posterior(self):
        w = np.exp(self.logp - self.logp.max(axis=(1, 2), keepdims=True))
        self.w = w / w.sum(axis=(1, 2), keepdims=True)
        if self.calibrated or self._started:
            self.r_c = np.einsum("tij,i->t", self.w, self.r_grid)
            self.e_c = np.einsum("tij,j->t", self.w, self.e_grid)

    def trial(self, k, r_true, e_true):
        t = self.r_c.size
        if self.mode == "thompson":
            redraw = self._redraw
            if self._trial is not None and k % self.hold and redraw is None:
                return self._trial  # keep the draw for ``hold`` rounds
            flat = self.w.reshape(t, -1)
            u = self.rng.random(t)[:, None]
            idx = np.minimum((np.cumsum(flat, axis=1) < u).sum(axis=1), flat.shape[1] - 1)
            i, j = np.unravel_index(idx, self.w.shape[1:])
            hr = 0.5 * (self.r_grid[1] - self.r_grid[0])
            he = 0.5 * (self.e_grid[1] - self.e_grid[0])
            new = (
                self.r_grid[i] + self.rng.uniform(-hr, hr, t),
                self.e_grid[j] + self.rng.uniform(-he, he, t),
            )
            if self._trial is not None and k % self.hold and redraw is not None:
                # mid-hold: only the re-centred trajectories take a new draw
                new = tuple(np.where(redraw, n, o) for n, o in zip(new, self._trial, strict=True))
            self._redraw = None
            self._trial = new
            return self._trial
        a = self.rng.choice((-1.0, 1.0), t)
        b = self.rng.choice((-1.0, 1.0), t)
        self._trial = (self.r_c * (1.0 + a * self.d_r), self.e_c + b * self.d_e)
        return self._trial

    def recenter(self, mask, r0, e0, sd_r: float, sd_e: float) -> None:
        """Replace the posterior of the trajectories in ``mask`` by a Gaussian prior around
        (r0, e0) (arrays (T,)) with widths (sd_r, sd_e): a fresh calibration probe has
        arrived.  The next Thompson draw for those trajectories is taken from it.  Widths
        are floored at half a grid cell so the prior is never a single point."""
        mask = np.asarray(mask, bool)
        if not mask.any():
            return
        sd_r = max(sd_r, 0.5 * (self.r_grid[1] - self.r_grid[0]))
        sd_e = max(sd_e, 0.5 * (self.e_grid[1] - self.e_grid[0]))
        gr = (self.r_grid[None, :] - np.asarray(r0, float)[mask, None]) / sd_r
        ge = (self.e_grid[None, :] - np.asarray(e0, float)[mask, None]) / sd_e
        self.logp[mask] = -0.5 * (gr[:, :, None] ** 2 + ge[:, None, :] ** 2)
        self._started = True
        self._posterior()
        if self._trial is not None and self.mode == "thompson":
            self._redraw = mask

    def update(self, k, s_q, s_p):
        rh, eh = self._trial
        dr = self.r_grid[None, :, None] / rh[:, None, None] - 1.0
        de = self.e_grid[None, None, :] - eh[:, None, None]
        v_now = self.var_model(dr, de)
        # the syndromes of round k respond equally to the trials of rounds k and k-1
        v = v_now if self._v_prev is None else 0.5 * (v_now + self._v_prev)
        self._v_prev = v_now
        ss = (np.asarray(s_q) ** 2 + np.asarray(s_p) ** 2)[:, None, None]
        ll = -np.log(v) - 0.5 * ss / v
        self.logp = self.forget * self.logp + ll
        self._started = True
        self._posterior()


# --------------------------------------------------------------------------- loop
@dataclass
class LoopResult:
    p_round: np.ndarray  # (R,) frame-tracked flip probability of each round
    z: np.ndarray  # (R, T) soft binned Pauli after each round
    r_true: np.ndarray  # (R, T)
    e_true: np.ndarray
    r_est: np.ndarray  # (R, T) central estimate used in round k (before its update)
    e_est: np.ndarray
    r_trial: np.ndarray  # (R, T) setting actually compiled in round k
    e_trial: np.ndarray
    s_q: np.ndarray  # (R, T)
    s_p: np.ndarray
    min_kept: float
    settings: dict = field(default_factory=dict)

    def p_mean(self, burn: int = 0) -> float:
        return float(self.p_round[burn:].mean())

    def p_se(self, burn: int = 0) -> float:
        """Standard error of ``p_mean`` treating the per-round values as independent."""
        x = self.p_round[burn:]
        return float(x.std(ddof=1) / math.sqrt(x.size))

    def p_blocks(self, burn: int = 3, block: int = 100) -> np.ndarray:
        """Per-trajectory, per-block flip probability (see ``flip_prob_blocks``)."""
        return flip_prob_blocks(self.z, burn, block)

    def p_traj_mean(self, burn: int = 3, block: int = 100) -> tuple[float, float]:
        """Logical error per round as the UNWEIGHTED mean over trajectories (and blocks)
        of ``p_blocks``, with its standard error over trajectories (this s.e. includes
        the spread of the drift realisations, e.g. the random sine phases)."""
        pb = self.p_blocks(burn, block)
        per_traj = pb.mean(axis=0)
        return float(per_traj.mean()), float(per_traj.std(ddof=1) / math.sqrt(per_traj.size))


def frame_flip_prob(z_prev: np.ndarray, z: np.ndarray) -> float:
    """p = (1 - sum sgn(z_prev) z / sum |z_prev|) / 2 (see module doc).

    Caveat: pooled over trajectories this is a |z_prev|-WEIGHTED mean.  Trajectories with
    a large gate error have a smaller |z| and get less weight, so for a mixed ensemble
    (some trajectories with large error, some with small) it is biased LOW (test: half
    at r +5 %, e +1 %, half at zero error -> 0.034 instead of 0.047).  Fine for
    homogeneous ensembles; otherwise use ``flip_prob_blocks``."""
    return float(0.5 * (1.0 - np.sum(np.sign(z_prev) * z) / np.sum(np.abs(z_prev))))


def flip_prob_blocks(z: np.ndarray, burn: int = 3, block: int = 100) -> np.ndarray:
    """Flip probability per trajectory and per block of ``block`` rounds:
    p[b, t] = (1 - sum_k sgn(z_{k-1,t}) z_{k,t} / sum_k |z_{k-1,t}|) / 2 over the rounds k of
    block b (rounds >= burn; a short last block is dropped).  Pooling over time within one
    trajectory keeps the denominator stable; averaging the result unweighted over
    trajectories removes the |z| weighting bias of the ensemble-pooled estimator (valid
    when the error rate changes little within a block).  ``z`` (R, T); returns (B, T)."""
    z = np.asarray(z, float)
    burn = max(int(burn), 1)
    zp, zz = z[burn - 1 : -1], z[burn:]
    nb = zz.shape[0] // block
    if nb == 0:
        raise ValueError("fewer rounds than one block")
    num = (np.sign(zp) * zz)[: nb * block].reshape(nb, block, -1).sum(axis=1)
    den = np.abs(zp)[: nb * block].reshape(nb, block, -1).sum(axis=1)
    return 0.5 * (1.0 - num / den)


def run_loop(
    controller: Controller,
    drift: tuple[np.ndarray, np.ndarray],
    delta: float = 0.3,
    sigma: float = 0.15,
    basis: str = "Z",
    cutoff: int = 80,
    sigma_m: float = 0.2,
    delta_env: float | None = None,
    t_gate: float = 100e-6,
    seed: int = 0,
    dx: float = 0.02,
    calibrated_start: bool = False,
    gain: float = 1.0,
    sigma_rot: float = 0.0,
    t_idle_rot: float = 0.0,
    correct: bool = True,
) -> LoopResult:
    """Closed-loop memory experiment.  ``drift`` = (r, e), each (R, T) (``rounds.drift_*``).
    Each round: controller.trial -> gate errors r/r_hat, e - e_hat (all four effects of
    ``rounds.py``) -> EC round -> controller.update(syndromes).  ``delta_env`` defaults to
    Delta / sqrt(2) as in M2.  ``calibrated_start``: every controller (except "fixed")
    starts from the true values of round 0; otherwise from the nominal point.

    Options added for M5 (defaults = old behaviour): ``gain`` damped correction (see
    ``rounds.ec_round``); ``sigma_rot`` random rotation per round (Markovian motional
    dephasing); ``t_idle_rot`` time per round OUTSIDE the gates during which the detuning
    mismatch also turns the mode (extra rotation (e - e_hat) delta0 t_idle_rot per round;
    0 = the M3/M4 model where it acts only during the gates); ``correct=False`` = "do
    nothing" memory (same idle noise, no syndromes, no correction, no envelope filter;
    the controller is not used)."""
    r_all, e_all = (np.asarray(x, float) for x in drift)
    n_rounds, n_traj = r_all.shape
    delta_env = delta / math.sqrt(2.0) if delta_env is None else delta_env
    rng = np.random.default_rng(seed)
    init = (r_all[0], e_all[0]) if calibrated_start else None
    controller.reset(n_traj, np.random.default_rng(seed + 1_000_003), init)
    lab = {"Z": "0", "X": "+"}[basis]
    c = np.repeat(gkp_state(lab, delta, cutoff)[:, None], n_traj, axis=1)
    pb = binned_paulis(cutoff)[basis]
    z_prev = np.real(np.sum(c.conj() * (pb @ c), axis=0))
    keys = ("p", "z", "re", "ee", "rt", "et", "sq", "sp")
    out = {k: [] for k in keys}
    min_kept = 1.0
    for k in range(n_rounds):
        r_c, e_c = controller.estimate
        out["re"].append(np.array(r_c, float))
        out["ee"].append(np.array(e_c, float))
        r_hat, e_hat = controller.trial(k, r_all[k], e_all[k])
        r_eff = r_all[k] / r_hat
        phi = rotation_angle(e_all[k] - e_hat, t_gate=t_gate)
        phi_idle = rotation_angle(e_all[k] - e_hat, t_gate=t_idle_rot) if t_idle_rot else None
        c, sq, sp, kept = ec_round(
            c, rng, sigma, sigma_m, dx, r_eff, r_eff, phi, r_eff, correct,
            delta_env if correct else None, gain, sigma_rot, phi_idle,
        )  # fmt: skip
        if correct:
            controller.update(k, sq, sp)
        else:
            sq = sp = np.full(n_traj, np.nan)
        z = np.real(np.sum(c.conj() * (pb @ c), axis=0))
        out["p"].append(frame_flip_prob(z_prev, z))
        z_prev = z
        min_kept = min(min_kept, kept)
        for key, val in (("z", z), ("rt", r_hat), ("et", e_hat), ("sq", sq), ("sp", sp)):
            out[key].append(np.array(val, float))
    a = {k: np.array(v) for k, v in out.items()}
    return LoopResult(
        p_round=a["p"],
        z=a["z"],
        r_true=r_all,
        e_true=e_all,
        r_est=a["re"],
        e_est=a["ee"],
        r_trial=a["rt"],
        e_trial=a["et"],
        s_q=a["sq"],
        s_p=a["sp"],
        min_kept=min_kept,
        settings=dict(
            controller=controller.name,
            delta=delta,
            sigma=sigma,
            basis=basis,
            cutoff=cutoff,
            sigma_m=sigma_m,
            delta_env=delta_env,
            n_rounds=n_rounds,
            n_traj=n_traj,
            t_gate=t_gate,
            seed=seed,
            calibrated_start=calibrated_start,
            gain=gain,
            sigma_rot=sigma_rot,
            t_idle_rot=t_idle_rot,
            correct=correct,
        ),
    )


def tracking_rms(res: LoopResult, burn: int = 0) -> tuple[float, float]:
    """RMS over rounds >= burn and trajectories of (r_est - r_true), (e_est - e_true)."""
    dr = res.r_est[burn:] - res.r_true[burn:]
    de = res.e_est[burn:] - res.e_true[burn:]
    return float(np.sqrt(np.mean(dr**2))), float(np.sqrt(np.mean(de**2)))
