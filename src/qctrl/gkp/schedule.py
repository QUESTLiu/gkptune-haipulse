"""Wall-clock time model for drift compensation of a GKP memory (M3/M4, GKP side).

Independent of the FNO.  Strategies differ only in WHEN fresh calibration values reach
the gates and how precise they are; the recompiler itself is ideal (gates are the exact
gates for the estimated calibration, see ``control.py``).

Time model (all numbers are parameters of ``TimeModel``; defaults and sources)
------------------------------------------------------------------------------
* EC round: ``t_round`` = 1 ms.  Estimate: 2 CD gates x 100 us (native CD, docs/physics.md
  section 5) + 2 ancilla fluorescence readouts (~0.2-0.3 ms each for 40Ca+) + ancilla
  reset / correction pulses (~0.05 ms)  ->  ~0.7-1 ms.  Assumption, not an ETH number.
* Calibration probe on a SPECTATOR (a second ion / mode that shares the drift), so the
  logical qubit is not touched; probes only add latency.  (Probing the GKP mode itself
  would stop error correction for ~0.3 s = 300 rounds; at sigma = 0.15 per round the
  shift error grows to 0.15 sqrt(300) = 2.6 >> sqrt(pi)/2 and the logical state is lost.)
  - detuning error e (delta = delta0 (1 + e)): motional Ramsey of a Fock 0/1
    superposition for a wait tau_e; phase e delta0 tau_e; projection-noise-limited
    readout at the steepest point (1 bit per shot, contrast C_e = exp(-tau_e / T2_mot)):
        sigma_e = 1 / (C_e delta0 tau_e sqrt(N_e)).
    Unambiguous range |e| < pi / (delta0 tau_e) (5 % for tau_e = 1 ms), fine because the
    previous probe is a good prior.  T2_mot = 16.4 ms (de Neeve 2022, docs/physics.md).
  - drive ratio r = eta Omega / (eta0 Omega0): a spin rotation of nominal total angle
    theta_r driven by the same (sideband / CD) drive, phase r theta_r, contrast C_r:
        sigma_r = 1 / (C_r theta_r sqrt(N_r)).
  - each shot costs its interaction time + ``t_shot_overhead`` (cooling of the
    spectator mode + state preparation + readout, ~1.5 ms).  Probe duration
        D = N_e (tau_e + t_ovh) + N_r (tau_r + t_ovh).
    The probe measures the drift averaged over its window; we use the value at the
    window midpoint (exact to first order in the drift).
* Recompile: n_pulses distinct pulses per update (the q-syndrome CD and the
  p-syndrome CD; corrections reuse them).  FNO ~1 ms per pulse; GRAPE 2-5 min per pulse
  (one restart, docs/physics.md), ``grape_workers`` pulses in parallel.
* While a probe runs and while pulses are being compiled the logical qubit keeps running
  EC rounds with the OLD pulses.  New pulses take effect at the first round after
  ``probe end + compile time``.

Drift (seconds)
---------------
``SineDrift``: r = 1 + A_r sin(2 pi t / P + th_r), e = A_e sin(2 pi t / P + th_e), random
phases per trajectory (each trajectory is a random point of the cycle = steady state).
``RandomWalkDrift``: Brownian r, e with rms change s sqrt(dt) (s in 1/sqrt(s)), anchored
at (1, 0) at window time 0 (absolute level is irrelevant, only differences matter).

Simulation window: rounds k = 0..R-1 at times k t_round of a run that started long ago
(steady state).  Probe j starts at s_j = (j + u) P_probe (random offset u per trajectory),
is measured at s_j + D / 2 and is in use from s_j + D + t_compile on.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .control import BayesController, Controller
from .rounds import DELTA0


# --------------------------------------------------------------------------- time model
@dataclass
class TimeModel:
    t_round: float = 1e-3  # s, one EC round (2 CDs + 2 readouts + resets)
    # detuning probe (motional Ramsey on the spectator)
    n_shots_e: int = 100
    tau_e: float = 1e-3  # s Ramsey wait
    t2_mot: float = 16.4e-3  # s motional T2 (de Neeve 2022)
    # drive probe (spin rotation by the same drive)
    n_shots_r: int = 50
    theta_r: float = 10 * math.pi  # rad nominal total rotation angle
    tau_r: float = 0.5e-3  # s interaction time per drive-probe shot
    contrast_r: float = 0.9
    t_shot_overhead: float = 1.5e-3  # s cooling + preparation + readout per shot
    delta0: float = DELTA0  # rad/s nominal detuning
    # recompile
    n_pulses: int = 2  # q-CD and p-CD
    t_fno: float = 1e-3  # s per pulse
    t_grape: float = 120.0  # s per pulse (2-5 min per restart, docs/physics.md)
    grape_workers: int = 2  # pulses compiled in parallel

    @property
    def contrast_e(self) -> float:
        return math.exp(-self.tau_e / self.t2_mot)

    @property
    def sigma_e(self) -> float:
        """Shot-noise-limited std of the fractional detuning error e."""
        return 1.0 / (self.contrast_e * self.delta0 * self.tau_e * math.sqrt(self.n_shots_e))

    @property
    def sigma_r(self) -> float:
        """Shot-noise-limited std of the drive ratio r."""
        return 1.0 / (self.contrast_r * self.theta_r * math.sqrt(self.n_shots_r))

    @property
    def probe_time(self) -> float:
        """Probe duration D (s)."""
        oh = self.t_shot_overhead
        return self.n_shots_e * (self.tau_e + oh) + self.n_shots_r * (self.tau_r + oh)

    def compile_time(self, kind: str) -> float:
        """Wall time (s) to recompile all pulses after a probe: 'fno', 'grape' or 'none'."""
        if kind == "fno":
            return self.n_pulses * self.t_fno
        if kind == "grape":
            return math.ceil(self.n_pulses / self.grape_workers) * self.t_grape
        if kind == "none":
            return 0.0
        raise ValueError(kind)

    def summary(self) -> dict:
        d = asdict(self)
        d.update(
            sigma_e=self.sigma_e,
            sigma_r=self.sigma_r,
            probe_time=self.probe_time,
            probe_rounds=self.probe_time / self.t_round,
            compile_fno=self.compile_time("fno"),
            compile_grape=self.compile_time("grape"),
        )
        return d


# --------------------------------------------------------------------------- drift
class SineDrift:
    """r = 1 + amp_r sin(2 pi t / period + th_r), e = amp_e sin(2 pi t / period + th_e);
    one random phase pair per trajectory (fixed at construction)."""

    kind = "sine"

    def __init__(self, n_traj, amp_r=0.05, amp_e=0.01, period=60.0, seed=0):
        rng = np.random.default_rng(seed)
        self.th_r, self.th_e = rng.uniform(0, 2 * np.pi, (2, n_traj))
        self.amp_r, self.amp_e, self.period = amp_r, amp_e, float(period)

    def sample(self, times):
        """times (M, T) in s -> (r, e), each (M, T)."""
        w = 2 * np.pi / self.period
        t = np.asarray(times, float)
        return 1.0 + self.amp_r * np.sin(w * t + self.th_r), self.amp_e * np.sin(w * t + self.th_e)

    def describe(self):
        return dict(kind="sine", amp_r=self.amp_r, amp_e=self.amp_e, period=self.period)


class RandomWalkDrift:
    """Brownian r, e: Var[x(t) - x(t')] = step^2 |t - t'| (step in 1/sqrt(s)), anchored
    at r = 1, e = 0 at t = 0.  ``sample`` draws ONE joint path through all requested
    times of a call (per trajectory), so call it once with every time you need."""

    kind = "rw"

    def __init__(self, n_traj, step_r=1e-3, step_e=2e-4, seed=0):
        self.n_traj = n_traj
        self.step_r, self.step_e = step_r, step_e
        self.rng = np.random.default_rng(seed)

    def sample(self, times):
        t = np.asarray(times, float)
        m, n = t.shape
        tt = np.concatenate([np.zeros((1, n)), t], axis=0)  # anchor at t = 0
        order = np.argsort(tt, axis=0, kind="stable")
        ts = np.take_along_axis(tt, order, axis=0)
        dt = np.diff(ts, axis=0)
        out = []
        for step in (self.step_r, self.step_e):
            inc = self.rng.normal(0.0, 1.0, dt.shape) * step * np.sqrt(dt)
            path = np.concatenate([np.zeros((1, n)), np.cumsum(inc, axis=0)], axis=0)
            vals = np.empty_like(path)
            np.put_along_axis(vals, order, path, axis=0)
            vals = vals - vals[0:1]  # value at the anchor t = 0 is 0
            out.append(vals[1:])
        return 1.0 + out[0], out[1]

    def describe(self):
        return dict(kind="rw", step_r=self.step_r, step_e=self.step_e)


# --------------------------------------------------------------------------- schedules
@dataclass
class Schedule:
    """Per-round tables for the window (all (R, T)): true values, the estimate in use,
    and ``arrival`` (True where a new estimate takes effect; round 0 counts)."""

    r_true: np.ndarray
    e_true: np.ndarray
    r_hat: np.ndarray
    e_hat: np.ndarray
    arrival: np.ndarray
    age: np.ndarray  # (R, T) s, time since the estimate in use was measured
    info: dict

    @property
    def drift(self):
        return self.r_true, self.e_true


def window_times(n_rounds: int, n_traj: int, t_round: float) -> np.ndarray:
    return np.repeat((np.arange(n_rounds) * t_round)[:, None], n_traj, axis=1)


def probe_schedule(
    drift,
    tm: TimeModel,
    n_rounds: int,
    n_traj: int,
    compile_kind: str = "fno",
    period: float | None = None,
    noise: bool = True,
    seed: int = 0,
) -> Schedule:
    """Probe every ``period`` s (default and minimum: back-to-back probes, period = D;
    for GRAPE the default is one compile pipeline, period = max(D, compile time)), then
    recompile with ``compile_kind``.  Returns the per-round estimate in use."""
    rng = np.random.default_rng(seed)
    d = tm.probe_time
    lat = d + tm.compile_time(compile_kind)
    if period is None:
        period = max(d, tm.compile_time(compile_kind)) if compile_kind == "grape" else d
    period = max(float(period), d)
    tw = window_times(n_rounds, n_traj, tm.t_round)
    u = rng.uniform(0.0, 1.0, n_traj)
    # index of the latest probe whose pulses are in use at round time t
    j = np.floor((tw - lat) / period - u[None, :]).astype(np.int64)
    t_meas = (j + u[None, :]) * period + 0.5 * d
    times = np.concatenate([tw, t_meas], axis=0)
    r_all, e_all = drift.sample(times)
    r_true, e_true = r_all[:n_rounds], e_all[:n_rounds]
    r_meas, e_meas = r_all[n_rounds:], e_all[n_rounds:]
    if noise:  # one noise draw per probe (shared by all rounds that use it)
        j0 = j.min(axis=0)
        nj = int((j - j0[None, :]).max()) + 1
        zr = rng.normal(0.0, tm.sigma_r, (nj, n_traj))
        ze = rng.normal(0.0, tm.sigma_e, (nj, n_traj))
        idx = j - j0[None, :]
        r_meas = r_meas + np.take_along_axis(zr, idx, axis=0)
        e_meas = e_meas + np.take_along_axis(ze, idx, axis=0)
    arrival = np.ones_like(j, dtype=bool)
    arrival[1:] = j[1:] != j[:-1]
    info = dict(
        compile_kind=compile_kind,
        period=period,
        latency=lat,
        probe_time=d,
        mean_age=float((tw - t_meas).mean()),
        noise=noise,
        drift=drift.describe(),
        time_model=tm.summary(),
    )
    return Schedule(r_true, e_true, r_meas, e_meas, arrival, tw - t_meas, info)


def nominal_schedule(drift, tm: TimeModel, n_rounds: int, n_traj: int) -> Schedule:
    """Fixed nominal pulses (r_hat = 1, e_hat = 0) forever."""
    tw = window_times(n_rounds, n_traj, tm.t_round)
    r, e = drift.sample(tw)
    arrival = np.zeros_like(r, dtype=bool)
    arrival[0] = True
    info = dict(compile_kind="none", drift=drift.describe(), time_model=tm.summary())
    return Schedule(r, e, np.ones_like(r), np.zeros_like(e), arrival, np.full_like(r, np.inf), info)


def once_schedule(
    drift, tm: TimeModel, n_rounds: int, n_traj: int, max_age: float = 3600.0, seed: int = 0
) -> Schedule:
    """Calibrated once (one probe, with its noise) at a random time 0..max_age before the
    window, pulses fixed since then: 'fixed pulses' for a random walk, where the nominal
    point has no meaning."""
    rng = np.random.default_rng(seed)
    tw = window_times(n_rounds, n_traj, tm.t_round)
    age0 = rng.uniform(0.0, max_age, n_traj)
    times = np.concatenate([tw, -age0[None, :]], axis=0)
    r_all, e_all = drift.sample(times)
    r_hat = np.repeat(r_all[-1:] + rng.normal(0, tm.sigma_r, (1, n_traj)), n_rounds, axis=0)
    e_hat = np.repeat(e_all[-1:] + rng.normal(0, tm.sigma_e, (1, n_traj)), n_rounds, axis=0)
    arrival = np.zeros_like(r_hat, dtype=bool)
    arrival[0] = True
    info = dict(
        compile_kind="once", max_age=max_age, drift=drift.describe(), time_model=tm.summary()
    )
    return Schedule(
        r_all[:n_rounds], e_all[:n_rounds], r_hat, e_hat, arrival, tw + age0[None, :], info
    )


# --------------------------------------------------------------------------- controller
class ScheduledController(Controller):
    """Uses the estimate table of a ``Schedule``.  With a ``tracker`` (a
    ``BayesController``, Thompson mode) the syndromes refine the estimate between probes:
    at every arrival the tracker posterior is replaced by a Gaussian around the probe
    value with widths ``inflate`` x (probe sigma) (+ the drift expected over the age,
    ``extra_sd``); between arrivals it updates from the syndromes as usual."""

    def __init__(self, schedule: Schedule, name: str, tracker: BayesController | None = None,
                 sd_r: float = 0.0, sd_e: float = 0.0, inflate: float = 1.5):  # fmt: skip
        self.s = schedule
        self.name = name
        self.tracker = tracker
        self.sd_r, self.sd_e, self.inflate = sd_r, sd_e, inflate

    def reset(self, n_traj, rng, init=None):
        super().reset(n_traj, rng, None)
        self.r_c, self.e_c = self.s.r_hat[0].copy(), self.s.e_hat[0].copy()
        if self.tracker is not None:
            self.tracker.reset(n_traj, rng, (self.r_c, self.e_c))

    def trial(self, k, r_true, e_true):
        rh, eh = self.s.r_hat[k], self.s.e_hat[k]
        if self.tracker is None:
            self.r_c, self.e_c = rh, eh
            return rh, eh
        arr = self.s.arrival[k]
        if arr.any():
            self.tracker.recenter(arr, rh, eh, self.inflate * self.sd_r, self.inflate * self.sd_e)
        out = self.tracker.trial(k, r_true, e_true)
        self.r_c, self.e_c = self.tracker.estimate
        return out

    def update(self, k, s_q, s_p):
        if self.tracker is not None:
            self.tracker.update(k, s_q, s_p)
            self.r_c, self.e_c = self.tracker.estimate


# --------------------------------------------------------------------------- lookup table
def rotation_for_trace_fidelity(fid: float, n_levels: int = 15) -> float:
    """Mode rotation angle phi whose trace fidelity on qubit (x) {n < K} equals ``fid``:
    |sum_{n<K} exp(-i phi n)| / K = |sin(K phi / 2) / (K sin(phi / 2))| = fid (smallest
    phi > 0).  Used to express a gate-fidelity loss as an equivalent detuning error."""
    from scipy.optimize import brentq

    if not 0.0 < fid < 1.0:
        raise ValueError("fid must be in (0, 1)")

    def f(phi):
        return abs(math.sin(n_levels * phi / 2) / (n_levels * math.sin(phi / 2))) - fid

    return brentq(f, 1e-9, 2 * math.pi / n_levels)


def lut_residual(e_hat, spacing: float, e_mid: float, offset=0.0, sign=1.0):
    """Gate error of a lookup-table pulse, expressed as an extra detuning mismatch:
    exact at the table nodes (``offset + k * spacing``), largest (``e_mid``) half way
    between them, with the bump shape of a linear-interpolation error
    ``e_mid * 4 x (1 - x)`` (x = position between two nodes, 0..1).  ``sign`` (+-1) is
    drawn independently of the probe noise (the interpolation error is not a shift of the
    detuning, so it should add to the probe error in quadrature, not cancel it)."""
    x = np.mod((np.asarray(e_hat, float) - offset) / spacing, 1.0)
    return sign * e_mid * 4.0 * x * (1.0 - x)


def lut_schedule(s: Schedule, spacing: float, e_mid: float, seed: int = 0) -> Schedule:
    """Probe + lookup-table recompile: same timing as the FNO schedule (instant), drive
    drift compensated exactly (the CD is linear in the drive), detuning from a table on
    a grid of e (random grid offset per trajectory) with the interpolation error of
    ``lut_residual`` (random sign per probe update); the gate then acts with
    e_true - e_hat + residual."""
    from dataclasses import replace

    rng = np.random.default_rng(seed)
    n_traj = s.e_hat.shape[1]
    offset = rng.uniform(0.0, spacing, n_traj)
    seg = np.cumsum(s.arrival, axis=0) - 1  # index of the estimate in use
    signs = rng.choice((-1.0, 1.0), size=(int(seg.max()) + 1, n_traj))
    sign = np.take_along_axis(signs, seg, axis=0)
    res = lut_residual(s.e_hat, spacing, e_mid, offset[None, :], sign)
    info = dict(s.info, compile_kind="lut", lut_spacing=spacing, lut_e_mid=e_mid)
    return replace(s, e_hat=s.e_hat - res, info=info)
