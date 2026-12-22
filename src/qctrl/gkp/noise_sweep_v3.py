"""Noise sweep v3: GKP sBs self-calibration with PUBLISHED lab-calibration numbers.

Question: do running sBs syndromes measure delta (and eta*Omega) better than the lab's periodic
calibration, when every calibration input is a published number?

Lab calibration (``CAL``) = the published per-calibration accuracy, drawn FRESH at every
calibration (not a systematic floor): each calibration is accurate to ~10-20 Hz.

    eth10  ETH, Gaussian s.d. 10 Hz (Fluehmann 2019 Suppl. A: "accuracy of around 10 Hz"),
           recal every 5 min for 20 s (Fluehmann & Home 2020 Suppl.)
    eth20  same with s.d. 20 Hz (Fluehmann & Home 2020: "accuracy of around +-20 Hz")
    syd50  Sydney, uniform +-50 Hz (MacDonell 2023 App. B: "to within 50 Hz", different
           experiment; the uniform reading of "within" is ASSUMED), recal every ~30 s (Matsos
           Nat. Phys. 2025 Methods); eta*Omega error per calibration N(0, 5e-4) (Valahu
           arXiv:2609.24147 SM: eta relative s.d. 5e-4, ASSUMED to apply per calibration);
           dead time per calibration 5 s (ASSUMED, not published; enters only through the
           lost-state charge, < 1e-4 of the floor)

The first calibration (t = 0) is shared by every method: truth = (r0, d0) drawn from the same
model (rng 13000 + seed; the SAME standard normal for eth10 and eth20, so rows are paired),
every controller starts told = (0, 0). ETH has no published eta*Omega calibration number:
recal calibrates eta*Omega perfectly (generous to recal) and r0 = 0.

Drifts (``drift_v3``), zero at t = 0:
    eth  delta: linear ramp, rate ~ U(+-1.8 Hz/min) (Fluehmann 2019: "up to 1.8 Hz/min"; the
         uniform spread is ASSUMED); eta*Omega: +-0.2 % sinusoid, 8 min period, -0.05 %/h
         (Oxford, Ballance 2016; no ETH number, ASSUMED for ETH) = ``noise_sweep`` ``eth``
    syd  delta: random walk with s.d. 3.2 Hz per 30 s (Matsos Nat. Phys. 2025: "drifts by
         sigma_delta ~ 2 pi x 3.2 Hz between calibrations"; random-walk SHAPE ASSUMED);
         eta*Omega: random walk with s.d. 1e-3 per 30 s (Valahu SM: "fractional standard
         deviation of 1e-3 ... between successive Rabi frequency calibrations"; servo interval
         and shape ASSUMED = 30 s, walk)

Tracker tables are built at a WRONG noise level k_model = ``K_MODEL_FACTOR`` x k (the truth
sits at the table scale s = 1/1.5 = 0.667, between nodes) and OursV3 learns the scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .noise_sweep import RecalNS, SinRampDrift, drift_of
from .sbs_v2 import SPSAV2

K_MODEL_FACTOR = 1.5  # tracker noise tables built at 1.5 x the true k (not at the truth)
SYD_WALK_D_HZ = 3.2  # Hz per 30 s (Matsos Nat. Phys. 2025)
SYD_WALK_R = 1e-3  # fractional per 30 s (Valahu SM, Rabi frequency)
SYD_WALK_T = 30.0  # s


@dataclass(frozen=True)
class CalModel:
    """Published lab calibration: per-calibration delta error (Gaussian s.d. ``sd_hz`` or
    uniform +-``uni_hz``), eta*Omega error s.d. ``sd_r`` (fraction), practice period and dead
    time per calibration (s)."""

    name: str
    platform: str
    sd_hz: float = 0.0
    uni_hz: float = 0.0
    sd_r: float = 0.0
    period_s: float = 300.0
    dead_s: float = 20.0

    def draw(self, rng, n: int = 1) -> np.ndarray:
        """n calibration errors (r, d Hz), shape (n, 2)."""
        z = rng.normal(0.0, 1.0, (n, 2))
        u = rng.uniform(-1.0, 1.0, n)
        d = z[:, 1] * self.sd_hz if self.sd_hz else u * self.uni_hz
        return np.column_stack([z[:, 0] * self.sd_r, d])

    def first(self, seed: int) -> tuple[float, float]:
        """The shared t = 0 calibration error (r0, d0) of one seed (paired across rows of the
        same shape: eth10 and eth20 use the same standard normal)."""
        e = self.draw(np.random.default_rng(13000 + seed), 1)[0]
        return float(e[0]), float(e[1])


CAL = {
    "eth10": CalModel("eth10", "eth", sd_hz=10.0, period_s=300.0, dead_s=20.0),
    "eth20": CalModel("eth20", "eth", sd_hz=20.0, period_s=300.0, dead_s=20.0),
    "syd50": CalModel("syd50", "syd", uni_hz=50.0, sd_r=5e-4, period_s=30.0, dead_s=5.0),
}


@dataclass
class Walk2Drift:
    """eps and delta random walks on a grid (linear interpolation)."""

    t_grid: np.ndarray
    e_grid: np.ndarray
    d_grid: np.ndarray

    def __call__(self, t: float) -> tuple[float, float]:
        return (
            float(np.interp(t, self.t_grid, self.e_grid)),
            float(np.interp(t, self.t_grid, self.d_grid)),
        )


@dataclass
class Offset2Drift:
    """base drift + the shared first-calibration error: truth = base + (r0, d0); every
    controller starts told = (0, 0)."""

    base: object
    r0: float
    d0: float

    def __call__(self, t: float) -> tuple[float, float]:
        e, d = self.base(t)
        return (e + self.r0, d + self.d0)


def syd_walk(seed: int, t_run: float, dt: float = 0.05) -> Walk2Drift:
    rng = np.random.default_rng(5000 + seed)
    n = int(math.ceil(t_run / dt)) + 2
    tg = np.arange(n) * dt
    f = math.sqrt(dt / SYD_WALK_T)
    se = rng.normal(0.0, SYD_WALK_R * f, n - 1)
    sd = rng.normal(0.0, SYD_WALK_D_HZ * f, n - 1)
    return Walk2Drift(
        tg, np.concatenate([[0.0], np.cumsum(se)]), np.concatenate([[0.0], np.cumsum(sd)])
    )


def drift_v3(platform: str, cal: CalModel | None, seed: int, t_run: float):
    """Slow drift of one run incl. the shared first-calibration error (``cal`` None: none)."""
    if platform == "eth":
        base = drift_of("eth", seed, t_run)
    elif platform == "syd":
        base = syd_walk(seed, t_run)
    elif platform == "none":
        base = SinRampDrift(0.0, 1.0, 0.0, 0.0, 0.0)
    else:
        raise ValueError(platform)
    if cal is None:
        return Offset2Drift(base, 0.0, 0.0)
    r0, d0 = cal.first(seed)
    return Offset2Drift(base, r0, d0)


class RecalV3(RecalNS):
    """Stop and recalibrate every ``period_s`` of QEC for ``dead_s``. Interval 0 uses the
    shared t = 0 calibration (told = (0, 0); its error is already in the truth offset); every
    later calibration sets told = true slow drift at the end of the calibration + a FRESH
    error from ``cal`` (rng 31000 + seed). period inf = fixed."""

    name = "recal"

    def __init__(self, period_s, dead_s, drift, cal: CalModel, seed=0):
        super().__init__(period_s, dead_s, drift, (0.0, 0.0), seed=31000 + seed)
        self.cal = cal

    def told_offset(self, k, t, slow):
        i = self.interval(t)
        if i not in self._cal:
            if i == 0:
                self._cal[i] = (0.0, 0.0)
            else:
                tr = self.drift(self.cal_time(i))
                err = self.cal.draw(self.rng, 1)[0]
                self._cal[i] = (tr[0] + float(err[0]), tr[1] + float(err[1]))
        return self._cal[i], (0.0, 0.0)


class SPSAWide(SPSAV2):
    """``SPSAV2`` with a wider told range (+-8 %, +-120 Hz, as the tracker's grid) so a
    calibration error of up to ~3 sigma is reachable."""

    LIM = (0.08, 120.0)

    def update(self, k, rec):
        self.y[self.phase] += float(np.mean(np.asarray(rec) < 0))
        self.cnt += 1
        if self.cnt < self.n_eval:
            return
        self.y[self.phase] /= self.n_eval
        self.cnt = 0
        if self.phase == 0:
            self.phase = 1
            return
        g = (self.y[0] - self.y[1]) / (2.0 * self.delta)
        step = np.clip(-self.a * g * 100.0, -1.0, 1.0) * self.c
        step = np.clip(step, -self.max_step, self.max_step)
        lo = [-self.LIM[0], -self.LIM[1]]
        self.theta = np.clip(self.theta + step, lo, list(self.LIM))
        self.history.append((k, self.told))
        self.delta = self.rng.choice([-1.0, 1.0], 2)
        self.phase, self.y = 0, [0.0, 0.0]


SPSA_GRID = tuple(
    (a, n) for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0) for n in (30.0, 100.0, 300.0, 1000.0)
)


def paired_stats(x, y) -> dict:
    """Per-seed ratio x / y (baseline / ours): median, p10, p90, share of seeds where ours
    loses (ratio < 1), n."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
    r = x[ok] / y[ok]
    if len(r) == 0:
        return {"n": 0}
    return {
        "n": int(len(r)),
        "median": float(np.median(r)),
        "p10": float(np.quantile(r, 0.1)),
        "p90": float(np.quantile(r, 0.9)),
        "ours_loses": float(np.mean(r < 1.0)),
    }
