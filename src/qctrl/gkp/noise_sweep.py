"""Does in-QEC drift tracking gain more when the hardware noise is lower?

Pieces on top of the existing sBs loop (``sbs_v2`` + ``correction_compare.EngineNVF`` truth,
``sbs_v3_noise.OursV3`` tracker, ``probes`` direct logical metric); no new simulator:

* ``noise_k(k, flip)``: every de Neeve noise channel x k (white motional dephasing, mains
  amplitude, slow delta spread, spin T2 RATE, heating); the repump recoil is kept as is
  (it is a photon kick, not a "noise level"); readout = projective with a symmetric flip
  ``flip`` that is NOT scaled (a readout choice, 0 = perfect). k = 1, flip 0.01 is ``ETH_V2``.
* ``est_family(k, s, flip)``: the tracker's noise model at its nuisance scale s = the same
  family at k * s (recoil and flip fixed, as the truth family).
* drift scenarios from the literature,
  every drift is zero at t = 0 (calibrated at the start):
    eth    delta: linear ramp, rate ~ U(-1.8, +1.8) Hz/min per run (Fluehmann 2019: "up to
           1.8 Hz/min"); eta*Omega: Oxford (Ballance 2016) +-0.2 % sinusoid, period 8 min,
           random phase, plus -0.05 %/h slope (no ETH number exists; assumption)
    syd    eta*Omega: 0.5 % amplitude sinusoid, period 54 s, random phase (Valahu 2026);
           delta: the ETH ramp x 3, rate ~ U(-5.4, +5.4) Hz/min (assumption)
    fast   delta: random walk 1 Hz/sqrt(s) (charging surface-trap regime: STRESS for ETH);
           eta*Omega: as eth
* ``RecalNS``: periodic stop-and-recalibrate (perfect by default), ETH practice 20 s every
  5 min: up [0, P), dead [P, P + D), up [P + D, 2P + D), ... ; the start (t = 0) is calibrated
  for free, like every other method.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .measure import CDPulse, min_jump_cd_omega
from .sbs_loop import ToldPulseSet
from .sbs_v2 import DT_SLOT, ETH_V2, GAMMA3_HZ, T_SMALL_ETH, FixedV2, NoiseV2, RecalV2

T2_ETH_US = 1700.0
HEAT_ETH = 10.0
SLOW_SIGMA_ETH = 6.0
SCENARIOS = ("eth", "syd", "fast")


# --------------------------------------------------------------------------- noise family
def noise_k(k: float, flip: float = 0.0, base: NoiseV2 = ETH_V2) -> NoiseV2:
    """de Neeve noise with every channel x k except the recoil (kept) and the readout flip."""
    if k < 0:
        raise ValueError("k must be >= 0")
    return replace(
        base,
        gamma_hz=GAMMA3_HZ * k,
        t2_us=(T2_ETH_US / k) if k > 0 else None,
        heat_per_s=HEAT_ETH * k,
        mains_scale=1.0 * k,
        delta_slow_sigma_hz=SLOW_SIGMA_ETH * k,
        meas=("ideal", float(flip)),
        name=f"ns_k{k:g}_f{flip:g}",
    )


def est_family(k: float, s: float, flip: float = 0.0) -> NoiseV2:
    """Tracker model at nuisance scale s: the truth family at k * s (recoil, flip fixed)."""
    return noise_k(k * s, flip)


def scale_small(e, m: float):
    """Both small sBs CDs x m (as ``small_cd.scaled_small_engine``), big CD unchanged; works
    for ``EngineV2`` (tables) and ``EngineNVF`` (truth). Returns e."""
    e.m_small = float(m)
    if m != 1.0:
        eps = e.eps_small * m
        ns = int(round(T_SMALL_ETH / DT_SLOT))
        e.small0 = CDPulse(min_jump_cd_omega(1j * eps, T_SMALL_ETH, ns), DT_SLOT, 1j * eps)
        e.told_pulses = ToldPulseSet(e.big0, e.small0)
        e._pc.clear()
    return e


# --------------------------------------------------------------------------- drifts
@dataclass
class SinRampDrift:
    """eps(t) = a (sin(w t + phi) - sin phi) + slope_e t ; delta(t) = rate_d t (Hz)."""

    amp_e: float
    period_e_s: float
    phase_e: float
    slope_e: float
    rate_d: float

    def __call__(self, t: float) -> tuple[float, float]:
        w = 2.0 * math.pi / self.period_e_s
        e = self.amp_e * (math.sin(w * t + self.phase_e) - math.sin(self.phase_e))
        return (e + self.slope_e * t, self.rate_d * t)


@dataclass
class WalkDrift:
    """delta = random walk on a grid (linear interpolation), eps from ``eps_part``."""

    t_grid: np.ndarray
    d_grid: np.ndarray
    eps_part: SinRampDrift

    def __call__(self, t: float) -> tuple[float, float]:
        return (self.eps_part(t)[0], float(np.interp(t, self.t_grid, self.d_grid)))


OXF_AMP, OXF_PERIOD, OXF_SLOPE = 0.002, 480.0, -0.0005 / 3600.0
ETH_RATE_HZ_S = 1.8 / 60.0
SYD_AMP, SYD_PERIOD = 0.005, 54.0
FAST_D = 1.0  # Hz / sqrt(s)


def drift_of(scen: str, seed: int, t_run: float, dt_walk: float = 0.05):
    """Seeded drift for one run (rng = 5000 + seed, so paired across methods and k)."""
    rng = np.random.default_rng(5000 + seed)
    ph = float(rng.uniform(0, 2 * math.pi))
    u = float(rng.uniform(-1.0, 1.0))
    if scen == "eth":
        return SinRampDrift(OXF_AMP, OXF_PERIOD, ph, OXF_SLOPE, u * ETH_RATE_HZ_S)
    if scen == "syd":
        return SinRampDrift(SYD_AMP, SYD_PERIOD, ph, 0.0, 3.0 * u * ETH_RATE_HZ_S)
    if scen == "fast":
        n = int(math.ceil(t_run / dt_walk)) + 2
        tg = np.arange(n) * dt_walk
        steps = rng.normal(0.0, FAST_D * math.sqrt(dt_walk), n - 1)
        dg = np.concatenate([[0.0], np.cumsum(steps)])
        return WalkDrift(tg, dg, SinRampDrift(OXF_AMP, OXF_PERIOD, ph, OXF_SLOPE, 0.0))
    if scen == "nodrift":
        return SinRampDrift(0.0, 1.0, 0.0, 0.0, 0.0)
    raise ValueError(scen)


# --------------------------------------------------------------------------- baselines
class FixedCal(FixedV2):
    """Calibrated once at t = 0 with a calibration error ``err`` = (eps, Hz) (0 = perfect)."""

    name = "fixed"

    def __init__(self, err=(0.0, 0.0)):
        self.err = (float(err[0]), float(err[1]))

    def told_offset(self, k, t, slow):
        return self.err, (0.0, 0.0)


class RecalNS(RecalV2):
    """Stop and recalibrate every ``period_s`` of QEC for ``dead_s``; told = drift at the end of
    the calibration + Gaussian error (``sigma``; default perfect). t = 0 is calibrated for free
    (as every method). Up intervals: [0, P), [P + D, 2P + D), ..."""

    name = "recal"

    def __init__(self, period_s, dead_s, drift, sigma=(0.0, 0.0), seed=0):
        super().__init__(period_s, dead_s, drift, sigma, seed)

    def interval(self, t: float) -> int:
        """Index of the up interval containing t (or the calibration just before it)."""
        if t < self.P:
            return 0
        return 1 + int((t - self.P) // (self.P + self.Dd))

    def up(self, t) -> bool:
        if t < self.P:
            return True
        return ((t - self.P) % (self.P + self.Dd)) >= self.Dd

    def cal_time(self, i: int) -> float:
        return 0.0 if i == 0 else self.P + (i - 1) * (self.P + self.Dd) + self.Dd

    def told_offset(self, k, t, slow):
        i = self.interval(t)
        if i not in self._cal:
            tr = self.drift(self.cal_time(i))
            err = self.rng.normal(0, 1, 2) * np.asarray(self.sigma)
            self._cal[i] = (tr[0] + err[0], tr[1] + err[1])
        return self._cal[i], (0.0, 0.0)

    def dead_fraction(self, t_run: float) -> float:
        n = 0.0
        t = self.P
        while t < t_run:
            n += min(self.Dd, t_run - t)
            t += self.P + self.Dd
        return n / t_run


def probe_starts_up(ctrl, n_cyc: int, n_probe: int, n_probes: int, rng, tc: float) -> list[int]:
    """Uniform probe starts; for ``RecalNS`` only probes that sit in ONE up interval."""
    if not isinstance(ctrl, RecalNS):
        hi = n_cyc - n_probe
        return sorted(int(x) for x in rng.integers(0, hi + 1, n_probes))
    out: list[int] = []
    for _ in range(200_000):
        if len(out) >= n_probes:
            break
        s = int(rng.integers(0, n_cyc - n_probe - 3))
        t0, t1 = s * tc, (s + n_probe + 3) * tc
        if ctrl.up(t0) and ctrl.up(t1) and ctrl.interval(t0) == ctrl.interval(t1):
            out.append(s)
    return sorted(out)


def wall_rate(eps_cycle: float, t_cycle_s: float, dead_frac: float = 0.0) -> float:
    """Logical errors per wall-clock second: QEC runs only in up time, so
    eps per cycle x cycles per second x (1 - dead fraction)."""
    return eps_cycle / t_cycle_s * (1.0 - dead_frac)


def lifetime_cycles(eps: float) -> float:
    """Logical lifetime in cycles for an error eps per cycle (P decays as (1 - 2 eps)^n)."""
    if eps <= 0:
        return math.inf
    return -1.0 / math.log(max(1.0 - 2.0 * eps, 1e-300))


# ------------------------------------------------------------------ fastest pulses under a cap
NOMINAL_BIG_PEAK = 1.6794879071726487  # rad/us: peak of the 50 us smoothest big CD (cap_fast.json)
DT_TONE = 0.25  # us


def flat_cap_cd(
    x: complex,
    eta: float,
    delta: float,
    cap: float,
    t_slot: float,
    ramp_us: float = 0.0,
    dt=DT_TONE,
):
    """Fastest exact CD under |Omega| <= cap (Omega in rad/us, H = eta Omega sigma_x X): a tone
    (laser at the told delta) from t = 0 with sin^2 on/off ramps of ``ramp_us`` and a flat top
    of as many dt slots as needed (none if the ramps alone suffice), zero afterwards; amplitude
    set so that beta = x exactly. A told eta*Omega
    change moves the LENGTH (longer pulse). Returns (pulse over ``t_slot``, tone length in us)."""
    n = int(round(t_slot / dt))
    t = (np.arange(n) + 0.5) * dt
    t0 = np.arange(n) * dt
    if delta == 0:
        integ = np.full(n, dt, dtype=np.complex128)
    else:
        integ = (np.exp(1j * delta * (t0 + dt)) - np.exp(1j * delta * t0)) / (1j * delta)
    a = -0.5j * eta * np.exp(-1j * delta * t) * integ  # beta per unit amplitude per slot
    nr = int(round(ramp_us / dt))
    up = np.sin(0.5 * math.pi * (np.arange(nr) + 0.5) / nr) ** 2 if nr else np.zeros(0)
    target = abs(complex(x)) * (1 - 1e-12)
    for p in range(0, n - 2 * nr + 1):
        env = np.concatenate([up, np.ones(p), up[::-1]])
        k = len(env)
        if k == 0:
            continue
        c = complex(np.dot(env, a[:k]))
        if abs(c) * cap >= target:
            w = np.zeros(n, dtype=np.complex128)
            w[:k] = complex(x) / c * env * np.exp(-1j * delta * t[:k])
            return CDPulse(np.stack([w.real, w.imag], axis=1), dt, complex(x), delta), k * dt
    raise ValueError("slot too short for this CD under the cap")


def cap_slots(x_big, x_small, cap, ramp_us=0.0, eta=None, head: float = 1.05):
    """Slot lengths (us, multiples of DT_SLOT) for the big and small capped CDs: nominal tone
    length x ``head`` (room for a longer pulse for an eta*Omega drift down to ~-4.5 %)."""
    from .measure import DELTA0, ETA0

    eta = ETA0 if eta is None else eta
    out = []
    for x in (x_big, 1j * x_small):
        L0 = flat_cap_cd(x, eta, DELTA0, cap, 400.0, ramp_us)[1]
        L = max(L0 * head, L0 + 2 * DT_TONE)
        out.append(max(DT_SLOT, math.ceil(L / DT_SLOT - 1e-9) * DT_SLOT))
    return tuple(out)


def _cap_init(self, cap, m, delta_gkp, gaps_us, kw, ramp_us=0.0):
    d2 = delta_gkp**2
    xb = math.sqrt(math.pi / 2) * math.cosh(d2)
    xs = math.sqrt(math.pi / 2) * math.sinh(d2) / 2.0 * m
    tb, ts = cap_slots(xb, xs, cap, ramp_us)
    kw = dict(kw, delta_gkp=delta_gkp, t_big_us=tb, t_small_us=ts, t_half_us=tb + 2 * ts + gaps_us)
    return xb, xs, tb, ts, kw


class _CapMixin:
    """Big and small sBs CDs = ``flat_cap_cd`` at the told (eps, delta); cached per told."""

    def _setup_cap(self, cap, m, xb, xs, tb, ts, ramp_us=0.0):
        self.cap, self.m_small, self.t_big_slot, self.t_small_slot = cap, m, tb, ts
        self.ramp_us = ramp_us
        self.x_big, self.eps_small = xb, xs  # eps_small here already includes m
        self.small0 = flat_cap_cd(1j * xs, _eta(0.0), _dlt(0.0), cap, ts, ramp_us)[0]
        self.big0 = flat_cap_cd(xb, _eta(0.0), _dlt(0.0), cap, tb, ramp_us)[0]
        self._pc = {}

    def pulses(self, told_eff):
        key = (round(told_eff[0], 9), round(told_eff[1], 6))
        p = self._pc.get(key)
        if p is None:
            eta, d = _eta(told_eff[0]), _dlt(told_eff[1])
            p = (
                flat_cap_cd(self.x_big, eta, d, self.cap, self.t_big_slot, self.ramp_us)[0],
                flat_cap_cd(1j * self.eps_small, eta, d, self.cap, self.t_small_slot, self.ramp_us)[
                    0
                ],
            )
            self._pc[key] = p
            if len(self._pc) > 20000:
                self._pc.clear()
        return p

    def tone_lengths(self, told=(0.0, 0.0)):
        eta, d = _eta(told[0]), _dlt(told[1])
        return (
            flat_cap_cd(self.x_big, eta, d, self.cap, self.t_big_slot, self.ramp_us)[1],
            flat_cap_cd(1j * self.eps_small, eta, d, self.cap, self.t_small_slot, self.ramp_us)[1],
        )


def _eta(eps):
    from .measure import ETA0

    return ETA0 * (1.0 + eps)


def _dlt(dhz):
    from .sbs_loop import delta_of_hz

    return delta_of_hz(dhz)


def cap_engine_v2(
    cap: float, m: float = 1.0, gaps_us: float = 15.0, delta_gkp=0.30, ramp_us: float = 0.0, **kw
):
    """EngineV2 (tables) with the fastest capped flat-tone CDs; half round = big slot + 2 small
    slots + repump 10 us + gaps 5 us (``gaps_us`` = 15)."""
    from .sbs_v2 import EngineV2

    class EngineCapV2(_CapMixin, EngineV2):
        pass

    xb, xs, tb, ts, kw2 = _cap_init(None, cap, m, delta_gkp, gaps_us, kw, ramp_us)
    e = EngineCapV2(**kw2)
    e._setup_cap(cap, m, xb, xs, tb, ts, ramp_us)
    return e


def cap_engine_nvf(
    cap: float, m: float = 1.0, gaps_us: float = 15.0, delta_gkp=0.30, ramp_us: float = 0.0, **kw
):
    """EngineNVF (truth: time-resolved spin flip in the big CD) with the capped flat tones."""
    from .correction_compare import EngineNVF

    class EngineCapNVF(_CapMixin, EngineNVF):
        pass

    xb, xs, tb, ts, kw2 = _cap_init(None, cap, m, delta_gkp, gaps_us, kw, ramp_us)
    e = EngineCapNVF(**kw2)
    e._setup_cap(cap, m, xb, xs, tb, ts, ramp_us)
    return e
