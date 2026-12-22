"""Noise sweep v2: realistic ancilla readout, swept recalibration, model-free SPSA, and a real
Sydney (171Yb+) platform model.

Builds on ``noise_sweep`` (ETH noise family ``noise_k``, drifts, ``RecalNS``, capped flat-tone
engines). New pieces:

Readout (what a single ion can give a tracker every sBs round)
    de Neeve 2022 never reads the ancilla during QEC: a bright fluorescence detection scatters
    ~1000 photons and destroys the code; the reset is optical pumping (|1>_S = D5/2 -> 854 nm
    -> P3/2 -> one 393 nm photon, ~2 photons scattered in total, supp. D). The only per-round
    signal that keeps the sequence unchanged is to DETECT that repump photon (herald). The
    herald fires only on the rare outcome -1, with probability eff = 1 - (1 - eps_det)^n_ph
    (n_ph detectable photons per repump: 1 for 40Ca+, ~3 for 171Yb+), plus a background click
    p_bg per repump window. ``READOUT`` lists the variants (eps_det = single-photon detection
    efficiency of the imaging system; ASSUMED, no ETH or Sydney number published):
        ideal  projective, no extra recoil (bound; needs e.g. a second readout ion)
        h10    eps_det 10 %  (optimistic: high-NA optics)
        h1     eps_det 1 %   (realistic: NA ~0.3-0.4 lens x detector QE)
        h03    eps_det 0.3 % (pessimistic)
    Reading the spin by fluorescence every N-th round is dominated (``fluor_every_n_cost``).
    The tracker is NOT told the true herald efficiency / background: ``assumed_meas``.

Sydney platform (Matsos PRL 2024 / Nat. Phys. 2025; Valahu arXiv:2609.24147)
    g = eta Omega = 2 pi x 2.4 kHz (Nat. Phys. Eq. 1), constant amplitude, phase-modulated
    (a flat tone at the told delta IS a phase ramp); white motional dephasing Lindblad
    sqrt(Gamma) a^dag a, Gamma = 18 /s (PRL SM G); heating 0.2 quanta/s; spin T2* 8.7 s;
    static 2 pi x 18 Hz offset (PRL SM) -> used as the delta CALIBRATION error; no mains model
    published (none used); Omega drift 0.5 % / 54 s period (Valahu SM, with their servo);
    no published Sydney delta drift (ETH ramp used, ASSUMED). Reset / recoil for 171Yb+ in an
    sBs loop never published: pumping 10 us + 5 us gaps (as ETH), recoil E|alpha|^2 0.015
    (~3 scattered 369 nm photons, ASSUMED, see ``SYD_RECOIL_VAR``). Lamb-Dicke CDs (Sydney's
    eta 0.083 makes beyond-LD terms larger than at ETH: not modelled). In LD only g matters,
    so the engines keep the code's eta0 = 0.05 and set Omega_cap = g / eta0.

Cost map (cheap, exact-in-the-limit baselines)
    For quasi-static drift the logical error per cycle depends only on the CURRENT mismatch
    (told - true) = (r, d). ``CostMap`` interpolates direct-probe measurements eps(r, d) taken
    at constant mismatch; ``schedule_eps`` then averages eps over any calibration schedule and
    drift trajectory (fixed vs horizon, recal swept over period x dead time x calibration
    precision). Checked against direct fixed / recal runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .noise_sweep import (
    ETH_RATE_HZ_S,
    SinRampDrift,
    cap_engine_nvf,
    cap_engine_v2,
    drift_of,
)
from .sbs_v2 import NoiseV2

# --------------------------------------------------------------------------- readout
HERALD_BG = 1e-3  # background click per repump window (assumed, as sbs_loop_v2 h10)


def herald_meas(eps_det: float, n_ph: int = 1, p_bg: float = HERALD_BG) -> tuple:
    """Herald readout tuple for ``NoiseV2.meas``: eff = P(>= 1 detected of n_ph photons)."""
    eff = 1.0 - (1.0 - float(eps_det)) ** int(n_ph)
    return ("herald", eff, float(p_bg))


READOUT_EPS = {"h10": 0.10, "h1": 0.01, "h03": 0.003}


def readout(name: str, n_ph: int = 1) -> tuple:
    """Readout variant by name (``ideal`` or ``h10``/``h1``/``h03``; n_ph photons per repump)."""
    if name == "ideal":
        return ("ideal", 0.0)
    if name.startswith("flip"):
        return ("ideal", float(name[4:]))
    return herald_meas(READOUT_EPS[name], n_ph)


def assumed_meas(meas: tuple, seed: int, f_eff: float = 1.25, f_bg: float = 2.0) -> tuple:
    """The tracker's (wrong) readout model: herald efficiency x f_eff or / f_eff and background
    x f_bg or / f_bg (both up for (seed // 2) % 2 == 0, both down otherwise; independent of the
    noise-scale parity); ideal flip f -> f x f_bg or / f_bg (flip 0 stays 0). Default = coarse
    knowledge (eff +-25 %, background x 2); f_eff = f_bg = 1.1 = readout calibrated to 10 %."""
    up = (seed // 2) % 2 == 0
    if meas[0] == "ideal":
        return ("ideal", float(meas[1]) * (f_bg if up else 1.0 / f_bg))
    eff = min(1.0, float(meas[1]) * (f_eff if up else 1.0 / f_eff))
    return ("herald", eff, float(meas[2]) * (f_bg if up else 1.0 / f_bg))


def fluor_every_n_cost(p_rare: float, n_half: int, p_logical: float = 0.5) -> float:
    """Extra logical error per CYCLE if the spin is read by fluorescence every ``n_half`` half
    rounds with the rare outcome mapped to bright: each bright detection (~1000 photons)
    destroys the code (logical error with probability ``p_logical``)."""
    return 2.0 * p_rare * p_logical / n_half


# --------------------------------------------------------------------------- Sydney
SYD_G = 2.0 * math.pi * 2.4e-3  # rad/us, Nat. Phys. 2025 Eq. 1 (= our g = eta Omega)
SYD_G_PRL = 2.0 * math.pi * 2.0e-3  # rad/us, PRL 2024
SYD_GAMMA_PER_S = 18.0  # Lindblad sqrt(Gamma) a^dag a (PRL SM G)
SYD_HEAT = 0.2  # quanta / s
SYD_T2_US = 8.7e6  # spin T2* 8.7 s
SYD_STATIC_HZ = 18.0  # static offset in Sydney's own model -> calibration error
SYD_RECOIL_VAR = 0.015  # ASSUMED: ~3 x (369 nm absorption + emission), eta_369 ~ 0.08 radial
SYD_AMP, SYD_PERIOD = 0.005, 54.0  # Valahu SM: 0.5 % oscillation, 54 s
ETA_CODE = 0.05  # engines' internal eta (LD: only g = eta Omega matters)

SYD_BASE = NoiseV2(
    gamma_hz=SYD_GAMMA_PER_S / (4.0 * math.pi),
    t2_us=SYD_T2_US,
    heat_per_s=SYD_HEAT,
    recoil_var=SYD_RECOIL_VAR,
    meas=("ideal", 0.0),
    mains_scale=0.0,
    delta_slow_sigma_hz=0.0,
    name="syd",
)


def syd_noise_k(k: float, meas: tuple = ("ideal", 0.0)) -> NoiseV2:
    """Sydney noise with white dephasing, heating and spin-T2 rate x k (recoil and readout
    kept, as ``noise_k``)."""
    if k < 0:
        raise ValueError("k must be >= 0")
    return replace(
        SYD_BASE,
        gamma_hz=SYD_BASE.gamma_hz * k,
        t2_us=(SYD_T2_US / k) if k > 0 else None,
        heat_per_s=SYD_HEAT * k,
        meas=tuple(meas),
        name=f"syd_k{k:g}",
    )


def syd_cap(g: float = SYD_G) -> float:
    """Omega cap (rad/us) in the engines' eta0 units for a sideband rate g."""
    return g / ETA_CODE


def syd_engine_nvf(k: float, m: float = 1.0, meas=("ideal", 0.0), g: float = SYD_G, **kw):
    """Truth engine: every sBs CD = flat tone at constant g (ramp 1 us), half round = big slot
    + 2 small slots + 15 us (pumping 10 + gaps 5, assumed)."""
    kw.setdefault("cutoff", 100)
    kw.setdefault("n_flip", 4)
    kw.setdefault("ramp_us", 1.0)
    return cap_engine_nvf(syd_cap(g), m, noise=syd_noise_k(k, meas), **kw)


def syd_engine_v2(k: float, m: float = 1.0, g: float = SYD_G, dither=None, **kw):
    """Tracker-table engine (physics only, readout applied at load)."""
    kw.setdefault("cutoff", 100)
    kw.setdefault("ramp_us", 1.0)
    if dither is not None:
        kw["dither"] = dither
    return cap_engine_v2(syd_cap(g), m, noise=syd_noise_k(k), **kw)


def clamp_cap_pulses(e, step: float = 0.0025):
    """Capped-tone engines raise if a told eta*Omega is so low that the tone no longer fits its
    slot (headroom 5 %). Wrap ``e.pulses``: on that error, raise the told eps in ``step`` until
    it fits (the hardware cannot stretch the slot; counted in ``e.n_clamped``, per new told)."""
    orig = e.pulses
    e.n_clamped = 0

    def pulses(told_eff):
        try:
            return orig(told_eff)
        except ValueError:
            e.n_clamped += 1
            eps = float(told_eff[0])
            for _ in range(400):
                eps += step
                try:
                    return orig((eps, told_eff[1]))
                except ValueError:
                    continue
            raise

    e.pulses = pulses
    return e


def syd_est_family(k: float, s: float) -> NoiseV2:
    return syd_noise_k(k * s)


# --------------------------------------------------------------------------- drifts
@dataclass
class OffsetDrift:
    """base drift + a constant delta offset d0 (Hz): a calibration error at t = 0 that every
    method starts with (the told value starts at 0 = the calibrated value)."""

    base: object
    d0: float

    def __call__(self, t: float) -> tuple[float, float]:
        e, d = self.base(t)
        return (e, d + self.d0)


def drift_v2(scen: str, seed: int, t_run: float, cal_sigma_hz: float = 0.0):
    """Drift scenarios of v2 (rng 5000 + seed as ``noise_sweep.drift_of``, so ETH/fast are
    bit-identical to v1):
        eth     ETH delta ramp +-1.8 Hz/min, Oxford Omega (v1 ``eth``)
        ramp3   3 x ETH delta ramp (ASSUMED stress; v1 ``syd`` = "Sydney-like", renamed)
        fast    delta random walk 1 Hz/sqrt(s) (stress)
        sydney  Sydney Omega 0.5 % / 54 s (Valahu) + ETH delta ramp (no Sydney number, assumed)
    ``cal_sigma_hz`` > 0: add a constant delta calibration error d0 ~ N(0, sigma)
    (rng 13000 + seed)."""
    if scen == "ramp3":
        base = drift_of("syd", seed, t_run)
    elif scen == "sydney":
        rng = np.random.default_rng(5000 + seed)
        ph = float(rng.uniform(0, 2 * math.pi))
        u = float(rng.uniform(-1.0, 1.0))
        base = SinRampDrift(SYD_AMP, SYD_PERIOD, ph, 0.0, u * ETH_RATE_HZ_S)
    else:
        base = drift_of(scen, seed, t_run)
    if cal_sigma_hz > 0:
        d0 = float(np.random.default_rng(13000 + seed).normal(0.0, cal_sigma_hz))
        return OffsetDrift(base, d0)
    return base


# --------------------------------------------------------------------------- cost map
class CostMap:
    """eps(r, d): logical error per cycle at a constant mismatch r = told eta*Omega relative
    error minus truth (fraction), d = told delta - true delta (Hz). Bilinear interpolation on
    the measured grid; outside the grid the nearest edge value (flagged by ``out_frac``)."""

    def __init__(self, r_grid, d_grid, eps):
        self.r = np.asarray(r_grid, dtype=float)
        self.d = np.asarray(d_grid, dtype=float)
        self.eps = np.asarray(eps, dtype=float)
        assert self.eps.shape == (len(self.r), len(self.d))
        self.n_out = 0
        self.n_eval = 0

    def __call__(self, r, d) -> np.ndarray:
        r = np.atleast_1d(np.asarray(r, dtype=float))
        d = np.atleast_1d(np.asarray(d, dtype=float))
        out = (r < self.r[0]) | (r > self.r[-1]) | (d < self.d[0]) | (d > self.d[-1])
        self.n_out += int(out.sum())
        self.n_eval += r.size
        rc = np.clip(r, self.r[0], self.r[-1])
        dc = np.clip(d, self.d[0], self.d[-1])
        i = np.clip(np.searchsorted(self.r, rc) - 1, 0, len(self.r) - 2)
        j = np.clip(np.searchsorted(self.d, dc) - 1, 0, len(self.d) - 2)
        tr = (rc - self.r[i]) / (self.r[i + 1] - self.r[i])
        td = (dc - self.d[j]) / (self.d[j + 1] - self.d[j])
        E = self.eps
        return (
            (1 - tr) * (1 - td) * E[i, j]
            + tr * (1 - td) * E[i + 1, j]
            + (1 - tr) * td * E[i, j + 1]
            + tr * td * E[i + 1, j + 1]
        )

    @property
    def out_frac(self) -> float:
        return self.n_out / max(self.n_eval, 1)


def mismatch(told: tuple[float, float], truth: tuple[float, float]) -> tuple[float, float]:
    """(r, d) with r = (1 + told_e) / (1 + true_e) - 1 (the CD amplitude error) and
    d = told_delta - true_delta (Hz)."""
    return (1.0 + told[0]) / (1.0 + truth[0]) - 1.0, told[1] - truth[1]


@dataclass
class Schedule:
    """Periodic stop-and-recalibrate: QEC for ``period_s``, then a calibration of ``dead_s``;
    the told value after each calibration = truth at its end + Gaussian error (sigma_r,
    sigma_d Hz). t = 0 starts with a calibration with the same error model (the first one is
    not counted as dead time). period = inf: fixed (calibrated once)."""

    period_s: float
    dead_s: float = 0.0
    sigma_r: float = 0.0
    sigma_d: float = 0.0

    @property
    def dead_frac(self) -> float:
        if not math.isfinite(self.period_s):
            return 0.0
        return self.dead_s / (self.period_s + self.dead_s)


def eth_short_cal_sigma(
    dead_s: float, per_shot_hz: float = 50.0, shot_s: float = 250e-6, floor_hz: float = 0.0
) -> float:
    """delta calibration error from N = dead / shot repeats of ETH's short sequence ("50 Hz
    precision with a < 250 us sequence", de Neeve 2022 supp.), shot-noise limited, combined
    with a systematic floor (ETH quotes +-10-20 Hz accuracy for its 20 s routine)."""
    n = max(1.0, dead_s / shot_s)
    return math.sqrt(per_shot_hz**2 / n + floor_hz**2)


def schedule_eps(
    cmap: CostMap,
    drift,
    sched: Schedule,
    t_run: float,
    rng,
    dt: float = 0.05,
    horizon: float | None = None,
    loss_per_cal: float = 0.0,
    t_cycle_s: float = 150e-6,
    told0: tuple[float, float] | None = None,
) -> dict:
    """Average logical error per QEC cycle over the first ``horizon`` (default ``t_run``) of
    QEC up time for one drift trajectory and one schedule (cost-map model). Calibration c
    (c = 0 at t = 0, free) sets told = truth at its end + error; QEC between calibrations.
    ``loss_per_cal``: logical failure probability charged for every calibration stop (QEC
    stops; the state is lost and re-prepared), spread over the QEC cycles of one period.
    Returns eps (up-time mean), eps_loss (with the stop charge), n_cal, dead_frac."""
    T = t_run if horizon is None else min(horizon, t_run)
    n = max(1, int(round(T / dt)))
    h = T / n
    t_up = (np.arange(n) + 0.5) * h
    P, D = sched.period_s, sched.dead_s
    fin = math.isfinite(P)
    c = np.floor(t_up / P).astype(int) if fin else np.zeros(n, dtype=int)
    t_lab = t_up + c * D
    n_cal = int(c.max()) + 1
    t_cal = np.array([0.0] + [(i + 1) * (P + D) for i in range(n_cal - 1)]) if fin else [0.0]
    ev = (
        drift.vec if hasattr(drift, "vec") else (lambda ts: np.array([drift(float(t)) for t in ts]))
    )
    tc = ev(np.asarray(t_cal, dtype=float))
    er = rng.normal(0, 1, (n_cal, 2)) * np.array([sched.sigma_r, sched.sigma_d])
    told = tc + er
    if told0 is not None:  # the t = 0 setting is given (e.g. nominal, with the truth offset)
        told[0] = np.asarray(told0, dtype=float)
    tr = ev(t_lab)
    tl = told[c]
    r = (1.0 + tl[:, 0]) / (1.0 + tr[:, 0]) - 1.0
    d = tl[:, 1] - tr[:, 1]
    eps = float(np.mean(cmap(r, d)))
    eps_loss = eps + (loss_per_cal * t_cycle_s / P if (loss_per_cal and fin) else 0.0)
    return {"eps": eps, "eps_loss": eps_loss, "n_cal": n_cal - 1, "dead_frac": sched.dead_frac}


class TabDrift:
    """A drift tabulated on a grid (linear interpolation; ``vec`` evaluates arrays):
    speeds up ``schedule_eps`` sweeps. dt 0.05 s is far below every drift time scale used."""

    def __init__(self, drift, t_max: float, dt: float = 0.05):
        self.t = np.arange(0.0, t_max + 2 * dt, dt)
        v = np.array([drift(float(x)) for x in self.t])
        self.e, self.d = v[:, 0], v[:, 1]

    def vec(self, ts) -> np.ndarray:
        ts = np.asarray(ts, dtype=float)
        return np.column_stack([np.interp(ts, self.t, self.e), np.interp(ts, self.t, self.d)])

    def __call__(self, t: float) -> tuple[float, float]:
        r = self.vec([t])[0]
        return (float(r[0]), float(r[1]))


def quantiles(x, qs=(0.1, 0.5, 0.9)) -> list[float]:
    x = np.asarray(x, dtype=float)
    return [float(np.quantile(x, q)) for q in qs]


# --------------------------------------------------------------------------- wrong family
SKEW = {"gamma": 1.5, "t2_rate": 1.25, "heat": 1.3, "mains": 0.8, "recoil": 0.7}


def skew_family(nz: NoiseV2) -> NoiseV2:
    """The tracker's wrong-SHAPE noise model: channel ratios off (white dephasing x 1.5, spin
    T2 rate x 1.25, heating x 1.3, mains x 0.8, recoil x 0.7; fixed in advance, as
    ``sbs_v3_noise.ETH_SKEW`` but applied to the model instead of the truth)."""
    return replace(
        nz,
        gamma_hz=nz.gamma_hz * SKEW["gamma"],
        t2_us=None if not nz.t2_us else nz.t2_us / SKEW["t2_rate"],
        heat_per_s=nz.heat_per_s * SKEW["heat"],
        mains_scale=nz.mains_scale * SKEW["mains"],
        recoil_var=nz.recoil_var * SKEW["recoil"],
        name=nz.name + "_skew",
    )
