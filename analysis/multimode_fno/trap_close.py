"""Close-mode traps for the multi-mode compiler (new file; trap.py stays as Phase 1 uses it).

Close radial trap = radial chain (one direction, M = N, N 2-5) with at least one spectator mode
within [dlo, dhi) of the tones (default 0.03-0.3 MHz) and none closer than dlo. These traps need
the close-mode effective model (effmm_close.EffMMClose); trap.sample_trap (default) excludes them.

Rule (my choice): N uniform in 2..5, target mode p random with |b_{i0 p}| >= 0.3, addressed ion i0
random among those, eta_p = 0.05 x U[0.85, 1.15], delta = 2 pi x 10 kHz x U[0.95, 1.05],
nu_p = 2 pi x U[1.2, 3.0] MHz; the radial / axial ratio is NOT drawn uniformly but solved so that
the closest spectator sits at a drawn distance d ~ log-uniform in [dlo, dhi); rejected if
|eta_{i0 k}| > 0.12, ratio outside [1.5, 60] or more than nnear_max spectators within dhi.
"""

from __future__ import annotations

import numpy as np
import trap as TR
from scipy.optimize import brentq

DLO = TR.TWO_PI * 0.03
DHI = TR.TWO_PI * 0.3


def min_det(kind, N, i0, p, nu_p, eta_p, s_delta, ratio):
    tr = TR.make_trap(kind, N, i0, p, nu_p, eta_p, s_delta, ratio)
    return float(np.min(np.abs(tr.det_s()))) if tr.spec else np.inf, tr


def solve_ratio(N, p, nu_p, s_delta, dist, lo=1.5, hi=60.0):
    """Radial ratio so that the closest spectator is dist (rad/us) from the tones (or None)."""

    def f(r):
        return min_det("radial", N, 0, p, nu_p, TR.ETA0, s_delta, r)[0] - dist

    rs = np.geomspace(lo, hi, 80)
    vals = []
    for r in rs:
        try:
            vals.append(f(r))
        except Exception:  # unstable chain (zigzag) at small ratio
            vals.append(np.nan)
    vals = np.array(vals)
    for a in range(len(rs) - 1):
        if np.isfinite(vals[a]) and np.isfinite(vals[a + 1]) and vals[a] * vals[a + 1] < 0:
            return float(brentq(f, rs[a], rs[a + 1], xtol=1e-10))
    return None


def n_near(tr, dhi=DHI):
    return int(np.sum(np.abs(tr.det_s()) < dhi)) if tr.spec else 0


def make_close(N, p, i0, nu_p, eta_p, s_delta, dist, nnear_max=4, dhi=DHI):
    r = solve_ratio(N, p, nu_p, s_delta, dist)
    if r is None:
        return None
    tr = TR.make_trap("radial", N, i0, p, nu_p, eta_p, s_delta, r)
    if np.any(np.abs(tr.eta[i0]) > TR.ETA_MAX) or n_near(tr, dhi) > nnear_max:
        return None
    tr.kind = "radial_close"
    tr.meta["dist_MHz"] = float(dist / TR.TWO_PI)
    return tr


def sample_trap_close(rng, dlo=DLO, dhi=DHI, n_choices=(2, 3, 4, 5), nnear_max=2,
                      eta_rel=(0.85, 1.15), sd_rel=(0.95, 1.05), max_tries=2000):  # fmt: skip
    for _ in range(max_tries):
        N = int(rng.choice(n_choices))
        p = int(rng.integers(N))
        _, b = TR.radial_w(N, 4.0)
        ok = np.where(np.abs(b[:, p]) >= 0.3)[0]
        if len(ok) == 0:
            continue
        i0 = int(rng.choice(ok))
        nu_p = TR.TWO_PI * float(rng.uniform(TR.NU_LO, TR.NU_HI))
        eta_p = TR.ETA0 * float(rng.uniform(*eta_rel))
        s_delta = float(rng.uniform(*sd_rel))
        dist = float(np.exp(rng.uniform(np.log(dlo), np.log(dhi))))
        tr = make_close(N, p, i0, nu_p, eta_p, s_delta, dist, nnear_max, dhi)
        if tr is None:
            continue
        # radial mode vectors do not depend on the ratio, so the |b| check above holds
        return tr
    raise RuntimeError("no close trap found")


def sample_trap_mix(rng, p_close=0.3, nnear_max=2, **kw):
    """Training mix: close radial trap with probability p_close, else trap.sample_trap."""
    if rng.uniform() < p_close:
        return sample_trap_close(rng, nnear_max=nnear_max)
    return TR.sample_trap(rng, **kw)
