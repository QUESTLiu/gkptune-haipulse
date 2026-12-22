"""Short interleaved delta probes as a lab baseline: ``run_ft.py`` unchanged
plus the ``ProbeKF`` controller.

Row names: ``recalsp<t_p>x<P>`` (probe t_p s after every P s of QEC, sigma = sigma_row *
sqrt(20 / t_p)) and ``recalsph<t_p>x<P>`` (same, probes 2x more precise). Everything else
(arguments, seeds, output layout, checkpoints, progress files) as ``run_ft.py``.

    python run_sp.py --setting k1 --cal eth20 --ctrls recalsp1x7.5,recalsp20x150 ... --root D
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_ft as R  # noqa: E402

from qctrl.gkp.full_test import ETH_RATE_HZ_S, WALK_HZ_RTS  # noqa: E402
from qctrl.gkp.noise_sweep_v3 import RecalV3  # noqa: E402

T_ANCHOR = 20.0  # s, the published 20-s calibration (Fluehmann & Home 2020)


def parse_sp(name: str):
    """'recalsp0.25x1.875' -> (t_p, P, sigma factor); 'recalsph..' -> factor 0.5."""
    body = name[len("recalsp") :]
    fac = 1.0
    if body.startswith("h"):
        body, fac = body[1:], 0.5
    tp, p = body.split("x")
    return float(tp), float(p), fac


class ProbeKF(RecalV3):
    """Stop every ``P`` s of QEC for a ``t_p``-s delta probe; combine all probes with a Kalman
    filter on (delta, ramp rate) that knows the true walk, ramp bound and probe noise; told
    delta = filter prediction (linear ramp feed-forward). Told eta*Omega = true value at the
    last probe (perfect, as RecalV3). Probe errors use RecalV3's rng stream and draw call."""

    name = "recalsp"

    def __init__(self, t_p, period_s, drift, cal, seed=0, fac=1.0):
        super().__init__(period_s, t_p, drift, cal, seed=seed)
        self.t_p = float(t_p)
        self.fac = float(fac)
        self.sig = fac * math.sqrt(T_ANCHOR / self.t_p)  # multiplies the cal draw (sd_hz)
        self.q = WALK_HZ_RTS**2
        self.x = np.zeros(2)
        self.Pm = np.diag([cal.sd_hz**2, ETH_RATE_HZ_S**2 / 3.0])
        self.t_x = 0.0
        self.done = 0
        self._cal = {0: (0.0, 0.0)}
        self.hist = []  # (t_k, y_k, delta_hat after update)

    def _predict(self, dt):
        F = np.array([[1.0, dt], [0.0, 1.0]])
        self.x = F @ self.x
        self.Pm = F @ self.Pm @ F.T + np.array([[self.q * dt, 0.0], [0.0, 0.0]])

    def _advance(self, i):
        for j in range(self.done + 1, i + 1):
            tj = self.cal_time(j)
            self._predict(tj - self.t_x)
            self.t_x = tj
            tr = self.drift(tj)
            err = self.cal.draw(self.rng, 1)[0]
            y = tr[1] + self.sig * float(err[1])
            r2 = (self.sig * self.cal.sd_hz) ** 2
            s = self.Pm[0, 0] + r2
            K = self.Pm[:, 0] / s
            self.x = self.x + K * (y - self.x[0])
            self.Pm = self.Pm - np.outer(K, self.Pm[0, :])
            self._cal[j] = (float(tr[0] + err[0]), float(self.x[0]))
            self.hist.append((tj, y, float(self.x[0])))
            self.done = j

    def told_delta(self, t):
        i = self.interval(t)
        self._advance(i)
        return float(self.x[0] + self.x[1] * (t - self.t_x))

    def told_offset(self, k, t, slow):
        i = self.interval(t)
        d = self.told_delta(t)
        return (self._cal[i][0], d), (0.0, 0.0)


_make_ctrl = R.make_ctrl


def make_ctrl(name, seed, drift, e, meas, extra):
    if name.startswith("recalsp"):
        tp, p, fac = parse_sp(name)
        return ProbeKF(tp, p, drift, R.cal_model(), seed=seed, fac=fac)
    return _make_ctrl(name, seed, drift, e, meas, extra)


R.make_ctrl = make_ctrl

if __name__ == "__main__":
    R.main()
