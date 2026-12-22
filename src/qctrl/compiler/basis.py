"""Smooth pulse basis and peak cap (from analysis/effective_model/effsim.py, Phase B layout).

Each control = kb cubic B-splines (inner knots uniform on [0, 1]) times a 5 % sin^2 edge window,
so every pulse starts and ends at zero. CR: two real tone amplitudes through the hard cap
A = h u / sqrt(1 + u^2) (h 0.85 -> Omega_k = 2 |A_k| < 1.7 rad/us). CD / CS (linear solve):
one complex envelope z = Bw c, no cap map (the peak is checked and reported instead).
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline

EDGE = 0.05


def window(x):
    """5 % sin^2 edge window on x = t / T in [0, 1]."""
    x = np.clip(np.asarray(x, float), 0, 1)
    e = np.ones_like(x)
    a = x < EDGE
    e[a] = np.sin(0.5 * np.pi * x[a] / EDGE) ** 2
    b = x > 1 - EDGE
    e[b] = np.sin(0.5 * np.pi * (1 - x[b]) / EDGE) ** 2
    return e


def dwindow(x):
    x = np.clip(np.asarray(x, float), 0, 1)
    d = np.zeros_like(x)
    a = x < EDGE
    d[a] = np.pi / EDGE * np.sin(0.5 * np.pi * x[a] / EDGE) * np.cos(0.5 * np.pi * x[a] / EDGE)
    b = x > 1 - EDGE
    d[b] = (
        -np.pi
        / EDGE
        * np.sin(0.5 * np.pi * (1 - x[b]) / EDGE)
        * np.cos(0.5 * np.pi * (1 - x[b]) / EDGE)
    )
    return d


class Basis:
    """kb free coefficients per control; values / d/dx at points x in [0, 1]."""

    def __init__(self, kb: int = 24):
        self.kb = int(kb)
        n_all = self.kb + 2
        inner = np.linspace(0, 1, n_all - 2)
        self.t = np.r_[[0.0] * 3, inner, [1.0] * 3]
        self.n_all = n_all

    def _design(self, x, nu=0):
        x = np.clip(np.asarray(x, float), 0, 1)
        out = np.zeros((len(x), self.n_all))
        for j in range(self.n_all):
            c = np.zeros(self.n_all)
            c[j] = 1.0
            out[:, j] = BSpline(self.t, c, 3, extrapolate=False)(x, nu)
        return np.nan_to_num(out)[:, 1:-1]

    def mats(self, x):
        """(Bw, dBw/dx) with the window: u(x) = Bw @ c."""
        B, dB = self._design(x), self._design(x, 1)
        w, dw = window(x), dwindow(x)
        return w[:, None] * B, dw[:, None] * B + w[:, None] * dB


def cap_cr_np(u, h):
    """CR cap: real u (..., 2) -> tone amplitudes h u / sqrt(1 + u^2)."""
    u = np.asarray(u, float)
    return (h * u / np.sqrt(1 + u**2)).astype(complex)


def dcap_cr_np(u, h):
    """d/du of cap_cr_np."""
    u = np.asarray(u, float)
    return h / (1 + u**2) ** 1.5
