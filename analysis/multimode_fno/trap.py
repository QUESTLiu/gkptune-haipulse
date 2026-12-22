"""Traps for the multi-mode compiler: N ions, M = N modes (axial or one radial direction).

A trap = mode frequencies nu_k (rad/us), Lamb-Dicke matrix eta[i, k] (ions x modes), target ion i0,
target mode p. Only the ADDRESSED ion's row matters for the physics (one beam on ion i0); the net
sees the whole (padded) matrix plus the masks.

Sampling rule (my choice):
  kind      axial or radial (50 / 50); N in 1..NMAX (N = 1 = the single-mode case)
  nu_p      target mode frequency 2 pi x U[NU_LO, NU_HI] MHz; axial nu_z = nu_p / w_p, radial
            ratio nu_r / nu_z in U[2.5, 6], nu_z = nu_p / w_p (w = mode frequency / nu_z)
  eta       eta[i, k] = s b_ik sqrt(nu_p / nu_k), s set so eta[i0, p] = 0.05 x U[0.85, 1.15]
            (the told-eta range of Phase B); mode vector sign flipped so eta[i0, p] > 0
  i0, p     random with |b_{i0 p}| >= 0.3 (a weakly coupled ion-mode pair needs huge drive)
  rejected  any |eta[i0, k]| > ETA_MAX, or a spectator closer than DMIN to the tones:
            |nu_k - omega_L| < DMIN with omega_L = nu_p - delta.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis/multi_ion_purity"))

NMAX = 5
TWO_PI = 2 * math.pi
NU_LO, NU_HI = 1.2, 3.0  # MHz
ETA0 = 0.05
DELTA0 = TWO_PI * 0.01  # rad/us
ETA_MAX = 0.12
DMIN = TWO_PI * 0.3  # rad/us (2 pi x 300 kHz), default; validation tests closer modes too


def axial_w(N):
    import mip

    w, b, _ = mip.axial_chain(N)
    return np.asarray(w, float), np.asarray(b, float)


def radial_w(N, ratio):
    import mip

    if N == 1:
        return np.array([ratio]), np.ones((1, 1))
    w, b = mip.radial_chain(N, ratio)
    return np.asarray(w, float), np.asarray(b, float)


class Trap:
    """nus (M,), eta (N, M), i0, p, delta (rad/us); spectators = all k != p."""

    def __init__(self, nus, eta, i0, p, delta, kind="", meta=None):
        self.nus = np.asarray(nus, float)
        self.eta = np.asarray(eta, float)
        self.i0, self.p = int(i0), int(p)
        self.delta = float(delta)
        self.kind = kind
        self.meta = meta or {}
        self.N, self.M = self.eta.shape
        self.spec = [k for k in range(self.M) if k != self.p]

    @property
    def nu_p(self):
        return float(self.nus[self.p])

    @property
    def eta_p(self):
        return float(self.eta[self.i0, self.p])

    @property
    def omega_L(self):
        return self.nu_p - self.delta

    def eta_s(self):
        return np.array([self.eta[self.i0, k] for k in self.spec])

    def nu_s(self):
        return np.array([self.nus[k] for k in self.spec])

    def det_s(self):
        """Spectator detuning from the tones nu_k - omega_L (rad/us)."""
        return self.nu_s() - self.omega_L

    def to_dict(self):
        return dict(
            nus=self.nus.tolist(),
            eta=self.eta.tolist(),
            i0=self.i0,
            p=self.p,
            delta=self.delta,
            kind=self.kind,
            meta=self.meta,
        )

    @staticmethod
    def from_dict(d):
        return Trap(
            d["nus"], d["eta"], d["i0"], d["p"], d["delta"], d.get("kind", ""), d.get("meta")
        )

    def features(self, nmax=NMAX):
        """Padded net inputs: nu_k / (2 pi MHz) relative to nu_p, eta (x 10), masks."""
        nu = np.zeros(nmax)
        nu[: self.M] = self.nus / TWO_PI
        eta = np.zeros((nmax, nmax))
        eta[: self.N, : self.M] = self.eta
        mi = np.zeros(nmax)
        mi[self.i0] = 1
        mp = np.zeros(nmax)
        mp[self.p] = 1
        present = np.zeros(nmax)
        present[: self.M] = 1
        return dict(nu=nu, eta=eta, ion_mask=mi, mode_mask=mp, present=present)


def make_trap(kind, N, i0, p, nu_p, eta_p, s_delta=1.0, ratio=3.0):
    if kind == "axial":
        w, b = axial_w(N)
    else:
        w, b = radial_w(N, ratio)
    nus = nu_p * w / w[p]
    sgn = np.sign(b[i0, :])
    sgn[sgn == 0] = 1.0
    b = b * sgn[None, :]
    raw = b * np.sqrt(nu_p / nus)[None, :]
    eta = raw * (eta_p / raw[i0, p])
    return Trap(
        nus,
        eta,
        i0,
        p,
        DELTA0 * s_delta,
        kind,
        dict(N=N, ratio=ratio if kind == "radial" else None, s_delta=s_delta),
    )


def sample_trap(
    rng,
    nmax=NMAX,
    dmin=DMIN,
    kinds=("axial", "radial"),
    n_choices=None,
    eta_rel=(0.85, 1.15),
    sd_rel=(0.95, 1.05),
    max_tries=1000,
):
    for _ in range(max_tries):
        kind = kinds[rng.integers(len(kinds))]
        N = int(rng.choice(n_choices)) if n_choices is not None else int(rng.integers(1, nmax + 1))
        ratio = float(rng.uniform(2.5, 6.0))
        w, b = axial_w(N) if kind == "axial" else radial_w(N, ratio)
        p = int(rng.integers(N))
        ok = np.where(np.abs(b[:, p]) >= 0.3)[0]
        if len(ok) == 0:
            continue
        i0 = int(rng.choice(ok))
        nu_p = TWO_PI * float(rng.uniform(NU_LO, NU_HI))
        eta_p = ETA0 * float(rng.uniform(*eta_rel))
        s_delta = float(rng.uniform(*sd_rel))
        tr = make_trap(kind, N, i0, p, nu_p, eta_p, s_delta, ratio)
        if np.any(np.abs(tr.eta[i0]) > ETA_MAX):
            continue
        if len(tr.spec) and np.min(np.abs(tr.det_s())) < dmin:
            continue
        return tr
    raise RuntimeError("no trap found")
