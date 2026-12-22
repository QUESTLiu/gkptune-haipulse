"""Trap description for the multi-mode compiler (same format as analysis/multimode_fno/trap.py).

A trap = mode frequencies nu_k (rad/us), Lamb-Dicke matrix eta[i, k] (ions x modes), addressed
ion i0, target mode p, and the told detuning delta (rad/us). Only the addressed ion's eta row
enters the physics (one beam on ion i0); the CR net also sees the padded matrix and the masks.

``Trap.to_dict`` / ``Trap.from_dict`` use the exact dict layout of the analysis code, so point
files (e.g. analysis/multimode_fno/points_eval_mm.jsonl) load directly.
"""

from __future__ import annotations

import math

import numpy as np

NMAX = 5
TWO_PI = 2 * math.pi
NU_LO, NU_HI = 1.2, 3.0  # MHz, target-mode range of the CR net's training traps
ETA0 = 0.05
DELTA0 = TWO_PI * 0.01  # rad/us (2 pi x 10 kHz)
ETA_MAX = 0.12
DMIN = TWO_PI * 0.3  # rad/us: sampler rule (spectators >= 0.3 MHz from the tones)


class Trap:
    """nus (M,), eta (N, M), i0, p, delta (rad/us); spectators = all k != p."""

    def __init__(self, nus, eta, i0, p, delta, kind="", meta=None):
        self.nus = np.asarray(nus, float)
        self.eta = np.atleast_2d(np.asarray(eta, float))
        self.i0, self.p = int(i0), int(p)
        self.delta = float(delta)
        self.kind = kind
        self.meta = meta or {}
        self.N, self.M = self.eta.shape
        if len(self.nus) != self.M:
            raise ValueError(f"trap: {len(self.nus)} mode frequencies but eta has {self.M} modes")
        if not (0 <= self.i0 < self.N and 0 <= self.p < self.M):
            raise ValueError(f"trap: ion {self.i0} / mode {self.p} out of range")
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

    def min_spectator_mhz(self):
        """Distance of the closest spectator from the tones (MHz); inf for one mode."""
        return float(np.min(np.abs(self.det_s())) / TWO_PI) if self.spec else math.inf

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

    def with_told(self, eta_scale=1.0, delta=None):
        """Copy with the eta matrix scaled (told eta) and / or delta replaced (rad/us)."""
        return Trap(
            self.nus,
            self.eta * float(eta_scale),
            self.i0,
            self.p,
            self.delta if delta is None else float(delta),
            self.kind,
            dict(self.meta),
        )

    def single_mode(self):
        """The target mode alone (spectators removed)."""
        return Trap([self.nu_p], [[self.eta_p]], 0, 0, self.delta, "single")

    def features(self, nmax=NMAX):
        """Padded net inputs: nu_k / (2 pi MHz), eta matrix, masks."""
        if nmax < self.N or nmax < self.M:
            raise ValueError(f"trap {self.N} ions x {self.M} modes exceeds the net size {nmax}")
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


# --------------------------------------------------------------------------- chains
def axial_chain(N: int):
    """(nu_k / nu_z ascending, b (N ions, N modes), Hessian) for an axial Coulomb chain."""
    if N == 1:
        return np.array([1.0]), np.ones((1, 1)), np.ones((1, 1))

    def force(u):
        f = u.copy()
        for i in range(N):
            for j in range(N):
                if i != j:
                    f[i] -= np.sign(u[i] - u[j]) / (u[i] - u[j]) ** 2
        return f

    from scipy.optimize import fsolve

    u = fsolve(force, np.linspace(-1, 1, N) * N**0.6)
    A = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                A[i, j] = -2 / abs(u[i] - u[j]) ** 3
        A[i, i] = 1 - A[i].sum()
    w, b = np.linalg.eigh(A)
    return np.sqrt(w), b, A


def radial_chain(N: int, ratio: float):
    """Radial modes (frequencies / nu_z, descending: COM first), ratio = nu_r / nu_z."""
    if N == 1:
        return np.array([ratio]), np.ones((1, 1))
    _, _, A = axial_chain(N)
    Br = (ratio**2 + 0.5) * np.eye(N) - 0.5 * A
    w, b = np.linalg.eigh(Br)
    o = np.argsort(-w)
    return np.sqrt(w[o]), b[:, o]


def make_trap(kind, N, i0, p, nu_p, eta_p, s_delta=1.0, ratio=3.0):
    """Chain trap: target mode p at nu_p (rad/us), eta[i0, p] = eta_p, delta = DELTA0 s_delta."""
    if kind == "axial":
        w, b, _ = axial_chain(N)
    else:
        w, b = radial_chain(N, ratio)
    nus = nu_p * w / w[p]
    sgn = np.sign(b[i0, :])
    sgn[sgn == 0] = 1.0
    b = b * sgn[None, :]
    raw = b * np.sqrt(nu_p / nus)[None, :]
    eta = raw * (eta_p / raw[i0, p])
    meta = dict(N=N, ratio=ratio if kind == "radial" else None, s_delta=s_delta)
    return Trap(nus, eta, i0, p, DELTA0 * s_delta, kind, meta)


def sample_trap(rng, nmax=NMAX, dmin=DMIN, kinds=("axial", "radial"), n_choices=None,
                eta_rel=(0.85, 1.15), sd_rel=(0.95, 1.05), max_tries=1000):  # fmt: skip
    """Random trap (same rule as analysis/multimode_fno/trap.sample_trap)."""
    for _ in range(max_tries):
        kind = kinds[rng.integers(len(kinds))]
        N = int(rng.choice(n_choices)) if n_choices is not None else int(rng.integers(1, nmax + 1))
        ratio = float(rng.uniform(2.5, 6.0))
        w, b = axial_chain(N)[:2] if kind == "axial" else radial_chain(N, ratio)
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
