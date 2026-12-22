"""Multi-mode linear solve for CD and CS (from analysis/multimode_fno/cd_lin_mm.py).

Lamb-Dicke first order (CD) / second order (CS), least-norm smooth envelope (24 cubic B-splines
x 5 % sin^2 window, complex coefficients c, z = Bw c):

  CD   balanced tones A_+1 = z, A_-1 = -conj(z);  int z e^{i delta t} dt = x / eta_p (target),
       int z e^{i Delta_k t} dt = 0 for every spectator k (Delta_k = nu_k - omega_L).
  CS   tones on the second sidebands A_+2 = w, A_-2 = conj(w), w = e^{-2 i delta t} z;
       int w e^{2 i delta t} dt = i r / eta_p^2 (target), = 0 at every pair frequency
       Delta_k + Delta_l except (p, p) (spectator and target-spectator two-mode squeezing).
"""

from __future__ import annotations

import itertools

import numpy as np


def basis_ints(basis, T, omegas, n=4001):
    """M[r, j] = int phi_j(t) e^{i w_r t} dt (trapezoid on n points)."""
    t = np.linspace(0, T, n)
    Bw, _ = basis.mats(t / T)
    E = np.exp(1j * np.outer(omegas, t))
    return np.trapezoid(E[:, :, None] * Bw[None], t, axis=1)


def solve_cd(basis, T, eta_p, delta, x, det_spec=()):
    """Least-norm complex coefficients c (kb,) with z = Bw c."""
    om = np.r_[delta, np.asarray(det_spec, float)]
    M = basis_ints(basis, T, om)
    y = np.zeros(len(om), complex)
    y[0] = x / eta_p
    return M.conj().T @ np.linalg.solve(M @ M.conj().T, y)


def solve_cs(basis, T, tr, r, spectators=True):
    """CS coefficients (envelope u of w = e^{-2 i delta t} u)."""
    om = [2 * tr.delta]
    if spectators and tr.spec:
        dets = {tr.p: tr.delta}
        for k, dk in zip(tr.spec, tr.det_s(), strict=True):
            dets[k] = dk
        for k, j in itertools.combinations_with_replacement(sorted(dets), 2):
            if k == tr.p and j == tr.p:
                continue
            om.append(dets[k] + dets[j])
    M = basis_ints(basis, T, np.array(om) - 2 * tr.delta)
    y = np.zeros(len(om), complex)
    y[0] = 1j * r / tr.eta_p**2
    return M.conj().T @ np.linalg.solve(M @ M.conj().T, y)
