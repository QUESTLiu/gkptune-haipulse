"""Flat CD pulse for the robustness maps (closed, told hw; CD and CDbig points of points.json).

Flat pulse = constant-envelope tone that follows the mode frequency at the TOLD detuning,
200 slots, sampled at the slot midpoints t_k:

    Omega_x(t_k) = A cos(delta_told t_k + phi),   Omega_y(t_k) = -A sin(delta_told t_k + phi)

(cd_v2: H = delta n + eta Omega_x sx X + eta Omega_y sx P; in the frame of the mode the a^dag
coefficient is eta (Omega_x + i Omega_y) e^{i delta t} / 2, so this sign makes it constant).
Only A and phi are calibrated, at the told eta, Omega, delta, by the slot-exact closed form

    beta = -i (drive eta0 / 2) A e^{-i phi} sum_k e^{-i delta t_k} int_slot_k e^{i delta t} dt = x,

no shaping and no optimiser. drive = told eta / eta0 * told Omega / Omega0 (rmap.told_drive; H1, H2
already carry eta0). In the Lamb-Dicke model this is the exact gate D(x sx) up to a global phase,
so F(0) should be 1 up to round-off; it is checked here with the float64 map scorer (true frame,
n < K, score cutoff of rmap.SPEC). Result: 1 - F(0) <= 1e-14 at all 8 points, so no numerical
polish of (A, phi) is needed.

Output: --out-dir/flat_<gate>.npz (pid, u physical rad/us float64, A, phi, F0, peak) for
score.py --extra flat=...

    .venv/bin/python analysis/robustness_maps/make_flat.py --gate CD
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rmap

HERE = Path(__file__).resolve().parent
N_SLOTS = 200


def flat_pulse(x, T, delta, drive, eta0, A=None, phi=None):
    """(u (N, 2), A, phi). A, phi from the closed form unless given."""
    dt = T / N_SLOTS
    t0 = np.arange(N_SLOTS) * dt
    tm = t0 + dt / 2
    if A is None:
        Ik = (np.exp(1j * delta * (t0 + dt)) - np.exp(1j * delta * t0)) / (1j * delta)
        S = np.sum(np.exp(-1j * delta * tm) * Ik)  # = T * sinc-like factor, real for a full sum
        c = x / (-1j * drive * eta0 / 2 * S)  # c = A e^{-i phi}
        A, phi = float(abs(c)), float(-np.angle(c))
    ph = delta * tm + phi
    return np.stack([A * np.cos(ph), -A * np.sin(ph)], 1), A, phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=["CD", "CDbig"], required=True)
    ap.add_argument("--out-dir", type=Path, default=HERE / "pulses")
    a = ap.parse_args()
    from qctrl.physics.expm import set_expm_mode

    set_expm_mode("accurate")
    gate, sp = a.gate, rmap.SPEC[a.gate]
    pts = json.loads((HERE / "points.json").read_text())["points"][gate]
    _, cfg, *_ = rmap._build_env_ham("CD", 100.0, 20, rmap.nominal_eta())
    eta0, d0 = float(cfg.eta), float(cfg.delta_rad_per_us)
    out = {k: [] for k in ("pid", "u", "A", "phi", "F0", "peak")}
    for p in pts:
        T = rmap.GATE_T_REF["CD"] * p["T_frac"]
        delta = d0 * p["s_delta"]
        drive = rmap.told_drive("CD", p)
        u, A, phi = flat_pulse(p["x"], T, delta, drive, eta0)
        sc = rmap.MapScorer("CD", p, sp["c"], sp["K"])
        F0 = float(sc(u, [0.0], [0.0])[0, 0])
        print(
            f"{gate} pid {p['pid']} {p['label']}: A {A:.4f} rad/us, phi {phi:.4f}, F0 {F0:.15f}",
            flush=True,
        )
        for k, v in zip(out, (p["pid"], u, A, phi, F0, float(np.abs(u).max())), strict=True):
            out[k].append(v)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(a.out_dir / f"flat_{gate}.npz", **{k: np.asarray(v) for k, v in out.items()})
    print("wrote", a.out_dir / f"flat_{gate}.npz")


if __name__ == "__main__":
    main()
