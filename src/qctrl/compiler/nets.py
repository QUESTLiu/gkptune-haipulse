"""CR nets: the unified multi-ion net uni_v3 (default; shared trunk + per-gate heads, the CR
head is used), the multi-ion CR-only net CR_mm_v1 (trap-conditioned) and the single-mode Phase B
net effB_CR_cap17_v1 (fallback; ignores the spectators).

uni_v3 stores params with a shared trunk ("lift", "blocks") and "heads"[gate] = (hblocks, proj1,
proj2); gate_params() turns them into plain fno_jax params for one gate (= analysis/unified_mm/
umm.gate_params). Its CR inputs are the same as CR_mm_v1's (x scale 0.1-0.5, T feature 0.7-2x,
gate one-hot CR), read from the checkpoint cfg (x_scale, t_feat) when present.

Inputs (from analysis/effective_model/train_eff.py, analysis/multimode_fno/train_mm.py and
analysis/unified_mm/umm.py):
per time point t/T, sin/cos(pi k t/T) k = 1..4, and the scaled scalars theta, log T_frac, told
eta_p / 0.05, told delta / delta0; the multi-ion net adds trap features constant in time (mode
frequencies relative to the target mode, nu_p, padded 5 x 5 eta matrix / 0.05, ion / mode /
present masks, gate one-hot). Output (200, 2) projected on the smooth basis (24 B-splines per
tone, least squares) -> coefficients (24, 2); the pulse is A = cap(Bw @ coef).

The net runs in float32 (the stored parameters are float32), whatever jax_enable_x64 is; the
projection is done in float64 numpy.
"""

from __future__ import annotations

import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np

from .basis import Basis
from .trap import DELTA0, ETA0, TWO_PI

ROOT = Path(__file__).resolve().parents[3]
X_RANGE = (0.10, 0.50)
T_RANGE = (0.70, 2.00)
ETA_PCT, DEL_PCT, OM_PCT = 0.15, 0.05, 0.15
C_TRAP = 5 + 1 + 25 + 15 + 3
GATES = ("CR", "CD", "CS")


def point_features(P, N, x_range=X_RANGE, t_range=T_RANGE):
    """P (B, 4) [theta, T_frac, s_eta, s_delta] -> (B, N, 13) (train_eff.features, gate CR;
    umm.point_feats with the checkpoint's CR x scale and T feature range)."""
    P = np.asarray(P, float)
    t = (np.arange(N) + 0.5) / N
    k = np.arange(1, 5)
    tf = np.concatenate(
        [t[:, None], np.sin(np.pi * np.outer(t, k)), np.cos(np.pi * np.outer(t, k))], 1
    )
    lo, hi = x_range
    t0, t1 = t_range
    sc = np.stack(
        [
            2 * (P[:, 0] - lo) / (hi - lo) - 1,
            2 * (np.log(P[:, 1]) - np.log(t0)) / np.log(t1 / t0) - 1,
            (P[:, 2] - 1) / ETA_PCT,
            (P[:, 3] - 1) / DEL_PCT,
        ],
        1,
    )
    B = len(P)
    return np.concatenate(
        [np.broadcast_to(tf, (B, N, tf.shape[1])), np.broadcast_to(sc[:, None, :], (B, N, 4))], -1
    ).astype(np.float64)


def trap_feats(traps, gate="CR"):
    """(B, 49) trap features (train_mm.trap_feats)."""
    out = np.zeros((len(traps), C_TRAP))
    for b, tr in enumerate(traps):
        f = tr.features()
        nu = np.where(f["present"] > 0, f["nu"] - tr.nu_p / TWO_PI, 0.0)
        g = np.zeros(3)
        g[GATES.index(gate)] = 1
        out[b] = np.concatenate(
            [
                nu,
                [tr.nu_p / TWO_PI - 2.1],
                (f["eta"] / ETA0).ravel(),
                f["ion_mask"],
                f["mode_mask"],
                f["present"],
                g,
            ]
        )
    return out


def mm_features(P, traps, N, x_range=X_RANGE, t_range=T_RANGE, gate="CR"):
    """(B, N, 62) for P [x, T_frac, s_eta, s_delta]; (B, N, 63) with the told-Omega channel
    (s_om - 1) / 0.15 last when P has a fifth column s_om = Omega / Omega_0 (uni_v4 on)."""
    P = np.atleast_2d(np.asarray(P, float))
    base = point_features(P[:, :4], N, x_range, t_range)
    tf = trap_feats(traps, gate)
    parts = [base, np.broadcast_to(tf[:, None, :], (len(P), N, C_TRAP))]
    if P.shape[1] > 4:
        om = (P[:, 4] - 1) / OM_PCT
        parts.append(np.broadcast_to(om[:, None, None], (len(P), N, 1)))
    return np.concatenate(parts, -1)


def net_point(theta, T_frac, trap, s_om=None):
    """Net point vector [x, T_frac, s_eta, s_delta(, s_om)] from the (told) trap and the told
    drive Omega / Omega_0 (a real net input for nets with omega_input; never used to rescale)."""
    v = [theta, T_frac, trap.eta_p / ETA0, trap.delta / DELTA0]
    if s_om is not None:
        v.append(s_om)
    return np.array(v, float)


def gate_params(params, gate):
    """Plain fno_jax params for one gate (identity if the net has no per-gate heads)."""
    if "heads" not in params:
        return params
    h = params["heads"][gate]
    p = {k: v for k, v in params.items() if k not in ("heads", "blocks")}
    p["blocks"] = list(params["blocks"]) + list(h["hblocks"])
    p["proj1"], p["proj2"] = h["proj1"], h["proj2"]
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CRNet:
    """One checkpoint (pickle of train_eff.save: leaves, treedef, cfg) and one gate head.
    gate CR (default), CD (small and big CD: the unified net's CD head) or CS; non-CR gates
    need a unified net. omega_input: the net takes told Omega / Omega_0 as an input (uni_v4 on)."""

    def __init__(self, path, gate="CR"):
        import jax

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from models import fno_jax

        self.path = Path(path)
        with open(self.path, "rb") as f:
            d = pickle.load(f)
        params = jax.tree_util.tree_unflatten(d["tree"], d["leaves"])
        self.cfg = d["cfg"]
        self.unified = "heads" in params
        self.gate = gate
        if gate != "CR" and not (self.unified and gate in params["heads"]):
            raise ValueError(f"{self.path.name} has no {gate} head")
        self.params = gate_params(params, gate)
        self.multimode = bool(self.cfg.get("multimode", False))
        self.omega_input = bool(self.cfg.get("omega_input", False))
        self.x_range = tuple(float(q) for q in self.cfg.get("x_scale", {}).get(gate, X_RANGE))
        self.t_range = tuple(float(q) for q in (self.cfg.get("t_feat") or {}).get(gate, T_RANGE))
        self.N = int(self.cfg["N"])
        self.modes = int(self.cfg["modes"])
        self.sha = sha256(self.path)
        basis = Basis(int(self.cfg["kb"]))
        x = (np.arange(self.N) + 0.5) / self.N
        self.Pj = np.linalg.pinv(basis._design(x))  # (kb, N), float64
        self._fwd = jax.jit(lambda p, f: fno_jax.forward(p, f, self.modes))

    def features(self, P, traps):
        P = np.atleast_2d(np.asarray(P, float))
        if P.shape[1] != (5 if self.omega_input else 4):
            raise ValueError(
                f"net point needs {5 if self.omega_input else 4} columns, got {P.shape[1]}"
            )
        if self.multimode:
            f = mm_features(P, traps, self.N, self.x_range, self.t_range, self.gate)
        else:
            f = point_features(P, self.N, self.x_range, self.t_range)
        return f.astype(np.float32)

    def coef(self, P, traps):
        """(B, kb, 2) float64 coefficients."""
        y = np.asarray(self._fwd(self.params, self.features(P, traps)), np.float64)
        return np.einsum("jn,bnc->bjc", self.Pj, y)
