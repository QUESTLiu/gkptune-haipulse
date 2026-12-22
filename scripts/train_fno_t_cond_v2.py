"""T-conditioned v2 retrain — per-instance T ∝ |x| with distributional-robust loss.

Sibling of `scripts/train_fno_end2end_lindblad.py`. The parent trainer is
NOT modified. This script:
  - warm-starts from jid280664 (dist-robust) with c_in 75 → 76 pad
  - turns on `unified_T_cond=True` (adds the T_norm input channel)
  - samples T per instance as T_sample = T_ref(gate) · |x| / x_ref(gate),
    floored at T_floor
  - keeps the distributional-robust loss (average over η/Ω/γ perturbations)

Per-step protocol:
  1. Sample gate uniformly ∈ {CD, CS, CR}
  2. Sample batch_size x-values from that gate's [α_low, α_high]
  3. Compute T_sample per element (per the scaling law)
  4. Build obs with gate one-hot, γ_norm, T_norm, η_norm, Ω_norm
  5. FNO forward → pulse per sample; dt per sample = T_sample / N_slots
  6. Distributional-robust loss (average over n_perturbations of (η, Ω, γ))
  7. Adam step

See `analysis/t_cond/DESIGN.md` for the physics motivation and Part 6 risks.
"""

from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import pickle
import signal
import sys
import time
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in [str(PROJECT_ROOT), str(PROJECT_ROOT / "src")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from engine.lindblad_propagator import (  # noqa: E402
    channel_trace_fidelity,
    propagate_lindblad,
)
from models.fno_jax import (  # noqa: E402
    attach_film_to_warmstart,
    init_film_params,
)
from models.fno_jax import film_forward as fno_film_forward  # noqa: E402
from models.fno_jax import forward as fno_forward  # noqa: E402
from models.fno_jax import init_params as fno_init_params  # noqa: E402
from qctrl.envs import QCMEnv  # noqa: E402
from qctrl.physics import (  # noqa: E402
    build_hamiltonian,
    build_target,
    subspace_target,
    trace_fidelity,
)
from qctrl.physics.block_propagate import (  # noqa: E402
    make_block_solver,
    make_full_solver,
    make_parity_sector_solver,
)
from qctrl.physics.cd_exact import cd_trace_F  # noqa: E402
from qctrl.physics.expm import set_expm_mode  # noqa: E402
from qctrl.physics.propagate import propagate  # noqa: E402
from scripts.train_fno_end2end_lindblad import (  # noqa: E402
    HW_AMP_CAP_RAD_PER_US,
    UNIFIED_GATE_SPEC,
    _ham_kwargs,
    _load_env_cfg,
    _target_kwargs,
    _unified_onehot_vec,
    build_obs_batch,
    cr_target_of,
    load_jax_fno_checkpoint,
    save_jax_fno_checkpoint,
    set_cr_target,
    warm_start_pad_lift,
)

jax.config.update("jax_enable_x64", False)


def _forward_maybe_film(
    params: dict, obs_batch: jnp.ndarray, modes: int, film_cond: jnp.ndarray | None
) -> jnp.ndarray:
    """Wrapper: dispatch to film_forward when the params carry a FiLM MLP.

    obs_batch: (B, T, c_in) as usual.
    film_cond: (B, cond_dim) or None.  When present AND params have
               'film_mlp', use FiLM path; otherwise fall back to plain
               fno_forward (backwards-compatible with all pre-v38 ckpts).
    """
    if "film_mlp" in params and film_cond is not None:
        return fno_film_forward(params, obs_batch, film_cond, modes)
    return fno_forward(params, obs_batch, modes)


# ----------------------------------------------------------------------
# Per-gate T scaling law (from DESIGN.md Part 1)
# ----------------------------------------------------------------------
GATE_T_REF = {"CD": 100.0, "CR": 300.0, "CS": 1300.0}  # HyPulse native T (µs)
GATE_X_REF = {"CD": 0.50, "CR": 0.50, "CS": 0.40}  # HyPulse tuned x_ref
T_FLOOR = 50.0  # geometric-bound floor
# Power of eta in each gate's drive coupling: CD (eta*Omega folded into the
# cd_v1 control) and CR (g_eff = eta) are linear, CS (eta^2/4) is quadratic.
GATE_DRIVE_EXP = {"CD": 1, "CR": 1, "CS": 2}
T_LOW_NORM = 50.0  # T_norm normalizer low
T_HIGH_NORM = 1300.0  # T_norm normalizer high

# v35-specialist: when non-empty, restricts training + eval to this subset
# of gates.  main() sets this from args.gates_only.  Default None means
# all gates active (v25 behavior).
ACTIVE_GATES: list[str] | None = None


GATE_SAMPLE_P: list[float] | None = None  # set from --gate-weights (None = uniform)

# v37 per-gate simulation (opt-in; empty = every gate uses --cutoff, old behaviour).
GATE_CUTOFF: dict[str, int] = {}  # --gate-cutoff
GATE_SOLVER: dict[str, object] = {}  # gate -> (pulse, dt, drive, drift) -> U, training (remat)
GATE_EVAL_FID: dict[str, object] = {}  # gate -> jitted batch closed F (no remat)


def _gate_cut(gate: str, default: int) -> int:
    """Simulation cutoff of `gate` (--gate-cutoff), else the global --cutoff."""
    return int(GATE_CUTOFF.get(gate, default))


def _parse_gate_map(text: str, cast=float) -> dict:
    """'CD=100,CR=20' -> {'CD': 100, 'CR': 20} (gate names upper-cased)."""
    out = {}
    for tok in (t.strip() for t in text.split(",") if t.strip()):
        k, v = tok.split("=")
        k = k.strip().upper()
        if k not in GATE_T_REF:
            raise SystemExit(f"unknown gate {k!r} in {text!r}")
        out[k] = cast(v)
    return out


def _val_alphas(gate: str, args) -> np.ndarray:
    """Validation gate parameters: linspace(alpha_low, alpha_high, --val-grid-size) plus the
    extra values of --val-extra-x for this gate (e.g. 'CD=1.2533', several joined by ':')."""
    spec = UNIFIED_GATE_SPEC[gate]
    xs = list(np.linspace(spec["alpha_low"], spec["alpha_high"], args.val_grid_size))
    extra = getattr(args, "val_extra_x", "") or ""
    for tok in (t.strip() for t in extra.split(",") if t.strip()):
        g, vals = tok.split("=")
        if g.strip().upper() == gate:
            xs += [float(v) for v in vals.split(":") if v.strip()]
    return np.asarray(xs)


def _choose_gate(rng: np.random.Generator) -> str:
    """Gate for one batch; uniform unless --gate-weights (same rng draw count either way)."""
    return str(rng.choice(_active_gates(), p=GATE_SAMPLE_P))


def _active_gates() -> list[str]:
    return ACTIVE_GATES if ACTIVE_GATES else list(GATE_T_REF.keys())


def _sample_T(gate: str, x: float) -> float:
    """T_sample(gate, x) = T_ref · |x| / x_ref, floored at T_FLOOR."""
    return max(T_FLOOR, GATE_T_REF[gate] * abs(x) / GATE_X_REF[gate])


def _t_input(fno_cfg, gate, T_us):
    """T input channel value, using the encoding stored in the checkpoint.

    "relative": log2(T / T_native(gate)), so 0.5x -> -1 and 2x -> +1 for every
    gate. Otherwise the legacy global map over [T_low_norm, T_high_norm].
    """
    T_us = np.asarray(T_us, dtype=np.float64)
    if fno_cfg.get("T_encoding") == "relative":
        return np.log2(T_us / float(fno_cfg["gate_T_ref"][gate]))
    lo = float(fno_cfg.get("T_low_norm") or T_LOW_NORM)
    hi = float(fno_cfg.get("T_high_norm") or T_HIGH_NORM)
    return 2.0 * (T_us - lo) / (hi - lo) - 1.0


def _T_norm(T_us: float) -> float:
    """Linear remap to [−1, +1] over the [T_LOW_NORM, T_HIGH_NORM] range."""
    return 2.0 * (T_us - T_LOW_NORM) / (T_HIGH_NORM - T_LOW_NORM) - 1.0


def _norms(fno_cfg, gamma_hz, eta, omega):
    """Trainer-compatible obs normalizations (matches train_fno_end2end_lindblad.py:2219-2224)."""
    if fno_cfg.get("gamma_encoding") == "log":
        lo, hi = float(fno_cfg["gamma_low"]), float(fno_cfg["gamma_high"])
        g = np.maximum(np.asarray(gamma_hz, dtype=np.float64), 1e-6)
        gamma_norm = 2.0 * (np.log(g) - np.log(lo)) / (np.log(hi) - np.log(lo)) - 1.0
    else:
        gamma_norm = (gamma_hz - 20.0) / 20.0
    eta_norm = None
    omega_norm = None
    if bool(fno_cfg.get("hw_cond", False)):
        eta_low = float(fno_cfg["eta_low"])
        eta_high = float(fno_cfg["eta_high"])
        omega_low = float(fno_cfg["omega_low"])
        omega_high = float(fno_cfg["omega_high"])
        eta_norm = 2.0 * (eta - eta_low) / (eta_high - eta_low) - 1.0
        omega_norm = 2.0 * (omega - omega_low) / (omega_high - omega_low) - 1.0
    return gamma_norm, eta_norm, omega_norm


def _x_wide_features(x, lo, hi, n_harm):
    """(B, 1 + 2H) wide gate-parameter features: z = 2(x-lo)/(hi-lo) - 1, then
    sin(pi k (z+1)/2) and cos(pi k (z+1)/2), k = 1..H (k = 1 is one-to-one on [lo, hi])."""
    z = 2.0 * (np.asarray(x, dtype=np.float64) - lo) / (hi - lo) - 1.0
    ang = np.pi * np.arange(1, n_harm + 1)[None, :] * (z[:, None] + 1.0) / 2.0
    return np.concatenate([z[:, None], np.sin(ang), np.cos(ang)], axis=1).astype(np.float32)


def _obs_batch(fno_cfg, gate, env, alphas, **kw):
    """build_obs_batch + the v37 wide gate-parameter channels (only for --x-wide ckpts).

    Without fno_cfg["x_wide"] this is exactly build_obs_batch (old ckpts unchanged).
    With it, gates listed in x_wide see their old x features at x clipped to the env range
    and get 1 + 2H extra channels appended last; other gates get zeros there.
    """
    xw = fno_cfg.get("x_wide") or {}
    if not xw:
        return build_obs_batch(env, alphas, **kw)
    xs = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
    n_harm = int(fno_cfg["x_wide_harmonics"])
    if gate in xw:
        lo_env, hi_env = (float(v) for v in env._active_gate_range())
        base = build_obs_batch(env, np.clip(xs, lo_env, hi_env), **kw)
        lo, hi = (float(v) for v in xw[gate])
        extra = _x_wide_features(xs, lo, hi, n_harm)
    else:
        base = build_obs_batch(env, xs, **kw)
        extra = np.zeros((len(xs), 1 + 2 * n_harm), dtype=np.float32)
    B, T, _ = base.shape
    return np.concatenate([base, np.broadcast_to(extra[:, None, :], (B, T, extra.shape[1]))], -1)


def _drift_in(fno_cfg, cfg, T_us, delta_scale=1.0):
    """drift_phase_rad input (delta * T, told delta) for drift-phase models, else None."""
    if not bool(fno_cfg.get("drift_phase_channel", False)):
        return None
    return np.asarray(float(cfg.delta_rad_per_us) * np.asarray(delta_scale) * np.asarray(T_us))


def _delta_norm(fno_cfg, delta_scale):
    """δ input channel: multiplier δ/δ0 mapped to [-1, +1]; None if not hw-delta."""
    if not bool(fno_cfg.get("hw_delta", False)):
        return None
    lo, hi = float(fno_cfg["delta_scale_low"]), float(fno_cfg["delta_scale_high"])
    return 2.0 * (delta_scale - lo) / (hi - lo) - 1.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--init-checkpoint",
        required=True,
        type=str,
        help="Warm-start ckpt (jid280664 dist-robust, c_in=75).",
    )
    p.add_argument("--out", required=True, type=str)
    p.add_argument("--log", required=True, type=str)
    p.add_argument("--n-steps", default=5000, type=int)
    p.add_argument("--batch-size", default=6, type=int)
    p.add_argument("--lr", default=1e-4, type=float)
    p.add_argument(
        "--lr-final",
        default=None,
        type=float,
        help="If set: cosine decay of the physics lr from --lr to --lr-final over --n-steps "
        "(after --lr-warmup-steps linear warmup from 0). Default: constant --lr.",
    )
    p.add_argument(
        "--lr-warmup-steps",
        default=0,
        type=int,
        help="Linear lr warmup steps (only with --lr-final); softens the fresh Adam state.",
    )
    p.add_argument(
        "--hw-edge-frac",
        default=0.0,
        type=float,
        help="--hw-cond training: each of eta, Omega, delta is independently snapped to an "
        "edge of its range (+-range, random sign) with this probability, otherwise uniform. "
        "0 = plain uniform (old behaviour, same rng draws). 0.5 -> 1/8 of samples are corners.",
    )
    p.add_argument(
        "--cd-exact-loss",
        action="store_true",
        help="v43: CD training loss from the closed-form displacement F (qctrl.physics.cd_exact, "
        "exact, no matrix exponentials, ~100x cheaper, so large batches). Needs --gates-only CD, "
        "closed system, no hidden errors. Validation stays on the solver.",
    )
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--val-every", default=200, type=int)
    p.add_argument("--val-grid-size", default=13, type=int)
    p.add_argument(
        "--drift-phase-channel",
        action="store_true",
        help="Add sin/cos(delta*T) input channels (zero-init, step 0 = warm start): the "
        "drift turn during the gate, so T between training points is not new to the net.",
    )
    p.add_argument(
        "--hw-cond",
        action="store_true",
        help="Hardware-aware: add eta, Omega, delta input channels (zero-init, so step 0 "
        "reproduces the warm start), sample them per training example within the ranges "
        "below, and simulate each example with its own hardware. Best ckpt = highest "
        "worst-case F over a {low, nominal, high}^3 grid of told hardware.",
    )
    p.add_argument(
        "--frame-target",
        action="store_true",
        help="Score gates in the frame rotating with the told motional drift: target = "
        "exp(-i delta T a†a) U_target. The drift turn delta*T is tracked in software, "
        "so non-native T and told delta changes become learnable.",
    )
    p.add_argument(
        "--hw-exact-rescale",
        action="store_true",
        help="Divide the pulse by the told drive scale (eta/eta0)^k * Omega/Omega0, which "
        "compensates told eta/Omega exactly; the network then only learns the rest.",
    )
    p.add_argument(
        "--val-T-fracs",
        default="",
        type=str,
        help="Comma list of T/T_native values; best ckpt = worst-case F over them (and "
        "over the hw grid if --hw-cond).",
    )
    p.add_argument(
        "--gamma-range",
        default="",
        type=str,
        help="'lo,hi' in Hz: sample motional dephasing log-uniformly per example, feed it "
        "as a log-scaled input, simulate each example at its gamma. --nominal-gamma-hz is "
        "the center (paper value) and the default for evaluation.",
    )
    p.add_argument(
        "--gamma-warmstart-hz",
        default=0.0,
        type=float,
        help="The constant gamma (Hz) the warm start was trained at (legacy encoding).",
    )
    p.add_argument(
        "--T-encoding",
        default="",
        choices=("", "global", "relative"),
        help="T input encoding. 'relative' = log2(T/T_native) per gate. '' keeps the "
        "warm start's encoding.",
    )
    p.add_argument(
        "--cr-target",
        choices=["plain", "z"],
        default="plain",
        help="CR target: plain = CR(theta) (all models before v43); z = CR(theta) x "
        "exp(-i (theta/2) sigma_z). Stored in fno_cfg['cr_target'].",
    )
    p.add_argument(
        "--teacher-glob",
        default="",
        type=str,
        help="npz files from scripts/gen_teacher_pulses.py (refined pulses) for BC; "
        "several patterns separated by commas.",
    )
    p.add_argument(
        "--bc-steps",
        default=0,
        type=int,
        help="Pure behaviour-cloning steps on the teacher pulses before physics training.",
    )
    p.add_argument("--bc-lr", default=1e-3, type=float, help="Adam lr of the BC phase.")
    p.add_argument("--bc-batch", default=32, type=int, help="Batch size of the BC phase.")
    p.add_argument(
        "--bc-weight",
        default=0.0,
        type=float,
        help="Weight of the BC loss added to the physics loss after the BC phase.",
    )
    p.add_argument("--eta-range-pct", default=15.0, type=float)
    p.add_argument("--omega-range-pct", default=15.0, type=float)
    p.add_argument("--delta-range-pct", default=10.0, type=float)
    p.add_argument(
        "--delta-sigma",
        default=0.0,
        type=float,
        help="Hidden residual relative error on the detuning delta (drift H_d).",
    )
    p.add_argument(
        "--val-jitter-pct",
        default=0.0,
        type=float,
        help="If > 0, the best ckpt is chosen by worst-case F over an eta x Omega "
        "grid of {-p, 0, +p} percent at native T (mean over gates), not nominal F.",
    )
    p.add_argument(
        "--n-perturbations",
        default=4,
        type=int,
        help="Monte-Carlo samples over (η, Ω, γ) per training step.",
    )
    p.add_argument("--eta-sigma", default=0.05, type=float)
    p.add_argument("--omega-sigma", default=0.05, type=float)
    p.add_argument("--gamma-sigma", default=0.10, type=float)
    p.add_argument("--nominal-gamma-hz", default=18.0, type=float)
    p.add_argument(
        "--nominal-eta",
        default=None,
        type=float,
        help="Default: eta of the gate env yamls (ETH 0.05).",
    )
    p.add_argument("--nominal-omega", default=1.0, type=float)
    p.add_argument("--cutoff", default=15, type=int, help="simulation Fock cutoff")
    p.add_argument(
        "--score-levels",
        default=None,
        type=int,
        help="score F only on qubit x {n < K} (K levels; default = cutoff = full space). "
        "F = |Tr(P U_t^dag U P)| / 2K, targets built at --cutoff.",
    )
    p.add_argument(
        "--gate-cutoff",
        default="",
        help="v37: per-gate simulation cutoff, e.g. 'CD=100,CR=20,CS=20' (gates not listed "
        "use --cutoff). Training, validation and best-ckpt selection use each gate's own value.",
    )
    p.add_argument(
        "--gate-score",
        default="",
        help="v37: per-gate score levels K (F on qubit x {n < K}), e.g. 'CD=45,CR=15,CS=15' "
        "(gates not listed use --score-levels). Stored in the ckpt as gate_score_levels.",
    )
    p.add_argument(
        "--block-solver",
        default="",
        help="v37: comma list of gates simulated with the exact sigma_x-block solver "
        "(qctrl.physics.block_propagate; CD: one c x c chain via parity, CS: two; CR: two "
        "sigma_z (x) (-1)^n sectors). Closed "
        "system only (gamma = 0). Same unitary as the full solver up to round-off.",
    )
    p.add_argument(
        "--remat-gates",
        default="",
        help="v37: comma list of gates whose 200-slot propagation is wrapped in "
        "jax.checkpoint (backward recomputes each slot's expm: ~1.3x time, far less memory).",
    )
    p.add_argument(
        "--x-wide",
        default="",
        help="v37: wide gate-parameter encoding, e.g. 'CD=2.6'. Adds 1 + 2*H input channels "
        "(zero-init, appended last): z = 2x/x_max - 1 and sin/cos(pi k (z+1)/2), k = 1..H, "
        "zero for gates not listed. The old x features of a listed gate see x clipped to the "
        "env range (CD [0, 1]), since they repeat with period 1 in x and would alias big x. "
        "Step 0 = warm start for x inside the env range.",
    )
    p.add_argument(
        "--vmap-gates",
        default="",
        help="v37: comma list of gates (with --block-solver/--remat-gates) whose batch and "
        "perturbations are vmapped (run in parallel on the GPU) instead of lax.map "
        "(one after another). Same values; memory = batch x n_perturbations propagations.",
    )
    p.add_argument("--x-wide-harmonics", default=4, type=int, help="H for --x-wide.")
    p.add_argument(
        "--val-extra-x",
        default="",
        help="v37: extra validation gate parameters per gate on top of the uniform grid, e.g. "
        "'CD=1.2533' (GKP stabilizer CD); several values joined by ':'. Used in every "
        "validation and in best-ckpt selection.",
    )
    p.add_argument(
        "--bc-phase-gates",
        default="",
        help="v37: comma list of gates whose teachers are used in the BC phase (--bc-steps); "
        "default all teacher gates (old behaviour). The per-step BC pull (--bc-weight) "
        "still uses every gate's teachers.",
    )
    p.add_argument(
        "--bc-anchor-self",
        default="",
        help="v37: comma list of gates NOT in --bc-phase-gates whose outputs are held at the "
        "warm start during the BC phase: their BC target is the warm-start model's own "
        "pre-tanh output at their teacher inputs (shared weights would otherwise drift).",
    )
    p.add_argument(
        "--val-between",
        type=int,
        default=0,
        help="Opt-in: N random in-between validation points per gate (x, T, eta, Omega, delta "
        "uniform inside the training ranges, off the grid). Logged at every validation; the "
        "best ckpt then maximises min(grid worst, in-between worst) per gate. 0 = off.",
    )
    p.add_argument("--val-between-seed", type=int, default=20261031)
    p.add_argument(
        "--val-edge-T-fracs",
        default="",
        help="Opt-in (v45): extra T fractions, e.g. 0.70,0.72,0.75: the told hw grid (same x, "
        "cells mean over x) is also scored there. --val-T-fracs stays as it is, so the old "
        "numbers remain comparable. Needs --val-between.",
    )
    p.add_argument(
        "--val-corner-T-fracs",
        default="",
        help="Opt-in (v45): T fractions at which all box corners (x, eta, Omega, delta) are "
        "scored point by point (not a mean over x). Needs --val-between.",
    )
    p.add_argument(
        "--val-short-between",
        type=int,
        default=0,
        help="Opt-in (v45): N random points with T in [--t-low-frac, --t-short-high], hardware "
        "and x uniform (own seed --val-short-seed). Needs --val-between.",
    )
    p.add_argument("--val-short-seed", type=int, default=20261216)
    p.add_argument(
        "--t-short-high",
        type=float,
        default=0.778,
        help="Top of the short-T band for --t-short-share and --val-short-between.",
    )
    p.add_argument(
        "--t-short-share",
        type=float,
        default=0.0,
        help="Opt-in (v45, v25 sampler): this share of the non-replay batch draws T uniform in "
        "[--t-low-frac, --t-short-high]. 0 = old sampler, same rng draws.",
    )
    p.add_argument(
        "--corner-share",
        type=float,
        default=0.0,
        help="Opt-in (v45, --hw-cond): this share of the batch sits on a box corner: x, eta, "
        "Omega, delta all at a range end. T is not touched. 0 = same rng draws as before.",
    )
    p.add_argument(
        "--val-between-exclude",
        default=str(PROJECT_ROOT / "analysis/heldout_final/points.json"),
        help="held-out points json: the run fails if an in-between point coincides with one, "
        "or if the file is missing (--val-between > 0).",
    )
    p.add_argument(
        "--resume-state",
        default="",
        help="Opt-in full-state resume file (params, Adam state incl. the lr-schedule count, "
        "step, numpy / JAX RNG states, best-so-far, history). Saved after BC, at every "
        "validation, every --resume-every steps, and on SIGUSR1 (then the run exits with code "
        "99); if the file exists at start, the run continues exactly from it (no step-0 "
        "eval / baseline save, no BC phase). A finished run marks it done and exits at once.",
    )
    p.add_argument("--resume-every", type=int, default=0, help="extra state saves every N steps")
    p.add_argument(
        "--stop-after",
        type=int,
        default=0,
        help="save the resume state and exit (code 99) after this physics step (tests / ops)",
    )
    p.add_argument(
        "--softmin-tau",
        type=float,
        default=0.0,
        help="v39: physics loss = soft worst case tau*log(mean exp((1-F)/tau)) over the batch "
        "(and perturbations) instead of -mean F; e.g. 0.01. 0 = mean (default, old runs).",
    )
    p.add_argument(
        "--bc-weight-final",
        type=float,
        default=-1.0,
        help="v39: BC pull weight decays linearly from --bc-weight (step 1) to this (last "
        "step). < 0 = constant --bc-weight (default).",
    )
    p.add_argument(
        "--bc-t-curriculum",
        default="",
        help="v36e: 'GATE:F0:STEPS[,...]' - in the BC pull of the main loop, GATE's teachers are "
        "used only if T / T_native >= f(step), f falling linearly from F0 at step 1 to 0 at "
        "STEPS (e.g. 'CR:0.8:2000': long-T teachers first, short-T ones phased in). Default: off.",
    )
    p.add_argument(
        "--gate-weights",
        default="",
        help="per-gate batch sampling weights, e.g. 'CD=1,CR=2,CS=1' (default uniform)",
    )
    p.add_argument("--lambda-smooth", default=1e-3, type=float)
    p.add_argument(
        "--modes-override", default=0, type=int, help="Override FNO modes; 0 = use ckpt's modes."
    )
    p.add_argument(
        "--amp-headroom",
        type=float,
        default=None,
        help="Model output = H * amp_T * tanh(raw), so pulses may exceed amp_T by H (weaker "
        "told hardware needs stronger pulses). Stored in the ckpt as amp_headroom. Default: "
        "keep the init ckpt's value (1.0 for old ckpts = old behaviour). If it differs from "
        "the init ckpt, the last layer is scaled by H_old/H so small pulses are unchanged.",
    )
    p.add_argument(
        "--amp-cap",
        default=float(HW_AMP_CAP_RAD_PER_US),
        type=float,
        help="Per-gate amp_bound clamp (rad/µs). Default = HW_AMP_CAP=6.0.",
    )
    p.add_argument(
        "--t-ref-cd",
        default=100.0,
        type=float,
        help="CD gate T_ref (µs). Default 100 (HyPulse-native). Scale up 10× to "
        "make peaks Sydney-realistic (2π · 2.4 kHz = 0.015 rad/µs sideband).",
    )
    p.add_argument("--t-ref-cr", default=300.0, type=float, help="CR T_ref (µs).")
    p.add_argument("--t-ref-cs", default=1300.0, type=float, help="CS T_ref (µs).")
    p.add_argument(
        "--t-high-norm",
        default=1300.0,
        type=float,
        help="T_norm upper bound (µs). Bump when using 10× T_refs so T_norm still "
        "spans [-1, +1] over the training range.",
    )
    p.add_argument(
        "--warmup-steps",
        default=2000,
        type=int,
        help="Steps at fixed T = native (curriculum stage A).",
    )
    p.add_argument(
        "--ramp-steps",
        default=2000,
        type=int,
        help="Steps to linearly ramp T_range_frac from 0 → 1 (stage B).",
    )
    # v2.5 sampling flags — decouple T from x + add native-T replay.
    # Defaults preserve v2 behavior exactly (sampling-mode="v2").
    p.add_argument(
        "--sampling-mode",
        default="v2",
        choices=("v2", "v25"),
        help="v2 = T = T_ref·|x|/x_ref (default, backward-compatible).  "
        "v25 = T sampled uniformly in [t-low-frac·T_ref, t-high-frac·T_ref] "
        "INDEPENDENTLY of x, plus t-replay-frac of the batch is forced to "
        "T = T_ref (native-T replay to keep eval-relevant T in every batch).",
    )
    p.add_argument(
        "--t-low-frac",
        default=0.5,
        type=float,
        help="v25 only: lower bound of T-range as fraction of T_ref.",
    )
    p.add_argument(
        "--t-high-frac",
        default=2.0,
        type=float,
        help="v25 only: upper bound of T-range as fraction of T_ref.",
    )
    p.add_argument(
        "--t-replay-frac",
        default=0.20,
        type=float,
        help="v25 only: fraction of each batch clamped to T = T_ref, so "
        "eval-relevant T never leaves the training distribution.",
    )
    p.add_argument(
        "--eval-mode",
        default="native",
        choices=("native", "analytical"),
        help="v29 addition: 'native' evaluates every gate at T_ref (v25 default, "
        "backwards-compatible). 'analytical' evaluates each input at T = "
        "T_ref * |x|/x_ref floored at T_FLOOR (matches the v2 sampler + "
        "reflects the deployment scenario where the user asks for a per-x "
        "duration).  When training with --sampling-mode v2, --eval-mode "
        "analytical closes the train/eval-T mismatch that killed v3-sydney.",
    )
    p.add_argument(
        "--rotating-output",
        action="store_true",
        help="Rotate the output pulse per slot by m * told delta * (T_native - T) * t/T "
        "(m = 1 CD, 2 CS, 0 CR): the net then only needs the interaction-picture pulse, "
        "which is nearly T-independent for CD/CS. Identity at native T (step 0 = warm start).",
    )
    p.add_argument(
        "--rotate-pre-tanh",
        action="store_true",
        help="With --rotating-output: rotate the pre-tanh net output instead of the pulse, "
        "pulse = H amp tanh(R(theta) raw). Keeps every channel inside the same box "
        "|u| <= H as GRAPE in the physical (lab) frame (rotating the pulse after tanh can "
        "reach sqrt(2) H) and BC targets are exact (no clipping). Same at native T.",
    )
    p.add_argument(
        "--fold-T-input",
        action="store_true",
        help="When --T-encoding changes the warm start's T encoding, add w_T * (old - new) "
        "native-T input to each gate's one-hot lift column, so step 0 reproduces the warm "
        "start exactly at native T for every gate (v36).",
    )
    p.add_argument(
        "--init-random",
        action="store_true",
        help="v34-fresh: use RANDOM weights instead of warm-starting from "
        "--init-checkpoint. The ckpt is still read to get the architecture "
        "spec (c_in, c_out, width, modes, n_layers, unified_gates, "
        "gamma-cond, T-cond, hw-cond flags), but the weights are freshly "
        "initialized.  Use this when the warmstart basin is too far from "
        "the target regime (e.g. analytical-T after v25 independent-T).",
    )
    p.add_argument(
        "--gates-only",
        default="",
        type=str,
        help="v35-specialist: comma-separated subset of {CD, CS, CR} to "
        "train on.  Both training samples and eval iterate only over this "
        "subset.  Default '' (empty) means train on all three gates as "
        "before.  Use e.g. --gates-only CD to test whether a single-gate "
        "analytical-T specialist can escape the dt-range contamination "
        "that killed v29/v32/v34.",
    )
    # v38 FiLM: inject T_norm into every FNO block via a small MLP.
    p.add_argument(
        "--film-conditioning",
        action="store_true",
        help="v38: enable FiLM conditioning on T_norm.  Adds a small MLP "
        "that reads a (B, 1) T_norm vector and produces per-block (scale, "
        "shift) applied inside every FNO block.  Init as identity (default) "
        "so warmstarted ckpts still reproduce the source forward pass at "
        "step 0.",
    )
    p.add_argument(
        "--film-hidden-dim",
        default=64,
        type=int,
        help="v38: FiLM MLP hidden width.",
    )
    p.add_argument(
        "--film-init-scale",
        default=0.0,
        type=float,
        help="v38: FiLM output-layer weight scale.  0.0 = strict identity.",
    )
    # v31-gkp: extend training ranges to reach GKP-relevant displacements
    # (sqrt(pi/2) ~= 1.253).  Defaults preserve v25's ranges exactly.
    p.add_argument(
        "--alpha-high-cd",
        default=None,
        type=float,
        help="v31-gkp: override CD alpha_high (default uses UNIFIED_GATE_SPEC's 0.5).",
    )
    p.add_argument(
        "--alpha-high-cs",
        default=None,
        type=float,
        help="v31-gkp: override CS r_high (default 0.4).",
    )
    p.add_argument(
        "--alpha-high-cr",
        default=None,
        type=float,
        help="v31-gkp: override CR theta_high (default 0.5).",
    )
    p.add_argument(
        "--low-n-levels",
        default=0,
        type=int,
        help="Extra low-n score: trace F on qubit x {n < K_low} (e.g. 3-5); 0 = off (default, "
        "old loss). Training F = (1-w) F(n < K) + w F(n < K_low), w = --low-n-weight. "
        "Validation also logs the low-n worst F per gate.",
    )
    p.add_argument(
        "--low-n-weight", default=0.5, type=float, help="w of the low-n score (with K_low > 0)."
    )
    p.add_argument(
        "--select-metric",
        default="trace",
        choices=("trace", "combined", "min"),
        help="Best-ckpt score per cell: trace = F(n < K) (old); combined = the training mix "
        "(1-w) F + w F_low; min = min(F, F_low). Worst over cells as before. combined/min "
        "need --low-n-levels.",
    )
    p.add_argument(
        "--expm",
        default="jax",
        choices=("jax", "accurate"),
        help="Slot exponential: jax (old; float32 error up to ~2e-3 per slot at |dt H|_1 "
        "~7.8, e.g. CS at native T: up to 3.4e-3 in F) or accurate (qctrl.physics.expm: "
        "ceil scaling, same cost). Training and validation.",
    )
    p.add_argument(
        "--val-precision",
        default="f32",
        choices=("f32", "f64"),
        help="Validation simulation precision (pulses still from the float32 net). f64 "
        "matches numpy/QuTiP to ~1e-10; ~2-5x slower on CPU.",
    )
    return p.parse_args()


def _load_and_pad_ckpt(path: str, target_c_in: int, rng: jax.Array) -> tuple[dict, dict]:
    """Load a source ckpt and pad its lift-conv weight to target_c_in."""
    source_params, source_cfg = load_jax_fno_checkpoint(path)
    fresh_params, _ = fno_init_params(
        rng,
        c_in=target_c_in,
        c_out=int(source_cfg["c_out"]),
        width=int(source_cfg["width"]),
        n_layers=int(source_cfg["n_layers"]),
        modes=int(source_cfg["modes"]),
    )
    padded = warm_start_pad_lift(fresh_params, source_params, source_config=None)
    # New fno_cfg: same as source but with c_in bumped + unified_T_cond=True
    new_cfg = dict(source_cfg)
    new_cfg["c_in"] = target_c_in
    new_cfg["unified_T_cond"] = True
    new_cfg["T_low_norm"] = T_LOW_NORM
    new_cfg["T_high_norm"] = T_HIGH_NORM
    new_cfg["gate_T_ref"] = GATE_T_REF
    new_cfg["gate_x_ref"] = GATE_X_REF
    new_cfg["T_floor"] = T_FLOOR
    return padded, new_cfg


def nominal_eta() -> float:
    """Nominal Lamb-Dicke factor = eta of the unified CD env yaml (ETH: 0.05)."""
    stem = UNIFIED_GATE_SPEC["CD"]["env_yaml_stem"]
    return float(_load_env_cfg(PROJECT_ROOT / "configs" / "env" / f"{stem}.yaml").eta)


def _build_env_ham(gate: str, T_us: float, cutoff: int, eta_override: float | None = None):
    """Build (env, cfg, H_d, H1, H2, dt) for a given gate at a specific T_us.

    When `eta_override` is not None, `cfg.eta` is overwritten BEFORE env/ham
    build.  For CS this changes the `cs_v1` Hamiltonian's spin-motion
    coupling; for CR the same value is threaded into `g_eff` for
    `eq2_cr_v1`.  For CD (`cd_v1`) η is not a builder kwarg, so the override
    has no direct Hamiltonian effect but is still stored on cfg for
    downstream introspection (metrics, logs).
    """
    spec = UNIFIED_GATE_SPEC[gate]
    cfg = _load_env_cfg(PROJECT_ROOT / "configs" / "env" / f"{spec['env_yaml_stem']}.yaml")
    if eta_override is not None:
        cfg.eta = float(eta_override)
    n_int = int(cfg.num_intervals)
    orig_dt = float(cfg.interval_size)
    orig_amp = float(cfg.amp_bound)
    cfg.interval_size = T_us / n_int
    cfg.amp_bound = orig_amp * orig_dt / cfg.interval_size
    env = QCMEnv(cfg)
    ham_kw = dict(_ham_kwargs(cfg))
    ham_kw["cutoff"] = int(cutoff)
    H_d, (H1, H2), _ = build_hamiltonian(cfg.hamiltonian_model, **ham_kw)
    return env, cfg, H_d, H1, H2, float(cfg.interval_size)


def _sample_perturbation(key, eta_sigma, omega_sigma, gamma_sigma, delta_sigma):
    """Multiplicative scalings on (η, Ω, γ, δ) for distributional-robust loss."""
    k = jax.random.split(key, 4)
    eta_s = 1.0 + eta_sigma * jax.random.normal(k[0])
    omega_s = 1.0 + omega_sigma * jax.random.normal(k[1])
    gamma_s = jnp.maximum(1.0 + gamma_sigma * jax.random.normal(k[2]), 0.0)
    delta_s = 1.0 + delta_sigma * jax.random.normal(k[3])
    return eta_s, omega_s, gamma_s, delta_s


def _fid(U, U_t):
    """Trace F of U; stacked targets U_t (k, d, d) give (k,), one F per target.

    Stacked targets carry the low-n score (--low-n-levels, _score_targets): in training they
    are pre-weighted ((1-w) main, w low) and the loss uses their SUM; the eval scripts stack
    them unweighted and read each F. A single (d, d) target is the old scalar F, bit for bit.
    """
    if U_t.ndim == 3:
        return jax.vmap(lambda t: trace_fidelity(U, t))(U_t)
    return trace_fidelity(U, U_t)


def _cfid(Lam, U_t):
    """channel_trace_fidelity with the same stacked-target rule as _fid."""
    if U_t.ndim == 3:
        return jax.vmap(lambda t: channel_trace_fidelity(Lam, t))(U_t)
    return channel_trace_fidelity(Lam, U_t)


def _gate_fidelity(H_d, H1, H2, pulse, dt, gamma_hz, cutoff, U_target, drive, drift=1.0):
    """Trace F with the drive coupling scaled by `drive` and the drift by `drift`.

    drive = (eta/eta0)**k * (Omega/Omega0), drift = delta/delta0 (H_d = delta a†a
    for every gate). gamma_hz must be a Python float: at exactly 0 the
    closed-system propagator is used (same value as the Lindblad channel).
    """
    if gamma_hz == 0.0:
        U = propagate(drift * H_d, drive * H1, drive * H2, pulse, dt)
        return _fid(U, U_target)
    Lam = propagate_lindblad(
        drift * H_d, drive * H1, drive * H2, pulse, dt, gamma_hz, cutoff, remat=True
    )
    return _cfid(Lam, U_target)


@jax.jit
def _batch_closed_fid(H_d, H1, H2, dt, pulses, U_targets, drive, drift):
    """Closed-system trace F for a batch of pulses at one (drive, drift) setting."""

    def one(p, U_t):
        return _fid(propagate(drift * H_d, drive * H1, drive * H2, p, dt), U_t)

    return jax.vmap(one)(pulses, U_targets)


def _make_eval_fid(solver, vmap=False):
    """Jitted closed-system trace F for a batch of pulses with a per-gate solver (v37).

    vmap=True: pulses in parallel (GPU); else one after another (lax.map).
    """

    @jax.jit
    def fid(dt, pulses, U_targets, drive, drift):
        def one(a):
            return _fid(solver(a[0], dt, drive, drift), a[1])

        xs = (pulses, U_targets)
        return jax.vmap(one)(xs) if vmap else jax.lax.map(one, xs)

    return fid


@functools.partial(jax.jit, static_argnames=("cutoff",))
def _batch_lindblad_fid(H_d, H1, H2, dt, pulses, U_targets, drive, drift, gamma_hz, cutoff):
    """Lindblad trace F (motional dephasing gamma_hz) for a batch at one setting."""

    def one(p, U_t):
        Lam = propagate_lindblad(drift * H_d, drive * H1, drive * H2, p, dt, gamma_hz, cutoff)
        return _cfid(Lam, U_t)

    return jax.vmap(one)(pulses, U_targets)


def _per_sample_F(
    H_d,
    H1,
    H2,
    dt,
    gamma_hz,
    cutoff,
    pulse,
    U_target,
    perturb_key,
    eta_sigma,
    omega_sigma,
    gamma_sigma,
    delta_sigma,
    n_perturbations,
    drive_exp,
    drive_scale,
    drift_scale,
    gamma_scale=1.0,
    solver=None,
    vmap=False,
):
    """Distributional-robust F for one (pulse, U_target, dt) sample.

    solver (v37, closed system only): (pulse, dt, drive, drift) -> U, e.g. the exact
    sigma_x-block CD solver with slot remat; None = the old full propagation.

    drive_scale / drift_scale are this sample's true hardware (known to the
    model through its inputs when hw-cond is on). On top, hidden residual
    errors: eta and Omega rescale the drive coupling (eta_s**drive_exp *
    omega_s), delta rescales the drift H_d.
    """
    closed = gamma_hz == 0.0 and gamma_sigma == 0.0

    def _one_pert(k):
        eta_s, omega_s, gamma_s, delta_s = _sample_perturbation(
            k, eta_sigma, omega_sigma, gamma_sigma, delta_sigma
        )
        drive = drive_scale * eta_s**drive_exp * omega_s
        drift = drift_scale * delta_s
        if closed and solver is not None:
            return jnp.sum(_fid(solver(pulse, dt, drive, drift), U_target))
        if closed:
            return jnp.sum(
                _gate_fidelity(H_d, H1, H2, pulse, dt, 0.0, cutoff, U_target, drive, drift)
            )
        Lam = propagate_lindblad(
            drift * H_d,
            drive * H1,
            drive * H2,
            pulse,
            dt,
            gamma_s * gamma_hz * gamma_scale,
            cutoff,
            remat=True,
        )
        return jnp.sum(_cfid(Lam, U_target))

    keys = jax.random.split(perturb_key, n_perturbations)
    fids = jax.vmap(_one_pert)(keys) if vmap else jax.lax.map(_one_pert, keys)
    return jnp.mean(fids)


def _batched_F(
    H_d,
    H1,
    H2,
    dts,
    gamma_hz,
    cutoff,
    pulses,
    U_targets,
    perturb_key,
    eta_sigma,
    omega_sigma,
    gamma_sigma,
    delta_sigma,
    n_perturbations,
    drive_exp,
    drive_scales,
    drift_scales,
    gamma_scales,
    solver=None,
    vmap=False,
):
    """lax.map over samples; each sample has its own dt, U_target, pulse, hardware.

    vmap=True (v37 --vmap-gates): all samples and perturbations in parallel (GPU), same values.
    """
    B = pulses.shape[0]
    keys = jax.random.split(perturb_key, B)

    def _fn(args):
        p, U, dt, k, ds, fs, gs = args
        return _per_sample_F(
            H_d,
            H1,
            H2,
            dt,
            gamma_hz,
            cutoff,
            p,
            U,
            k,
            eta_sigma,
            omega_sigma,
            gamma_sigma,
            delta_sigma,
            n_perturbations,
            drive_exp,
            ds,
            fs,
            gs,
            solver=solver,
            vmap=vmap,
        )

    xs = (pulses, U_targets, dts, keys, drive_scales, drift_scales, gamma_scales)
    return jax.vmap(_fn)(xs) if vmap else jax.lax.map(_fn, xs)


def _smoothness(pulses):
    d = jnp.diff(pulses, axis=1)
    return jnp.mean(d * d)


def _cd_exact_cfg(args, fno_cfg, gate, cfg_gate):
    """(delta0, eta, K, K_low, w) for the closed-form CD loss, None if it is off for this gate."""
    if not getattr(args, "cd_exact_loss", False) or gate != "CD":
        return None
    if _active_gates() != ["CD"]:
        raise SystemExit("--cd-exact-loss needs --gates-only CD")
    if args.nominal_gamma_hz != 0.0 or args.eta_sigma or args.omega_sigma or args.delta_sigma:
        raise SystemExit("--cd-exact-loss: closed system with no hidden errors only")
    if not args.frame_target:
        raise SystemExit("--cd-exact-loss needs --frame-target")
    ln = _low_n(fno_cfg)
    K_low, w = ln if ln is not None else (0, 0.0)
    eta = float(args.nominal_eta)
    return float(cfg_gate.delta_rad_per_us), eta, _score_K(fno_cfg, gate), K_low, w


def _softmin_infidelity(fids, tau):
    """Soft worst case of the infidelities 1 - F (--softmin-tau, v39).

    tau * log(mean(exp((1 - F) / tau))): equals mean(1 - F) for tau -> inf and max(1 - F) for
    tau -> 0; always between the two. Gradients go mostly to the worst samples of the batch
    (weights ~ softmax((1 - F) / tau)). tau <= 0: plain mean (old behaviour)."""
    inf = 1.0 - jnp.ravel(fids)
    if tau is None or tau <= 0:
        return jnp.mean(inf)
    m = jnp.max(inf)
    return m + tau * jnp.log(jnp.mean(jnp.exp((inf - m) / tau)))


def _make_loss_grad(
    cutoff,
    gamma_hz,
    amp_bound,
    lambda_smooth,
    modes,
    n_perturbations,
    eta_sigma,
    omega_sigma,
    gamma_sigma,
    delta_sigma,
    drive_exp,
    out_rot=None,
    solver=None,
    vmap=False,
    rot_pre_tanh=False,
    softmin_tau=0.0,
    cd_exact=None,
):
    """Build a JIT'd (loss, grad) function keyed on gate-specific H_d/H1/H2.

    solver: optional closed-system propagator for this gate (see _per_sample_F).

    out_rot = (m * delta0, T_native, n_slots) for --rotating-output (pulse rotated per slot
    by m delta0 * told delta * (T_native - T) * t/T), else None. rot_pre_tanh: rotate the
    pre-tanh output instead (--rotate-pre-tanh, per-channel box |u| <= H kept).
    """

    def _loss(
        params,
        obs_batch,
        U_target_batch,
        dts,
        H_d,
        H1,
        H2,
        rng_key,
        film_cond,
        drive_scales,
        drift_scales,
        amp_scales,
        pulse_divs,
        gamma_scales,
    ):
        raw = _forward_maybe_film(params, obs_batch, modes, film_cond)
        theta = None
        if out_rot is not None:
            c_rot, T_nat, n_sl = out_rot
            tk = (jnp.arange(n_sl) + 0.5) / n_sl
            theta = c_rot * drift_scales[:, None] * (T_nat - dts[:, None] * n_sl) * tk[None, :]
            if rot_pre_tanh:
                raw = _rotate_pulses(raw, theta)
        pulses = amp_bound * amp_scales[:, None, None] * jnp.tanh(raw) / pulse_divs[:, None, None]
        if theta is not None and not rot_pre_tanh:
            pulses = _rotate_pulses(pulses, theta)
        if cd_exact is not None:  # U_target_batch = x (B,): closed-form F, see cd_exact
            delta0, eta, K, K_low, w = cd_exact

            def _one(p, dt, x, drive, drift):
                F = cd_trace_F(p, dt, x, drive, drift, delta0, eta, K)
                if K_low:
                    F_low = cd_trace_F(p, dt, x, drive, drift, delta0, eta, K_low)
                    F = (1.0 - w) * F + w * F_low
                return F

            fids = jax.vmap(_one)(pulses, dts, U_target_batch, drive_scales, drift_scales)
            loss_F = _softmin_infidelity(fids, softmin_tau) if softmin_tau > 0 else -jnp.mean(fids)
            return loss_F + lambda_smooth * _smoothness(pulses), fids
        fids = _batched_F(
            H_d,
            H1,
            H2,
            dts,
            gamma_hz,
            cutoff,
            pulses,
            U_target_batch,
            rng_key,
            eta_sigma,
            omega_sigma,
            gamma_sigma,
            delta_sigma,
            n_perturbations,
            drive_exp,
            drive_scales,
            drift_scales,
            gamma_scales,
            solver=solver,
            vmap=vmap,
        )
        loss_F = _softmin_infidelity(fids, softmin_tau) if softmin_tau > 0 else -jnp.mean(fids)
        loss_s = lambda_smooth * _smoothness(pulses)
        return loss_F + loss_s, fids

    return jax.jit(
        jax.value_and_grad(_loss, has_aux=True),
        static_argnums=(),  # amp_bound baked in via closure
    )


def _sample_batch(
    rng: np.random.Generator,
    batch_size: int,
    T_range_frac: float,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Return (gate, x_array, T_array).

    T_range_frac controls the curriculum on T:
      - 0.0            → T = gate's native T_ref (pure warmup)
      - r  in (0, 1)   → T mixes native and analytical:
                          T = (1-r) · T_ref  +  r · T_analytical(gate, x)
                          i.e. r = 0 means fixed at ref, r = 1 means full T ∝ |x|
      - 1.0            → full T ∝ |x| (final vary-T)

    This gives a smooth curriculum from fixed-T to full-vary without abrupt
    range jumps that destabilized v2.1.
    """
    gate = _choose_gate(rng)
    spec = UNIFIED_GATE_SPEC[gate]
    xs = rng.uniform(spec["alpha_low"], spec["alpha_high"], size=batch_size)
    T_ref = GATE_T_REF[gate]
    if T_range_frac <= 0.0:
        Ts = np.full(batch_size, T_ref, dtype=np.float64)
    else:
        T_full = np.array([_sample_T(gate, x) for x in xs], dtype=np.float64)
        r = float(T_range_frac)
        Ts = (1.0 - r) * T_ref + r * T_full
        Ts = np.maximum(Ts, T_FLOOR)
    return gate, xs, Ts


def _sample_batch_v25(
    rng: np.random.Generator,
    batch_size: int,
    T_range_frac: float,
    t_low_frac: float,
    t_high_frac: float,
    t_replay_frac: float,
    t_short_share: float = 0.0,
    t_short_high: float = 0.778,
) -> tuple[str, np.ndarray, np.ndarray]:
    """v2.5 sampler — T is decoupled from x, plus native-T replay.

    Diagnosis behind this sampler (v2 failure mode, jid282104 v3-sydney):
      The v2 sampler sets  T = T_ref · |x|/x_ref,  which for  x ∈ [α_low, α_high]
      confines all training T's to  [T_ref · α_low/α_high,  T_ref]  during
      full-vary.  Eval is at exactly T_ref; only ~1/batch samples land there,
      so gradient descent starves eval-relevant T and F collapses.

    v25 fix:
      - r == 0.0    : all samples at T_ref (unchanged warmup).
      - 0 < r ≤ 1.0 : T ~ Uniform[T_low(r), T_high(r)]  INDEPENDENT of x,
                       where the range widens with r:
                         T_low(r)  = (1-r) · T_ref + r · (t_low_frac · T_ref)
                         T_high(r) = (1-r) · T_ref + r · (t_high_frac · T_ref)
                      then `t_replay_frac` of the batch is clamped to T_ref
                      so eval-T never leaves the training distribution.
    """
    gate = _choose_gate(rng)
    spec = UNIFIED_GATE_SPEC[gate]
    xs = rng.uniform(spec["alpha_low"], spec["alpha_high"], size=batch_size)
    T_ref = GATE_T_REF[gate]
    if T_range_frac <= 0.0:
        Ts = np.full(batch_size, T_ref, dtype=np.float64)
        return gate, xs, Ts
    r = float(T_range_frac)
    T_low = (1.0 - r) * T_ref + r * (t_low_frac * T_ref)
    T_high = (1.0 - r) * T_ref + r * (t_high_frac * T_ref)
    Ts = rng.uniform(T_low, T_high, size=batch_size).astype(np.float64)
    n_replay = int(round(float(t_replay_frac) * batch_size))
    if n_replay > 0:
        replay_idx = rng.choice(batch_size, size=n_replay, replace=False)
        Ts[replay_idx] = T_ref
    n_short = int(round(float(t_short_share) * (batch_size - n_replay)))
    if n_short > 0 and r >= 1.0:  # opt-in (v45): extra points in the short-T band
        free = np.setdiff1d(np.arange(batch_size), replay_idx if n_replay > 0 else [])
        short_idx = rng.choice(free, size=n_short, replace=False)
        Ts[short_idx] = rng.uniform(t_low_frac * T_ref, t_short_high * T_ref, size=n_short)
    Ts = np.maximum(Ts, T_FLOOR)
    return gate, xs, Ts


def _snap_corners(rng, share, xs, x_range, scales, pcts) -> None:
    """Opt-in (--corner-share): put round(share * B) points on a box corner, in place.

    xs goes to x_range[0] or [1]; each array of `scales` (s_eta, s_om, s_del) to 1 +- its pct/100.
    Every coordinate gets its own random end, so all corners are reached."""
    B = len(xs)
    n = int(round(float(share) * B))
    if n <= 0:
        return
    idx = rng.choice(B, size=n, replace=False)
    xs[idx] = np.asarray(x_range, dtype=np.float64)[rng.integers(0, 2, n)]
    for arr, pct in zip(scales, pcts, strict=True):
        arr[idx] = 1.0 + rng.choice([-1.0, 1.0], size=n) * float(pct) / 100.0


def _curriculum_range_frac(step: int, warmup_steps: int, ramp_steps: int) -> float:
    """Return the T_range_frac for `step`:
    step ≤ warmup_steps                      → 0.0    (fixed at native T)
    warmup_steps < step ≤ warmup + ramp      → linear ramp 0 → 1
    step > warmup + ramp                     → 1.0    (full vary-T)
    """
    if step <= warmup_steps:
        return 0.0
    if step <= warmup_steps + ramp_steps:
        return (step - warmup_steps) / max(1, ramp_steps)
    return 1.0


def _eval_at_native_T(params, fno_cfg, args, cutoff) -> dict:
    """Per-gate eval on `val_grid_size` uniform inputs.

    Two eval modes (args.eval_mode):
      "native"     — every input for a gate uses that gate's T_ref (v25
                     default; keeps the historical train-eval mismatch).
      "analytical" — each input α uses  T = T_ref · |α| / x_ref, floored at
                     T_FLOOR.  Requires re-building the per-α env + Hamiltonian
                     inside the loop, so a little slower but represents the
                     actual deployment scenario for a T-conditioned model.
    """
    out = {}
    gamma_norm, eta_norm, omega_norm = _norms(
        fno_cfg, args.nominal_gamma_hz, args.nominal_eta, args.nominal_omega
    )
    eval_mode = getattr(args, "eval_mode", "native")
    for gate in _active_gates():
        cutoff_g = _gate_cut(gate, cutoff)
        closed_fn = GATE_EVAL_FID.get(gate) if args.nominal_gamma_hz == 0.0 else None
        alphas = _val_alphas(gate, args)
        onehot = _unified_onehot_vec(gate)
        fids = []
        Ts_used = []
        if eval_mode == "native":
            T_native = GATE_T_REF[gate]
            env, cfg, H_d, H1, H2, dt = _build_env_ham(
                gate, T_native, cutoff_g, eta_override=args.nominal_eta
            )
            t_norm = float(_t_input(fno_cfg, gate, T_native))
            obs = _obs_batch(
                fno_cfg,
                gate,
                env,
                alphas,
                gate_onehot=onehot,
                gamma_norm=gamma_norm,
                t_norm=t_norm,
                drift_phase_rad=_drift_in(fno_cfg, cfg, T_native),
                eta_norm=eta_norm,
                omega_norm=omega_norm,
                delta_norm=_delta_norm(fno_cfg, 1.0),
            )
            _cond = (
                jnp.asarray(np.full((len(alphas), 1), t_norm, dtype=np.float32))
                if bool(fno_cfg.get("film_conditioning", False))
                else None
            )
            raw = _forward_maybe_film(
                params, jnp.asarray(obs.astype(np.float32)), int(fno_cfg["modes"]), _cond
            )
            pulses = _amp_headroom(fno_cfg) * float(cfg.amp_bound) * jnp.tanh(raw)
            for i, a in enumerate(alphas):
                U_target = build_target(
                    cfg.target_name,
                    cutoff=cutoff_g,
                    dtype=jnp.complex64,
                    **_target_kwargs(
                        cfg.target_name,
                        float(a),
                        float(getattr(cfg, "target_phi", 0.0)),
                    ),
                )
                U_target = _frame_target(
                    fno_cfg, U_target, cfg.delta_rad_per_us, T_native, cutoff_g, gate
                )
                if closed_fn is not None:  # v37: closed solver (Lindblad at c 100 is too big)
                    fids.append(float(closed_fn(dt, pulses[i][None], U_target[None], 1.0, 1.0)[0]))
                    Ts_used.append(T_native)
                    continue
                Lam = propagate_lindblad(
                    H_d,
                    H1,
                    H2,
                    pulses[i],
                    dt,
                    args.nominal_gamma_hz,
                    cutoff_g,
                    remat=False,
                )
                fids.append(float(channel_trace_fidelity(Lam, U_target)))
                Ts_used.append(T_native)
        else:  # analytical
            for a in alphas:
                T_us = _sample_T(gate, float(a))
                env, cfg, H_d, H1, H2, dt = _build_env_ham(
                    gate, T_us, cutoff_g, eta_override=args.nominal_eta
                )
                t_norm = float(_t_input(fno_cfg, gate, T_us))
                obs = _obs_batch(
                    fno_cfg,
                    gate,
                    env,
                    np.array([a]),
                    gate_onehot=onehot,
                    gamma_norm=gamma_norm,
                    t_norm=t_norm,
                    drift_phase_rad=_drift_in(fno_cfg, cfg, T_us),
                    eta_norm=eta_norm,
                    omega_norm=omega_norm,
                    delta_norm=_delta_norm(fno_cfg, 1.0),
                )
                _cond = (
                    jnp.asarray(np.array([[t_norm]], dtype=np.float32))
                    if bool(fno_cfg.get("film_conditioning", False))
                    else None
                )
                raw = _forward_maybe_film(
                    params, jnp.asarray(obs.astype(np.float32)), int(fno_cfg["modes"]), _cond
                )
                pulse = _amp_headroom(fno_cfg) * float(cfg.amp_bound) * jnp.tanh(raw)[0]
                U_target = build_target(
                    cfg.target_name,
                    cutoff=cutoff_g,
                    dtype=jnp.complex64,
                    **_target_kwargs(
                        cfg.target_name,
                        float(a),
                        float(getattr(cfg, "target_phi", 0.0)),
                    ),
                )
                U_target = _frame_target(
                    fno_cfg, U_target, cfg.delta_rad_per_us, T_us, cutoff_g, gate
                )
                if closed_fn is not None:  # v37: closed solver (Lindblad at c 100 is too big)
                    fids.append(float(closed_fn(dt, pulse[None], U_target[None], 1.0, 1.0)[0]))
                    Ts_used.append(T_us)
                    continue
                Lam = propagate_lindblad(
                    H_d,
                    H1,
                    H2,
                    pulse,
                    dt,
                    args.nominal_gamma_hz,
                    cutoff_g,
                    remat=False,
                )
                fids.append(float(channel_trace_fidelity(Lam, U_target)))
                Ts_used.append(T_us)
        out[gate] = {
            "T_native": GATE_T_REF[gate],
            "eval_mode": eval_mode,
            "T_used_range": [float(min(Ts_used)), float(max(Ts_used))],
            "mean_F": float(np.mean(fids)),
            "min_F": float(np.min(fids)),
            "F": fids,
        }
    out["_agg"] = {"mean_F": float(np.mean([out[g]["mean_F"] for g in _active_gates()]))}
    return out


def _score_K(fno_cfg, gate=None):
    """Score levels K of `gate`: gate_score_levels[gate] (v37) else score_levels."""
    per_gate = fno_cfg.get("gate_score_levels") or {}
    if gate is not None and gate in per_gate:
        return int(per_gate[gate])
    return fno_cfg.get("score_levels")


def _frame_target(fno_cfg, U_target, delta_rad_per_us, T_us, cutoff, gate=None):
    """Target in the frame that rotates with the (told) motional drift.

    Free drift turns the oscillator by delta*T; it is a whole number of turns
    only at multiples of 2pi/delta (the native T's). A known turn is tracked in
    software (like a virtual Z), so frame-target models are scored against
    exp(-i delta T a†a) U_target. No-op for models trained without the flag.

    Also applies the low-Fock score (fno_cfg["score_levels"] = K < cutoff: only inputs
    qubit x {n < K} are scored, see qctrl.physics.subspace_target); no-op when K is
    missing or >= cutoff.
    """
    K = _score_K(fno_cfg, gate)
    if bool(fno_cfg.get("frame_target", False)):
        phases = jnp.exp(-1j * delta_rad_per_us * T_us * jnp.arange(cutoff))
        rot = jnp.concatenate([phases, phases]).astype(U_target.dtype)  # ancilla first
        U_target = rot[:, None] * U_target
    return subspace_target(U_target, cutoff, K)


def _low_n(fno_cfg) -> tuple[int, float] | None:
    """(K_low, weight) of the extra low-n score (--low-n-levels/--low-n-weight), or None."""
    K = int(fno_cfg.get("low_n_levels") or 0)
    w = float(fno_cfg.get("low_n_weight") or 0.0)
    return (K, w) if K > 0 and w > 0 else None


def _low_n_target(fno_cfg, U_target, delta_rad_per_us, T_us, cutoff, K_low, gate=None):
    """Frame target scored on qubit x {n < K_low} only (the low-n score)."""
    cfg_low = dict(fno_cfg, score_levels=int(K_low), gate_score_levels=None)
    return _frame_target(cfg_low, U_target, delta_rad_per_us, T_us, cutoff, gate)


def _score_targets(fno_cfg, U_target, delta_rad_per_us, T_us, cutoff, gate=None):
    """Training target: _frame_target, or with the low-n score on (fno_cfg low_n_levels K_low,
    low_n_weight w) the stack [(1-w) main, w low] whose summed F (_fid) is
    (1-w) F(n < K) + w F(n < K_low). Off (default): exactly _frame_target."""
    main = _frame_target(fno_cfg, U_target, delta_rad_per_us, T_us, cutoff, gate)
    ln = _low_n(fno_cfg)
    if ln is None:
        return main
    K_low, w = ln
    low = _low_n_target(fno_cfg, U_target, delta_rad_per_us, T_us, cutoff, K_low, gate)
    return jnp.stack([(1.0 - w) * main, w * low])


def _amp_headroom(fno_cfg) -> float:
    """Output headroom H: pulse = H * amp_T * tanh(raw). Old ckpts (no key) = 1."""
    return float(fno_cfg.get("amp_headroom", 1.0))


# Order m of the drive in a, a+ (CD: a, CS: a^2; CR: none usable). In the frame of the free
# drift that term turns as exp(i m delta t), so moving a pulse from T_native to T and
# rotating (ch0, ch1) by m delta (T_native - T) t/T keeps the interaction-picture pulse the
# same function of t/T (exact for CD/CS up to slot discretisation; see gen_teacher_T_cont).
OUT_ROT_ORDER = {"CD": 1, "CR": 0, "CS": 2}


def _out_rot_theta(fno_cfg, gate, T_us, delta_scale, n_slots, delta0):
    """Per-slot output rotation angle (B, n) for --rotating-output ckpts, else None."""
    if not bool(fno_cfg.get("rotating_output", False)) or OUT_ROT_ORDER[gate] == 0:
        return None
    T_us = np.atleast_1d(np.asarray(T_us, dtype=np.float64))
    ds = np.broadcast_to(np.asarray(delta_scale, dtype=np.float64), T_us.shape)
    tk = (np.arange(n_slots) + 0.5) / n_slots
    T0 = float(fno_cfg["gate_T_ref"][gate])
    c = OUT_ROT_ORDER[gate] * float(delta0)
    return (c * ds * (T0 - T_us))[:, None] * tk[None, :]


def _rotate_pulses(p, theta):
    """Rotate (..., n, 2) pulses per slot by theta (..., n)."""
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], axis=-1)


def _told_drive(fno_cfg, gate, s_eta, s_om):
    """Exact compensation of told eta/Omega: pulses are divided by this."""
    if not bool(fno_cfg.get("hw_exact_rescale", False)):
        return 1.0
    return s_eta ** GATE_DRIVE_EXP[gate] * s_om


def _raw_to_pulses(fno_cfg, raw, amp, div=1.0, theta=None):
    """Net output raw (B, n, 2) -> pulses amp * tanh(raw) / div, with the --rotating-output
    rotation theta (B, n) (None = none) applied after tanh, or before it for
    rotate_pre_tanh ckpts. Same expression as the trainer's loss."""
    pre = theta is not None and bool(fno_cfg.get("rotate_pre_tanh", False))
    if pre:
        raw = _rotate_pulses(raw, jnp.asarray(theta, jnp.float32))
    pulses = amp * jnp.tanh(raw) / div
    if theta is not None and not pre:
        pulses = _rotate_pulses(pulses, jnp.asarray(theta, jnp.float32))
    return pulses


def _trained_T_frac_range(fno_cfg) -> tuple[float, float] | None:
    """T / T_native range a ckpt was trained on: fno_cfg["T_frac_range"] (written since
    2026-10-26), else (0.5, 2) for relative-T ckpts (v36 on), else None (unknown: no clamp)."""
    r = fno_cfg.get("T_frac_range")
    if r is not None:
        return float(r[0]), float(r[1])
    if fno_cfg.get("T_encoding") == "relative":
        return 0.5, 2.0
    return None


_CLAMP_WARNED: set = set()
_CLAMP_TOL = 1e-6  # relative slack: grid edges computed in float are not clamped


def _clamp_warn(gate, name, vals, lo, hi):
    """vals clipped to [lo, hi] (one warning per gate and input name)."""
    v = np.asarray(vals, dtype=np.float64)
    tol = _CLAMP_TOL * max(abs(lo), abs(hi), 1.0)
    out = np.clip(v, lo, hi)
    bad = (v < lo - tol) | (v > hi + tol)
    if np.any(bad) and (gate, name) not in _CLAMP_WARNED:
        _CLAMP_WARNED.add((gate, name))
        warnings.warn(
            f"{gate}: {name} {np.atleast_1d(v)[np.atleast_1d(bad)][:4]} outside the trained "
            f"range [{lo:g}, {hi:g}]; clamped (the model was never trained there). "
            "Further clamps of this input are silent.",
            stacklevel=3,
        )
    return out if v.ndim else float(out)


def clamp_inputs(fno_cfg, gate, xs, T_us, eta, omega, delta_scale):
    """(xs, T_us, eta, omega, delta_scale) clamped to the ranges the ckpt was trained on.

    x: _gate_x_range; T: _trained_T_frac_range x T_native (if known); eta, Omega:
    eta_low..eta_high, omega_low..omega_high (hw-cond ckpts); delta: delta_scale_low..high
    (hw-delta ckpts). Values inside the range (up to a 1e-6 relative slack) are returned
    unchanged, so in-range calls are bit-identical. Warns once per gate and input.
    """
    lo, hi = _gate_x_range(fno_cfg, gate)
    xs = _clamp_warn(gate, "x", np.atleast_1d(np.asarray(xs, dtype=np.float64)), lo, hi)
    tr = _trained_T_frac_range(fno_cfg)
    if tr is not None:
        T0 = float((fno_cfg.get("gate_T_ref") or GATE_T_REF)[gate])
        T_us = _clamp_warn(gate, "T (us)", T_us, tr[0] * T0, tr[1] * T0)
    if bool(fno_cfg.get("hw_cond")) and eta is not None:
        eta = _clamp_warn(gate, "eta", eta, float(fno_cfg["eta_low"]), float(fno_cfg["eta_high"]))
    if bool(fno_cfg.get("hw_cond")) and omega is not None:
        omega = _clamp_warn(
            gate, "Omega", omega, float(fno_cfg["omega_low"]), float(fno_cfg["omega_high"])
        )
    if bool(fno_cfg.get("hw_delta")):
        delta_scale = _clamp_warn(
            gate,
            "delta/delta0",
            delta_scale,
            float(fno_cfg["delta_scale_low"]),
            float(fno_cfg["delta_scale_high"]),
        )
    return xs, T_us, eta, omega, delta_scale


def _fno_pulses(
    params,
    fno_cfg,
    gate,
    env,
    cfg,
    xs,
    T_us,
    eta,
    omega,
    s_eta=1.0,
    s_om=1.0,
    delta_scale=1.0,
    gamma_hz=0.0,
    amp_cap=200.0,
    clamp=True,
):
    """Physical pulses (B, n, 2) of a ckpt for gate parameters xs at gate time T_us.

    The one observation/output path shared by training validation and the eval scripts:
    told eta, omega (absolute values for the eta/Omega inputs), told delta scale and
    gamma; wide-x channels, drift phase channel, T encoding, FiLM, headroom, exact
    told-drive rescale (s_eta, s_om, hw_exact_rescale ckpts) and the output rotation
    are all taken from fno_cfg.

    clamp=True (default): the network INPUTS x, T, eta, Omega, delta are clamped to the
    trained range (clamp_inputs, with a warning). The physics stays at the real values:
    the exact told-drive rescale (s_eta, s_om) and the output rotation use the true T and
    delta. clamp=False: old behaviour (extrapolation tests only).
    """
    T_phys, d_phys = T_us, delta_scale
    if clamp:
        xs, T_us, eta, omega, delta_scale = clamp_inputs(
            fno_cfg, gate, xs, T_us, eta, omega, delta_scale
        )
    gn, en, on = _norms(fno_cfg, gamma_hz, eta, omega)
    t_in = float(_t_input(fno_cfg, gate, T_us))
    obs = _obs_batch(
        fno_cfg,
        gate,
        env,
        xs,
        gate_onehot=_unified_onehot_vec(gate),
        gamma_norm=gn,
        t_norm=t_in,
        drift_phase_rad=_drift_in(fno_cfg, cfg, T_us, delta_scale),
        eta_norm=en,
        omega_norm=on,
        delta_norm=_delta_norm(fno_cfg, delta_scale),
    )
    cond = (
        jnp.asarray(np.full((len(np.atleast_1d(xs)), 1), t_in, dtype=np.float32))
        if bool(fno_cfg.get("film_conditioning", False))
        else None
    )
    raw = _forward_maybe_film(
        params, jnp.asarray(obs.astype(np.float32)), int(fno_cfg["modes"]), cond
    )
    amp = min(float(cfg.amp_bound), amp_cap) * _amp_headroom(fno_cfg)
    th = _out_rot_theta(fno_cfg, gate, T_phys, d_phys, int(cfg.num_intervals), cfg.delta_rad_per_us)
    return _raw_to_pulses(fno_cfg, raw, amp, _told_drive(fno_cfg, gate, s_eta, s_om), th)


def _eval_metric(fno_cfg, gate, cutoff=None, score_levels=None) -> tuple[int, int]:
    """(simulation cutoff c, score levels K) to evaluate `gate` of a ckpt.

    cutoff given: c = cutoff, K = score_levels or c (the old eval-script rule).
    Else from the ckpt: gate_sim_cutoff / gate_score_levels (v37), else sim_cutoff /
    score_levels (v35b on), else 15 (older ckpts, trained and scored at c = K = 15);
    score_levels, if given, still overrides K.
    """
    if cutoff is not None:
        c = int(cutoff)
        K = int(score_levels or c)
    else:
        c = int((fno_cfg.get("gate_sim_cutoff") or {}).get(gate) or fno_cfg.get("sim_cutoff") or 15)
        K = int(score_levels or _score_K(fno_cfg, gate) or c)
    if c < K:
        raise ValueError(f"{gate}: score levels {K} > cutoff {c}")
    return c, K


def _gate_x_range(fno_cfg, gate) -> tuple[float, float]:
    """Gate-parameter range a ckpt was trained on: env range, CD up to x_wide high (v37)."""
    lo = float(UNIFIED_GATE_SPEC[gate]["alpha_low"])
    hi = float(UNIFIED_GATE_SPEC[gate]["alpha_high"])
    xw = (fno_cfg.get("x_wide") or {}).get(gate)
    if xw is not None:
        hi = max(hi, float(xw[1]))
    return lo, hi


def _eval_hw_cells(params, fno_cfg, args, cutoff, cells, told) -> dict:
    """Per-gate worst and mean F over cells (s_eta, s_omega, s_delta, s_T).

    s_eta, s_omega, s_delta multiply the nominal hardware; s_T multiplies the
    gate's native T (always told). told=True feeds the hardware values to the
    model's inputs (hw-cond models); told=False keeps nominal inputs, so the
    hardware cell is an error the model cannot see.

    worst_F / mean_F use the --select-metric score per cell (default: trace F, the old
    numbers). With --low-n-levels K_low also trace_worst_F and low{K_low}_worst/mean_F.
    --val-precision f64 simulates in float64.
    """
    out = {}
    K_low = int(getattr(args, "low_n_levels", 0) or 0)
    f64 = getattr(args, "val_precision", "f32") == "f64"
    for gate in _active_gates():
        cutoff_g = _gate_cut(gate, cutoff)
        alphas = _val_alphas(gate, args)
        nx = len(alphas)
        env_by_T = {}
        cell_F, cell_low = [], []
        for cell in cells:
            s_eta, s_om, s_del, s_T = cell[:4]
            gamma_hz = float(cell[4]) if len(cell) > 4 else float(args.nominal_gamma_hz)
            T = GATE_T_REF[gate] * s_T
            if s_T not in env_by_T:
                env, cfg, H_d, H1, H2, dt = _build_env_ham(
                    gate, T, cutoff_g, eta_override=args.nominal_eta
                )
                targets = jnp.stack(
                    [
                        build_target(
                            cfg.target_name,
                            cutoff=cutoff_g,
                            dtype=jnp.complex64,
                            **_target_kwargs(
                                cfg.target_name, float(a), float(getattr(cfg, "target_phi", 0.0))
                            ),
                        )
                        for a in alphas
                    ]
                )
                env_by_T[s_T] = (env, cfg, H_d, H1, H2, dt, targets)
            env, cfg, H_d, H1, H2, dt, targets = env_by_T[s_T]
            ie, io, idl = (s_eta, s_om, s_del) if told else (1.0, 1.0, 1.0)
            pulses = _fno_pulses(
                params,
                fno_cfg,
                gate,
                env,
                cfg,
                alphas,
                T,
                args.nominal_eta * ie,
                args.nominal_omega * io,
                s_eta=ie,
                s_om=io,
                delta_scale=idl,
                gamma_hz=gamma_hz,
                amp_cap=args.amp_cap,
            )
            dl = cfg.delta_rad_per_us * idl
            tgt = jnp.stack(
                [_frame_target(fno_cfg, targets[i], dl, T, cutoff_g, gate) for i in range(nx)]
            )
            if K_low:  # unweighted stack [main, low]: fids (n_x, 2)
                low = jnp.stack(
                    [
                        _low_n_target(fno_cfg, targets[i], dl, T, cutoff_g, K_low, gate)
                        for i in range(nx)
                    ]
                )
                tgt = jnp.stack([tgt, low], axis=1)
            drive = s_eta ** GATE_DRIVE_EXP[gate] * s_om
            fids = _sim_fids(
                gate, (H_d, H1, H2), dt, pulses, tgt, drive, s_del, gamma_hz, cutoff_g, f64
            )
            fids = np.asarray(fids, dtype=np.float64).reshape(nx, -1)
            cell_F.append(float(np.mean(fids[:, 0])))
            if K_low:
                cell_low.append(float(np.mean(fids[:, 1])))
        sel = _select_score(args, cell_F, cell_low)
        out[gate] = {"worst_F": float(min(sel)), "mean_F": float(np.mean(sel))}
        if K_low:
            out[gate]["trace_worst_F"] = float(min(cell_F))
            out[gate][f"low{K_low}_worst_F"] = float(min(cell_low))
            out[gate][f"low{K_low}_mean_F"] = float(np.mean(cell_low))
    out["_agg"] = {"worst_F": float(np.mean([out[g]["worst_F"] for g in _active_gates()]))}
    return out


def _draw_between_points(gate, n, seed, x_range, T_range, hw_pct, val_T):
    """n random (x, T_frac, s_eta, s_omega, s_delta), fixed seed, own rng (training rng untouched).

    x uniform, T_frac log-uniform, hardware uniform inside the training ranges; T at least
    0.3 % from every validation T, so no point is a grid node."""
    rng = np.random.default_rng([int(seed), {"CD": 1, "CR": 2, "CS": 3}[gate]])
    pe, po, pd = (float(v) / 100.0 for v in hw_pct)
    out = []
    while len(out) < n:
        x = rng.uniform(*x_range)
        f = float(np.exp(rng.uniform(np.log(T_range[0]), np.log(T_range[1]))))
        se, so, sd = (
            rng.uniform(1 - pe, 1 + pe),
            rng.uniform(1 - po, 1 + po),
            rng.uniform(1 - pd, 1 + pd),
        )
        if min(abs(np.log(f / t)) for t in val_T) < 0.003:
            continue
        out.append((float(x), f, float(se), float(so), float(sd)))
    return out


def _check_not_heldout(points, heldout, gate, tol=1e-3):
    """ValueError if an in-between point coincides (all 5 coordinates within tol) with a
    held-out point of analysis/heldout_final/points.json (these must stay unseen)."""
    keys = ("x", "T_frac", "s_eta", "s_omega", "s_delta")
    held = np.array([[float(p[k]) for k in keys] for p in heldout.get(gate, [])]).reshape(-1, 5)
    for pt in points:
        if len(held) and np.any(np.all(np.abs(held - np.asarray(pt)) < tol, axis=1)):
            raise ValueError(f"{gate}: in-between point {pt} coincides with a held-out point")


def _between_setup(args):
    """{gate: points} for --val-between, or None (off)."""
    if not args.val_between:
        return None
    if not args.hw_cond:
        raise ValueError("--val-between needs --hw-cond (selection on the told hw grid)")
    path = Path(args.val_between_exclude)
    if not path.exists():
        raise FileNotFoundError(f"--val-between-exclude {path} missing: cannot check held-out")
    heldout = json.loads(path.read_text())["points"]
    val_T = [float(v) for v in args.val_T_fracs.split(",")] if args.val_T_fracs else [1.0]
    pts = {}
    for g in _active_gates():
        spec = UNIFIED_GATE_SPEC[g]
        pts[g] = _draw_between_points(
            g, args.val_between, args.val_between_seed,
            (float(spec["alpha_low"]), float(spec["alpha_high"])),
            (float(args.t_low_frac), float(args.t_high_frac)),
            (args.eta_range_pct, args.omega_range_pct, args.delta_range_pct), val_T,
        )  # fmt: skip
        _check_not_heldout(pts[g], heldout, g)
    return pts


def _corner_points(x_range, hw_pct, T_fracs):
    """All box corners at each T: [(x, T_frac, s_eta, s_omega, s_delta)]; 2**4 per T."""
    pe, po, pd = (float(v) / 100.0 for v in hw_pct)
    return [
        (float(x), float(t), 1.0 + a * pe, 1.0 + b * po, 1.0 + c * pd)
        for t in T_fracs
        for x in x_range
        for a in (-1, 1)
        for b in (-1, 1)
        for c in (-1, 1)
    ]


def _edge_setup(args):
    """Opt-in extra selection sets (v45), or None: {"cells": told hw grid at the edge T,
    "points": {gate: {"corner": [...], "short": [...]}}}. The old sets are not changed."""
    edge_T = [float(v) for v in args.val_edge_T_fracs.split(",") if v.strip()]
    corner_T = [float(v) for v in args.val_corner_T_fracs.split(",") if v.strip()]
    if not (edge_T or corner_T or args.val_short_between):
        return None
    if not args.val_between:
        raise ValueError("the edge selection sets need --val-between (old selection logged)")
    heldout = json.loads(Path(args.val_between_exclude).read_text())["points"]
    hw_pct = (args.eta_range_pct, args.omega_range_pct, args.delta_range_pct)
    pe, po, pd = (v / 100.0 for v in hw_pct)
    cells = [
        (a, b, c, t)
        for a in (1 - pe, 1.0, 1 + pe)
        for b in (1 - po, 1.0, 1 + po)
        for c in (1 - pd, 1.0, 1 + pd)
        for t in edge_T
    ]
    pts = {}
    for g in _active_gates():
        spec = UNIFIED_GATE_SPEC[g]
        x_range = (float(spec["alpha_low"]), float(spec["alpha_high"]))
        short = []
        if args.val_short_between:
            short = _draw_between_points(
                g, args.val_short_between, args.val_short_seed, x_range,
                (float(args.t_low_frac), float(args.t_short_high)), hw_pct, edge_T or [1.0],
            )  # fmt: skip
        pts[g] = {"corner": _corner_points(x_range, hw_pct, corner_T), "short": short}
        _check_not_heldout(pts[g]["corner"] + short, heldout, g)
    return {"cells": cells, "points": pts}


def _eval_edge(params, fno_cfg, args, cutoff, edge) -> dict:
    """Scores of the edge sets: {"grid": _eval_hw_cells result or None, "corner"/"short":
    _eval_between result per gate or None when that set is empty}."""
    out = {"grid": None, "corner": None, "short": None}
    if edge["cells"]:
        out["grid"] = _eval_hw_cells(params, fno_cfg, args, cutoff, edge["cells"], True)
    for name in ("corner", "short"):
        pts = {g: edge["points"][g][name] for g in _active_gates()}
        if all(pts.values()):
            out[name] = _eval_between(params, fno_cfg, args, cutoff, pts)
    return out


def _agg_with_edge(grid, between, edge_res) -> float:
    """Selection score (v45): mean over gates of the worst over old grid, old in-between and
    every edge set."""
    sets = [grid, between] + [edge_res[k] for k in ("grid", "corner", "short") if edge_res[k]]
    return float(np.mean([min(s[g]["worst_F"] for s in sets) for g in _active_gates()]))


def _edge_str(res) -> str:
    return "  ".join(
        f"{k} {g}: {res[k][g]['worst_F']:.4f}"
        for k in ("grid", "corner", "short")
        if res[k]
        for g in _active_gates()
    )


_BETWEEN_ENV: dict = {}  # (gate, T, cutoff) -> built Hamiltonian: T values repeat every validation


def _eval_between(params, fno_cfg, args, cutoff, pts) -> dict:
    """Per-gate worst / mean of the single-point score (--select-metric) on the in-between set."""
    out = {}
    K_low = int(getattr(args, "low_n_levels", 0) or 0)
    f64 = getattr(args, "val_precision", "f32") == "f64"
    for gate in _active_gates():
        cut = _gate_cut(gate, cutoff)
        F, Fl = [], []
        for x, f, se, so, sd in pts[gate]:
            T = GATE_T_REF[gate] * f
            key = (gate, f, cut)
            if key not in _BETWEEN_ENV:
                _BETWEEN_ENV[key] = _build_env_ham(gate, T, cut, eta_override=args.nominal_eta)
            env, cfg, H_d, H1, H2, dt = _BETWEEN_ENV[key]
            target = build_target(
                cfg.target_name, cutoff=cut, dtype=jnp.complex64,
                **_target_kwargs(cfg.target_name, float(x), float(getattr(cfg, "target_phi", 0.0))),
            )  # fmt: skip
            pulses = _fno_pulses(
                params, fno_cfg, gate, env, cfg, np.array([x]), T, args.nominal_eta * se,
                args.nominal_omega * so, s_eta=se, s_om=so, delta_scale=sd,
                gamma_hz=float(args.nominal_gamma_hz), amp_cap=args.amp_cap,
            )  # fmt: skip
            dl = cfg.delta_rad_per_us * sd
            tgt = jnp.stack([_frame_target(fno_cfg, target, dl, T, cut, gate)])
            if K_low:
                low = jnp.stack([_low_n_target(fno_cfg, target, dl, T, cut, K_low, gate)])
                tgt = jnp.stack([tgt, low], axis=1)
            drive = se ** GATE_DRIVE_EXP[gate] * so
            fids = _sim_fids(
                gate, (H_d, H1, H2), dt, pulses, tgt, drive, sd,
                float(args.nominal_gamma_hz), cut, f64,
            )  # fmt: skip
            fids = np.asarray(fids, dtype=np.float64).reshape(1, -1)
            F.append(float(fids[0, 0]))
            if K_low:
                Fl.append(float(fids[0, 1]))
        sel = _select_score(args, F, Fl)
        out[gate] = {"worst_F": float(min(sel)), "mean_F": float(np.mean(sel)),
                     "trace_worst_F": float(min(F)), "trace_mean_F": float(np.mean(F))}  # fmt: skip
    return out


def _agg_with_between(grid, between) -> float:
    """Selection score: mean over gates of min(grid worst, in-between worst)."""
    gates = _active_gates()
    return float(np.mean([min(grid[g]["worst_F"], between[g]["worst_F"]) for g in gates]))


def _between_str(btw) -> str:
    return "  ".join(
        f"{g}: worst {btw[g]['worst_F']:.4f} mean {btw[g]['mean_F']:.4f}" for g in _active_gates()
    )


def _worst_str(res) -> str:
    """'CD: 0.9990  CR: ...' (+ ' [trace 0.9991 low4 0.9950]' when the low-n score is on)."""
    parts = []
    for g in _active_gates():
        r = res[g]
        extra = [
            f"{k.removesuffix('_worst_F')} {v:.4f}"
            for k, v in r.items()
            if k != "worst_F" and k.endswith("_worst_F")
        ]
        parts.append(f"{g}: {r['worst_F']:.4f}" + (f" [{' '.join(extra)}]" if extra else ""))
    return "  ".join(parts)


def _select_score(args, cell_F, cell_low):
    """Per-cell selection score (--select-metric): trace F, combined (1-w) F + w F_low, or
    min(F, F_low)."""
    m = getattr(args, "select_metric", "trace")
    if m == "trace" or not cell_low:
        return list(cell_F)
    w = float(args.low_n_weight)
    if m == "combined":
        return [(1 - w) * a + w * b for a, b in zip(cell_F, cell_low, strict=True)]
    return [min(a, b) for a, b in zip(cell_F, cell_low, strict=True)]


_EVAL_FID64: dict = {}


def _sim_fids(gate, Hs, dt, pulses, tgt, drive, drift, gamma_hz, cutoff, f64=False):
    """Validation F of a batch (closed: GATE_EVAL_FID solver or full; open: Lindblad).

    f64=True: the same simulation in float64 (jax.enable_x64 inside; H, pulses, targets
    cast up; pulses are the float32 net's output). Float32 with the old jax expm is off by
    up to 3.4e-3 per point for CS (analysis/certify/v35c); float64 matches numpy/QuTiP.
    """
    H_d, H1, H2 = Hs
    if not f64:
        if gamma_hz == 0.0 and gate in GATE_EVAL_FID:  # v37 block / per-gate solver
            return GATE_EVAL_FID[gate](dt, pulses, tgt, drive, drift)
        if gamma_hz == 0.0:
            return _batch_closed_fid(H_d, H1, H2, dt, pulses, tgt, drive, drift)
        return _batch_lindblad_fid(
            H_d, H1, H2, dt, pulses, tgt, drive, drift, gamma_hz, cutoff=cutoff
        )
    with jax.enable_x64(True):
        H_d, H1, H2, tgt = (jnp.asarray(np.asarray(a), jnp.complex128) for a in (H_d, H1, H2, tgt))
        p = jnp.asarray(np.asarray(pulses), jnp.float64)
        if gamma_hz == 0.0 and gate in GATE_EVAL_FID:  # same solver type, built in float64
            if gate not in _EVAL_FID64:
                made = make_block_solver(H_d, H1, H2, cutoff)
                sol = made[0] if made is not None else make_full_solver(H_d, H1, H2)
                _EVAL_FID64[gate] = _make_eval_fid(sol)
            out = _EVAL_FID64[gate](float(dt), p, tgt, float(drive), float(drift))
        elif gamma_hz == 0.0:
            out = _batch_closed_fid(H_d, H1, H2, float(dt), p, tgt, float(drive), float(drift))
        else:
            out = _batch_lindblad_fid(
                H_d, H1, H2, float(dt), p, tgt, float(drive), float(drift), gamma_hz, cutoff=cutoff
            )
        return np.asarray(out)


def _selection_cells(args):
    """(cells, told, label) used to pick the best ckpt, or None for nominal F."""
    T_fracs = [float(x) for x in args.val_T_fracs.split(",")] if args.val_T_fracs else [1.0]
    if args.gamma_range:
        lo, hi = (float(v) for v in args.gamma_range.split(","))
        gammas = [lo, float(args.nominal_gamma_hz), hi]
        base = [(1.0, 1.0, 1.0, t) for t in T_fracs]
        if args.hw_cond:
            pe, po, pd = (
                args.eta_range_pct / 100,
                args.omega_range_pct / 100,
                args.delta_range_pct / 100,
            )
            base = [
                (a, b, c, t)
                for a in (1 - pe, 1.0, 1 + pe)
                for b in (1 - po, 1.0, 1 + po)
                for c in (1 - pd, 1.0, 1 + pd)
                for t in T_fracs
            ]
        return [c + (g,) for c in base for g in gammas], True, "told gamma x T (x hw) grid"
    if args.hw_cond:
        pe, po, pd = (
            args.eta_range_pct / 100,
            args.omega_range_pct / 100,
            args.delta_range_pct / 100,
        )
        hw = [
            (a, b, c)
            for a in (1 - pe, 1.0, 1 + pe)
            for b in (1 - po, 1.0, 1 + po)
            for c in (1 - pd, 1.0, 1 + pd)
        ]
        return [h + (t,) for h in hw for t in T_fracs], True, "told hw x T grid"
    if args.val_jitter_pct > 0:
        e = (1.0 - args.val_jitter_pct / 100.0, 1.0, 1.0 + args.val_jitter_pct / 100.0)
        cells = [(a, b, 1.0, t) for a in e for b in e for t in T_fracs]
        return cells, False, f"hidden ±{args.val_jitter_pct:g}% eta x Omega x T grid"
    if args.val_T_fracs:
        return [(1.0, 1.0, 1.0, t) for t in T_fracs], True, "T grid"
    return None


_TEACHER_TFRAC: dict = {}  # gate -> T / T_native of each teacher row (for --bc-t-curriculum)


def _load_teacher(args, fno_cfg, ham_cache) -> dict:
    """{gate: (obs, z_target)} from teacher npz files; z = arctanh(u / H), clipped.

    u = pulse / amp_T (may exceed 1 for headroom models, H = amp_headroom). Told
    eta/Omega per pulse come from eta_s/omega_s (default 1), delta from delta_s.
    """
    rows = {}
    files = sorted({f for pat in args.teacher_glob.split(",") for f in glob.glob(pat.strip())})
    for f in files:
        d = np.load(f, allow_pickle=True)
        g = str(d["gate"])
        if g == "CR" and g in _active_gates():
            t_tgt = str(d["cr_target"]) if "cr_target" in d.files else "plain"
            if t_tgt != cr_target_of(fno_cfg):
                raise ValueError(f"{f}: CR teachers are for target {t_tgt!r}, not the run's")
        one = np.ones(len(d["x"]))
        ds = d["delta_s"] if "delta_s" in d.files else one
        es = d["eta_s"] if "eta_s" in d.files else one
        os_ = d["omega_s"] if "omega_s" in d.files else one
        rows.setdefault(g, []).append((d["x"], d["T"], d["u"], ds, es, os_))
    teacher = {}
    for g, parts in rows.items():
        if g not in _active_gates():
            continue
        xs = np.concatenate([p[0] for p in parts])
        Ts = np.concatenate([p[1] for p in parts])
        us = np.concatenate([p[2] for p in parts]).astype(np.float32)
        dss = np.concatenate([p[3] for p in parts]).astype(np.float64)
        ess = np.concatenate([p[4] for p in parts]).astype(np.float64)
        oss = np.concatenate([p[5] for p in parts]).astype(np.float64)
        if np.any(dss != 1.0) and not bool(fno_cfg.get("hw_delta", False)):
            raise ValueError(f"{g}: teachers carry delta != 1 but the model is not told delta")
        if (np.any(ess != 1.0) or np.any(oss != 1.0)) and not bool(fno_cfg.get("hw_cond")):
            raise ValueError(f"{g}: teachers carry eta/Omega != 1 but the model is not told hw")
        if (np.any(ess != 1.0) or np.any(oss != 1.0)) and bool(fno_cfg.get("hw_exact_rescale")):
            raise ValueError(f"{g}: eta/Omega teachers need a model without --hw-exact-rescale")
        H = _amp_headroom(fno_cfg)
        if np.abs(us).max() > H:
            print(f"[t-cond-v2] WARNING teacher {g}: max |u| {np.abs(us).max():.3f} > H={H:g}")
        env = ham_cache[g][0]
        gn, en, on = _norms(
            fno_cfg, args.nominal_gamma_hz, args.nominal_eta * ess, args.nominal_omega * oss
        )
        obs = _obs_batch(
            fno_cfg,
            g,
            env,
            xs,
            gate_onehot=_unified_onehot_vec(g),
            gamma_norm=gn,
            t_norm=_t_input(fno_cfg, g, Ts).astype(np.float32),
            drift_phase_rad=_drift_in(fno_cfg, ham_cache[g][1], Ts, dss),
            eta_norm=en,
            omega_norm=on,
            delta_norm=_delta_norm(fno_cfg, dss),
        ).astype(np.float32)
        th = _out_rot_theta(fno_cfg, g, Ts, dss, us.shape[1], ham_cache[g][1].delta_rad_per_us)
        pre = bool(fno_cfg.get("rotate_pre_tanh", False))
        if th is not None and not pre:  # net output = teacher rotated back to the native frame
            us = np.asarray(_rotate_pulses(jnp.asarray(us), jnp.asarray(-th, jnp.float32)))
        n_clip = int((np.abs(us) > 0.995 * H).any(axis=(1, 2)).sum())
        z = np.arctanh(np.clip(us / H, -0.995, 0.995))
        if th is not None and pre:  # pre-tanh target rotated back (exact, no extra clipping)
            z = np.asarray(_rotate_pulses(jnp.asarray(z), jnp.asarray(-th, jnp.float32)))
        teacher[g] = (obs, z.astype(np.float32))
        _TEACHER_TFRAC[g] = (Ts / GATE_T_REF[g]).astype(np.float64)
        if n_clip:
            print(f"[t-cond-v2] WARNING teacher {g}: {n_clip} pulses clipped at 0.995 H in BC")
        sd = ess ** GATE_DRIVE_EXP[g] * oss
        print(
            f"[t-cond-v2] teacher {g}: {len(xs)} pulses, T in [{Ts.min():.0f}, {Ts.max():.0f}],"
            f" delta in [{dss.min():.3f}, {dss.max():.3f}], drive in [{sd.min():.3f},"
            f" {sd.max():.3f}], max |u|/H {np.abs(us).max() / H:.3f}"
        )
    return teacher


RESUME_EXIT = 99  # "stopped with a saved resume state": the batch wrapper re-submits


def _tree_np(tree):
    return jax.tree_util.tree_map(lambda v: np.asarray(v), tree)


def _tree_jnp(tree):
    return jax.tree_util.tree_map(lambda v: jnp.asarray(v), tree)


def _save_resume_state(path, **state):
    """Atomic pickle of the full training state (previous file kept as .prev)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    if path.exists():
        os.replace(path, path.with_name(path.name + ".prev"))
    os.replace(tmp, path)


def _load_resume_state(path):
    path = Path(path)
    for cand in (path, path.with_name(path.name + ".prev")):
        if cand.exists():
            try:
                with cand.open("rb") as f:
                    return pickle.load(f), cand
            except Exception as e:  # torn write: fall back to the previous copy
                print(f"[t-cond-v2] resume state {cand} unreadable ({e}); trying the next")
    return None, None


def main() -> None:
    args = parse_args()
    if args.nominal_eta is None:
        args.nominal_eta = nominal_eta()

    # CLI overrides for per-gate T scaling (v3 Sydney-realistic amps use 10×).
    GATE_T_REF["CD"] = float(args.t_ref_cd)
    GATE_T_REF["CR"] = float(args.t_ref_cr)
    GATE_T_REF["CS"] = float(args.t_ref_cs)
    # v35-specialist: filter to a subset of gates if --gates-only was set.
    if getattr(args, "gates_only", ""):
        global ACTIVE_GATES
        raw = [g.strip().upper() for g in args.gates_only.split(",") if g.strip()]
        for g in raw:
            if g not in GATE_T_REF:
                raise SystemExit(f"--gates-only: unknown gate {g!r}, valid: {list(GATE_T_REF)}")
        ACTIVE_GATES = raw
        print(f"[t-cond-v2] --gates-only: training only {ACTIVE_GATES}")
    if args.gate_weights:
        global GATE_SAMPLE_P
        wts = {
            k.strip().upper(): float(v)
            for k, v in (t.split("=") for t in args.gate_weights.split(","))
        }
        w = np.array([wts.get(g, 1.0) for g in _active_gates()])
        GATE_SAMPLE_P = list(w / w.sum())
        print(
            f"[t-cond-v2] gate sampling p: {dict(zip(_active_gates(), GATE_SAMPLE_P, strict=True))}"
        )
    set_cr_target(args.cr_target)
    print(f"[t-cond-v2] CR target: {args.cr_target} ({UNIFIED_GATE_SPEC['CR']['env_yaml_stem']})")
    # v31-gkp overrides for training-range extension (default None -> keep spec).
    for gate_key, arg_name in (
        ("CD", "alpha_high_cd"),
        ("CS", "alpha_high_cs"),
        ("CR", "alpha_high_cr"),
    ):
        override = getattr(args, arg_name, None)
        if override is not None:
            old = float(UNIFIED_GATE_SPEC[gate_key]["alpha_high"])
            UNIFIED_GATE_SPEC[gate_key]["alpha_high"] = float(override)
            print(f"[t-cond-v2] {gate_key} alpha_high override: {old:.3f} -> {override:.3f}")
    global T_HIGH_NORM
    T_HIGH_NORM = float(args.t_high_norm)
    print(
        f"[t-cond-v2] T_ref per gate: CD={GATE_T_REF['CD']:.0f}  "
        f"CR={GATE_T_REF['CR']:.0f}  CS={GATE_T_REF['CS']:.0f}  µs   "
        f"T_norm range: [{T_LOW_NORM}, {T_HIGH_NORM}]"
    )

    rng_np = np.random.default_rng(args.seed)
    rng_jax = jax.random.PRNGKey(args.seed)

    print(f"[t-cond-v2] arch-reference ckpt: {args.init_checkpoint}")
    src_params, src_cfg = load_jax_fno_checkpoint(args.init_checkpoint)
    src_c_in = int(src_cfg["c_in"])
    src_is_T_cond = bool(src_cfg.get("unified_T_cond", False))
    # v2/v3 warm-starts from a pre-T-cond ckpt (adds one channel).
    # v2.5 typically warm-starts from a v2 ckpt that is ALREADY T-cond
    # (jid281886, c_in=74).  Detect and skip the double-pad.
    target_c_in = src_c_in if src_is_T_cond else (src_c_in + 1)
    if args.hw_cond and not bool(src_cfg.get("hw_cond", False)):
        target_c_in += 3  # eta, Omega, delta channels appended after T_norm
    insert_drift_at = None
    if args.drift_phase_channel and not bool(src_cfg.get("drift_phase_channel", False)):
        # build_obs_batch puts sin/cos drift BEFORE eta/Omega/delta. A hw-cond warm start
        # already has those 3 columns at the end, so the 2 zero columns padded at the end
        # are moved in front of them below (step 0 still reproduces the warm start).
        if bool(src_cfg.get("hw_cond", False)):
            assert not args.init_random, "--init-random with drift insert not supported"
            insert_drift_at = src_c_in - 3
        target_c_in += 2
    # v37 wide gate-parameter channels (appended last, zero-init)
    x_wide = {g: (0.0, float(v)) for g, v in _parse_gate_map(args.x_wide).items()}
    n_xw_new = 0
    if x_wide:
        src_xw = src_cfg.get("x_wide") or {}
        if src_xw:
            same = {g: tuple(map(float, v)) for g, v in src_xw.items()} == x_wide and int(
                src_cfg.get("x_wide_harmonics", -1)
            ) == int(args.x_wide_harmonics)
            if not same:
                raise SystemExit(f"--x-wide {x_wide} differs from the warm start's {src_xw}")
        else:
            n_xw_new = 1 + 2 * int(args.x_wide_harmonics)
            target_c_in += n_xw_new
    elif src_cfg.get("x_wide"):
        x_wide = {g: tuple(map(float, v)) for g, v in src_cfg["x_wide"].items()}  # keep

    print(
        f"[t-cond-v2] source c_in={src_c_in}  "
        f"(unified_T_cond={src_is_T_cond}) → target c_in={target_c_in}"
    )
    rng_jax, init_key = jax.random.split(rng_jax)
    if args.init_random:
        # v34-fresh: keep the ckpt's arch spec but throw away its weights.
        # Fresh init lets the trainer find a different basin than the
        # warmstart's (needed for analytical-T where warmstart is too T-
        # adapted).
        fno_cfg = dict(src_cfg)
        fno_cfg["c_in"] = target_c_in
        fno_cfg["unified_T_cond"] = True
        fno_cfg["T_low_norm"] = T_LOW_NORM
        fno_cfg["T_high_norm"] = T_HIGH_NORM
        fno_cfg["gate_T_ref"] = GATE_T_REF
        fno_cfg["gate_x_ref"] = GATE_X_REF
        fno_cfg["T_floor"] = T_FLOOR
        if args.film_conditioning:
            params, film_cfg = init_film_params(
                init_key,
                c_in=target_c_in,
                cond_dim=1,
                c_out=int(fno_cfg["c_out"]),
                width=int(fno_cfg["width"]),
                n_layers=int(fno_cfg["n_layers"]),
                modes=int(fno_cfg["modes"]),
                film_hidden_dim=int(args.film_hidden_dim),
                film_init_scale=float(args.film_init_scale),
            )
            fno_cfg.update(film_cfg)
        else:
            params, _ = fno_init_params(
                init_key,
                c_in=target_c_in,
                c_out=int(fno_cfg["c_out"]),
                width=int(fno_cfg["width"]),
                n_layers=int(fno_cfg["n_layers"]),
                modes=int(fno_cfg["modes"]),
            )
        print(
            f"[t-cond-v2] --init-random: FRESH weights "
            f"(width={fno_cfg['width']}, modes={fno_cfg['modes']}, "
            f"n_layers={fno_cfg['n_layers']}, c_in={target_c_in}, "
            f"FiLM={args.film_conditioning})"
        )
    else:
        params, fno_cfg = _load_and_pad_ckpt(args.init_checkpoint, target_c_in, init_key)
    if insert_drift_at is not None:
        w = params["lift"]["w"]
        d0 = target_c_in - n_xw_new - 2  # padded drift columns (wide-x columns stay last)
        assert float(jnp.abs(w[:, d0:]).max()) == 0.0, "padded drift columns must be zero"
        cols = list(range(insert_drift_at)) + [d0, d0 + 1]
        cols += list(range(insert_drift_at, d0)) + list(range(d0 + 2, target_c_in))
        params["lift"] = {"w": w[:, jnp.asarray(cols)], "b": params["lift"]["b"]}
        print(f"[t-cond-v2] drift sin/cos columns inserted at {insert_drift_at} (before hw)")
    if args.T_encoding and args.fold_T_input and fno_cfg.get("T_encoding") != args.T_encoding:
        # T column = c_in_base + onehot_dim + 1 (gamma column comes first)
        oh0 = int(fno_cfg["c_in_base"])
        t_idx = oh0 + int(fno_cfg.get("unified_onehot_dim") or 0) + 1
        new_cfg = dict(fno_cfg, T_encoding=args.T_encoding)
        w = params["lift"]["w"]
        for g in _active_gates():
            T0 = float(fno_cfg["gate_T_ref"][g])
            old_in = float(_t_input(src_cfg, g, T0))  # as the warm start saw it
            new_in = float(_t_input(new_cfg, g, T0))
            j = oh0 + int(UNIFIED_GATE_SPEC[g]["onehot_idx"])
            w = w.at[:, j].add(w[:, t_idx] * (old_in - new_in))
            print(f"[t-cond-v2] fold T input {g}: native T input {old_in:+.3f} -> {new_in:+.3f}")
        params["lift"] = {"w": w, "b": params["lift"]["b"]}
    if args.T_encoding:
        fno_cfg["T_encoding"] = args.T_encoding
    if args.gamma_range:
        g_lo, g_hi = (float(v) for v in args.gamma_range.split(","))
        if fno_cfg.get("gamma_encoding") != "log":
            # The warm start only ever saw one constant gamma input; fold that
            # column's contribution into the lift bias and zero it, so step 0
            # reproduces the warm start for any gamma and training learns the
            # gamma dependence from a clean start.
            old_in = _norms(fno_cfg, args.gamma_warmstart_hz, args.nominal_eta, 1.0)[0]
            g_idx = int(fno_cfg["c_in_base"]) + int(fno_cfg.get("unified_onehot_dim") or 0)
            w, b = params["lift"]["w"], params["lift"]["b"]
            params["lift"] = {"w": w.at[:, g_idx].set(0.0), "b": b + w[:, g_idx] * old_in}
            print(f"[t-cond-v2] gamma input col {g_idx}: folded constant {old_in:+.3f} into bias")
        fno_cfg.update({"gamma_encoding": "log", "gamma_low": g_lo, "gamma_high": g_hi})
    fno_cfg["frame_target"] = bool(args.frame_target)
    # trained T / T_native range (input clamping in _fno_pulses); v2 sampler: unknown, keep old
    if args.n_steps <= args.warmup_steps:
        fno_cfg["T_frac_range"] = [1.0, 1.0]
    elif args.sampling_mode == "v25":
        fno_cfg["T_frac_range"] = [min(1.0, args.t_low_frac), max(1.0, args.t_high_frac)]
    if args.score_levels is not None and args.score_levels > args.cutoff:
        raise SystemExit("--score-levels must be <= --cutoff")
    fno_cfg["sim_cutoff"] = int(args.cutoff)
    if cr_target_of(fno_cfg) != args.cr_target:
        print(f"[t-cond-v2] warm start was trained on CR target {cr_target_of(fno_cfg)!r}")
    fno_cfg["cr_target"] = args.cr_target
    fno_cfg["score_levels"] = int(args.score_levels or args.cutoff)
    print(f"[t-cond-v2] sim cutoff {args.cutoff}, F scored on n < {fno_cfg['score_levels']}")
    # low-n score (opt-in; off removes the keys, so a warm start never inherits it silently)
    fno_cfg.pop("low_n_levels", None)
    fno_cfg.pop("low_n_weight", None)
    if args.low_n_levels > 0:
        if not 0.0 < args.low_n_weight <= 1.0:
            raise SystemExit("--low-n-weight must be in (0, 1]")
        fno_cfg["low_n_levels"] = int(args.low_n_levels)
        fno_cfg["low_n_weight"] = float(args.low_n_weight)
        print(
            f"[t-cond-v2] low-n score: F = {1 - args.low_n_weight:g} F(n < K) + "
            f"{args.low_n_weight:g} F(n < {args.low_n_levels})"
        )
    elif args.select_metric != "trace":
        raise SystemExit("--select-metric combined/min needs --low-n-levels")
    set_expm_mode(args.expm)
    fno_cfg["expm"] = args.expm
    # v37 per-gate cutoff / score levels (opt-in; stored so eval scripts can read them)
    GATE_CUTOFF.clear()
    GATE_CUTOFF.update(_parse_gate_map(args.gate_cutoff, int))
    gate_K = _parse_gate_map(args.gate_score, int)
    fno_cfg.pop("gate_sim_cutoff", None)
    fno_cfg.pop("gate_score_levels", None)
    if GATE_CUTOFF or gate_K:
        cut_all = {g: _gate_cut(g, args.cutoff) for g in GATE_T_REF}
        K_all = {g: int(gate_K.get(g, fno_cfg["score_levels"])) for g in GATE_T_REF}
        for g in GATE_T_REF:
            if K_all[g] > cut_all[g]:
                raise SystemExit(f"{g}: score levels {K_all[g]} > cutoff {cut_all[g]}")
        fno_cfg["gate_sim_cutoff"] = cut_all
        fno_cfg["gate_score_levels"] = K_all
        print(f"[t-cond-v2] per-gate sim cutoff {cut_all}, score levels K {K_all}")
    if x_wide:
        fno_cfg["x_wide"] = {g: list(v) for g, v in x_wide.items()}
        fno_cfg["x_wide_harmonics"] = int(src_cfg.get("x_wide_harmonics") or args.x_wide_harmonics)
        print(
            f"[t-cond-v2] wide x channels {fno_cfg['x_wide']} (H = {fno_cfg['x_wide_harmonics']}"
            f", {n_xw_new} new zero columns)"
        )
    if args.drift_phase_channel:
        fno_cfg["drift_phase_channel"] = True
    if args.rotating_output:
        fno_cfg["rotating_output"] = True
    if args.rotate_pre_tanh:
        if not fno_cfg.get("rotating_output"):
            raise SystemExit("--rotate-pre-tanh needs --rotating-output")
        fno_cfg["rotate_pre_tanh"] = True
    elif fno_cfg.get("rotate_pre_tanh"):
        print("[t-cond-v2] rotate_pre_tanh kept from the warm start")
    fno_cfg["hw_exact_rescale"] = bool(args.hw_exact_rescale)
    h_old = _amp_headroom(fno_cfg)
    if args.amp_headroom is not None and args.amp_headroom != h_old:
        if not args.init_random:
            # H*tanh(raw*h_old/H) ~ h_old*tanh(raw) for small raw: keeps small pulses
            r = h_old / float(args.amp_headroom)
            params["proj2"] = {k: v * r for k, v in params["proj2"].items()}
            print(f"[t-cond-v2] amp headroom {h_old:g} -> {args.amp_headroom:g}: proj2 x {r:.3f}")
        fno_cfg["amp_headroom"] = float(args.amp_headroom)
    print(f"[t-cond-v2] amp headroom H = {_amp_headroom(fno_cfg):g} (pulse = H*amp_T*tanh)")
    if args.hw_cond:
        pe, po, pd = (
            args.eta_range_pct / 100.0,
            args.omega_range_pct / 100.0,
            args.delta_range_pct / 100.0,
        )
        fno_cfg.update(
            {
                "hw_cond": True,
                "eta_low": args.nominal_eta * (1.0 - pe),
                "eta_high": args.nominal_eta * (1.0 + pe),
                "omega_low": args.nominal_omega * (1.0 - po),
                "omega_high": args.nominal_omega * (1.0 + po),
                "hw_delta": True,
                "delta_scale_low": 1.0 - pd,
                "delta_scale_high": 1.0 + pd,
            }
        )
        print(
            f"[t-cond-v2] hw-cond: eta ±{args.eta_range_pct:g}%, Omega ±{args.omega_range_pct:g}%, "
            f"delta ±{args.delta_range_pct:g}%  (c_in={target_c_in})"
        )

    # v38 FiLM: attach a fresh FiLM MLP (identity-init) to the trunk.
    # Persist the flag in fno_cfg so the loader can rebuild the arch later.
    if args.film_conditioning:
        rng_jax, film_key = jax.random.split(rng_jax)
        params = attach_film_to_warmstart(
            params,
            cond_dim=1,
            film_hidden_dim=int(args.film_hidden_dim),
            film_init_scale=float(args.film_init_scale),
            rng=film_key,
        )
        fno_cfg["film_conditioning"] = True
        fno_cfg["film_hidden_dim"] = int(args.film_hidden_dim)
        fno_cfg["film_cond_dim"] = 1
        fno_cfg["film_init_scale"] = float(args.film_init_scale)
        print(
            f"[t-cond-v2] FiLM ENABLED: cond_dim=1 (T_norm), "
            f"hidden={args.film_hidden_dim}, init_scale={args.film_init_scale}"
        )
    modes = args.modes_override or int(fno_cfg["modes"])

    print(
        f"[t-cond-v2] T range: [{T_LOW_NORM:.0f}, {T_HIGH_NORM:.0f}] µs; "
        f"per-gate T_ref: {GATE_T_REF}"
    )
    print(
        f"[t-cond-v2] distributional σ: η={args.eta_sigma}  Ω={args.omega_sigma}  "
        f"γ={args.gamma_sigma}  n_perturbations={args.n_perturbations}"
    )

    # Build (env, H_d, H1, H2) cache per gate at each gate's NOMINAL T from the
    # scaling law (we swap dt inside the loss per sample, so the cached H's are
    # T-independent).
    ham_cache = {
        g: _build_env_ham(
            g, GATE_T_REF[g], _gate_cut(g, args.cutoff), eta_override=args.nominal_eta
        )
        for g in GATE_T_REF
    }
    # v37 optional per-gate closed-system solvers (block solver and/or slot remat)
    block_gates = {g.strip().upper() for g in args.block_solver.split(",") if g.strip()}
    remat_gates = {g.strip().upper() for g in args.remat_gates.split(",") if g.strip()}
    vmap_gates = {g.strip().upper() for g in args.vmap_gates.split(",") if g.strip()}
    if not vmap_gates <= (block_gates | remat_gates):
        raise SystemExit("--vmap-gates must be a subset of --block-solver / --remat-gates")
    GATE_SOLVER.clear()
    GATE_EVAL_FID.clear()
    if (block_gates or remat_gates) and (args.nominal_gamma_hz != 0.0 or args.gamma_sigma != 0.0):
        raise SystemExit("--block-solver / --remat-gates are closed-system only (gamma 0)")
    if (block_gates or remat_gates) and args.gamma_range:
        raise SystemExit("--block-solver / --remat-gates do not support --gamma-range")
    for g in sorted(block_gates | remat_gates):
        if g not in GATE_T_REF:
            raise SystemExit(f"unknown gate {g!r} in --block-solver / --remat-gates")
        _, _, Hd_g, H1_g, H2_g, _ = ham_cache[g]
        c_g = _gate_cut(g, args.cutoff)
        rm = g in remat_gates
        vm = g in vmap_gates
        ex = "fixed" if vm else "jax"  # vmapped jax expm computes all branches: use fixed
        if g in block_gates:
            make = make_parity_sector_solver if g == "CR" else make_block_solver
            made = make(Hd_g, H1_g, H2_g, c_g, remat=rm, expm_impl=ex)
            made_eval = make(Hd_g, H1_g, H2_g, c_g, remat=False, expm_impl=ex)
            if made is None:
                raise SystemExit(f"{g}: Hamiltonian is not block-diagonal")
            GATE_SOLVER[g], info = made
            ev = made_eval[0]
            print(f"[t-cond-v2] {g}: sigma_x-block solver {info}, remat {rm}, vmap {vm}")
        else:
            GATE_SOLVER[g] = make_full_solver(Hd_g, H1_g, H2_g, remat=True, expm_impl=ex)
            ev = make_full_solver(Hd_g, H1_g, H2_g, remat=False, expm_impl=ex)
            print(f"[t-cond-v2] {g}: full solver with slot remat, vmap {vm}")
        GATE_EVAL_FID[g] = _make_eval_fid(ev, vmap=vm)

    # v2.1 fix: build a SEPARATE loss+grad JIT per gate, each with its own
    # amp_bound. The previous v2 baked CD's amp_bound into every gate's loss,
    # corrupting CS/CR gradients. Per-gate JIT compiles are recomputed once
    # (constant compile-time; runtime is identical to a single closure).
    loss_grad_by_gate = {}
    for gate, (_, cfg_gate, *_) in ham_cache.items():
        raw = float(cfg_gate.amp_bound)
        capped = min(raw, args.amp_cap)  # HW AWG cap (unphysical above; from --amp-cap)
        loss_grad_by_gate[gate] = _make_loss_grad(
            cutoff=_gate_cut(gate, args.cutoff),
            gamma_hz=args.nominal_gamma_hz,
            amp_bound=capped * _amp_headroom(fno_cfg),
            lambda_smooth=args.lambda_smooth,
            modes=modes,
            n_perturbations=args.n_perturbations,
            eta_sigma=args.eta_sigma,
            omega_sigma=args.omega_sigma,
            gamma_sigma=args.gamma_sigma,
            delta_sigma=args.delta_sigma,
            drive_exp=GATE_DRIVE_EXP[gate],
            out_rot=(
                (
                    OUT_ROT_ORDER[gate] * float(cfg_gate.delta_rad_per_us),
                    float(GATE_T_REF[gate]),
                    int(cfg_gate.num_intervals),
                )
                if bool(fno_cfg.get("rotating_output", False)) and OUT_ROT_ORDER[gate]
                else None
            ),
            solver=GATE_SOLVER.get(gate),
            vmap=gate in vmap_gates,
            rot_pre_tanh=bool(fno_cfg.get("rotate_pre_tanh", False)),
            softmin_tau=float(args.softmin_tau),
            cd_exact=_cd_exact_cfg(args, fno_cfg, gate, cfg_gate),
        )
        if capped < 0.99 * raw:
            print(
                f"[t-cond-v2] WARNING: {gate} amp_bound {raw:.3f} capped to {capped:.3f}; "
                "warm-started pulses shrink by this factor (raise --amp-cap to avoid)."
            )
        tag = "" if capped == raw else f"  (CAPPED from {raw:.3f})"
        print(
            f"[t-cond-v2] built loss_grad for {gate}  amp_bound={capped:.3f} rad/µs"
            f"  (cap = {args.amp_cap} rad/µs){tag}"
        )

    if args.lr_final is not None:
        lr_sched = optax.warmup_cosine_decay_schedule(
            init_value=0.0 if args.lr_warmup_steps > 0 else args.lr,
            peak_value=args.lr,
            warmup_steps=args.lr_warmup_steps,
            decay_steps=args.n_steps,
            end_value=args.lr_final,
        )
        print(
            f"[t-cond-v2] lr: warmup {args.lr_warmup_steps} -> {args.lr:g}, cosine to "
            f"{args.lr_final:g} at step {args.n_steps}"
        )
        opt = optax.adam(lr_sched)
    else:
        opt = optax.adam(args.lr)
    opt_state = opt.init(params)

    resumed, start_step = False, 1
    stop_flag = {"usr1": False}
    if args.resume_state:
        st, src = _load_resume_state(args.resume_state)
        if st is not None and st.get("done"):
            print(f"[t-cond-v2] resume state {src} says the run is finished; nothing to do")
            return
        if st is not None:
            assert st["n_steps"] == args.n_steps, "resume with a different --n-steps"
            params = _tree_jnp(st["params"])
            opt_state = jax.tree_util.tree_unflatten(
                jax.tree_util.tree_structure(opt_state),
                [jnp.asarray(v) for v in st["opt_state_leaves"]],
            )
            rng_np.bit_generator.state = st["rng_np"]
            rng_jax = jnp.asarray(st["rng_jax"])
            resumed, start_step = True, int(st["step"]) + 1
            print(f"[t-cond-v2] RESUMED from {src}: continue at step {start_step}")

        def _on_usr1(signum, frame):
            stop_flag["usr1"] = True
            print("[t-cond-v2] SIGUSR1: will save the resume state after this step", flush=True)

        signal.signal(signal.SIGUSR1, _on_usr1)

    # Initial nominal eval
    val0 = None
    if not resumed:
        print("[t-cond-v2] initial per-gate eval @ NATIVE T …")
        val0 = _eval_at_native_T(params, fno_cfg, args, args.cutoff)
        print(
            f"[t-cond-v2] step 0 nominal F: {val0['_agg']['mean_F']:.5f}  "
            + "  ".join(
                f"{g}@T={GATE_T_REF[g]:.0f}: {val0[g]['mean_F']:.4f}" for g in _active_gates()
            )
        )
    jit0 = None
    best_agg = val0["_agg"]["mean_F"] if val0 is not None else None
    selection = _selection_cells(args)
    if selection is not None:
        sel_cells, sel_told, sel_label = selection
        print(f"[t-cond-v2] best ckpt by worst F over {sel_label} ({len(sel_cells)} cells)")
        if not resumed:
            jit0 = _eval_hw_cells(params, fno_cfg, args, args.cutoff, sel_cells, sel_told)
            best_agg = jit0["_agg"]["worst_F"]
            print(f"[t-cond-v2] step 0 worst F: {best_agg:.5f}  " + _worst_str(jit0))
    between_pts = _between_setup(args)
    btw0 = None
    if between_pts is not None and not resumed:
        btw0 = _eval_between(params, fno_cfg, args, args.cutoff, between_pts)
        print(f"[t-cond-v2] step 0 in-between ({args.val_between} pts): " + _between_str(btw0))
        best_agg = _agg_with_between(jit0, btw0)
        print(f"[t-cond-v2] step 0 selection score (min grid, in-between): {best_agg:.5f}")
    edge_sets = _edge_setup(args)
    edge0 = None
    if edge_sets is not None and not resumed:
        edge0 = _eval_edge(params, fno_cfg, args, args.cutoff, edge_sets)
        print("[t-cond-v2] step 0 edge sets: " + _edge_str(edge0))
        best_agg = _agg_with_edge(jit0, btw0, edge0)
        print(f"[t-cond-v2] step 0 selection score (with edge sets): {best_agg:.5f}")
    if resumed:  # never overwrite the best / baseline ckpt of the interrupted run
        best_agg, history = st["best_agg"], st["history"]
    else:
        save_jax_fno_checkpoint(params, fno_cfg, Path(args.out))  # baseline ckpt at step 0
        history = [{"step": 0, "eval": val0, "jitter": jit0, "between": btw0, "edge": edge0}]

    def _save_state(step_done, done=False):
        if not args.resume_state:
            return
        _save_resume_state(
            args.resume_state,
            params=_tree_np(params),
            opt_state_leaves=[np.asarray(v) for v in jax.tree_util.tree_leaves(opt_state)],
            rng_np=rng_np.bit_generator.state,
            rng_jax=np.asarray(rng_jax),
            step=int(step_done),
            n_steps=int(args.n_steps),
            best_agg=best_agg,
            best_ckpt=str(args.out),
            history=history,
            done=bool(done),
        )

    teacher = _load_teacher(args, fno_cfg, ham_cache) if args.teacher_glob else {}

    def _bc_loss(prm, o, z):
        # Error relative to each teacher pulse's own size, so small-amplitude
        # gates (CD uses ~7% of its bound) weigh as much as saturated ones.
        err = jnp.mean((_forward_maybe_film(prm, o, modes, None) - z) ** 2, axis=(1, 2))
        return jnp.mean(err / (jnp.mean(z**2, axis=(1, 2)) + 1e-4))

    bc_vg = jax.jit(jax.value_and_grad(_bc_loss))

    bc_tcur = {}
    for item in [v for v in args.bc_t_curriculum.split(",") if v.strip()]:
        g_c, f0_c, n_c = item.split(":")
        bc_tcur[g_c.strip().upper()] = (float(f0_c), int(n_c))

    def _bc_batch(gate_bc, n, step=None):
        obs_g, z_g = teacher[gate_bc]
        if step is not None and gate_bc in bc_tcur:  # long-T teachers first
            f0_c, n_c = bc_tcur[gate_bc]
            f_min = f0_c * max(0.0, 1.0 - (step - 1) / max(1, n_c))
            pool = np.flatnonzero(_TEACHER_TFRAC[gate_bc] >= f_min - 1e-9)
            idx = rng_np.choice(pool, size=min(n, len(pool)), replace=False)
        else:
            idx = rng_np.choice(len(z_g), size=min(n, len(z_g)), replace=False)
        return jnp.asarray(obs_g[idx]), jnp.asarray(z_g[idx])

    if bc_tcur:
        print(f"[t-cond-v2] BC T-curriculum (gate: start T/T_native, steps): {bc_tcur}")

    if teacher and args.bc_steps > 0 and not resumed:
        bc_gates = [g.strip().upper() for g in args.bc_phase_gates.split(",") if g.strip()]
        bc_gates = [g for g in teacher if not bc_gates or g in bc_gates]
        anchor = [g.strip().upper() for g in args.bc_anchor_self.split(",") if g.strip()]
        anchor = [g for g in teacher if g in anchor and g not in bc_gates]
        print(f"[t-cond-v2] BC phase on teachers of {bc_gates}, self-anchor {anchor}")
        pool_o = [teacher[g][0] for g in bc_gates]
        pool_z = [teacher[g][1] for g in bc_gates]
        fwd0 = jax.jit(lambda o, prm=params: _forward_maybe_film(prm, o, modes, None))
        for g in anchor:  # target = the warm start's own output at the teacher inputs
            o_g = teacher[g][0]
            z_g = np.concatenate(
                [np.asarray(fwd0(jnp.asarray(o_g[i : i + 256]))) for i in range(0, len(o_g), 256)]
            )
            pool_o.append(o_g)
            pool_z.append(z_g.astype(np.float32))
            print(f"[t-cond-v2] self-anchor {g}: {len(o_g)} inputs (warm-start outputs)")
        obs_all = jnp.asarray(np.concatenate(pool_o))
        z_all = jnp.asarray(np.concatenate(pool_z))
        bc_opt = optax.adam(args.bc_lr)
        bc_state = bc_opt.init(params)
        for bc_step in range(1, args.bc_steps + 1):
            idx = rng_np.choice(len(z_all), size=min(args.bc_batch, len(z_all)), replace=False)
            bc_loss, bc_grads = bc_vg(params, obs_all[idx], z_all[idx])
            upd, bc_state = bc_opt.update(bc_grads, bc_state, params)
            params = optax.apply_updates(params, upd)
            g_bc = ",".join(bc_gates)
            if bc_step % 100 == 0 or bc_step == args.bc_steps:
                print(f"[t-cond-v2] BC step {bc_step:5d}  gate={g_bc}  loss={float(bc_loss):.5f}")
        val_bc = _eval_at_native_T(params, fno_cfg, args, args.cutoff)
        agg_bc = val_bc["_agg"]["mean_F"]
        jit_bc = None
        if selection is not None:
            jit_bc = _eval_hw_cells(params, fno_cfg, args, args.cutoff, sel_cells, sel_told)
            agg_bc = jit_bc["_agg"]["worst_F"]
            print(f"[t-cond-v2] after BC  worst F={agg_bc:.5f}  " + _worst_str(jit_bc))
        btw_bc = None
        if between_pts is not None:
            btw_bc = _eval_between(params, fno_cfg, args, args.cutoff, between_pts)
            agg_bc = _agg_with_between(jit_bc, btw_bc)
            print(f"[t-cond-v2] after BC in-between: {_between_str(btw_bc)}  select {agg_bc:.5f}")
        if agg_bc > best_agg:
            best_agg = agg_bc
            save_jax_fno_checkpoint(params, fno_cfg, Path(args.out))
        save_jax_fno_checkpoint(params, fno_cfg, Path(str(args.out).replace(".zip", "_last.zip")))
        # full-set BC loss per gate (relative error, same as the BC objective): capacity check
        bc_full = {}
        bc_eval = jax.jit(_bc_loss)
        for g_t, (o_t, z_t) in teacher.items():
            tot, n_t = 0.0, len(z_t)
            for i0 in range(0, n_t, 512):
                ob, zb = jnp.asarray(o_t[i0 : i0 + 512]), jnp.asarray(z_t[i0 : i0 + 512])
                tot += float(bc_eval(params, ob, zb)) * len(zb)
            bc_full[g_t] = tot / max(1, n_t)
        print(
            "[t-cond-v2] BC teacher loss at end of BC (full set, relative MSE): "
            + "  ".join(f"{g_t}: {v:.5f}" for g_t, v in bc_full.items()),
            flush=True,
        )
        history.append(
            {
                "step": 0,
                "phase": "after_bc",
                "eval": val_bc,
                "jitter": jit_bc,
                "between": btw_bc,
                "bc_teacher_loss": bc_full,
            }
        )
        _save_state(0)  # BC done: a restart from here skips it

    t0 = time.time()
    gamma_norm, eta_norm, omega_norm = _norms(
        fno_cfg, args.nominal_gamma_hz, args.nominal_eta, args.nominal_omega
    )

    print(f"[t-cond-v2] sampling-mode = {args.sampling_mode}")
    if args.sampling_mode == "v25":
        print(
            f"[t-cond-v2] v25 flags: T_low_frac={args.t_low_frac}  "
            f"T_high_frac={args.t_high_frac}  T_replay_frac={args.t_replay_frac}"
        )

    for step in range(start_step, args.n_steps + 1):
        T_range_frac = _curriculum_range_frac(step, args.warmup_steps, args.ramp_steps)
        if args.sampling_mode == "v25":
            gate, xs, Ts = _sample_batch_v25(
                rng_np,
                args.batch_size,
                T_range_frac=T_range_frac,
                t_low_frac=args.t_low_frac,
                t_high_frac=args.t_high_frac,
                t_replay_frac=args.t_replay_frac,
                t_short_share=args.t_short_share,
                t_short_high=args.t_short_high,
            )
        else:
            gate, xs, Ts = _sample_batch(rng_np, args.batch_size, T_range_frac=T_range_frac)
        env, cfg, H_d, H1, H2, _ = ham_cache[gate]

        onehot = _unified_onehot_vec(gate)
        t_norms = _t_input(fno_cfg, gate, Ts).astype(np.float32)
        B = len(xs)
        if args.hw_cond:
            s_eta = rng_np.uniform(1 - args.eta_range_pct / 100, 1 + args.eta_range_pct / 100, B)
            s_om = rng_np.uniform(1 - args.omega_range_pct / 100, 1 + args.omega_range_pct / 100, B)
            s_del = rng_np.uniform(
                1 - args.delta_range_pct / 100, 1 + args.delta_range_pct / 100, B
            )
            if args.hw_edge_frac > 0:
                # corner-heavy: snap each axis to +-range edge with prob hw_edge_frac
                for arr, pct in (
                    (s_eta, args.eta_range_pct),
                    (s_om, args.omega_range_pct),
                    (s_del, args.delta_range_pct),
                ):
                    snap = rng_np.random(B) < args.hw_edge_frac
                    sign = np.where(rng_np.random(B) < 0.5, -1.0, 1.0)
                    arr[snap] = 1 + sign[snap] * pct / 100
            if args.corner_share > 0:
                spec = UNIFIED_GATE_SPEC[gate]
                _snap_corners(
                    rng_np, args.corner_share, xs, (spec["alpha_low"], spec["alpha_high"]),
                    (s_eta, s_om, s_del),
                    (args.eta_range_pct, args.omega_range_pct, args.delta_range_pct),
                )  # fmt: skip
            _, en_b, on_b = _norms(
                fno_cfg, args.nominal_gamma_hz, args.nominal_eta * s_eta, args.nominal_omega * s_om
            )
            dn_b = _delta_norm(fno_cfg, s_del)
        else:
            s_eta, s_om, s_del = np.ones(B), np.ones(B), np.ones(B)
            en_b, on_b, dn_b = eta_norm, omega_norm, None
        drive_scales = jnp.asarray(s_eta ** GATE_DRIVE_EXP[gate] * s_om, dtype=jnp.float32)
        drift_scales = jnp.asarray(s_del, dtype=jnp.float32)
        pulse_divs = jnp.asarray(
            np.broadcast_to(_told_drive(fno_cfg, gate, s_eta, s_om), (B,)), dtype=jnp.float32
        )
        # Same pulse area at every T (amp * dt fixed), as in _build_env_ham, capped.
        amp_native = float(cfg.amp_bound)
        amp_T = np.minimum(amp_native * GATE_T_REF[gate] / Ts, args.amp_cap)
        amp_scales = jnp.asarray(amp_T / min(amp_native, args.amp_cap), dtype=jnp.float32)
        if args.gamma_range:
            g_lo, g_hi = (float(v) for v in args.gamma_range.split(","))
            gammas_b = np.exp(rng_np.uniform(np.log(g_lo), np.log(g_hi), B))
            gn_b = _norms(fno_cfg, gammas_b, args.nominal_eta, args.nominal_omega)[0]
            gamma_scales = jnp.asarray(gammas_b / args.nominal_gamma_hz, dtype=jnp.float32)
        else:
            gn_b = gamma_norm
            gamma_scales = jnp.ones((B,), dtype=jnp.float32)
        obs = _obs_batch(
            fno_cfg,
            gate,
            env,
            xs,
            gate_onehot=onehot,
            gamma_norm=gn_b,
            t_norm=t_norms,
            drift_phase_rad=_drift_in(fno_cfg, cfg, Ts, s_del),
            eta_norm=en_b,
            omega_norm=on_b,
            delta_norm=dn_b,
            fast_x=bool(args.cd_exact_loss),
        )
        target_name = cfg.target_name
        cut_g = _gate_cut(gate, args.cutoff)
        exact_cd = args.cd_exact_loss and gate == "CD"
        U_targets = (
            jnp.asarray(xs, dtype=jnp.float32)
            if exact_cd
            else jnp.stack(
                [
                    build_target(
                        target_name,
                        cutoff=cut_g,
                        dtype=jnp.complex64,
                        **_target_kwargs(
                            target_name, float(x), float(getattr(cfg, "target_phi", 0.0))
                        ),
                    )
                    for x in xs
                ]
            )
        )
        if not exact_cd and (
            args.frame_target or _score_K(fno_cfg, gate) < cut_g or _low_n(fno_cfg)
        ):
            U_targets = jnp.stack(
                [
                    _score_targets(
                        fno_cfg,
                        U_targets[i],
                        cfg.delta_rad_per_us * float(s_del[i]),
                        float(Ts[i]),
                        cut_g,
                        gate,
                    )
                    for i in range(B)
                ]
            )
        dts = jnp.array(Ts / float(cfg.num_intervals), dtype=jnp.float32)
        del cfg

        rng_jax, step_key = jax.random.split(rng_jax)
        _film_cond_batch = (
            jnp.asarray(t_norms.reshape(-1, 1))
            if bool(fno_cfg.get("film_conditioning", False))
            else None
        )
        (loss_val, fids), grads = loss_grad_by_gate[gate](
            params,
            jnp.asarray(obs.astype(np.float32)),
            U_targets,
            dts,
            H_d,
            H1,
            H2,
            step_key,
            _film_cond_batch,
            drive_scales,
            drift_scales,
            amp_scales,
            pulse_divs,
            gamma_scales,
        )
        bc_w = args.bc_weight
        if args.bc_weight_final >= 0:  # linear decay of the BC pull over the run (v39)
            bc_w = args.bc_weight + (args.bc_weight_final - args.bc_weight) * (step - 1) / max(
                1, args.n_steps - 1
            )
        if bc_w > 0 and gate in teacher:
            _, g_bc = bc_vg(params, *_bc_batch(gate, args.batch_size, step))
            grads = jax.tree_util.tree_map(lambda a, b, w=bc_w: a + w * b, grads, g_bc)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        if step % 10 == 0 or step == args.n_steps:
            if T_range_frac <= 0.0:
                phase = "warmup"
            elif T_range_frac >= 1.0:
                phase = "full-vary"
            else:
                phase = f"ramp:{T_range_frac:.2f}"
            print(
                f"[t-cond-v2] step {step:5d} ({phase})  gate={gate}  "
                f"batch_robust_F={float(jnp.mean(fids)):.4f}  "
                f"T range=[{Ts.min():.0f}, {Ts.max():.0f}]  "
                f"wall {time.time() - t0:.1f}s"
            )

        if step % args.val_every == 0 or step == args.n_steps:
            val = _eval_at_native_T(params, fno_cfg, args, args.cutoff)
            agg = val["_agg"]["mean_F"]
            jit = None
            if selection is not None:
                jit = _eval_hw_cells(params, fno_cfg, args, args.cutoff, sel_cells, sel_told)
                agg = jit["_agg"]["worst_F"]
                print(f"[t-cond-v2] step {step:5d}  worst F={agg:.5f}  " + _worst_str(jit))
            btw = None
            if between_pts is not None:
                btw = _eval_between(params, fno_cfg, args, args.cutoff, between_pts)
                agg = _agg_with_between(jit, btw)
                print(
                    f"[t-cond-v2] step {step:5d}  in-between {_between_str(btw)}  select {agg:.5f}"
                )
            edge_res = None
            if edge_sets is not None:  # "select" above stays the old (b) score, in the log
                edge_res = _eval_edge(params, fno_cfg, args, args.cutoff, edge_sets)
                agg = _agg_with_edge(jit, btw, edge_res)
                print(f"[t-cond-v2] step {step:5d}  edge {_edge_str(edge_res)}  select {agg:.5f}")
            if agg > best_agg:
                best_agg = agg
                save_jax_fno_checkpoint(params, fno_cfg, Path(args.out))
            # Also always overwrite the "_last.zip" snapshot so wall-kill
            # never loses trained state.
            save_jax_fno_checkpoint(
                params,
                fno_cfg,
                Path(str(args.out).replace(".zip", "_last.zip")),
            )
            print(
                f"[t-cond-v2] step {step:5d}  eval agg={agg:.5f}  best={best_agg:.5f}  "
                + "  ".join(f"{g}: {val[g]['mean_F']:.4f}" for g in _active_gates())
            )
            history.append(
                {"step": step, "eval": val, "jitter": jit, "between": btw, "edge": edge_res}
            )
            _save_state(step)
        elif args.resume_every and step % args.resume_every == 0:
            _save_state(step)
        if stop_flag["usr1"] or (args.stop_after and step == args.stop_after):
            _save_state(step)
            save_jax_fno_checkpoint(
                params, fno_cfg, Path(str(args.out).replace(".zip", "_last.zip"))
            )
            print(f"[t-cond-v2] stopped after step {step}; resume state {args.resume_state}")
            sys.exit(RESUME_EXIT)

    # Save the FINAL model state regardless of best_agg — protects against
    # runs where noise / regime shift causes agg to never beat warmstart.
    # See v30 (jid285029) and v29 (jid284847): both silently ended with the
    # warmstart ckpt because best_agg never improved.
    last_ckpt_path = Path(str(args.out).replace(".zip", "_last.zip"))
    save_jax_fno_checkpoint(params, fno_cfg, last_ckpt_path)
    print(f"[t-cond-v2] saved final-state ckpt → {last_ckpt_path}")
    _save_state(args.n_steps, done=True)

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).write_text(
        json.dumps(
            {
                "args": vars(args),
                "ckpt_cfg_snapshot": {
                    k: v
                    for k, v in fno_cfg.items()
                    if isinstance(v, int | float | str | bool | list | dict)
                },
                "best_agg_F": best_agg,
                "final_agg_F": float(agg) if "agg" in dir() else None,
                "history": history,
            },
            indent=2,
            default=str,
        )
    )
    print(
        f"[t-cond-v2] done. best agg={best_agg:.5f}  best-ckpt → {args.out}   "
        f"last-ckpt → {last_ckpt_path}   log → {args.log}"
    )


if __name__ == "__main__":
    main()
