"""End-to-end FNO training against the differentiable Lindblad simulator.

No GRAPE demonstrations. The FNO learns to produce noise-robust CD pulses by
maximizing the *noisy* trace fidelity (under cavity-Fock dephasing at γ=18 Hz)
across a uniform-α distribution. Gradient flows end-to-end:

    α ~ U[0.05, 0.50]   ──┐
    obs_seq(α)            │
        ↓                 │
    FNO (JAX)             │── one batch of B α
        ↓                 │
    pulse = amp · tanh(.)─┘
        ↓
    Λ = propagate_lindblad(pulse) @ γ_hz
        ↓
    F_n = channel_trace_fidelity(Λ_n, U_target(α_n))
        ↓
    loss = -mean_n(F_n) + λ_smooth · smoothness(pulse_n)
        ↓
    Adam step on FNO params

Validation every --val-every steps on a fixed 5-α held-out set (same indices
as the prior noise-aware smokes), reporting noisy_F (Lindblad @γ_hz) and
clean_F (closed-system). Best-by-noisy-F checkpoint tracked.

Compute warning: each gradient step propagates B Lindblad channels through 200
segments at d=30. Forward Lindblad ~6.75 s/pulse; backward ~3×. At B=8 the
per-step cost is dominated by the Lindblad backward. Use --batch-size 4 or
fewer for a faster iteration cadence.

Saves checkpoint as `checkpoints/fno_cd_end2end_lindblad.zip` (a pickle-dumped
dict with the JAX param leaves converted to numpy, plus reconstruction config).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jax.scipy.linalg import expm  # noqa: E402

from engine.lindblad_propagator import (  # noqa: E402
    channel_trace_fidelity,
    propagate_lindblad,
)
from models.fno_jax import (  # noqa: E402
    FNOGammaConditioned,  # noqa: E402
    attach_film_to_warmstart,
    init_film_params,
    init_params,
    n_params,
)
from models.fno_jax import film_forward as fno_film_forward  # noqa: E402
from models.fno_jax import forward as fno_forward  # noqa: E402
from qctrl.envs import QCMEnv, QCMEnvConfig  # noqa: E402
from qctrl.physics import (  # noqa: E402
    build_hamiltonian,
    build_target,
    process_fidelity,
    propagate,
    trace_fidelity,
)
from qctrl.rlfd import load_pulse_library  # noqa: E402
from scripts.fno_helpers import GATE_PARAM_BY_TARGET, build_obs_sequence  # noqa: E402

# ----- Phase-4 unified all-gate model (analysis/phase4_unified/DESIGN.md) -----
# Order-preserving spec keyed by canonical gate name.  The `onehot_idx` field
# is a STABLE contract: index i names the FNO input channel c_in_base + i.
# Any change to these indices breaks trained-ckpt compatibility.
UNIFIED_ONEHOT_DIM = 3

# --- hw-cond physics-safeguard + feasibility constants (2026-08-15 pivot) ---
# Hard cap on the per-sample effective amp_bound after hw multiplier.  At
# (η=0.15, Ω=2) for CS this would otherwise reach 3.0 · 2 · (0.15/0.083)² ≈
# 19.6 rad/µs, an unphysical drive.  Clamped to 6.0 rad/µs = 2× v0r baseline;
# we chose the clamp option over per-gate Ω caps for
# uniformity.  Caveat (paper): at clamped cells the obs channel Ω_norm no
# longer 1-to-1 tracks the physical drive envelope — gradient w.r.t. Ω
# vanishes at the clamp boundary.  Cells that would otherwise be clamped
# are still in the val grid + logged, but if they trigger the feasibility
# mask (below) they don't drag the MIN-metric ckpt selection.
HW_AMP_CAP_RAD_PER_US = 6.0

# Per-gate target reachability check (rough physical drive-integral for the
# demo-corpus max target parameter, per configs/env/*.yaml comment on demo
# ranges).  CD α_max=0.50, CS r_max=0.40, CR θ_max=0.50.  If
# coupling_gate(η) · eff_amp_bound(η, Ω, gate) · T_us < target_max_gate,
# the cell is INFEASIBLE at that gate and excluded from the MIN-metric
# ckpt selection.
HW_GATE_TARGET_MAX = {"CD": 0.50, "CS": 0.40, "CR": 0.50}


UNIFIED_GATE_SPEC = {
    "CD": {
        "slug": "cd",
        "onehot_idx": 0,
        "env_yaml_stem": "cd_eth",
        "fixture_glob_rel": "CD/CD_*.json",
        "alpha_low": 0.05,
        "alpha_high": 0.50,
    },
    "CS": {
        "slug": "cs",
        "onehot_idx": 1,
        "env_yaml_stem": "cs_eth",
        "fixture_glob_rel": "CS/CS_*.json",
        "alpha_low": 0.05,
        "alpha_high": 0.40,
    },
    "CR": {
        "slug": "cr",
        "onehot_idx": 2,
        "env_yaml_stem": "cr_eth",
        "fixture_glob_rel": "CR_*.json",
        "alpha_low": 0.10,
        "alpha_high": 0.50,
    },
}


# CR target. "plain" = CR(theta), all models and numbers before v43;
# "z" = CR(theta) x exp(-i (theta/2) sigma_z). Stored in fno_cfg["cr_target"] (no key = plain).
CR_TARGET_STEM = {"plain": "cr_eth", "z": "cr_z_eth"}


def set_cr_target(name: str) -> None:
    """Choose the CR target for this process: every env / cfg built after this call uses it."""
    if name not in CR_TARGET_STEM:
        raise ValueError(f"unknown CR target {name!r}: {sorted(CR_TARGET_STEM)}")
    UNIFIED_GATE_SPEC["CR"]["env_yaml_stem"] = CR_TARGET_STEM[name]


def cr_target_of(fno_cfg: dict) -> str:
    """CR target a checkpoint was trained on; older checkpoints have no key = plain."""
    return str(fno_cfg.get("cr_target", "plain"))


def _unified_onehot_vec(gate_name: str) -> np.ndarray:
    """One-hot channel-vec for `gate_name`.  Shape (UNIFIED_ONEHOT_DIM,)."""
    vec = np.zeros(UNIFIED_ONEHOT_DIM, dtype=np.float32)
    vec[UNIFIED_GATE_SPEC[gate_name]["onehot_idx"]] = 1.0
    return vec


# ---- per-gate T / amp resolution helpers (v1-realistic per-gate T patch,
#      2026-08-20; see analysis/phase5_device_aware/PER_GATE_T_PATCH.md).
#      Backward-compat: if all three per-gate flags are None, these return
#      the scalar args.duration_us / None-for-amp exactly, so the trainer's
#      numeric behavior is bit-identical to the pre-patch scalar-only path.
#      Bit-exact-default proved by test_per_gate_T_default_bit_exact.py.
def _resolve_gate_T(gate_name: str, args) -> float | None:
    """Per-gate T resolution.

    Order:  (1) --duration-us-<gate> if set, else
            (2) --duration-us (scalar) if set, else
            (3) None → caller falls through to yaml-native.
    """
    per_gate = getattr(args, f"duration_us_{gate_name.lower()}", None)
    if per_gate is not None:
        return float(per_gate)
    if getattr(args, "duration_us", None) is not None:
        return float(args.duration_us)
    return None


def _resolve_gate_amp(gate_name: str, args) -> float | None:
    """Per-gate amp_bound OVERRIDE resolution (applies AFTER amp·dt rescale).

    Order:  (1) --amp-bound-<gate> if set, else
            (2) None → caller keeps whatever amp_bound comes out of the
                yaml-native amp·dt-invariance rescale (see _resolve_gate_T).
    """
    per_gate = getattr(args, f"amp_bound_{gate_name.lower()}", None)
    if per_gate is not None:
        return float(per_gate)
    return None


def _any_per_gate_T_set(args) -> bool:
    """True if ANY --duration-us-<gate> flag was set on the CLI."""
    return any(
        getattr(args, f"duration_us_{g.lower()}", None) is not None for g in UNIFIED_GATE_SPEC
    )


def _any_per_gate_amp_set(args) -> bool:
    """True if ANY --amp-bound-<gate> flag was set on the CLI."""
    return any(getattr(args, f"amp_bound_{g.lower()}", None) is not None for g in UNIFIED_GATE_SPEC)


def _load_env_cfg(path: Path) -> QCMEnvConfig:
    raw = yaml.safe_load(path.read_text())
    raw.pop("seed", None)
    return QCMEnvConfig(seed=0, **raw)


def _ham_kwargs(cfg: QCMEnvConfig) -> dict:
    """Per-gate Hamiltonian builder kwargs, mirroring qctrl/envs/qcm_env.py.

    cd_v1 swallows extras via **ignored, but eq2_cr_v1 *requires* g_eff and
    phi0; cs_v1 *requires* eta. The training script must dispatch correctly
    or the CR/CS builders raise TypeError at startup.
    """
    kw = {"cutoff": cfg.cutoff, "delta": cfg.delta_rad_per_us, "dtype": jnp.complex128}
    if cfg.hamiltonian_model == "eq2_cr_v1":
        kw["g_eff"] = cfg.eta
        kw["phi0"] = cfg.phi0
    elif cfg.hamiltonian_model in ("cs_v1", "cd_v2"):
        kw["eta"] = cfg.eta
    return kw


def _target_kwargs(target_name: str, value: float, target_phi: float = 0.0) -> dict:
    """Per-gate build_target() kwargs. The gate-varying value goes in under
    the gate's own kwarg name (theta/alpha/r); CS additionally needs `phi`.
    """
    kw = {GATE_PARAM_BY_TARGET[target_name]: float(value)}
    if target_name == "conditional_squeezing":
        kw["phi"] = float(target_phi)
    return kw


def save_jax_fno_checkpoint(params: dict, config: dict, out_path: Path) -> None:
    """Save (params, config) to a pickle-dumped dict (numpy leaves + config).

    Also persists the FiLM MLP subtree (`film_mlp`) if present in params —
    added 2026-08-11 for Phase-5 v1 Option C.  Loader handles the presence
    or absence of this subtree transparently.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np_params = {
        "lift": {k: np.asarray(params["lift"][k]) for k in ("w", "b")},
        "proj1": {k: np.asarray(params["proj1"][k]) for k in ("w", "b")},
        "proj2": {k: np.asarray(params["proj2"][k]) for k in ("w", "b")},
        "blocks": [
            {
                "spec": {
                    "re": np.asarray(b["spec"]["re"]),
                    "im": np.asarray(b["spec"]["im"]),
                },
                "point": {k: np.asarray(b["point"][k]) for k in ("w", "b")},
            }
            for b in params["blocks"]
        ],
    }
    if "film_mlp" in params:
        np_params["film_mlp"] = {
            "hidden": {k: np.asarray(params["film_mlp"]["hidden"][k]) for k in ("w", "b")},
            "out": {k: np.asarray(params["film_mlp"]["out"][k]) for k in ("w", "b")},
        }
    payload = {
        "format": "fno_jax_e2e_lindblad",
        "model_kwargs": config,
        "params_np": np_params,
    }
    with out_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_jax_fno_checkpoint(path: Path) -> tuple[dict, dict]:
    with Path(path).open("rb") as f:
        ckpt = pickle.load(f)
    np_params = ckpt["params_np"]
    config = ckpt["model_kwargs"]
    params = {
        "lift": {k: jnp.asarray(np_params["lift"][k]) for k in ("w", "b")},
        "proj1": {k: jnp.asarray(np_params["proj1"][k]) for k in ("w", "b")},
        "proj2": {k: jnp.asarray(np_params["proj2"][k]) for k in ("w", "b")},
        "blocks": [
            {
                "spec": {
                    "re": jnp.asarray(b["spec"]["re"]),
                    "im": jnp.asarray(b["spec"]["im"]),
                },
                "point": {k: jnp.asarray(b["point"][k]) for k in ("w", "b")},
            }
            for b in np_params["blocks"]
        ],
    }
    if "film_mlp" in np_params:
        params["film_mlp"] = {
            "hidden": {k: jnp.asarray(np_params["film_mlp"]["hidden"][k]) for k in ("w", "b")},
            "out": {k: jnp.asarray(np_params["film_mlp"]["out"][k]) for k in ("w", "b")},
        }
    return params, config


def _multi_scalar_encoding(x_norm: np.ndarray) -> np.ndarray:
    """4-channel Fourier basis of a scalar in [-1, +1].

    Returns `(sin(π x), cos(π x), sin(2π x), cos(2π x))` as shape (B, 4)
    if input is (B,), or (4,) if input is scalar.  Frequencies chosen
    per V1_POSTMORTEM.md §15.4 encoding-choice discussion:

    - k=1 (period 2 over the input range) — one full sin/cos cycle
      spanning [-1, +1].  Fully-cycle bandwidth for smooth γ/T
      dependence.
    - k=2 (period 1) — two cycles; finer local resolution.  Second
      Fourier degree captures curvature that k=1 alone can't.

    At x = ±1, all four channels coincide (sin(±π)=0, cos(±π)=-1,
    sin(±2π)=0, cos(±2π)=+1).  Injectivity over [-1, +1] is
    preserved when combined with x_norm itself as an additional
    channel (x_norm distinguishes ±1).  This is why the trainer
    always keeps the raw x_norm channel PLUS these 4 extras — never
    replaces one with the other.
    """
    arr = np.asarray(x_norm, dtype=np.float32)
    pi_x = np.pi * arr
    two_pi_x = 2.0 * pi_x
    channels = np.stack(
        [np.sin(pi_x), np.cos(pi_x), np.sin(two_pi_x), np.cos(two_pi_x)],
        axis=-1,
    )
    return channels.astype(np.float32)


def _base_obs_fast(env, alphas) -> np.ndarray:
    """(B, T, c) as build_obs_sequence per alpha: only the gate-parameter columns of
    QCMEnv._build_obs depend on alpha, so one template plus those columns is enough."""
    xs = np.asarray(alphas, dtype=np.float64)
    tpl = build_obs_sequence(env, float(xs[0]))
    obs = np.array(np.broadcast_to(tpl, (len(xs), *tpl.shape)))
    K_t, K_th = env.cfg.n_fourier_features, env.cfg.n_theta_fourier_features
    lo, hi = (float(v) for v in env._active_gate_range())
    th = 2.0 * (xs - lo) / (hi - lo) - 1.0 if hi != lo else np.zeros_like(xs)
    ks = np.arange(1, K_th + 1, dtype=np.float64)
    i0 = 1 + 2 * K_t
    cols = np.concatenate([th[:, None], np.sin(np.pi * ks * th[:, None]),
                           np.cos(np.pi * ks * th[:, None])], axis=1)  # fmt: skip
    obs[:, :, i0 : i0 + 1 + 2 * K_th] = cols[:, None, :].astype(np.float32)
    return obs


def build_obs_batch(
    env,
    alphas: np.ndarray,
    gate_onehot: np.ndarray | None = None,
    gamma_norm: np.ndarray | float | None = None,
    t_norm: np.ndarray | float | None = None,
    multi_scalar_gamma_norm: np.ndarray | float | None = None,
    multi_scalar_t_norm: np.ndarray | float | None = None,
    drift_phase_rad: np.ndarray | float | None = None,
    eta_norm: np.ndarray | float | None = None,
    omega_norm: np.ndarray | float | None = None,
    delta_norm: np.ndarray | float | None = None,
    fast_x: bool = False,
) -> np.ndarray:
    """For each α in `alphas`, build the (T, c_in_base) obs sequence via
    qctrl.envs.qcm_env._build_obs. Returns (B, T, c_in_base), extended
    with optional gate-one-hot channels then optional γ_norm channel
    then optional T_norm channel, then optional multi-scalar γ extras,
    then optional multi-scalar T extras.

    Reads env.cfg device params (delta, eta, phi0, interval_size) per call.

    Channel layout when all optionals are set (v1 + multi-scalar):
      [c_in_base (69)] + [gate_onehot (UNIFIED_ONEHOT_DIM=3)] +
      [γ_norm (1)] + [T_norm (1)] +
      [γ-extras (4)] + [T-extras (4)]  = 82 channels total.
    Multi-scalar extras appended AT THE END so warm-start-from-v1
    (c_in=74) is preserved: first 74 columns match v1 exactly, the
    +N pad adds only the extras columns.

    Order preserved for warm-start compatibility across phases:
      Phase-4 unified (72)                   is a prefix of
      Phase-5 v0 unified-γ (73)              is a prefix of
      Phase-5 v1 unified-γ+T (74)            is a prefix of
      Phase-5 v1 + multi-scalar-γ (78)       is a prefix of
      Phase-5 v1 + multi-scalar-γ+T (82).

    `gate_onehot` (Phase-4 unified path): 1-D array of length UNIFIED_ONEHOT_DIM
    with a single 1.0 in the active gate's slot and 0.0 elsewhere.  Appended
    per-timestep so the FNO sees "which gate this is" as extra input channels.
    Per-gate models (non-unified) pass None and land at the historic c_in=69.

    `gamma_norm` (Phase-5 v0 device-aware): per-sample γ_norm =
    (γ_hz - 20) / 20 ∈ [-1, +1].  Accepts either a scalar (broadcast to
    every sample in the batch) or a (B,) array (per-sample γ, used at
    training time when each sample has its own γ_hz).  Appended
    per-timestep as a single channel — γ is device-level and constant
    over the pulse, so time-broadcast is the honest encoding.  None
    preserves the Phase-4 unified c_in=72 shape.

    `t_norm` (Phase-5 v1 device-aware): per-sample T_norm = linear
    remap of T (µs) into [-1, +1] over the [T_low, T_high] training
    range.  Same shape rules as gamma_norm (scalar or (B,)).  Same
    time-broadcast encoding — T is device-level, constant over the
    pulse.  None preserves the Phase-5 v0 c_in=73 shape.

    `multi_scalar_gamma_norm` (V1_POSTMORTEM §15.4/§15.5 mechanism
    fix — 2026-08-09): if provided, appends 4
    Fourier-basis channels `(sin(π γ_n), cos(π γ_n), sin(2π γ_n),
    cos(2π γ_n))` computed from the passed γ_norm values (typically
    the SAME values as `gamma_norm`).  Accepts scalar (broadcast) or
    (B,) array.  Breaks the single-column-bandwidth bottleneck
    diagnosed in §15.3 by giving γ 5 total scalar features (γ_norm
    + 4 extras) at the input layer.  None preserves prior obs shape.

    `multi_scalar_t_norm` (V1_POSTMORTEM §15.4/§15.5 mechanism fix
    for T): same idea for T_norm.  4 Fourier extras appended AFTER
    the multi-scalar γ extras.  None preserves prior obs shape.

    `drift_phase_rad` (V1_POSTMORTEM §20.6 Path (i) Option B,
    2026-08-13): if provided, appends 2 channels — `sin(drift_phase)`
    and `cos(drift_phase)` — where `drift_phase = Δ · T (rad)` for
    each sample.  The Δ·T value is passed raw in radians; the sin/cos
    encoding is 2π-periodic so no explicit `mod 2π` is needed and the
    integer-cycle wrap-around (0 ≡ 2π) is smooth by construction.
    Accepts scalar (broadcast to all samples) or (B,) array (per-
    sample T-varying case).  Appended AT THE END of the obs channel
    order so warm-start-from-prior-checkpoint remains a prefix (v0r
    c_in=73 → drift-phase-on c_in=75 is a +2 pad, both new columns
    zero-init OR scale-fresh-init per --warm-start-new-channel-
    init-scale).  Default None preserves prior obs shape byte-for-
    byte — verified by
    analysis/phase5_device_aware/test_drift_phase_channel_default_bit_exact.py.

    `eta_norm` (Phase-5 v1 hw-cond, 2026-08-15 scope change):
    if provided, appends 1 channel with the per-sample Lamb-Dicke
    parameter η normalized into [-1, +1] over the training range
    [η_low, η_high] = [0.05, 0.15] (η_norm = 2·(η - 0.05)/0.10 - 1).
    Accepts scalar (broadcast) or (B,) array.  Appended AFTER drift
    channels so warm-start prefix property holds: v0r (c_in=73) +
    hw-cond (η + Ω) = c_in=75.  Default None preserves prior obs
    shape byte-for-byte.  Bit-exact-default proof: test_hw_cond_
    default_bit_exact.py.

    `omega_norm` (Phase-5 v1 hw-cond, 2026-08-15 scope change):
    if provided, appends 1 channel with the per-sample sideband Rabi
    scale factor Ω normalized into [-1, +1] over the training range
    [Ω_low, Ω_high] = [0.5, 2.0] (Ω_norm = 2·(Ω - 0.5)/1.5 - 1).
    Ω is a DIMENSIONLESS multiplier on the baseline amp_bound
    (Ω_center=1.0 ↔ our current amp_bound = 3.0 rad/µs at T=100,
    which is 34% of Sydney Ωj=2π·2.4 kHz per §7.5.2 amp disclosure).
    Paper frames Ω ∈ [0.5, 2.0] as "17%-68% of Sydney Ωj across the
    training range."  Appended immediately after eta_norm (order
    matters: η then Ω, so warm-starting a future ckpt from a hw-cond
    ckpt is a well-defined prefix).  Default None preserves prior
    obs shape byte-for-byte.

    `delta_norm`: per-sample motional detuning δ normalized into [-1, +1]
    over the training range.  Appended after omega_norm.  Default None
    preserves prior obs shape byte-for-byte.
    """
    if fast_x:  # vectorised, same values up to float32 round-off (large training batches)
        obs = _base_obs_fast(env, alphas)
    else:
        obs_list = []
        for a in alphas:
            obs_list.append(build_obs_sequence(env, float(a)))
        obs = np.stack(obs_list).astype(np.float32)
    B, T, _ = obs.shape
    if gate_onehot is not None:
        oh = np.broadcast_to(gate_onehot.astype(np.float32), (B, T, gate_onehot.shape[-1]))
        obs = np.concatenate([obs, oh], axis=-1)
    if gamma_norm is not None:
        gn_arr = np.asarray(gamma_norm, dtype=np.float32)
        if gn_arr.ndim == 0:
            gn_arr = np.full((B,), float(gn_arr), dtype=np.float32)
        if gn_arr.shape != (B,):
            raise ValueError(f"gamma_norm must be scalar or shape ({B},); got shape {gn_arr.shape}")
        gn = np.broadcast_to(gn_arr.reshape(B, 1, 1), (B, T, 1))
        obs = np.concatenate([obs, gn], axis=-1)
    if t_norm is not None:
        tn_arr = np.asarray(t_norm, dtype=np.float32)
        if tn_arr.ndim == 0:
            tn_arr = np.full((B,), float(tn_arr), dtype=np.float32)
        if tn_arr.shape != (B,):
            raise ValueError(f"t_norm must be scalar or shape ({B},); got shape {tn_arr.shape}")
        tn = np.broadcast_to(tn_arr.reshape(B, 1, 1), (B, T, 1))
        obs = np.concatenate([obs, tn], axis=-1)
    if multi_scalar_gamma_norm is not None:
        gn_extras_input = np.asarray(multi_scalar_gamma_norm, dtype=np.float32)
        if gn_extras_input.ndim == 0:
            gn_extras_input = np.full((B,), float(gn_extras_input), dtype=np.float32)
        if gn_extras_input.shape != (B,):
            raise ValueError(
                f"multi_scalar_gamma_norm must be scalar or shape ({B},); "
                f"got shape {gn_extras_input.shape}"
            )
        gn_extras = _multi_scalar_encoding(gn_extras_input)  # (B, 4)
        gn_extras_bcast = np.broadcast_to(gn_extras[:, None, :], (B, T, 4))
        obs = np.concatenate([obs, gn_extras_bcast], axis=-1)
    if multi_scalar_t_norm is not None:
        tn_extras_input = np.asarray(multi_scalar_t_norm, dtype=np.float32)
        if tn_extras_input.ndim == 0:
            tn_extras_input = np.full((B,), float(tn_extras_input), dtype=np.float32)
        if tn_extras_input.shape != (B,):
            raise ValueError(
                f"multi_scalar_t_norm must be scalar or shape ({B},); "
                f"got shape {tn_extras_input.shape}"
            )
        tn_extras = _multi_scalar_encoding(tn_extras_input)  # (B, 4)
        tn_extras_bcast = np.broadcast_to(tn_extras[:, None, :], (B, T, 4))
        obs = np.concatenate([obs, tn_extras_bcast], axis=-1)
    if drift_phase_rad is not None:
        dp_arr = np.asarray(drift_phase_rad, dtype=np.float32)
        if dp_arr.ndim == 0:
            dp_arr = np.full((B,), float(dp_arr), dtype=np.float32)
        if dp_arr.shape != (B,):
            raise ValueError(
                f"drift_phase_rad must be scalar or shape ({B},); got shape {dp_arr.shape}"
            )
        # sin/cos of drift phase — 2π-periodic, so integer-cycle
        # wrap-around is smooth by construction.  Both are in [-1, +1]
        # so no further normalization needed.
        dp_sin = np.sin(dp_arr).astype(np.float32)
        dp_cos = np.cos(dp_arr).astype(np.float32)
        dp_extras = np.stack([dp_sin, dp_cos], axis=-1)  # (B, 2)
        dp_extras_bcast = np.broadcast_to(dp_extras[:, None, :], (B, T, 2))
        obs = np.concatenate([obs, dp_extras_bcast], axis=-1)
    if eta_norm is not None:
        en_arr = np.asarray(eta_norm, dtype=np.float32)
        if en_arr.ndim == 0:
            en_arr = np.full((B,), float(en_arr), dtype=np.float32)
        if en_arr.shape != (B,):
            raise ValueError(f"eta_norm must be scalar or shape ({B},); got shape {en_arr.shape}")
        en = np.broadcast_to(en_arr.reshape(B, 1, 1), (B, T, 1))
        obs = np.concatenate([obs, en], axis=-1)
    if omega_norm is not None:
        on_arr = np.asarray(omega_norm, dtype=np.float32)
        if on_arr.ndim == 0:
            on_arr = np.full((B,), float(on_arr), dtype=np.float32)
        if on_arr.shape != (B,):
            raise ValueError(f"omega_norm must be scalar or shape ({B},); got shape {on_arr.shape}")
        on = np.broadcast_to(on_arr.reshape(B, 1, 1), (B, T, 1))
        obs = np.concatenate([obs, on], axis=-1)
    if delta_norm is not None:
        dn_arr = np.asarray(delta_norm, dtype=np.float32)
        if dn_arr.ndim == 0:
            dn_arr = np.full((B,), float(dn_arr), dtype=np.float32)
        if dn_arr.shape != (B,):
            raise ValueError(f"delta_norm must be scalar or shape ({B},); got shape {dn_arr.shape}")
        dn = np.broadcast_to(dn_arr.reshape(B, 1, 1), (B, T, 1))
        obs = np.concatenate([obs, dn], axis=-1)
    return obs


def _smoothness(pulses: jnp.ndarray) -> jnp.ndarray:
    """Mean squared first difference along the time axis. Encourages smooth
    pulses; helps amortize away spiky GRAPE-like minima.

    pulses: (B, T, 2). Returns scalar.
    """
    diffs = pulses[:, 1:, :] - pulses[:, :-1, :]
    return jnp.mean(diffs**2)


def make_loss_grad(H_d, H1, H2, dt, gamma_hz, cutoff, amp_bound, lambda_smooth: float, modes: int):
    """Build the JIT'd loss + grad over (params, obs_batch, U_target_batch).

    Loss = -mean_n(F_n) + λ_smooth · smoothness(pulse_n). `modes` is static
    (closed over).

    Memory: propagate_lindblad(..., remat=True) + jax.lax.map over the batch
    axis instead of jax.vmap. The blocked-√T remat inside propagate_lindblad
    (commit f0dd8b4) only bounds the *per-α* scan-carry memory; a vmap over
    the batch axis re-batches those carries and re-OOMs at B=8 on A100. The
    lax.map path runs each α's forward-and-backward sequentially, so the
    per-α remat gives its intended memory bound. Same pattern already in
    models/wrappers/mlp_direct_wrapper.py and fno_direct_wrapper.py.
    """

    def _per_alpha_F(pulse, U_target):
        # pulse: (T, 2), U_target: (d, d). Returns scalar F.
        Lambda = propagate_lindblad(H_d, H1, H2, pulse, dt, gamma_hz, cutoff, remat=True)
        return channel_trace_fidelity(Lambda, U_target)

    def _batched_F(pulses, U_target_batch):
        return jax.lax.map(
            lambda args: _per_alpha_F(args[0], args[1]),
            (pulses, U_target_batch),
        )

    def _loss(params, obs_batch, U_target_batch):
        raw = fno_forward(params, obs_batch, modes)  # (B, T, 2)
        pulses = amp_bound * jnp.tanh(raw)
        fids = _batched_F(pulses, U_target_batch)  # (B,)
        loss_F = -jnp.mean(fids)
        loss_s = lambda_smooth * _smoothness(pulses)
        return loss_F + loss_s, fids

    # has_aux=True so we get (loss, fids) back; grad w.r.t. params only.
    return jax.jit(jax.value_and_grad(_loss, has_aux=True))


# ---------------------------------------------------------------------------
# LF-FNO (low-Fock regularized FNO) — Phase-2 DESIGN.md §3.3, 2026-08-06.
# Everything below is only used when --model-type lf_fno; the plain-FNO path
# above and the γ-conditioned path further below are untouched.
#
# Loss addition (in addition to the plain-FNO fidelity + smoothness):
#   loss += λ_amp  · mean_α mean_t (pulse²)                 (bounded rms)
#   loss += λ_fock · mean_α mean_t max(⟨n⟩(t) - N_bound, 0)² (low-Fock traj)
#
# Trajectory ⟨n⟩(t) uses the same Trotter split as engine/lindblad_propagator.py
# (unitary sandwich + elementwise Fock-dephasing) but retains every intermediate
# ρ so we can penalize the transient Fock-excursion — same code path exercised
# in analysis/phase1_mechanism/fock_excursion.py.  Backprop through the
# trajectory is fine (the propagator is already end-to-end differentiable
# in JAX).
# ---------------------------------------------------------------------------


def _lf_dephasing_factor(cutoff: int, gamma_hz: float, dt: float, dtype):
    """D[a,b] = exp(-γ_ang (n_a - n_b)² dt).  Joint basis of dim 2·cutoff."""
    dim = 2 * cutoff
    n_diag = jnp.arange(dim) % cutoff
    diff_sq = (n_diag[:, None] - n_diag[None, :]) ** 2
    gamma_ang = 2.0 * jnp.pi * gamma_hz * 1e-6  # rad/µs
    return jnp.exp(-gamma_ang * diff_sq * dt).astype(dtype)


def _lf_mean_n_trajectory(H_d, H1, H2, controls, dt, gamma_hz, cutoff, rho_init):
    """Return ⟨n⟩(t) at every timestep, shape (T+1,).  Same Trotter split as
    fock_excursion.py::trotter_trajectory but folds the Fock-diagonal-observable
    projection into the scan carry so we don't need to materialize every
    intermediate ρ in memory."""
    D = _lf_dephasing_factor(cutoff, gamma_hz, dt, H_d.dtype)
    real_dtype = jnp.zeros(1, dtype=H_d.dtype).real.dtype
    n_arr = jnp.arange(cutoff, dtype=real_dtype)

    def _mean_n(rho):
        # Partial trace over qubit: sum |0⟩⟨0| and |1⟩⟨1| oscillator blocks,
        # then take the Fock-diagonal projection weighted by n.
        rho_osc_diag = jnp.abs(jnp.diag(rho)[:cutoff]) + jnp.abs(jnp.diag(rho)[cutoff : 2 * cutoff])
        return jnp.sum(rho_osc_diag * n_arr)

    def step(rho, c):
        H = H_d + c[0] * H1 + c[1] * H2
        U = expm(-1j * dt * H)
        rho = U @ rho @ U.conj().T
        rho = rho * D
        return rho, _mean_n(rho)

    _, mn_scan = jax.lax.scan(step, rho_init, controls)
    mn0 = _mean_n(rho_init)
    return jnp.concatenate([mn0[None], mn_scan], axis=0)  # (T+1,)


def _lf_initial_rho(cutoff: int, target_name: str, dtype) -> jnp.ndarray:
    """Canonical initial state for the Fock-excursion regularizer, per gate.

    For CD (σ_x-conditioned): |+⟩_q ⊗ |0⟩_osc — matches
    analysis/phase1_mechanism/fock_excursion.py exactly, so any conclusions
    from that Phase-1 measurement carry over.  For CR/CS we'd re-check; the
    launch config is CD-only per DESIGN.md §7 non-goals, so we keep this
    single canonical choice and error out for unknown targets to force an
    explicit revisit if the caller strays.
    """
    del target_name  # CD-only launch; keep the branch minimal
    dim = 2 * cutoff
    psi = np.zeros(dim, dtype=np.complex128)
    psi[0] = 1.0 / np.sqrt(2.0)  # |0⟩_q ⊗ |0⟩_osc component
    psi[cutoff] = 1.0 / np.sqrt(2.0)  # |1⟩_q ⊗ |0⟩_osc component
    return jnp.asarray(np.outer(psi, psi.conj())).astype(dtype)


def make_loss_grad_lf(
    H_d,
    H1,
    H2,
    dt,
    gamma_hz,
    cutoff,
    amp_bound,
    lambda_smooth: float,
    lambda_amp: float,
    lambda_fock: float,
    n_bound: float,
    rho_init,
    modes: int,
    per_sample_gamma: bool = False,
    per_sample_T: bool = False,
    amp_penalty_basis: str = "pulse",
    film_conditioning: bool = False,
    per_sample_loss_weights: bool = False,
):
    """LF-FNO loss builder.  Fidelity term identical to make_loss_grad;
    adds the two DESIGN.md §3.3 penalties on pulse amplitude and
    trajectory Fock excursion.

    per_sample_gamma (Phase-5 v0 device-aware): when False (default,
    unchanged Phase-2 / 3 / 4 behavior), γ is fixed at the passed
    `gamma_hz` scalar and baked into the JIT'd closure; the returned
    loss-grad has signature (params, obs_batch, U_target_batch).
    When True, γ_hz varies per batch sample: the passed `gamma_hz`
    scalar is IGNORED (kept in the signature for call-surface parity
    across per-gate closures), and the returned loss-grad has
    signature (params, obs_batch, U_target_batch, gamma_hz_batch).
    Each sample's γ threads through propagate_lindblad and
    _lf_mean_n_trajectory via jax.lax.map's third input array.  The
    FNO forward is unchanged — the γ_norm channel lives in obs_batch
    (appended by build_obs_batch's gamma_norm kwarg), not in the
    loss builder.  Ref: analysis/phase5_device_aware/DESIGN.md §3.

    per_sample_T (Phase-5 v1 device-aware, per V1_SCOPE.md §2 option
    B): when True, `dt` (== interval_size µs) and `amp_bound` (pulse-
    scaling ceiling in rad/µs) both vary per batch sample.  Requires
    per_sample_gamma=True (v1 = γ+T conditioning; T without γ is not
    a supported combination).  The passed `dt` and `amp_bound`
    scalars are IGNORED (kept in the signature for parity).  The
    returned loss-grad has signature
      (params, obs_batch, U_target_batch, gamma_hz_batch, dt_batch,
       amp_bound_batch).
    Both dt_batch and amp_bound_batch have shape (B,); dt_batch
    threads to propagate_lindblad + _lf_mean_n_trajectory per sample
    via lax.map; amp_bound_batch broadcasts to (B, T, 2) for pulse
    scaling `amp_bound_batch[:, None, None] * jnp.tanh(raw)`.  T_norm
    and γ_norm channels live in obs_batch (appended by
    build_obs_batch's t_norm and gamma_norm kwargs).  Physics-scope
    non-changes:
      · H_d / H1 / H2 stay closed over — T does NOT touch the
        Hamiltonian (only dt = interval_size and amp_bound); see
        V1_SCOPE.md §1.
      · _smoothness is intentionally dt-invariant — it operates on
        raw pulse gradients per timestep, agnostic to physical time
        per step.  At varying T, a fast pulse (small dt) has larger
        "physical" gradients but the same raw-value gradient we
        penalize.  Matches v0 (T=100-fixed) behavior exactly when
        dt_batch is constant.
      · cutoff, rho_init, modes, λ knobs stay closed over — all are
        loss-hyperparameters or FNO-arch params, not per-sample.

    Memory: same lax.map + remat pattern as make_loss_grad — the
    trajectory scan is a separate per-α cost but each α is processed
    sequentially, so per-α remat inside propagate_lindblad still bounds
    the peak.  The trajectory scan itself is not remat-wrapped (it's
    cheap next to the Λ-superoperator scan: single-state ρ is d×d not
    d⁴).

    amp_penalty_basis (Phase-5 v1 Cause-B fix per V1_POSTMORTEM.md §9
    Option 2 / §13; default preserves v0):
      · "pulse" (default, unchanged) — penalties computed on the
        physical pulse `pulses = amp_bound * tanh(raw)`.  At v0 (T=100,
        amp_bound=3.0) this is what shipped.  Under amp·dt-invariance
        rescale at T ≠ 100, amp_bound scales as 1/dt, so the penalty
        term scales as amp_bound² across T — the 9× penalty asymmetry
        that made CD collapse first in v1 wide-T runs.
      · "normalized" (Cause-B fix) — penalties computed on the
        NORMALIZED pulse `pulses / amp_bound = tanh(raw)`, i.e. the
        penalty is amp_bound²-independent.  Effectively `amp_pen /
        amp_bound²` and `smoothness(pulses / amp_bound)`.  Removes the
        T-dependent asymmetry.  For v0 (fixed amp_bound = 3.0), scaling
        by 1/amp_bound² = 1/9 is a constant factor — mathematically
        equivalent to λ_amp' = 9·λ_amp under "pulse" mode, so
        NUMERICALLY DIFFERENT numbers (won't match a v0 rerun bit-
        exactly, but v0 would need its λ_amp rescaled to compensate;
        no v0 recipe change).  For v1 (per-sample amp_bound), the per-
        sample normalization is what actually removes the asymmetry.
    Default "pulse" preserves v0's ckpt bit-exactly (verified by
    analysis/phase5_device_aware/test_amp_penalty_basis_invariance.py).

    film_conditioning (Phase-5 v1 Option C per V1_POSTMORTEM.md §19,
    2026-08-11): when True, the FNO forward pass is `fno_film_forward(
    params, obs_batch, cond_batch, modes)` instead of `fno_forward(
    params, obs_batch, modes)`, and the returned loss-grad accepts an
    additional `cond_batch` argument threaded via JIT.  Requires
    per_sample_T=True (FiLM is the v1 mechanism).  `cond_batch` has
    shape (B, cond_dim); the FNO forward is otherwise unchanged, so
    all per-sample plumbing (γ_hz_batch, dt_batch, amp_bound_batch) is
    identical.  Default False preserves v0/v1 recipe byte-for-byte.
    Identity-at-init smoke-verified by
    analysis/phase5_device_aware/test_film_identity_at_init.py.
    """
    if film_conditioning and not per_sample_T:
        raise ValueError(
            "film_conditioning=True requires per_sample_T=True "
            "(FiLM lives in the v1 γ+T regime; per_sample_T=True "
            "implies per_sample_gamma=True)"
        )
    if per_sample_T and not per_sample_gamma:
        raise ValueError(
            "per_sample_T=True requires per_sample_gamma=True; "
            "T-only conditioning without γ is not a supported v1 combination"
        )
    if per_sample_loss_weights and not per_sample_T:
        raise ValueError(
            "per_sample_loss_weights=True requires per_sample_T=True "
            "(the hw-cond path — which is the only caller that uses "
            "cell weights — always runs with per_sample_T=True effectively)"
        )
    if amp_penalty_basis not in ("pulse", "normalized"):
        raise ValueError(
            f"amp_penalty_basis must be 'pulse' or 'normalized'; got {amp_penalty_basis!r}"
        )

    if per_sample_T:
        # Ignore build-time scalars — all three (dt, gamma, amp) are per-sample JIT args.
        del dt, gamma_hz, amp_bound  # noqa: F841 — retained in signature for parity

        def _per_alpha(pulse, U_target, gamma_hz_i, dt_i):
            Lambda = propagate_lindblad(H_d, H1, H2, pulse, dt_i, gamma_hz_i, cutoff, remat=True)
            F = channel_trace_fidelity(Lambda, U_target)
            mean_n_t = _lf_mean_n_trajectory(H_d, H1, H2, pulse, dt_i, gamma_hz_i, cutoff, rho_init)
            excursion = jnp.maximum(mean_n_t - n_bound, 0.0)
            fock_pen = jnp.mean(excursion**2)
            amp_pen = jnp.mean(pulse**2)
            return F, amp_pen, fock_pen

        def _batched(pulses, U_target_batch, gamma_hz_batch, dt_batch):
            return jax.lax.map(
                lambda args: _per_alpha(args[0], args[1], args[2], args[3]),
                (pulses, U_target_batch, gamma_hz_batch, dt_batch),
            )

        if film_conditioning:
            if per_sample_loss_weights:

                def _loss(
                    params,
                    obs_batch,
                    U_target_batch,
                    gamma_hz_batch,
                    dt_batch,
                    amp_bound_batch,
                    cond_batch,
                    sample_weights_batch,
                ):
                    raw = fno_film_forward(params, obs_batch, cond_batch, modes)
                    pulses = amp_bound_batch[:, None, None] * jnp.tanh(raw)
                    fids, amps, focks = _batched(pulses, U_target_batch, gamma_hz_batch, dt_batch)
                    # Loss weight applies to fidelity term ONLY; regularizers stay
                    # at global scale so per-cell weighting doesn't distort them.
                    loss_F = -jnp.mean(sample_weights_batch * fids)
                    if amp_penalty_basis == "normalized":
                        inv_amp2 = 1.0 / (amp_bound_batch**2)
                        loss_s = lambda_smooth * _smoothness(
                            pulses / amp_bound_batch[:, None, None]
                        )
                        loss_a = lambda_amp * jnp.mean(amps * inv_amp2)
                    else:
                        loss_s = lambda_smooth * _smoothness(pulses)
                        loss_a = lambda_amp * jnp.mean(amps)
                    loss_f = lambda_fock * jnp.mean(focks)
                    return loss_F + loss_s + loss_a + loss_f, fids

                return jax.jit(jax.value_and_grad(_loss, has_aux=True))

            def _loss(
                params,
                obs_batch,
                U_target_batch,
                gamma_hz_batch,
                dt_batch,
                amp_bound_batch,
                cond_batch,
            ):
                raw = fno_film_forward(params, obs_batch, cond_batch, modes)
                pulses = amp_bound_batch[:, None, None] * jnp.tanh(raw)
                fids, amps, focks = _batched(pulses, U_target_batch, gamma_hz_batch, dt_batch)
                loss_F = -jnp.mean(fids)
                if amp_penalty_basis == "normalized":
                    inv_amp2 = 1.0 / (amp_bound_batch**2)
                    loss_s = lambda_smooth * _smoothness(pulses / amp_bound_batch[:, None, None])
                    loss_a = lambda_amp * jnp.mean(amps * inv_amp2)
                else:
                    loss_s = lambda_smooth * _smoothness(pulses)
                    loss_a = lambda_amp * jnp.mean(amps)
                loss_f = lambda_fock * jnp.mean(focks)
                return loss_F + loss_s + loss_a + loss_f, fids

            return jax.jit(jax.value_and_grad(_loss, has_aux=True))

        if per_sample_loss_weights:

            def _loss(
                params,
                obs_batch,
                U_target_batch,
                gamma_hz_batch,
                dt_batch,
                amp_bound_batch,
                sample_weights_batch,
            ):
                raw = fno_forward(params, obs_batch, modes)
                pulses = amp_bound_batch[:, None, None] * jnp.tanh(raw)
                fids, amps, focks = _batched(pulses, U_target_batch, gamma_hz_batch, dt_batch)
                # Loss weight applies to fidelity term ONLY; regularizers stay
                # at global scale so per-cell weighting doesn't distort them.
                loss_F = -jnp.mean(sample_weights_batch * fids)
                if amp_penalty_basis == "normalized":
                    inv_amp2 = 1.0 / (amp_bound_batch**2)
                    loss_s = lambda_smooth * _smoothness(pulses / amp_bound_batch[:, None, None])
                    loss_a = lambda_amp * jnp.mean(amps * inv_amp2)
                else:
                    loss_s = lambda_smooth * _smoothness(pulses)
                    loss_a = lambda_amp * jnp.mean(amps)
                loss_f = lambda_fock * jnp.mean(focks)
                return loss_F + loss_s + loss_a + loss_f, fids

            return jax.jit(jax.value_and_grad(_loss, has_aux=True))

        def _loss(params, obs_batch, U_target_batch, gamma_hz_batch, dt_batch, amp_bound_batch):
            raw = fno_forward(params, obs_batch, modes)
            # Per-sample amp_bound: broadcast (B,) → (B, T, 2) for pulse scaling.
            pulses = amp_bound_batch[:, None, None] * jnp.tanh(raw)
            fids, amps, focks = _batched(pulses, U_target_batch, gamma_hz_batch, dt_batch)
            loss_F = -jnp.mean(fids)
            if amp_penalty_basis == "normalized":
                # Cause-B fix: penalty on tanh(raw) — amp_bound²-independent.
                inv_amp2 = 1.0 / (amp_bound_batch**2)  # (B,)
                loss_s = lambda_smooth * _smoothness(pulses / amp_bound_batch[:, None, None])
                loss_a = lambda_amp * jnp.mean(amps * inv_amp2)
            else:
                # "pulse" default — byte-for-byte identical to pre-flag code.
                loss_s = lambda_smooth * _smoothness(pulses)
                loss_a = lambda_amp * jnp.mean(amps)
            loss_f = lambda_fock * jnp.mean(focks)
            return loss_F + loss_s + loss_a + loss_f, fids

        return jax.jit(jax.value_and_grad(_loss, has_aux=True))

    if per_sample_gamma:
        # Ignore the build-time scalar; γ_hz is a per-sample JIT arg.
        del gamma_hz  # noqa: F841 — retained in signature for parity

        def _per_alpha(pulse, U_target, gamma_hz_i):
            Lambda = propagate_lindblad(H_d, H1, H2, pulse, dt, gamma_hz_i, cutoff, remat=True)
            F = channel_trace_fidelity(Lambda, U_target)
            mean_n_t = _lf_mean_n_trajectory(H_d, H1, H2, pulse, dt, gamma_hz_i, cutoff, rho_init)
            excursion = jnp.maximum(mean_n_t - n_bound, 0.0)
            fock_pen = jnp.mean(excursion**2)
            amp_pen = jnp.mean(pulse**2)
            return F, amp_pen, fock_pen

        def _batched(pulses, U_target_batch, gamma_hz_batch):
            return jax.lax.map(
                lambda args: _per_alpha(args[0], args[1], args[2]),
                (pulses, U_target_batch, gamma_hz_batch),
            )

        def _loss(params, obs_batch, U_target_batch, gamma_hz_batch):
            raw = fno_forward(params, obs_batch, modes)
            pulses = amp_bound * jnp.tanh(raw)
            fids, amps, focks = _batched(pulses, U_target_batch, gamma_hz_batch)
            loss_F = -jnp.mean(fids)
            if amp_penalty_basis == "normalized":
                # Cause-B fix: amp_bound is a Python scalar constant here;
                # dividing by amp_bound² is a constant factor.  For a fresh
                # per-sample-γ v0 rerun this would change the numerical loss,
                # so the flag defaults to "pulse" to preserve v0's recipe.
                inv_amp2 = 1.0 / (amp_bound**2)
                loss_s = lambda_smooth * _smoothness(pulses / amp_bound)
                loss_a = lambda_amp * jnp.mean(amps) * inv_amp2
            else:
                loss_s = lambda_smooth * _smoothness(pulses)
                loss_a = lambda_amp * jnp.mean(amps)
            loss_f = lambda_fock * jnp.mean(focks)
            return loss_F + loss_s + loss_a + loss_f, fids

        return jax.jit(jax.value_and_grad(_loss, has_aux=True))

    # ---- static-γ path (Phase-2 / 3 / 4 default; unchanged) ----
    def _per_alpha(pulse, U_target):
        Lambda = propagate_lindblad(H_d, H1, H2, pulse, dt, gamma_hz, cutoff, remat=True)
        F = channel_trace_fidelity(Lambda, U_target)
        mean_n_t = _lf_mean_n_trajectory(H_d, H1, H2, pulse, dt, gamma_hz, cutoff, rho_init)
        # Squared-excursion above N_bound, averaged over t.
        excursion = jnp.maximum(mean_n_t - n_bound, 0.0)
        fock_pen = jnp.mean(excursion**2)
        amp_pen = jnp.mean(pulse**2)  # mean over (T, 2)
        return F, amp_pen, fock_pen

    def _batched(pulses, U_target_batch):
        # jax.lax.map over the batch axis; returns (fids, amps, focks) each (B,)
        return jax.lax.map(
            lambda args: _per_alpha(args[0], args[1]),
            (pulses, U_target_batch),
        )

    def _loss(params, obs_batch, U_target_batch):
        raw = fno_forward(params, obs_batch, modes)
        pulses = amp_bound * jnp.tanh(raw)
        fids, amps, focks = _batched(pulses, U_target_batch)
        loss_F = -jnp.mean(fids)
        if amp_penalty_basis == "normalized":
            # Same rationale as per_sample_gamma branch above — flag default
            # preserves the static-γ recipe used by Phase-2/3/4/5 v0 ships.
            inv_amp2 = 1.0 / (amp_bound**2)
            loss_s = lambda_smooth * _smoothness(pulses / amp_bound)
            loss_a = lambda_amp * jnp.mean(amps) * inv_amp2
        else:
            loss_s = lambda_smooth * _smoothness(pulses)
            loss_a = lambda_amp * jnp.mean(amps)
        loss_f = lambda_fock * jnp.mean(focks)
        return loss_F + loss_s + loss_a + loss_f, fids

    return jax.jit(jax.value_and_grad(_loss, has_aux=True))


# ---------------------------------------------------------------------------
# γ-conditioned pilot (phase-2, 2026-07-27). Everything below is only used
# when --model-type fno_gamma_conditioned; the plain-FNO path above is
# untouched.
# ---------------------------------------------------------------------------


def make_loss_grad_gamma_conditioned(
    H_d, H1, H2, dt, cutoff, amp_bound, lambda_smooth: float, modes: int
):
    """Like make_loss_grad but γ_hz varies per batch element.

    The batch tuple gains two extra arrays: (γ_hz_batch, γ_norm_batch).
    γ_hz_batch feeds propagate_lindblad per-α (each element uses its own γ).
    γ_norm_batch = (γ_hz - 20) / 20 feeds the γ-conditioned FNO forward.

    Memory: same pattern as make_loss_grad above — propagate_lindblad(...,
    remat=True) + jax.lax.map over the batch. Without both fixes the
    backward at batch=8, cutoff=15 needs ~43 GB temp on CPU (58+ GB on
    GPU) and OOMs the A100 80GB at MEM_FRACTION=0.35 (28 GB budget).
    With both: ~4 GB peak. Verified via compiled.memory_analysis().
    """

    def _per_alpha_F(pulse, U_target, gamma_hz):
        Lambda = propagate_lindblad(H_d, H1, H2, pulse, dt, gamma_hz, cutoff, remat=True)
        return channel_trace_fidelity(Lambda, U_target)

    def _batched_F(pulses, U_target_batch, gamma_hz_batch):
        return jax.lax.map(
            lambda args: _per_alpha_F(args[0], args[1], args[2]),
            (pulses, U_target_batch, gamma_hz_batch),
        )

    def _loss(params, obs_batch, U_target_batch, gamma_hz_batch, gamma_norm_batch):
        raw = FNOGammaConditioned.forward(params, obs_batch, gamma_norm_batch, modes)  # (B, T, 2)
        pulses = amp_bound * jnp.tanh(raw)
        fids = _batched_F(pulses, U_target_batch, gamma_hz_batch)
        loss_F = -jnp.mean(fids)
        loss_s = lambda_smooth * _smoothness(pulses)
        return loss_F + loss_s, fids

    return jax.jit(jax.value_and_grad(_loss, has_aux=True))


def warm_start_pad_lift(
    fresh_params: dict,
    source_params: dict,
    source_config: dict | None = None,
    new_channel_init_scale: float = 0.0,
) -> dict:
    """Warm-start a wider-c_in FNO from a narrower-c_in checkpoint.

    Generalizes the original Phase-2 plain-FNO → γ-conditioned +1 pad
    to any positive c_in delta.  The pad width is inferred from the
    lift-conv shapes: fresh.shape[1] − source.shape[1] pad-columns
    are appended.

    Special case (early-return, shape-identical): if source and fresh
    lift-conv shapes match exactly, params are returned as-is — no pad
    needed.  Subsumes the original `source_config['gamma_conditioned']
    is True → direct copy` short-circuit (the shape now IS the source
    of truth; source_config kwarg retained for signature stability).

    Callers:
      · Phase-2 plain-FNO → γ-conditioned (c_in 69 → 70): +1 pad
      · Phase-5 unified → unified+γ (c_in 72 → 73):        +1 pad
    Any positive delta is accepted; typical use will be +1 for a
    single new device channel.

    new_channel_init_scale (Phase-5 v1 warm-start-trap fix per
    V1_POSTMORTEM.md §14.6; default preserves prior
    behavior):
      · 0.0 (default, unchanged) — pad new-channel columns with EXACT
        ZERO.  At step 1 the new channels have zero effect on output
        (verified bit-exactly by test_warm_start_pad_v1.py check 10).
        This is what shipped for Phase-2/3/4/5 v0 warm-start paths.
      · > 0.0 (warm-start-trap fix) — pad new-channel columns with
        `fresh_lift_w[:, N_src:] * scale` where fresh_lift_w is drawn
        from FNO init's He-uniform (`U[-√(3/fan_in), +√(3/fan_in)]`,
        std ≈ √(3/fan_in) / √3 = √(1/fan_in)).  Non-zero column values
        break the gradient-starvation trap described in §14.6 trap
        type B — the new-channel column receives non-zero gradient
        from step 1 instead of being frozen at zero until the
        second-order signal accumulates.  Scale 0.1 (10 % of fresh
        magnitude) is the recommended starting point: strong enough
        to break starvation, small enough to preserve the source
        basin's step-1 output within ~10 % perturbation per hidden
        unit.  Scale 0.0 is the safe default that preserves all
        existing warm-start paths byte-for-byte.
    Bit-exact preservation of default (0.0) is verified by
    analysis/phase5_device_aware/test_warm_start_pad_v1.py's
    original checks (which pre-date this kwarg).
    """
    del source_config  # signature-stable; shape is authoritative

    if new_channel_init_scale < 0.0:
        raise ValueError(
            f"new_channel_init_scale must be non-negative; got {new_channel_init_scale}"
        )

    src_lift_w = source_params["lift"]["w"]
    fresh_lift_w = fresh_params["lift"]["w"]
    if src_lift_w.shape == fresh_lift_w.shape:
        return source_params
    if src_lift_w.shape[0] != fresh_lift_w.shape[0]:
        raise ValueError(
            f"warm-start width mismatch: source lift.w {tuple(src_lift_w.shape)} "
            f"vs fresh {tuple(fresh_lift_w.shape)}  "
            "(hidden-width axis 0 must match; only axis 1 (c_in) can be padded)"
        )
    n_pad = fresh_lift_w.shape[1] - src_lift_w.shape[1]
    if n_pad < 0:
        raise ValueError(
            f"warm-start c_in shrink not supported: source c_in "
            f"{src_lift_w.shape[1]} > fresh c_in {fresh_lift_w.shape[1]}"
        )
    # n_pad == 0 handled by the shape-identical short-circuit above.
    if new_channel_init_scale == 0.0:
        # Default: exact-zero pad (preserves prior byte-exact behavior).
        pad_cols = jnp.zeros((src_lift_w.shape[0], n_pad), dtype=src_lift_w.dtype)
    else:
        # Warm-start-trap fix: scaled fresh init for the new columns.
        pad_cols = fresh_lift_w[:, src_lift_w.shape[1] :] * new_channel_init_scale
    padded_lift_w = jnp.concatenate([src_lift_w, pad_cols], axis=1)
    return {
        "lift": {"w": padded_lift_w, "b": source_params["lift"]["b"]},
        "proj1": source_params["proj1"],
        "proj2": source_params["proj2"],
        "blocks": source_params["blocks"],
    }


def eval_held_out_gamma_conditioned(
    params,
    modes: int,
    env,
    alphas: np.ndarray,
    H_d,
    H1,
    H2,
    cutoff,
    dt,
    gamma_hz: float,
    amp_bound,
    target_name: str,
    target_phi: float = 0.0,
) -> dict:
    """Like eval_held_out but calls FNOGammaConditioned.forward with a
    γ_norm broadcast to every sample. Result schema is identical."""
    from models.fno_jax import _gamma_norm

    obs_arr = build_obs_batch(env, alphas)
    obs_j = jnp.asarray(obs_arr)
    gn = _gamma_norm(gamma_hz)  # scalar
    raw = FNOGammaConditioned.forward(params, obs_j, gn, modes)  # (B, T, 2)
    pulses = amp_bound * jnp.tanh(raw)
    n_F, c_F = [], []
    for i, a in enumerate(alphas):
        U_tgt = build_target(
            target_name,
            cutoff=cutoff,
            dtype=jnp.complex128,
            **_target_kwargs(target_name, float(a), target_phi),
        )
        Lambda = propagate_lindblad(H_d, H1, H2, pulses[i], dt, gamma_hz, cutoff)
        n_F.append(float(channel_trace_fidelity(Lambda, U_tgt)))
        U_clean = propagate(H_d, H1, H2, pulses[i], dt)
        c_F.append(float(trace_fidelity(U_clean, U_tgt)))
    return {
        "gamma_hz": float(gamma_hz),
        "alphas": alphas.tolist(),
        "noisy_F": n_F,
        "clean_F": c_F,
        "noisy_F_mean": float(np.mean(n_F)),
        "noisy_F_min": float(np.min(n_F)),
        "noisy_F_max": float(np.max(n_F)),
        "clean_F_mean": float(np.mean(c_F)),
    }


def eval_held_out(
    params,
    modes: int,
    env,
    alphas: np.ndarray,
    H_d,
    H1,
    H2,
    cutoff,
    dt,
    gamma_hz,
    amp_bound,
    target_name: str,
    target_phi: float = 0.0,
    gate_onehot: np.ndarray | None = None,
    gamma_norm: np.ndarray | float | None = None,
    t_norm: np.ndarray | float | None = None,
    multi_scalar_gamma_norm: np.ndarray | float | None = None,
    multi_scalar_t_norm: np.ndarray | float | None = None,
    drift_phase_rad: np.ndarray | float | None = None,
    film_cond: np.ndarray | None = None,
    eta_norm: np.ndarray | float | None = None,
    omega_norm: np.ndarray | float | None = None,
) -> dict:
    """Per-gate-param noisy_F (Lindblad) + clean_F (closed-system).

    `alphas` is the array of gate-param values (named `alphas` for back-compat
    with the CD-only original; build_target is dispatched with the gate's own
    kwarg name — `theta` for CR, `alpha` for CD, `r` for CS). `target_phi` is
    the auxiliary squeeze angle used by CS only (ignored otherwise).

    `gate_onehot` (Phase-4 unified path): passed through to build_obs_batch so
    validation uses the same c_in = 69 + UNIFIED_ONEHOT_DIM inputs the trainer
    saw.  Per-gate eval leaves it None (c_in = 69).

    `gamma_norm` (Phase-5 v0 device-aware): passed through to build_obs_batch
    so validation uses the c_in = 73 input the γ-cond trainer saw.  Scalar
    (broadcast) is the typical val use since val is at a single anchor γ;
    per-sample (B,) array is supported for γ-generalization sweeps.  Note:
    the Lindblad propagator still uses the passed `gamma_hz` scalar for all
    samples — pass matching values, i.e. gamma_norm = (gamma_hz - 20) / 20.

    `t_norm` (Phase-5 v1 device-aware): passed through to build_obs_batch
    so validation uses the c_in = 74 input the γ+T-cond trainer saw.  For
    val at a fixed T anchor, pass scalar t_norm matching the anchor's T.
    The Lindblad propagator uses the passed `dt` scalar for all samples —
    caller must pass matching (dt, t_norm) pair, i.e. dt = T_anchor /
    num_intervals and t_norm = 2*(T_anchor - T_low) / (T_high - T_low) - 1.
    """
    obs_arr = build_obs_batch(
        env,
        alphas,
        gate_onehot=gate_onehot,
        gamma_norm=gamma_norm,
        t_norm=t_norm,
        multi_scalar_gamma_norm=multi_scalar_gamma_norm,
        multi_scalar_t_norm=multi_scalar_t_norm,
        drift_phase_rad=drift_phase_rad,
        eta_norm=eta_norm,
        omega_norm=omega_norm,
    )
    obs_j = jnp.asarray(obs_arr)
    if film_cond is not None:
        # FiLM val (V1_POSTMORTEM.md §19): cond_batch shape (B, cond_dim);
        # per-sample scale/shift threaded via fno_film_forward.  Caller must
        # pass film_cond built from the SAME (γ_norm, T_norm) values used
        # for the obs channel and Lindblad propagator (matching anchor).
        cond_j = jnp.asarray(film_cond)
        pulses = amp_bound * jnp.tanh(fno_film_forward(params, obs_j, cond_j, modes))
    else:
        pulses = amp_bound * jnp.tanh(fno_forward(params, obs_j, modes))  # (B, T, 2)
    n_F = []
    c_F = []
    for i, a in enumerate(alphas):
        U_tgt = build_target(
            target_name,
            cutoff=cutoff,
            dtype=jnp.complex128,
            **_target_kwargs(target_name, float(a), target_phi),
        )
        Lambda = propagate_lindblad(H_d, H1, H2, pulses[i], dt, gamma_hz, cutoff)
        n_F.append(float(channel_trace_fidelity(Lambda, U_tgt)))
        U_clean = propagate(H_d, H1, H2, pulses[i], dt)
        c_F.append(float(trace_fidelity(U_clean, U_tgt)))
    return {
        "alphas": alphas.tolist(),
        "noisy_F": n_F,
        "clean_F": c_F,
        "noisy_F_mean": float(np.mean(n_F)),
        "noisy_F_min": float(np.min(n_F)),
        "noisy_F_max": float(np.max(n_F)),
        "clean_F_mean": float(np.mean(c_F)),
    }


# ---------------------------------------------------------------------------
# Phase-4 unified all-gate LF-FNO — analysis/phase4_unified/DESIGN.md.
#
# Trains a single FNO across all N gates in --unified-gates with a stable
# 3-slot one-hot appended to the obs (c_in 69 → 72).  Per-step: one loss-grad
# closure per active gate (each closed over its own H_d/H1/H2/rho_init), grads
# averaged across gates before the Adam step so LR from single-gate LF-FNO
# transfers directly.  Validation runs the trainer's per-gate eval_held_out on
# each gate's own held-out 49-midpoint grid; best-of-mean noisy_F drives the
# ckpt save.
#
# Non-goals in the scaffolding itself (leave to future work):
#   • width tuning: --width is inherited from the shared CLI (default 64; the
#     Phase-4 kickoff slurm will set it explicitly after the CR width verdict).
#   • gate token as learned embedding: hardcoded one-hot; see DESIGN §1.
#   • per-gate LF-Fock init state: reuses the CD-canonical |+⟩⊗|0⟩ from
#     _lf_initial_rho() for CR/CS too (same as per-gate slurm caveats).
#   • warm-start from a per-gate ckpt: rejected — c_in differs (69 vs 72
#     and no lift-conv-pad path).  Warm-start from a UNIFIED ckpt with
#     matching (width, n_layers, modes, unified_gates) is supported —
#     validated by dict equality on the full fno_config below.
#
# Phase-5 v0 (analysis/phase5_device_aware/DESIGN.md) extension:
#   • --unified-gamma-cond: appends γ_norm channel after the gate one-hot
#     (c_in 72 → 73), per-sample γ_hz sampled from [--gamma-low,
#     --gamma-high], val at a fixed γ anchor (--gamma).  Warm-start from
#     a Phase-4 unified ckpt (c_in=72) supported via lift-conv +1 zero-
#     column pad; all other fno_config fields must still match exactly.
#
# Phase-5 v1 (analysis/phase5_device_aware/V1_SCOPE.md) extension:
#   • --unified-T-cond: on top of --unified-gamma-cond, appends T_norm
#     channel after γ_norm (c_in 73 → 74), per-sample T ~ U[--T-low,
#     --T-high], dt = T / num_intervals and amp_bound = orig_amp *
#     orig_dt / dt computed per sample, threaded as JIT args into
#     make_loss_grad_lf(per_sample_gamma=True, per_sample_T=True).
#     Δ / eta / phi0 stay Sydney-fixed (H_d closed over; Δ-cond deferred
#     to v2 per V1_SCOPE.md §3).  Val at a fixed (γ, T) anchor
#     ((--gamma, --duration-us)) for stable ckpt selection.  Warm-start
#     from a Phase-5 v0 γ-cond ckpt (c_in=73) supported via lift-conv
#     +1 zero-column pad (verified locally by test_warm_start_pad_v1.py).
# ---------------------------------------------------------------------------


def _unified_main(args) -> None:
    # ---- validate incompatibilities up front ----
    if args.model_type != "lf_fno":
        raise SystemExit(
            "--unified-mode requires --model-type lf_fno (design decision, "
            "see analysis/phase4_unified/DESIGN.md §6 fallback).  The "
            "plain-fno and fno_gamma_conditioned paths remain single-gate."
        )
    # NB: --init-checkpoint is validated later against the built fno_config
    # (mirror of the plain-FNO main() path); a matching-unified-config
    # ckpt is accepted, everything else raises.  See warm-start block
    # after init_params below.
    if args.warm_start is not None:
        raise SystemExit("--warm-start incompatible with --unified-mode.")
    if args.eval_gamma_sweep:
        raise SystemExit(
            "--eval-gamma-sweep incompatible with --unified-mode.  Use "
            "scripts/benchmark_architectures.py --eval-only with "
            "--eval-gamma <γ> per gate for the per-γ sweep."
        )

    # ---- resolve gate spec ----
    gate_names = [g.strip() for g in args.unified_gates.split(",") if g.strip()]
    for g in gate_names:
        if g not in UNIFIED_GATE_SPEC:
            raise SystemExit(
                f"unknown gate {g!r} in --unified-gates; "
                f"must be a subset of {sorted(UNIFIED_GATE_SPEC)}"
            )
    n_gates = len(gate_names)
    if n_gates < 2:
        raise SystemExit(
            f"--unified-mode needs at least 2 gates (got {gate_names}); "
            "for 1 gate use single-gate mode."
        )
    gamma_cond = bool(getattr(args, "unified_gamma_cond", False))
    T_cond = bool(getattr(args, "unified_T_cond", False))
    if T_cond and not gamma_cond:
        raise SystemExit(
            "--unified-T-cond requires --unified-gamma-cond (Phase-5 v1 = γ+T "
            "conditioning; T without γ is not a supported combination — see "
            "V1_SCOPE.md §2 option B rationale)."
        )
    # ---- v1-realistic per-gate T / amp preflight asserts (2026-08-20; see
    # PER_GATE_T_PATCH.md §3.5, §3.11).  Per-gate T semantics don't compose
    # with the T-cond / multi-scalar-T / val-T-grid machinery, which all
    # treat T as a per-sample or per-run scalar rather than a per-gate
    # constant.  Fail loud rather than silently produce garbage.
    _has_per_gate_T = _any_per_gate_T_set(args)
    _has_per_gate_amp = _any_per_gate_amp_set(args)
    if _has_per_gate_T:
        if T_cond:
            raise SystemExit(
                "--duration-us-<gate> is incompatible with --unified-T-cond "
                "(v1-realistic uses per-gate FIXED T; T-cond treats T as a "
                "per-sample scalar).  See PER_GATE_T_PATCH.md §3.11."
            )
        if bool(getattr(args, "multi_scalar_T", False)):
            raise SystemExit(
                "--duration-us-<gate> is incompatible with --multi-scalar-T "
                "(v1-realistic has no per-sample T variation; the multi-scalar-T "
                "channel would carry no information).  See PER_GATE_T_PATCH.md §3.11."
            )
        if getattr(args, "val_T_grid", None):
            raise SystemExit(
                "--duration-us-<gate> is incompatible with --val-T-grid "
                "(v1-realistic uses one fixed T per gate; a shared multi-T "
                "val grid has no meaning).  See PER_GATE_T_PATCH.md §3.5."
            )
        # Info-only warning if some per-gate flags set but not all — user
        # is mixing scalar fallback with per-gate override.  Legal, but
        # worth surfacing so it's not accidental.
        _missing = [
            g for g in gate_names if getattr(args, f"duration_us_{g.lower()}", None) is None
        ]
        if _missing:
            print(
                f"[unified] WARNING: --duration-us-<gate> set for some gates but not "
                f"{_missing} — those gates fall back to --duration-us scalar / yaml-native.",
                flush=True,
            )
    if gamma_cond:
        gamma_msg = f"γ ~ U[{args.gamma_low}, {args.gamma_high}] per sample; val at γ={args.gamma}"
    else:
        gamma_msg = f"γ={args.gamma} (fixed)"
    if T_cond:
        T_msg = f"T ~ U[{args.T_low}, {args.T_high}] µs per sample; val at T={args.duration_us}µs"
    elif _has_per_gate_T or _has_per_gate_amp:
        # Per-gate T / amp print built AFTER bundles are built so the effective
        # values are known.  Placeholder here so the shape of the header line
        # stays the same; real per-gate summary printed at the end of the
        # bundle-build loop below.
        T_msg = "T per gate (see per-gate lines below)"
    else:
        T_msg = f"T={args.duration_us}µs (fixed)"
    print(
        f"[unified] gates={gate_names}  batch_per_gate={args.batch_per_gate}  "
        f"total_batch={args.batch_per_gate * n_gates}  n_steps={args.n_steps}  "
        f"lr={args.lr}  {gamma_msg}  {T_msg}"
        f"  (one-hot dim={UNIFIED_ONEHOT_DIM}, "
        f"γ-cond={'ON' if gamma_cond else 'OFF'}, T-cond={'ON' if T_cond else 'OFF'})"
    )

    # ---- default --out when user didn't override ----
    _default_out_str = str(PROJECT_ROOT / "checkpoints" / "fno_cd_end2end_lindblad.zip")
    if str(args.out) == _default_out_str:
        # Phase-5 v0 / v1 each get their own ckpt-dir slug so artifacts
        # stay clearly separated.
        if T_cond:
            _slug = "fno_unified_gTcond_lf_v1"
        elif gamma_cond:
            _slug = "fno_unified_gcond_lf_v0"
        else:
            _slug = "fno_unified_lf_v0"
        args.out = PROJECT_ROOT / "benchmark" / "checkpoints" / _slug / "ckpt_best.zip"
        print(f"[unified] auto-set --out to {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)

    # ---- build per-gate bundles ----
    gate_bundles = []
    for name in gate_names:
        spec = UNIFIED_GATE_SPEC[name]
        yaml_path = PROJECT_ROOT / "configs" / "env" / f"{spec['env_yaml_stem']}.yaml"
        cfg = _load_env_cfg(yaml_path)

        # Cache the yaml-native (pre-rescale) dt+amp so T-cond training can
        # compute per-sample dt = T/num_intervals + amp = orig_amp*orig_dt/dt
        # against the SAME reference the --duration-us rescale would use.
        # For CD/CS/CR env yamls these are 1.5 µs and 1.0 rad/µs (verified
        # via configs/env/*.yaml).  The amp·dt invariance is preserved
        # per sample because amp*dt = orig_amp*orig_dt is a constant.
        orig_dt = cfg.interval_size
        orig_amp = cfg.amp_bound

        # v1-realistic per-gate T + amp override (2026-08-20; see PER_GATE_T_
        # PATCH.md §3.1).  Fall-through: per-gate flag > scalar > yaml-native.
        # When all per-gate flags are None, _resolve_gate_T returns
        # args.duration_us (or None), so this branch reproduces the pre-patch
        # scalar rescale exactly — bit-identical behavior for existing slurms.
        _T_us_this = _resolve_gate_T(name, args)
        if _T_us_this is not None:
            new_dt = _T_us_this / cfg.num_intervals
            new_amp = orig_amp * orig_dt / new_dt
            cfg.interval_size = new_dt
            cfg.amp_bound = new_amp
        # Per-gate amp OVERRIDE applied AFTER the amp·dt rescale, so v1-
        # realistic regimes can pin amp_bound independently of the rescale
        # (e.g. CS T=1300 wants amp=0.1, not the rescale's ~0.23).
        _amp_override_this = _resolve_gate_amp(name, args)
        if _amp_override_this is not None:
            cfg.amp_bound = _amp_override_this
        # Effective T for this gate = T if set (rescale ran) else yaml-native
        # cfg.interval_size * cfg.num_intervals.  Cached for downstream reads
        # (reachability sanity, val-loop anchor, config JSON schema).
        _T_us_effective_this = float(cfg.interval_size) * int(cfg.num_intervals)

        env = QCMEnv(cfg)
        H_d, (H1, H2), _ = build_hamiltonian(cfg.hamiltonian_model, **_ham_kwargs(cfg))
        target_phi = float(getattr(cfg, "target_phi", 0.0))

        # Held-out midpoint grid, per-gate (each gate has its own fixture library).
        fixture_glob = str(PROJECT_ROOT / "tests" / "fixtures" / spec["fixture_glob_rel"])
        param_kwarg = GATE_PARAM_BY_TARGET[cfg.target_name]
        demos = load_pulse_library(fixture_glob)
        demos.sort(key=lambda p: p.params[param_kwarg])
        train_grid = np.array([p.params[param_kwarg] for p in demos], dtype=np.float64)
        mid = 0.5 * (train_grid[:-1] + train_grid[1:])
        val_idx = [int(s) for s in args.val_alpha_indices.split(",")]
        val_alphas = np.array([mid[i] for i in val_idx], dtype=np.float64)

        onehot_vec = _unified_onehot_vec(name)

        gate_bundles.append(
            {
                "name": name,
                "slug": spec["slug"],
                "cfg": cfg,
                "env": env,
                "H_d": H_d,
                "H1": H1,
                "H2": H2,
                "target_phi": target_phi,
                "val_alphas": val_alphas,
                "alpha_low": spec["alpha_low"],
                "alpha_high": spec["alpha_high"],
                "onehot_vec": onehot_vec,
                "onehot_idx": spec["onehot_idx"],
                "yaml_path": str(yaml_path),
                "fixture_glob": fixture_glob,
                "orig_dt": orig_dt,  # yaml-native dt (µs), for T-cond per-sample math
                "orig_amp": orig_amp,  # yaml-native amp_bound (rad/µs), same
                # Per-gate effective T (µs) and amp_bound (rad/µs) after all
                # rescales + overrides — used by reachability sanity, val-loop
                # T anchor, drift-phase channel, and config JSON schema.
                # Under scalar --duration-us path these mirror the shared
                # scalar; under v1-realistic they differ per gate.
                "T_us_effective": _T_us_effective_this,
                "amp_bound_effective": float(cfg.amp_bound),
                # loss_grad populated below (needs FNO modes, which needs c_in).
            }
        )
        print(
            f"[unified] gate={name}  yaml={yaml_path.name}  ham={cfg.hamiltonian_model}  "
            f"target={cfg.target_name}  T={cfg.interval_size * cfg.num_intervals:.2f}µs  "
            f"amp_bound={cfg.amp_bound:.4f}  gate-param∈[{spec['alpha_low']}, "
            f"{spec['alpha_high']}]  val_grid={val_alphas.tolist()}  "
            f"onehot_idx={spec['onehot_idx']}"
        )

    # ---- init unified FNO with c_in = c_in_base + UNIFIED_ONEHOT_DIM (+1 γ) (+1 T) ----
    sample_env = gate_bundles[0]["env"]
    sample_alpha = gate_bundles[0]["val_alphas"][0]
    sample_onehot = gate_bundles[0]["onehot_vec"]
    # Build a sample obs WITH γ_norm / t_norm / multi-scalar extras if the
    # respective conds/flags are on, so c_in_unified captures the total channel
    # count.  Sample values don't matter for init — only presence in the concat.
    sample_gn = 0.0 if gamma_cond else None
    sample_tn = 0.0 if T_cond else None
    multi_gamma_flag = bool(getattr(args, "multi_scalar_gamma", False))
    multi_T_flag = bool(getattr(args, "multi_scalar_T", False))
    if multi_gamma_flag and not gamma_cond:
        raise SystemExit(
            "--multi-scalar-gamma requires --unified-gamma-cond (the multi-scalar "
            "γ extras are computed from γ_norm, which requires γ conditioning)."
        )
    if multi_T_flag and not T_cond:
        raise SystemExit(
            "--multi-scalar-T requires --unified-T-cond (the multi-scalar T "
            "extras are computed from T_norm, which requires T conditioning)."
        )
    sample_ms_gn = 0.0 if multi_gamma_flag else None
    sample_ms_tn = 0.0 if multi_T_flag else None
    drift_flag = bool(getattr(args, "drift_phase_channel", False))
    # Δ for drift-phase computation (V1_POSTMORTEM §20.6 Path (i) Option B).
    # All three env yamls have identical delta_rad_per_us = 2π · 10 kHz per
    # the Sydney anchor (verified 2026-08-13).  We use the first gate
    # bundle's Δ; a cross-gate consistency check runs when drift_flag is on.
    if drift_flag:
        for gb in gate_bundles[1:]:
            if float(gb["cfg"].delta_rad_per_us) != float(gate_bundles[0]["cfg"].delta_rad_per_us):
                raise SystemExit(
                    "--drift-phase-channel requires all gate env yamls to share "
                    "the same delta_rad_per_us (drift phase = Δ · T is defined "
                    "at the device level).  "
                    f"gate {gb['name']} has Δ={gb['cfg'].delta_rad_per_us} vs "
                    f"gate {gate_bundles[0]['name']} Δ={gate_bundles[0]['cfg'].delta_rad_per_us}."
                )
    drift_delta = float(gate_bundles[0]["cfg"].delta_rad_per_us) if drift_flag else 0.0
    sample_drift = 0.0 if drift_flag else None
    # hw-cond (2026-08-15 scope pivot): 2 extra channels (η_norm, Ω_norm)
    # appended AT END of the obs stack.  Sample values 0.0 → η at mid of
    # [-1, 1] and Ω at mid of [-1, 1]; presence-only for c_in accounting.
    hw_flag = bool(getattr(args, "hw_cond", False))
    hw_obs_effective_flag = bool(getattr(args, "hw_obs_effective", False))
    hw_cell_weights_flag = bool(getattr(args, "hw_loss_cell_weights", False))
    # Parsed gate weights dict (None when flag not set).  Missing gates
    # default to 1.0 at aggregation time.
    _raw_gate_weights = getattr(args, "gate_loss_weights_parsed", None)
    gate_weights_flag = bool(_raw_gate_weights)
    gate_weight_by_name = _raw_gate_weights or {}
    sample_eta_norm = 0.0 if hw_flag else None
    sample_omega_norm = 0.0 if hw_flag else None
    sample_obs = build_obs_batch(
        sample_env,
        np.array([sample_alpha]),
        gate_onehot=sample_onehot,
        gamma_norm=sample_gn,
        t_norm=sample_tn,
        multi_scalar_gamma_norm=sample_ms_gn,
        multi_scalar_t_norm=sample_ms_tn,
        drift_phase_rad=sample_drift,
        eta_norm=sample_eta_norm,
        omega_norm=sample_omega_norm,
    )
    _gamma_extra = 1 if gamma_cond else 0
    _T_extra = 1 if T_cond else 0
    _ms_gamma_extra = 4 if multi_gamma_flag else 0
    _ms_T_extra = 4 if multi_T_flag else 0
    _drift_extra = 2 if drift_flag else 0
    _hw_extra = 2 if hw_flag else 0
    c_in_base = (
        sample_obs.shape[-1]
        - UNIFIED_ONEHOT_DIM
        - _gamma_extra
        - _T_extra
        - _ms_gamma_extra
        - _ms_T_extra
        - _drift_extra
        - _hw_extra
    )
    c_in_unified = sample_obs.shape[-1]
    expected_c_in = (
        c_in_base
        + UNIFIED_ONEHOT_DIM
        + _gamma_extra
        + _T_extra
        + _ms_gamma_extra
        + _ms_T_extra
        + _drift_extra
        + _hw_extra
    )
    if expected_c_in != c_in_unified:
        raise RuntimeError(
            f"unified obs channel-count sanity failed: base={c_in_base} + "
            f"one-hot={UNIFIED_ONEHOT_DIM} + γ={_gamma_extra} + T={_T_extra} + "
            f"ms-γ={_ms_gamma_extra} + ms-T={_ms_T_extra} + drift={_drift_extra} + "
            f"hw={_hw_extra} != unified={c_in_unified}"
        )

    rng = jax.random.PRNGKey(args.seed)
    params_rng, film_rng = jax.random.split(rng)
    film_flag = bool(getattr(args, "film_conditioning", False))
    film_include_gate = bool(getattr(args, "film_include_gate", False))
    # FiLM cond-vector dim (V1_POSTMORTEM.md §19.2 + §19.11):
    #   base = 2 raw scalars (γ, T) or 8-dim multi-scalar Fourier extras
    #   + UNIFIED_ONEHOT_DIM extra dims when --film-include-gate is on
    #     (§19.11 gate-aware FiLM fix for the CR bottleneck).
    film_cond_dim = None
    if film_flag:
        base_cond_dim = 8 if args.film_inputs == "multi_scalar" else 2
        film_cond_dim = base_cond_dim + (UNIFIED_ONEHOT_DIM if film_include_gate else 0)
        params, fno_config = init_film_params(
            params_rng,
            c_in=c_in_unified,
            cond_dim=film_cond_dim,
            c_out=2,
            width=args.width,
            modes=args.modes,
            n_layers=args.n_layers,
            film_hidden_dim=args.film_hidden_dim,
            film_init_scale=args.film_init_scale,
        )
    else:
        params, fno_config = init_params(
            params_rng,
            c_in=c_in_unified,
            c_out=2,
            width=args.width,
            modes=args.modes,
            n_layers=args.n_layers,
        )
    fno_config["unified_mode"] = True
    fno_config["unified_gates"] = gate_names
    fno_config["unified_onehot_dim"] = int(UNIFIED_ONEHOT_DIM)
    fno_config["c_in_base"] = int(c_in_base)
    fno_config["unified_gamma_cond"] = bool(gamma_cond)
    fno_config["unified_T_cond"] = bool(T_cond)
    fno_config["multi_scalar_gamma"] = bool(multi_gamma_flag)
    fno_config["multi_scalar_T"] = bool(multi_T_flag)
    fno_config["drift_phase_channel"] = bool(drift_flag)
    fno_config["hw_cond"] = bool(hw_flag)
    if hw_flag:
        fno_config["eta_low"] = float(args.eta_low)
        fno_config["eta_high"] = float(args.eta_high)
        fno_config["eta_ref"] = float(args.eta_ref)
        fno_config["omega_low"] = float(args.omega_low)
        fno_config["omega_high"] = float(args.omega_high)
        fno_config["hw_amp_cap"] = float(HW_AMP_CAP_RAD_PER_US)
        fno_config["hw_gate_target_max"] = {k: float(v) for k, v in HW_GATE_TARGET_MAX.items()}
        fno_config["hw_obs_effective"] = bool(hw_obs_effective_flag)
        fno_config["hw_loss_cell_weights"] = bool(hw_cell_weights_flag)
        fno_config["hw_cell_weight_value"] = float(getattr(args, "hw_cell_weight_value", 1.0))
    # gate_loss_weights recorded regardless of hw-cond (works with any unified run)
    if gate_weights_flag:
        fno_config["gate_loss_weights"] = {k: float(v) for k, v in gate_weight_by_name.items()}
    if film_flag:
        fno_config["film_inputs"] = args.film_inputs
        fno_config["film_include_gate"] = bool(film_include_gate)
    if gamma_cond:
        # Range recorded for downstream eval / paper-writing sanity
        # (γ inside the training distribution vs extrapolation).
        fno_config["gamma_low"] = float(args.gamma_low)
        fno_config["gamma_high"] = float(args.gamma_high)
    if T_cond:
        fno_config["T_low"] = float(args.T_low)
        fno_config["T_high"] = float(args.T_high)
    # v1-realistic per-gate T + amp (2026-08-20; PER_GATE_T_PATCH.md §3.6).
    # Always populated as {gate: value}; equal-valued for scalar --duration-us
    # so downstream eval scripts can read _by_gate uniformly.
    fno_config["duration_us_by_gate"] = {
        gb["name"]: float(gb["T_us_effective"]) for gb in gate_bundles
    }
    fno_config["amp_bound_by_gate"] = {
        gb["name"]: float(gb["amp_bound_effective"]) for gb in gate_bundles
    }
    # Per-gate flag values (None if not set) — reproducibility record so a
    # ckpt.fno_config alone tells you which CLI shape produced it.
    fno_config["duration_us_scalar"] = (
        float(args.duration_us) if args.duration_us is not None else None
    )
    for _g in ("cd", "cs", "cr"):
        fno_config[f"duration_us_{_g}"] = getattr(args, f"duration_us_{_g}", None)
        fno_config[f"amp_bound_{_g}"] = getattr(args, f"amp_bound_{_g}", None)
    print(
        f"[unified] FNO params: {n_params(params)}  c_in={c_in_unified} "
        f"(base={c_in_base} + one-hot={UNIFIED_ONEHOT_DIM} + γ={_gamma_extra} + T={_T_extra} + "
        f"ms-γ={_ms_gamma_extra} + ms-T={_ms_T_extra} + drift={_drift_extra})  "
        f"width={args.width}  modes={args.modes}  n_layers={args.n_layers}"
    )
    if drift_flag:
        print(
            f"[unified] drift-phase channel ON  Δ={drift_delta:.6f} rad/µs "
            f"(2 channels: sin(Δ·T), cos(Δ·T) appended AT END of obs)"
        )
    if film_flag:
        gate_note = " + gate-onehot" if film_include_gate else ""
        print(
            f"[unified] FiLM ON  cond_dim={film_cond_dim} ({args.film_inputs}{gate_note})  "
            f"hidden_dim={args.film_hidden_dim}  init_scale={args.film_init_scale}"
        )

    # ---- optional warm-start from a matching (or +γ/+T pad) unified ckpt ----
    # Mirrors the plain-FNO main() init_checkpoint path (see the block
    # right after init_params in main()).  Optimizer state is NOT loaded
    # (fresh Adam moments), matching the plain-FNO convention.
    #
    # Compat matrix (verified locally for the +γ and +T pads via
    # analysis/phase4_unified/test_scaffolding.py and
    # analysis/phase5_device_aware/test_warm_start_pad_v1.py):
    #   src unified,     fresh unified            → direct copy
    #   src unified,     fresh unified+γ (v0)      → +1 pad (γ)
    #   src unified,     fresh unified+γ+T (v1)    → +2 pad (γ + T)
    #   src unified+γ,   fresh unified+γ           → direct copy
    #   src unified+γ,   fresh unified+γ+T (v1)    → +1 pad (T)   ← v1 kickoff
    #   src unified+γ+T, fresh unified+γ+T         → direct copy
    #   src per-gate (unified_mode absent)         → rejected
    if args.init_checkpoint is not None:
        print(f"[unified] warm-start: loading params from {args.init_checkpoint}")
        ckpt_params, ckpt_config = load_jax_fno_checkpoint(args.init_checkpoint)
        if not ckpt_config.get("unified_mode"):
            raise SystemExit(
                "--init-checkpoint under --unified-mode requires a "
                "unified ckpt (fno_config['unified_mode'] == True); "
                f"the given ckpt has unified_mode={ckpt_config.get('unified_mode')!r}."
                "  Per-gate → unified warm-start would need a lift-conv "
                "padded warm-start path (c_in 69 → 72), not implemented."
            )
        # Fields that must match regardless of γ-cond/T-cond delta.
        _match_keys = (
            "c_out",
            "width",
            "modes",
            "n_layers",
            "unified_mode",
            "unified_gates",
            "unified_onehot_dim",
            "c_in_base",
        )
        for k in _match_keys:
            if ckpt_config.get(k) != fno_config.get(k):
                raise SystemExit(
                    f"--init-checkpoint architecture mismatch on {k!r}: "
                    f"source={ckpt_config.get(k)!r} vs fresh={fno_config.get(k)!r}"
                )
        src_c_in = int(ckpt_config["c_in"])
        fresh_c_in = int(fno_config["c_in"])
        src_gc = bool(ckpt_config.get("unified_gamma_cond", False))
        fresh_gc = bool(fno_config.get("unified_gamma_cond", False))
        src_Tc = bool(ckpt_config.get("unified_T_cond", False))
        fresh_Tc = bool(fno_config.get("unified_T_cond", False))
        # V1_POSTMORTEM §15.4 multi-scalar flags: default False in prior ckpts
        # (which lack these keys) so .get(..., False) is the right fallback.
        src_msg = bool(ckpt_config.get("multi_scalar_gamma", False))
        fresh_msg = bool(fno_config.get("multi_scalar_gamma", False))
        src_msT = bool(ckpt_config.get("multi_scalar_T", False))
        fresh_msT = bool(fno_config.get("multi_scalar_T", False))
        # Sanity: forbid downgrades (going from a more-conditioned ckpt to
        # a less-conditioned fresh model — the extra channels in source
        # would need to be dropped, no such path exists).
        src_film = bool(ckpt_config.get("film_conditioning", False))
        fresh_film = bool(film_flag)
        src_drift = bool(ckpt_config.get("drift_phase_channel", False))
        fresh_drift = bool(drift_flag)
        # hw-cond (2026-08-15 evening pivot): adds 2 channels (η_norm, Ω_norm)
        # AT END of the obs stack.  Warm-start path must also gain them from
        # a source that lacks them (typical: v0r ckpt at c_in=73 → fresh
        # hw-cond at c_in=75, +2 pad).  Bug fix (jid274752 crash 2026-08-15):
        # this was missing from the delta validator + downgrade guard.
        src_hw = bool(ckpt_config.get("hw_cond", False))
        fresh_hw = bool(hw_flag)
        # --hw-obs-effective (2026-08-16) is a per-encoding semantic flag, NOT
        # a channel-count change (c_in unchanged).  We do NOT block warm-start
        # on mismatch — that's precisely the resume path this flag targets
        # (jid274822 trained hw_obs_effective=False, resume with =True to
        # surface the honest post-clamp Ω_norm).  Just warn at load time so
        # the operator sees the semantic shift.
        src_hw_obs_eff = bool(ckpt_config.get("hw_obs_effective", False))
        fresh_hw_obs_eff = bool(hw_obs_effective_flag)
        if (
            (src_gc and not fresh_gc)
            or (src_Tc and not fresh_Tc)
            or (src_msg and not fresh_msg)
            or (src_msT and not fresh_msT)
            or (src_film and not fresh_film)
            or (src_drift and not fresh_drift)
            or (src_hw and not fresh_hw)
        ):
            raise SystemExit(
                "--init-checkpoint downgrade not supported: source has "
                f"γ-cond={src_gc}, T-cond={src_Tc}, ms-γ={src_msg}, ms-T={src_msT}, "
                f"FiLM={src_film}, drift={src_drift}, hw={src_hw} "
                f"but fresh has γ-cond={fresh_gc}, T-cond={fresh_Tc}, "
                f"ms-γ={fresh_msg}, ms-T={fresh_msT}, FiLM={fresh_film}, "
                f"drift={fresh_drift}, hw={fresh_hw}.  "
                "Would require dropping input channels or FiLM subtree; no such path "
                "in warm_start_pad_lift."
            )
        if src_film and fresh_film:
            # Sanity: source FiLM cond_dim / hidden_dim must match fresh.
            for k in ("film_cond_dim", "film_hidden_dim"):
                if ckpt_config.get(k) != fno_config.get(k):
                    raise SystemExit(
                        f"--init-checkpoint FiLM architecture mismatch on {k!r}: "
                        f"source={ckpt_config.get(k)!r} vs fresh={fno_config.get(k)!r}"
                    )
        c_in_delta = fresh_c_in - src_c_in
        gained_gamma = (not src_gc) and fresh_gc
        gained_T = (not src_Tc) and fresh_Tc
        gained_ms_gamma = (not src_msg) and fresh_msg
        gained_ms_T = (not src_msT) and fresh_msT
        gained_drift = (not src_drift) and fresh_drift
        gained_hw = (not src_hw) and fresh_hw
        # Each conditioning-axis gain adds 1 col (γ_norm or T_norm); each
        # multi-scalar gain adds 4 cols (Fourier extras); drift-phase gain
        # adds 2 cols (sin, cos); hw-cond gain adds 2 cols (η_norm, Ω_norm).
        expected_delta = (
            int(gained_gamma)
            + int(gained_T)
            + 4 * int(gained_ms_gamma)
            + 4 * int(gained_ms_T)
            + 2 * int(gained_drift)
            + 2 * int(gained_hw)
        )
        if c_in_delta != expected_delta:
            raise SystemExit(
                f"--init-checkpoint c_in delta mismatch: source c_in={src_c_in} "
                f"→ fresh c_in={fresh_c_in} (delta {c_in_delta}); "
                f"expected {expected_delta} from γ-gain={gained_gamma}, "
                f"T-gain={gained_T}, ms-γ-gain={gained_ms_gamma}, "
                f"ms-T-gain={gained_ms_T}, drift-gain={gained_drift}, "
                f"hw-gain={gained_hw}.  "
                "Something's off in the config match keys."
            )
        if c_in_delta == 0:
            # Direct copy — both same regime.
            params = ckpt_params
            print(
                f"[unified] warm-start OK: direct copy (c_in={src_c_in}, "
                f"γ-cond={src_gc}, T-cond={src_Tc}, hw={src_hw}).  Optimizer state reset."
            )
        else:
            # Pad path: warm_start_pad_lift infers pad width from lift-conv
            # shape delta (generalized helper, verified locally for +1 pads
            # via the two test_*.py scripts).
            params = warm_start_pad_lift(
                params, ckpt_params, new_channel_init_scale=args.warm_start_new_channel_init_scale
            )
            gained_str = ", ".join(
                s
                for s, cond in [
                    ("γ", gained_gamma),
                    ("T", gained_T),
                    ("ms-γ×4", gained_ms_gamma),
                    ("ms-T×4", gained_ms_T),
                    ("drift×2", gained_drift),
                    ("hw×2", gained_hw),
                ]
                if cond
            )
            init_note = (
                "zero-column pad (scale=0.0, exact zero — new channels have NO effect at step 1)"
                if args.warm_start_new_channel_init_scale == 0.0
                else f"scaled-fresh-init pad (scale={args.warm_start_new_channel_init_scale}, "
                f"new-channel column ≈ scale × fresh init; breaks gradient starvation trap)"
            )
            print(
                f"[unified] warm-start OK: {src_c_in} → {fresh_c_in} (+{c_in_delta} pad "
                f"for new channel{'s' if c_in_delta > 1 else ''}: {gained_str}); "
                f"lift-conv padded via {init_note}.  Optimizer "
                "state reset (fresh Adam moments)."
            )

        # --hw-obs-effective semantic-shift notice (2026-08-16): warn if the
        # Ω_norm channel semantics changes between source and fresh.  Not a
        # blocker — the flag was designed to allow this transition (jid274822
        # resume with obsfix on).  No c_in change; direct-copy path handles
        # it, model just sees a new distribution on Ω_norm for clamped cells.
        if fresh_hw and src_hw and src_hw_obs_eff != fresh_hw_obs_eff:
            print(
                f"[unified] WARNING: hw_obs_effective source={src_hw_obs_eff} "
                f"→ fresh={fresh_hw_obs_eff} — Ω_norm channel semantics differ "
                "between the ckpt training and this run.  At cells where the "
                "HW_AMP_CAP clamp fires, the model will see a shifted Ω_norm "
                "distribution vs what it was trained on.  Intended behavior for "
                "the obsfix resume path (Ω_norm now reports post-clamp "
                "effective drive); if unintended, restart without --hw-obs-"
                "effective or warm-start from a matching ckpt."
            )

        # FiLM warm-start attach (V1_POSTMORTEM.md §19.3): if the fresh
        # model is FiLM-conditioned but the source ckpt has no film_mlp
        # subtree (e.g. warm-starting from v0r), splice in a fresh
        # identity-init FiLM MLP.  Direct-copies from a FiLM ckpt are a
        # no-op (attach_film_to_warmstart handles both cases).
        if film_flag:
            src_has_film = bool(ckpt_config.get("film_conditioning", False))
            params = attach_film_to_warmstart(
                params,
                cond_dim=film_cond_dim,
                film_hidden_dim=args.film_hidden_dim,
                film_init_scale=args.film_init_scale,
                rng=film_rng,
            )
            if src_has_film:
                film_note = "direct-copy (source is already FiLM)"
            else:
                film_note = (
                    f"fresh identity-init (source has no film_mlp; "
                    f"init_scale={args.film_init_scale})"
                )
            print(f"[unified] FiLM warm-start: {film_note}.")

    # ---- per-gate LF loss-grad closures ----
    # Same ρ_init (|+⟩⊗|0⟩) for all gates — matches per-gate CR/CS slurm caveats
    # (initial-state matters only if the Fock penalty binds, which it hasn't
    # under any per-gate LF-FNO run to date).
    rho_init_lf = _lf_initial_rho(
        gate_bundles[0]["cfg"].cutoff,
        gate_bundles[0]["cfg"].target_name,
        dtype=gate_bundles[0]["H_d"].dtype,
    )
    print(
        f"[unified] LF knobs: λ_amp={args.lambda_amp}  λ_fock={args.lambda_fock}  "
        f"N_bound={args.n_bound}  (shared init state |+⟩⊗|0⟩ across gates)"
    )
    # hw-cond forces per_sample_T path (to reuse per-sample amp_bound_batch
    # plumbing).  dt_batch will be constant (fixed T = 100) but amp_bound_
    # batch varies per sample per gate via hw formula (see training loop).
    effective_per_sample_T = T_cond or hw_flag
    if hw_flag and not gamma_cond:
        # Redundant with argparse guardrail but defensive.
        raise SystemExit(
            "--hw-cond requires --unified-gamma-cond (checked at argparse; belt+braces)."
        )
    for gb in gate_bundles:
        gb["loss_grad"] = make_loss_grad_lf(
            gb["H_d"],
            gb["H1"],
            gb["H2"],
            gb["cfg"].interval_size,  # ignored when per_sample_T=True
            args.gamma,  # ignored when per_sample_gamma=True
            gb["cfg"].cutoff,
            gb["cfg"].amp_bound,  # ignored when per_sample_T=True
            args.lambda_smooth,
            args.lambda_amp,
            args.lambda_fock,
            args.n_bound,
            rho_init_lf,
            fno_config["modes"],
            per_sample_gamma=gamma_cond,
            per_sample_T=effective_per_sample_T,
            amp_penalty_basis=args.amp_penalty_basis,
            film_conditioning=film_flag,
            per_sample_loss_weights=hw_cell_weights_flag,
        )
    # Per-gate H1 exponent on (η / η_ref) for the hw-cond pulse-multiplier
    # trick (equivalent to per-sample H1 rebuild; proved in
    # test_hw_cond_pulse_multiplier_equivalence.py).  CS gets η²/4, CR gets η,
    # CD has no η dependence in cd_v1.
    hw_gate_eta_exp = {"CD": 0, "CR": 1, "CS": 2}
    for gb in gate_bundles:
        gb["hw_eta_exp"] = hw_gate_eta_exp.get(gb["name"], 0)
    # --- hw-cond feasibility mask: auto-derive
    # from the reachability estimate; cells where coupling · eff_amp_bound · T
    # < target_max at ANY gate are excluded from MIN-metric ckpt selection
    # (but still logged in val_record).  Cell-level mask = AND over per-gate
    # feasibility; a cell is INFEASIBLE if ANY of CD/CS/CR is infeasible at
    # that cell.  Prints the effective mask at init so the user sees exactly
    # which cells contribute to the MIN pass rule. ---
    hw_feasibility = None
    if hw_flag and getattr(args, "val_hw_grid", None):
        _eta_list, _omega_list = args.val_hw_grid
        _amp_baseline_by_gate = {gb["name"]: float(gb["cfg"].amp_bound) for gb in gate_bundles}
        _coupling_by_gate = {
            "CD": lambda _e: 1.0,
            "CR": lambda _e: float(_e),
            "CS": lambda _e: float(_e) ** 2 / 4.0,
        }
        hw_feasibility = {}
        _n_feasible = 0
        for _eta in _eta_list:
            for _omega in _omega_list:
                _per_gate_feas = {}
                for gb in gate_bundles:
                    _exp = int(gb["hw_eta_exp"])
                    _eta_scale = (_eta / float(args.eta_ref)) ** _exp
                    _amp_raw = _amp_baseline_by_gate[gb["name"]] * _omega * _eta_scale
                    _amp_eff = min(_amp_raw, HW_AMP_CAP_RAD_PER_US)
                    _coup = _coupling_by_gate[gb["name"]](_eta)
                    # Per-gate T (v1-realistic).  Under scalar --duration-us this
                    # is identical for every gate → same value as before the patch.
                    _reach = _coup * _amp_eff * float(gb["T_us_effective"])
                    _target = HW_GATE_TARGET_MAX[gb["name"]]
                    _per_gate_feas[gb["name"]] = bool(_reach >= _target)
                _cell_feas = all(_per_gate_feas.values())
                hw_feasibility[(float(_eta), float(_omega))] = {
                    **_per_gate_feas,
                    "cell_feasible": _cell_feas,
                }
                if _cell_feas:
                    _n_feasible += 1
        _n_cells = len(hw_feasibility)
        print(
            f"[unified][hw-cond] feasibility mask (HW_AMP_CAP={HW_AMP_CAP_RAD_PER_US} rad/µs; "
            f"target_max CD/CS/CR={HW_GATE_TARGET_MAX}): "
            f"{_n_feasible}/{_n_cells} cells feasible for MIN-metric ckpt selection"
        )
        for (_eta, _omega), _v in sorted(hw_feasibility.items()):
            _marker = "F" if _v["cell_feasible"] else "-"
            _gate_msgs = "  ".join(f"{g}:{'Y' if _v[g] else 'N'}" for g in ("CD", "CS", "CR"))
            print(f"[unified][hw-cond]   [{_marker}]  (η={_eta:.4f}, Ω={_omega:.4f})  {_gate_msgs}")
        if _n_feasible == 0:
            raise SystemExit(
                "[unified][hw-cond] NO cells are feasible under the mask — MIN metric would "
                "have no support.  Check --eta-*/--omega-* ranges vs HW_GATE_TARGET_MAX + "
                "HW_AMP_CAP_RAD_PER_US in scripts/train_fno_end2end_lindblad.py."
            )
        # Cache on args for the val loop.
        args._hw_feasibility = hw_feasibility

    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr))
    opt_state = optimizer.init(params)

    log = {
        "args": {
            "model_type": args.model_type,
            "unified_mode": True,
            "unified_gates": gate_names,
            "unified_onehot_dim": int(UNIFIED_ONEHOT_DIM),
            "c_in_base": int(c_in_base),
            "c_in_unified": int(c_in_unified),
            "unified_gamma_cond": bool(gamma_cond),
            "gamma_low": float(args.gamma_low) if gamma_cond else None,
            "gamma_high": float(args.gamma_high) if gamma_cond else None,
            "unified_T_cond": bool(T_cond),
            "T_low": float(args.T_low) if T_cond else None,
            "T_high": float(args.T_high) if T_cond else None,
            "amp_penalty_basis": args.amp_penalty_basis,
            "warm_start_new_channel_init_scale": float(args.warm_start_new_channel_init_scale),
            "multi_scalar_gamma": bool(getattr(args, "multi_scalar_gamma", False)),
            "multi_scalar_T": bool(getattr(args, "multi_scalar_T", False)),
            "drift_phase_channel": bool(drift_flag),
            "drift_phase_delta_rad_per_us": drift_delta if drift_flag else None,
            "film_conditioning": bool(film_flag),
            "film_hidden_dim": int(args.film_hidden_dim) if film_flag else None,
            "film_init_scale": float(args.film_init_scale) if film_flag else None,
            "film_inputs": args.film_inputs if film_flag else None,
            "film_cond_dim": int(film_cond_dim) if film_flag else None,
            "film_include_gate": bool(film_include_gate) if film_flag else None,
            "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
            "gamma": args.gamma,
            "duration_us": args.duration_us,
            # v1-realistic per-gate T + amp (2026-08-20; PER_GATE_T_PATCH.md
            # §3.6).  Always populated as {gate: T_effective}, even when
            # scalar --duration-us was used — in that case all values are
            # identical.  Downstream eval scripts read from _by_gate so they
            # don't have to branch on scalar vs per-gate.
            "duration_us_by_gate": {gb["name"]: float(gb["T_us_effective"]) for gb in gate_bundles},
            "amp_bound_by_gate": {
                gb["name"]: float(gb["amp_bound_effective"]) for gb in gate_bundles
            },
            "duration_us_cd": getattr(args, "duration_us_cd", None),
            "duration_us_cs": getattr(args, "duration_us_cs", None),
            "duration_us_cr": getattr(args, "duration_us_cr", None),
            "amp_bound_cd": getattr(args, "amp_bound_cd", None),
            "amp_bound_cs": getattr(args, "amp_bound_cs", None),
            "amp_bound_cr": getattr(args, "amp_bound_cr", None),
            "batch_per_gate": args.batch_per_gate,
            "n_gates": n_gates,
            "total_batch": args.batch_per_gate * n_gates,
            "n_steps": args.n_steps,
            "lr": args.lr,
            "lambda_smooth": args.lambda_smooth,
            "lambda_amp": args.lambda_amp,
            "lambda_fock": args.lambda_fock,
            "n_bound": args.n_bound,
            "val_every": args.val_every,
            "val_alpha_indices": [int(s) for s in args.val_alpha_indices.split(",")],
            "val_T_grid": getattr(args, "val_T_grid", None),
            "hw_cond": bool(hw_flag),
            "eta_low": float(args.eta_low) if hw_flag else None,
            "eta_high": float(args.eta_high) if hw_flag else None,
            "eta_ref": float(args.eta_ref) if hw_flag else None,
            "omega_low": float(args.omega_low) if hw_flag else None,
            "omega_high": float(args.omega_high) if hw_flag else None,
            "val_hw_grid": (
                {"eta_list": args.val_hw_grid[0], "omega_list": args.val_hw_grid[1]}
                if getattr(args, "val_hw_grid", None)
                else None
            ),
            "hw_gate_eta_exp": (
                {gb["name"]: int(gb["hw_eta_exp"]) for gb in gate_bundles} if hw_flag else None
            ),
            "hw_obs_effective": bool(hw_obs_effective_flag),
            "hw_loss_cell_weights": bool(hw_cell_weights_flag),
            "hw_cell_weight_value": float(getattr(args, "hw_cell_weight_value", 1.0)),
            "gate_loss_weights": (
                {k: float(v) for k, v in gate_weight_by_name.items()} if gate_weights_flag else None
            ),
            "hw_amp_cap": (float(HW_AMP_CAP_RAD_PER_US) if hw_flag else None),
            "hw_gate_target_max": (
                {k: float(v) for k, v in HW_GATE_TARGET_MAX.items()} if hw_flag else None
            ),
            "hw_feasibility_mask": (
                {
                    f"eta={eta:.4f},omega={omega:.4f}": v
                    for (eta, omega), v in (getattr(args, "_hw_feasibility", None) or {}).items()
                }
                if hw_flag and getattr(args, "val_hw_grid", None)
                else None
            ),
            "per_gate": [
                {
                    "name": gb["name"],
                    "yaml": gb["yaml_path"],
                    "fixture_glob": gb["fixture_glob"],
                    "alpha_low": gb["alpha_low"],
                    "alpha_high": gb["alpha_high"],
                    "onehot_idx": gb["onehot_idx"],
                    "val_alphas": gb["val_alphas"].tolist(),
                    "amp_bound": gb["cfg"].amp_bound,
                    "interval_size": gb["cfg"].interval_size,
                    "hamiltonian_model": gb["cfg"].hamiltonian_model,
                    "target_name": gb["cfg"].target_name,
                }
                for gb in gate_bundles
            ],
            "seed": args.seed,
        },
        "n_params": n_params(params),
        "fno_config": fno_config,
        "train_steps": [],
        "val_checkpoints": [],
    }

    best_val_combined = -float("inf")
    best_val_step = 0
    t_start = time.perf_counter()
    np_rng = np.random.default_rng(args.seed)

    for step in range(1, args.n_steps + 1):
        # Per-gate: sample its own α range, build obs + U_target, call loss_grad.
        # Grads accumulated across gates then averaged before the Adam step.
        #
        # NOTE on DESIGN §3 "stratified batch=6 (2/gate)": functionally
        # equivalent, but NOT a literal mixed batch=6 fed to a single loss
        # call.  A mixed batch would require gate-dispatched physics inside
        # the JIT'd loss (lax.switch per sample → 3× compile blow-up and
        # awkward remat).  Instead each gate runs its own JIT'd loss_grad
        # closure (closed over that gate's H_d/H1/H2), producing per-gate
        # grads that we sum-then-average before Adam.  With grad averaging
        # the effective per-gate weight is 1/n_gates, matching what a
        # stratified batch=6 with mean-over-samples-loss would give — LR
        # from the single-gate LF-FNO recipe (5e-4) transfers unchanged.
        total_grads = None
        _sum_gate_weights = 0.0  # accumulates Σ w_gate for gate-loss-weights aggregation
        per_gate_step = {}
        for gb in gate_bundles:
            alphas_b = np_rng.uniform(gb["alpha_low"], gb["alpha_high"], size=args.batch_per_gate)
            if gamma_cond:
                # Phase-5 v0: per-sample γ_hz ~ U[low, high]; γ_norm =
                # (γ − 20) / 20 threads through the obs channel and the
                # Lindblad propagator argument in the loss-grad closure.
                gammas_b = np_rng.uniform(
                    args.gamma_low, args.gamma_high, size=args.batch_per_gate
                ).astype(np.float64)
                gamma_norm_b = ((gammas_b - 20.0) / 20.0).astype(np.float32)
            else:
                gammas_b = None
                gamma_norm_b = None
            if T_cond:
                # Phase-5 v1: per-sample T_us ~ U[T_low, T_high]; derive
                # dt = T/num_intervals and amp = orig_amp*orig_dt/dt
                # (amp·dt-invariance rescale) per sample; thread T_norm
                # into obs AND (dt, amp) into the loss-grad JIT args.
                #
                # Why amp·dt invariant (and not amp fixed, or amp·√dt)?
                # Physics: per Trotter step the max drive-rotation
                # contribution is amp·dt (integrated H₁/H₂ * step time).
                # Over num_intervals=200 steps at fixed amp·dt, the max
                # cumulative rotation is num_intervals·(amp·dt) = 200 ·
                # 1.5 = 300 rad — the "reachable α set."  Preserving
                # amp·dt keeps this reachable set CONSTANT across T,
                # which matters because our α ranges (CD [0.05, 0.50],
                # CR [0.10, 0.50], CS [0.05, 0.40]) must stay
                # achievable at every T in [T_low, T_high].  Alternative
                # choices:
                #   · amp fixed → max reachable α scales linearly with T
                #     (shrinks below α_max at low T, wastes amp headroom
                #     at high T).  Rejected: would need per-T α ranges.
                #   · amp·√dt fixed → no physical motivation; would come
                #     from a stochastic/diffusive scaling but the drive
                #     is coherent, integrates linearly in dt per step.
                # Caveat honesty: amp·dt invariance is a training-time
                # NORMALIZATION choice, not a physics requirement.  It
                # keeps the reachable set constant, but the LEARNED
                # optimal pulse might prefer a different amp·T balance
                # across T values (e.g. use lower amp when T is large
                # even if extra amp is available).  If Phase-5 v1's
                # T=300 numbers underperform the T=300 specialist by
                # more than the T=100 gap suggests, revisit this
                # convention as a candidate suspect (V1_SCOPE.md §7 R6).
                T_us_b = np_rng.uniform(args.T_low, args.T_high, size=args.batch_per_gate).astype(
                    np.float64
                )
                num_intervals = gb["cfg"].num_intervals
                dt_b = (T_us_b / float(num_intervals)).astype(np.float64)
                amp_b = (gb["orig_amp"] * gb["orig_dt"] / dt_b).astype(np.float64)
                # T_norm ∈ [-1, +1] linear remap over the training range
                # (matches build_obs_batch's t_norm expectation).
                t_norm_b = (2.0 * (T_us_b - args.T_low) / (args.T_high - args.T_low) - 1.0).astype(
                    np.float32
                )
            else:
                T_us_b = None
                dt_b = None
                amp_b = None
                t_norm_b = None
            # hw-cond (2026-08-15 scope pivot): per-sample η, Ω sampling.
            # v1 hw-cond scope: T fixed (--unified-T-cond OFF); dt_b constant
            # at yaml-native rescale for --duration-us; amp_b per-sample via
            # hw formula = amp_bound_baseline · Ω · (η/η_ref)^gate_eta_exp.
            # gate_eta_exp: CD=0 (η-independent per cd_v1), CR=1 (g_eff=η),
            # CS=2 (g=η²/4).  Applied as pulse multiplier via loss_grad's
            # per-sample amp_bound_batch (mathematically equivalent to per-
            # sample H1 rebuild; proved in test_hw_cond_pulse_multiplier_
            # equivalence.py).
            if hw_flag:
                eta_b = np_rng.uniform(
                    args.eta_low, args.eta_high, size=args.batch_per_gate
                ).astype(np.float64)
                omega_b = np_rng.uniform(
                    args.omega_low, args.omega_high, size=args.batch_per_gate
                ).astype(np.float64)
                eta_norm_b = (
                    2.0 * (eta_b - args.eta_low) / (args.eta_high - args.eta_low) - 1.0
                ).astype(np.float32)
                omega_norm_b = (
                    2.0 * (omega_b - args.omega_low) / (args.omega_high - args.omega_low) - 1.0
                ).astype(np.float32)
                # per-gate H1 exponent on (η/η_ref): p=0 CD, p=1 CR, p=2 CS
                gate_eta_exp = int(gb["hw_eta_exp"])
                eta_gate_scale = (eta_b / float(args.eta_ref)) ** gate_eta_exp
                # baseline amp_bound is the yaml-native amp_bound at --duration-us
                # (already rescaled at env build); multiplier = Ω · (η/η_ref)^p.
                amp_bound_baseline = float(gb["cfg"].amp_bound)
                dt_baseline = float(gb["cfg"].interval_size)
                # HARD CLAMP on eff amp_bound (unphysical-drive
                # safeguard).  Reported to log as amp_bound_effective_mean AND
                # amp_bound_raw_mean so post-run analysis can tell how often the
                # clamp fired.
                amp_b_hw_raw = amp_bound_baseline * omega_b * eta_gate_scale
                amp_b_hw = np.clip(amp_b_hw_raw, 0.0, HW_AMP_CAP_RAD_PER_US).astype(np.float64)
                dt_b_hw = np.full((args.batch_per_gate,), dt_baseline, dtype=np.float64)
                # Under v1 hw-cond scope T_cond is OFF; hw takes over dt_b/amp_b.
                dt_b = dt_b_hw
                amp_b = amp_b_hw
                # --- Ω_norm obs channel: nominal OR effective (2026-08-16
                # --hw-obs-effective).  Nominal path is unchanged (omega_norm_b
                # computed above at gate-agnostic scope).  Effective path
                # reports the post-clamp Ω per gate — Ω_eff = amp_b_hw /
                # (amp_baseline · eta_gate_scale), i.e. the Ω the physics
                # actually delivers.  Same 1 scalar channel; value differs
                # per gate at cells where the clamp fires.  Gate-agnostic
                # cells (no clamp) give Ω_eff == Ω exactly.
                if hw_obs_effective_flag:
                    _omega_eff_gate = amp_b_hw / (amp_bound_baseline * eta_gate_scale)
                    omega_norm_b_gate = (
                        2.0
                        * (_omega_eff_gate - args.omega_low)
                        / (args.omega_high - args.omega_low)
                        - 1.0
                    ).astype(np.float32)
                else:
                    # Pre-flag path: obs sends nominal Ω regardless of gate/clamp.
                    omega_norm_b_gate = omega_norm_b
                # --- hw-loss-cell-weights (2026-08-16 targeted-resume fix) ---
                # Binned: w = 2.0 if (η ≥ 0.12 AND Ω ≤ 0.75), else 1.0.  Per-
                # batch normalize so mean(w_norm) = 1.0 (preserves lr).  Region
                # rule is gate-agnostic (depends only on sampled η, Ω).  Sample
                # weights same across gates for the same rng draw; but rng is
                # per-gate here so each gate's batch has its own draw.
                if hw_cell_weights_flag:
                    _in_boost = (eta_b >= 0.12) & (omega_b <= 0.75)
                    _boost_value = float(getattr(args, "hw_cell_weight_value", 1.0))
                    _w_raw = np.where(_in_boost, _boost_value, 1.0).astype(np.float64)
                    _w_mean = float(_w_raw.mean())
                    # _w_mean is always > 0 (min value is 1.0), so division safe.
                    sample_weights_b = (_w_raw / _w_mean).astype(np.float32)
                    _sample_weights_boost_frac = float(_in_boost.mean())
                    _sample_weights_mean_pre_norm = _w_mean
                else:
                    sample_weights_b = None
                    _sample_weights_boost_frac = None
                    _sample_weights_mean_pre_norm = None
            else:
                eta_b = None
                omega_b = None
                eta_norm_b = None
                omega_norm_b = None
                omega_norm_b_gate = None
                sample_weights_b = None
                _sample_weights_boost_frac = None
                _sample_weights_mean_pre_norm = None
            # Multi-scalar extras (V1_POSTMORTEM §15.4): if the flag is on,
            # feed the SAME γ_norm / t_norm values used above as the source of
            # the 4-channel Fourier extras appended at end of obs.
            ms_gn_b = gamma_norm_b if (multi_gamma_flag and gamma_cond) else None
            ms_tn_b = t_norm_b if (multi_T_flag and T_cond) else None
            # Drift-phase channel (V1_POSTMORTEM §20.6 Path (i) Option B):
            # per-sample drift_phase_rad = Δ · T_us where Δ is device-level
            # (identical across gates, checked at init).  T_us_b is None when
            # T_cond is off; drift_flag requires T_cond (guardrail at parse),
            # so drift_b is None iff drift_flag is False.
            drift_b = (drift_delta * T_us_b).astype(np.float32) if drift_flag else None
            obs_arr = build_obs_batch(
                gb["env"],
                alphas_b,
                gate_onehot=gb["onehot_vec"],
                gamma_norm=gamma_norm_b,
                t_norm=t_norm_b,
                multi_scalar_gamma_norm=ms_gn_b,
                multi_scalar_t_norm=ms_tn_b,
                drift_phase_rad=drift_b,
                eta_norm=eta_norm_b,
                omega_norm=omega_norm_b_gate,
            )
            U_target_batch = jnp.stack(
                [
                    build_target(
                        gb["cfg"].target_name,
                        cutoff=gb["cfg"].cutoff,
                        dtype=jnp.complex128,
                        **_target_kwargs(gb["cfg"].target_name, float(a), gb["target_phi"]),
                    )
                    for a in alphas_b
                ]
            )
            obs_j = jnp.asarray(obs_arr)
            # FiLM conditioning vector (V1_POSTMORTEM.md §19 + §19.11):
            #   base   = (γ_norm, T_norm) raw or 8-dim multi-scalar encoding
            #   + gate = this gate's one-hot (UNIFIED_ONEHOT_DIM=3) when
            #            --film-include-gate is on (§19.11 CR-bottleneck fix)
            # Only computed when the FiLM flag is on; JIT-baked into
            # fno_film_forward via cond_batch, no fallback path when off.
            if film_flag:
                if args.film_inputs == "multi_scalar":
                    cond_b = np.concatenate(
                        [_multi_scalar_encoding(gamma_norm_b), _multi_scalar_encoding(t_norm_b)],
                        axis=-1,
                    ).astype(np.float32)  # (B, 8)
                else:
                    cond_b = np.stack([gamma_norm_b, t_norm_b], axis=-1).astype(
                        np.float32
                    )  # (B, 2)
                if film_include_gate:
                    onehot_b = np.broadcast_to(
                        gb["onehot_vec"][None, :].astype(np.float32),
                        (cond_b.shape[0], UNIFIED_ONEHOT_DIM),
                    )
                    cond_b = np.concatenate([cond_b, onehot_b], axis=-1)
                cond_j = jnp.asarray(cond_b)
            # Dispatch on (gamma_cond, T_cond); T_cond requires gamma_cond
            # (guardrail at top of _unified_main).
            # NB: dispatch fans out on (T_cond+film, per_sample_T) × (cell_wts).
            # cell_weights extend the JIT signature by one arg (sample_weights_batch).
            if T_cond and film_flag and hw_cell_weights_flag:
                (g_loss, g_fids), g_grads = gb["loss_grad"](
                    params,
                    obs_j,
                    U_target_batch,
                    jnp.asarray(gammas_b),
                    jnp.asarray(dt_b),
                    jnp.asarray(amp_b),
                    cond_j,
                    jnp.asarray(sample_weights_b),
                )
            elif T_cond and film_flag:
                (g_loss, g_fids), g_grads = gb["loss_grad"](
                    params,
                    obs_j,
                    U_target_batch,
                    jnp.asarray(gammas_b),
                    jnp.asarray(dt_b),
                    jnp.asarray(amp_b),
                    cond_j,
                )
            elif effective_per_sample_T and hw_cell_weights_flag:
                # hw-cond path with cell weights: 7-arg call.
                (g_loss, g_fids), g_grads = gb["loss_grad"](
                    params,
                    obs_j,
                    U_target_batch,
                    jnp.asarray(gammas_b),
                    jnp.asarray(dt_b),
                    jnp.asarray(amp_b),
                    jnp.asarray(sample_weights_b),
                )
            elif effective_per_sample_T:
                # T_cond path OR hw-cond path (both build per_sample_T=True
                # loss_grad; hw uses constant dt_b + per-sample amp_b).
                (g_loss, g_fids), g_grads = gb["loss_grad"](
                    params,
                    obs_j,
                    U_target_batch,
                    jnp.asarray(gammas_b),
                    jnp.asarray(dt_b),
                    jnp.asarray(amp_b),
                )
            elif gamma_cond:
                gamma_hz_j = jnp.asarray(gammas_b)
                (g_loss, g_fids), g_grads = gb["loss_grad"](
                    params, obs_j, U_target_batch, gamma_hz_j
                )
            else:
                (g_loss, g_fids), g_grads = gb["loss_grad"](params, obs_j, U_target_batch)
            g_loss.block_until_ready()
            per_gate_step[gb["name"]] = {
                "loss": float(g_loss),
                "mean_noisy_F_train": float(jnp.mean(g_fids)),
                "alphas_sampled": alphas_b.tolist(),
            }
            if gammas_b is not None:
                per_gate_step[gb["name"]]["gammas_sampled"] = gammas_b.tolist()
                per_gate_step[gb["name"]]["gamma_mean"] = float(np.mean(gammas_b))
                per_gate_step[gb["name"]]["gamma_std"] = (
                    float(np.std(gammas_b, ddof=1)) if len(gammas_b) > 1 else 0.0
                )
            if T_us_b is not None:
                per_gate_step[gb["name"]]["T_us_sampled"] = T_us_b.tolist()
                per_gate_step[gb["name"]]["T_mean"] = float(np.mean(T_us_b))
                per_gate_step[gb["name"]]["T_std"] = (
                    float(np.std(T_us_b, ddof=1)) if len(T_us_b) > 1 else 0.0
                )
            if eta_b is not None:
                per_gate_step[gb["name"]]["eta_sampled"] = eta_b.tolist()
                per_gate_step[gb["name"]]["eta_mean"] = float(np.mean(eta_b))
                per_gate_step[gb["name"]]["omega_sampled"] = omega_b.tolist()
                per_gate_step[gb["name"]]["omega_mean"] = float(np.mean(omega_b))
                # Effective per-sample amp_bound (after HW_AMP_CAP clamp) vs
                # raw pre-clamp value — post-run analysis can measure how
                # often the clamp fired per gate.
                per_gate_step[gb["name"]]["amp_bound_effective_mean"] = float(np.mean(amp_b))
                per_gate_step[gb["name"]]["amp_bound_raw_mean"] = float(np.mean(amp_b_hw_raw))
                per_gate_step[gb["name"]]["amp_bound_clamp_fraction"] = float(
                    np.mean(amp_b_hw_raw > HW_AMP_CAP_RAD_PER_US)
                )
            if _sample_weights_boost_frac is not None:
                per_gate_step[gb["name"]]["sample_weights_boost_frac"] = _sample_weights_boost_frac
                per_gate_step[gb["name"]]["sample_weights_mean_pre_norm"] = (
                    _sample_weights_mean_pre_norm
                )
            # --- gate-loss-weights aggregation (2026-08-16).  Multiply g_grads
            # by w_gate (default 1.0) before summing; divide by Σ w_gate at
            # the end.  At all-1.0 defaults this is bit-exact vs the pre-flag
            # aggregation (mult by 1.0 is IEEE-754 identity).
            _w_gate = float(gate_weight_by_name.get(gb["name"], 1.0))
            _sum_gate_weights = _sum_gate_weights + _w_gate
            if _w_gate != 1.0:
                _scaled_grads = jax.tree_util.tree_map(lambda g, w=_w_gate: g * w, g_grads)
            else:
                _scaled_grads = g_grads
            if total_grads is None:
                total_grads = _scaled_grads
            else:
                total_grads = jax.tree_util.tree_map(lambda a, b: a + b, total_grads, _scaled_grads)

        # Average across gates so grad magnitude matches single-gate case.  At
        # default (all w=1) _sum_gate_weights == n_gates so this reproduces the
        # pre-flag arithmetic exactly.
        _sum_gw = _sum_gate_weights
        total_grads = jax.tree_util.tree_map(lambda g, s=_sum_gw: g / s, total_grads)
        updates, opt_state = optimizer.update(total_grads, opt_state)
        params = optax.apply_updates(params, updates)

        elapsed = time.perf_counter() - t_start
        step_log = {
            "step": int(step),
            "per_gate": per_gate_step,
            "mean_train_F_across_gates": float(
                np.mean([v["mean_noisy_F_train"] for v in per_gate_step.values()])
            ),
            "elapsed_s": elapsed,
        }
        log["train_steps"].append(step_log)
        if step <= 5 or step % 25 == 0:
            per_gate_msg = "  ".join(
                f"{name}:F={v['mean_noisy_F_train']:.3f}" for name, v in per_gate_step.items()
            )
            print(
                f"[train] step {step:>4d}/{args.n_steps}  {per_gate_msg}  "
                f"mean_F={step_log['mean_train_F_across_gates']:.4f}  elapsed={elapsed:.1f}s"
            )

        if step % args.val_every == 0 or step == args.n_steps:
            per_gate_val = {}
            # Val runs at the single (--gamma, --duration-us) anchor for
            # stable ckpt selection; (γ, T)-generalization tested at
            # eval-only time via slurm/eval_fno_unified.slurm with
            # different EVAL_GAMMA and (once v1 lands) EVAL_T.
            val_gamma_norm = (float(args.gamma) - 20.0) / 20.0 if gamma_cond else None
            # T anchor for val: use cfg.interval_size / cfg.amp_bound
            # (already reflect the --duration-us rescale done at env
            # build).  T_norm derived from args.duration_us against the
            # training [T_low, T_high] range; must sit inside the range
            # (else val is extrapolation and the ckpt-selection metric
            # is meaningless).
            if T_cond:
                T_anchor = float(args.duration_us)
                val_t_norm = 2.0 * (T_anchor - args.T_low) / (args.T_high - args.T_low) - 1.0
                if not (-1.0 <= val_t_norm <= 1.0):
                    raise SystemExit(
                        f"--duration-us={T_anchor} µs (val T anchor) is OUTSIDE the "
                        f"training range [{args.T_low}, {args.T_high}] — val would "
                        "extrapolate and ckpt-selection would be meaningless."
                    )
            else:
                val_t_norm = None
            # Multi-scalar val: at fixed anchor, the extras are computed from
            # the SAME γ_norm / t_norm scalars used above.
            val_ms_gamma = val_gamma_norm if (multi_gamma_flag and gamma_cond) else None
            val_ms_t = val_t_norm if (multi_T_flag and T_cond) else None
            # Drift-phase val (§20.6 Path (i) Option B): drift phase = Δ · T.
            # Under scalar --duration-us all gates share the same T so
            # val_drift is a scalar; under v1-realistic per-gate T each gate
            # has its own drift phase → dict indexed by gate name.  The
            # per-gate eval loop below reads the right value per iteration.
            # Bit-exact vs pre-patch: when all bundles share T_us_effective
            # (scalar --duration-us path), all dict values equal what the old
            # scalar formula would compute; the dict fallback resolves to the
            # same float per gate.
            if drift_flag:
                val_drift_by_gate = {
                    gb["name"]: drift_delta * float(gb["T_us_effective"]) for gb in gate_bundles
                }
            else:
                val_drift_by_gate = None
            # hw-cond val (2026-08-15 scope pivot): anchor at (η_ref, Ω=1)
            # which reproduces v0r behavior — no rescaling of amp_bound, no
            # η_gate_scale change.  η_norm and Ω_norm passed as obs channels.
            if hw_flag:
                val_eta_norm_anchor = (
                    2.0 * (float(args.eta_ref) - args.eta_low) / (args.eta_high - args.eta_low)
                    - 1.0
                )
                val_omega_norm_anchor = (
                    2.0 * (1.0 - args.omega_low) / (args.omega_high - args.omega_low) - 1.0
                )
            else:
                val_eta_norm_anchor = None
                val_omega_norm_anchor = None
            # FiLM val cond vector (V1_POSTMORTEM.md §19 + §19.11):
            # base (γ, T) part is anchor-fixed, gate one-hot part is per-gate.
            # Build the base row once outside the per-gate loop; append the
            # gate one-hot inside when --film-include-gate is on.
            if film_flag:
                if args.film_inputs == "multi_scalar":
                    val_cond_base = np.concatenate(
                        [
                            _multi_scalar_encoding(np.asarray(val_gamma_norm, dtype=np.float32)),
                            _multi_scalar_encoding(np.asarray(val_t_norm, dtype=np.float32)),
                        ]
                    ).astype(np.float32)  # (8,)
                else:
                    val_cond_base = np.array([val_gamma_norm, val_t_norm], dtype=np.float32)  # (2,)
            for gb in gate_bundles:
                if film_flag:
                    if film_include_gate:
                        val_cond_row = np.concatenate(
                            [val_cond_base, gb["onehot_vec"].astype(np.float32)]
                        )  # (base + UNIFIED_ONEHOT_DIM,)
                    else:
                        val_cond_row = val_cond_base
                    val_film_cond = np.broadcast_to(
                        val_cond_row[None, :], (len(gb["val_alphas"]), val_cond_row.shape[-1])
                    ).astype(np.float32)
                else:
                    val_film_cond = None
                # Per-gate drift-phase (v1-realistic per-gate T patch).  Under
                # scalar --duration-us all gates share the same drift phase so
                # val_drift_for_gate mirrors the pre-patch scalar; under per-
                # gate T each gate reads its own drift phase.
                val_drift_for_gate = (
                    val_drift_by_gate[gb["name"]] if val_drift_by_gate is not None else None
                )
                val = eval_held_out(
                    params,
                    fno_config["modes"],
                    gb["env"],
                    gb["val_alphas"],
                    gb["H_d"],
                    gb["H1"],
                    gb["H2"],
                    gb["cfg"].cutoff,
                    gb["cfg"].interval_size,
                    args.gamma,
                    gb["cfg"].amp_bound,
                    gb["cfg"].target_name,
                    gb["target_phi"],
                    gate_onehot=gb["onehot_vec"],
                    gamma_norm=val_gamma_norm,
                    t_norm=val_t_norm,
                    multi_scalar_gamma_norm=val_ms_gamma,
                    multi_scalar_t_norm=val_ms_t,
                    drift_phase_rad=val_drift_for_gate,
                    film_cond=val_film_cond,
                    eta_norm=val_eta_norm_anchor,
                    omega_norm=val_omega_norm_anchor,
                )
                per_gate_val[gb["name"]] = val

            combined_noisy = float(np.mean([v["noisy_F_mean"] for v in per_gate_val.values()]))
            val_record = {
                "step": int(step),
                "elapsed_s": elapsed,
                "per_gate": per_gate_val,
                "combined_noisy_F_mean": combined_noisy,
            }
            # --- multi-T val augmentation (V1_POSTMORTEM §20.9.2, 2026-08-14) ---
            # Default OFF (args.val_T_grid is None) → this block is a no-op;
            # per_gate_val / combined_noisy / val_record all remain the
            # single-T-anchor values computed above, so behavior is bit-exact
            # vs the pre-flag path (verified by test_val_T_grid_default_bit_
            # exact.py).  When ON: evaluates at every T in the grid (skipping
            # the anchor since we already have it), overrides combined_noisy
            # with MIN over T (min > mean because mean lets a collapsed edge-T
            # hide behind a strong anchor — §20.9.2 diagnosis), and augments
            # val_record with per-T-per-gate details for downstream analysis.
            if getattr(args, "val_T_grid", None):
                _T_anchor = float(args.duration_us)
                per_T_per_gate = {_T_anchor: per_gate_val}
                for _T_val in args.val_T_grid:
                    if _T_val == _T_anchor:
                        continue
                    per_T_per_gate[_T_val] = {}
                    _t_norm_T = 2.0 * (_T_val - args.T_low) / (args.T_high - args.T_low) - 1.0
                    _ms_t_T = _t_norm_T if (multi_T_flag and T_cond) else None
                    _drift_T = (drift_delta * _T_val) if drift_flag else None
                    for gb in gate_bundles:
                        # Mutate cfg for this T so build_obs_sequence sees the
                        # correct dt in reset_with_params; restored after loop.
                        _dt_T = _T_val / gb["cfg"].num_intervals
                        _amp_T = gb["orig_amp"] * gb["orig_dt"] / _dt_T
                        gb["cfg"].interval_size = _dt_T
                        gb["cfg"].amp_bound = _amp_T
                        if film_flag:
                            if args.film_inputs == "multi_scalar":
                                _cond_base_T = np.concatenate(
                                    [
                                        _multi_scalar_encoding(
                                            np.asarray(val_gamma_norm, dtype=np.float32)
                                        ),
                                        _multi_scalar_encoding(
                                            np.asarray(_t_norm_T, dtype=np.float32)
                                        ),
                                    ]
                                ).astype(np.float32)
                            else:
                                _cond_base_T = np.array(
                                    [val_gamma_norm, _t_norm_T], dtype=np.float32
                                )
                            _cond_row_T = (
                                np.concatenate([_cond_base_T, gb["onehot_vec"].astype(np.float32)])
                                if film_include_gate
                                else _cond_base_T
                            )
                            _film_cond_T = np.broadcast_to(
                                _cond_row_T[None, :],
                                (len(gb["val_alphas"]), _cond_row_T.shape[-1]),
                            ).astype(np.float32)
                        else:
                            _film_cond_T = None
                        _v_T = eval_held_out(
                            params,
                            fno_config["modes"],
                            gb["env"],
                            gb["val_alphas"],
                            gb["H_d"],
                            gb["H1"],
                            gb["H2"],
                            gb["cfg"].cutoff,
                            _dt_T,
                            args.gamma,
                            _amp_T,
                            gb["cfg"].target_name,
                            gb["target_phi"],
                            gate_onehot=gb["onehot_vec"],
                            gamma_norm=val_gamma_norm,
                            t_norm=_t_norm_T,
                            multi_scalar_gamma_norm=val_ms_gamma,
                            multi_scalar_t_norm=_ms_t_T,
                            drift_phase_rad=_drift_T,
                            film_cond=_film_cond_T,
                        )
                        per_T_per_gate[_T_val][gb["name"]] = _v_T
                # Restore each cfg to anchor T so downstream (next val steps,
                # any post-training eval) sees the recipe's configured values.
                for gb in gate_bundles:
                    _anchor_dt = _T_anchor / gb["cfg"].num_intervals
                    _anchor_amp = gb["orig_amp"] * gb["orig_dt"] / _anchor_dt
                    gb["cfg"].interval_size = _anchor_dt
                    gb["cfg"].amp_bound = _anchor_amp
                combined_per_T = {
                    _T: float(
                        np.mean(
                            [per_T_per_gate[_T][gb["name"]]["noisy_F_mean"] for gb in gate_bundles]
                        )
                    )
                    for _T in args.val_T_grid
                }
                combined_noisy = float(min(combined_per_T.values()))
                val_record["combined_noisy_F_mean"] = combined_noisy
                val_record["per_T_combined"] = {
                    str(_T): combined_per_T[_T] for _T in args.val_T_grid
                }
                val_record["per_T_per_gate"] = {
                    str(_T): {
                        _gn: {
                            "noisy_F_mean": per_T_per_gate[_T][_gn]["noisy_F_mean"],
                            "clean_F_mean": per_T_per_gate[_T][_gn]["clean_F_mean"],
                            "noisy_F_min": per_T_per_gate[_T][_gn]["noisy_F_min"],
                        }
                        for _gn in per_T_per_gate[_T]
                    }
                    for _T in args.val_T_grid
                }
            # --- multi-cell hw-grid val augmentation (2026-08-15 scope pivot) ---
            # Analog of multi-T val for the (η, Ω) grid.  Default OFF (args.
            # val_hw_grid is None) → no-op; anchor-only val is preserved.  When
            # ON: for each (η, Ω) cell != (η_ref, 1.0) anchor, run per-gate
            # eval with per-cell (eta_norm, omega_norm) obs channels and per-
            # cell amp_bound scaled by (η/η_ref)^gate_exp · Ω (mathematically
            # equivalent to per-sample H1 rebuild — proved in test_hw_cond_
            # pulse_multiplier_equivalence.py).  Best-ckpt selects on MIN
            # over cells.
            if getattr(args, "val_hw_grid", None):
                _eta_list, _omega_list = args.val_hw_grid
                _eta_anchor = float(args.eta_ref)
                _omega_anchor = 1.0
                _amp_base_by_gate = {gb["name"]: float(gb["cfg"].amp_bound) for gb in gate_bundles}
                per_hw_per_gate = {}  # {(η, Ω): {gate: eval_dict}}
                per_hw_per_gate[(_eta_anchor, _omega_anchor)] = per_gate_val
                for _eta in _eta_list:
                    _en = 2.0 * (_eta - args.eta_low) / (args.eta_high - args.eta_low) - 1.0
                    for _omega in _omega_list:
                        if _eta == _eta_anchor and _omega == _omega_anchor:
                            continue
                        # Nominal Ω_norm (used when --hw-obs-effective is OFF).
                        _on_nominal = (
                            2.0 * (_omega - args.omega_low) / (args.omega_high - args.omega_low)
                            - 1.0
                        )
                        per_hw_per_gate[(_eta, _omega)] = {}
                        for gb in gate_bundles:
                            _exp = int(gb["hw_eta_exp"])
                            _eta_scale = (float(_eta) / float(args.eta_ref)) ** _exp
                            # HARD CLAMP to HW_AMP_CAP_RAD_PER_US
                            # 2026-08-15 (matches training-loop clamp; see
                            # module docstring near HW_AMP_CAP_RAD_PER_US).
                            _amp_bound_cell = min(
                                _amp_base_by_gate[gb["name"]] * float(_omega) * _eta_scale,
                                HW_AMP_CAP_RAD_PER_US,
                            )
                            # --hw-obs-effective (2026-08-16): report per-gate
                            # post-clamp Ω_norm instead of nominal.  At cells
                            # where the clamp fires, this differs per gate.
                            if hw_obs_effective_flag:
                                _omega_eff_cell = _amp_bound_cell / (
                                    _amp_base_by_gate[gb["name"]] * _eta_scale
                                )
                                _on_cell = (
                                    2.0
                                    * (_omega_eff_cell - args.omega_low)
                                    / (args.omega_high - args.omega_low)
                                    - 1.0
                                )
                            else:
                                _on_cell = _on_nominal
                            _v_hw = eval_held_out(
                                params,
                                fno_config["modes"],
                                gb["env"],
                                gb["val_alphas"],
                                gb["H_d"],
                                gb["H1"],
                                gb["H2"],
                                gb["cfg"].cutoff,
                                gb["cfg"].interval_size,
                                args.gamma,
                                _amp_bound_cell,
                                gb["cfg"].target_name,
                                gb["target_phi"],
                                gate_onehot=gb["onehot_vec"],
                                gamma_norm=val_gamma_norm,
                                t_norm=val_t_norm,
                                multi_scalar_gamma_norm=val_ms_gamma,
                                multi_scalar_t_norm=val_ms_t,
                                drift_phase_rad=(
                                    val_drift_by_gate[gb["name"]]
                                    if val_drift_by_gate is not None
                                    else None
                                ),
                                film_cond=None,  # FiLM v1-only; incompatible with hw-cond
                                eta_norm=float(_en),
                                omega_norm=float(_on_cell),
                            )
                            per_hw_per_gate[(_eta, _omega)][gb["name"]] = _v_hw
                combined_per_hw = {}
                for cell, per_gate_cell in per_hw_per_gate.items():
                    combined_per_hw[cell] = float(
                        np.mean([per_gate_cell[gb["name"]]["noisy_F_mean"] for gb in gate_bundles])
                    )
                # MIN over FEASIBLE cells only.  Physics-
                # infeasible cells (per HW_GATE_TARGET_MAX reachability with
                # HW_AMP_CAP clamp) are still logged in per_hw_combined /
                # per_hw_per_gate for provenance, but they must NOT drag the
                # ckpt-selection metric (they're a physics limit, not a NN
                # failure).  Guaranteed nonempty by the init-time NO-cells-
                # feasible SystemExit.
                _feasibility = getattr(args, "_hw_feasibility", None) or {}
                _feasible_cells = [
                    cell
                    for cell in combined_per_hw
                    if _feasibility.get(cell, {}).get("cell_feasible", True)
                ]
                combined_noisy_min = float(min(combined_per_hw[c] for c in _feasible_cells))
                # If both val-T-grid and val-hw-grid are on (not v1 scope but
                # possible in future), the MIN is over the union.  Under v1
                # hw-cond scope T_cond is off ⇒ val_T_grid is None ⇒ this
                # simply replaces the anchor-only combined_noisy with the hw-
                # grid min.  Explicit: only overwrite if we haven't already
                # overwritten via val_T_grid (keeps semantics predictable).
                if not getattr(args, "val_T_grid", None):
                    combined_noisy = combined_noisy_min
                    val_record["combined_noisy_F_mean"] = combined_noisy
                # Serialize cells with str-keyed dicts for JSON compatibility.
                val_record["per_hw_combined"] = {
                    f"eta={eta:.4f},omega={omega:.4f}": val
                    for (eta, omega), val in combined_per_hw.items()
                }
                val_record["per_hw_per_gate"] = {
                    f"eta={eta:.4f},omega={omega:.4f}": {
                        _gn: {
                            "noisy_F_mean": per_hw_per_gate[(eta, omega)][_gn]["noisy_F_mean"],
                            "clean_F_mean": per_hw_per_gate[(eta, omega)][_gn]["clean_F_mean"],
                            "noisy_F_min": per_hw_per_gate[(eta, omega)][_gn]["noisy_F_min"],
                        }
                        for _gn in per_hw_per_gate[(eta, omega)]
                    }
                    for (eta, omega) in per_hw_per_gate
                }
                # Snapshot the feasibility mask into the val record so
                # downstream tooling (extract_stage2_*.py, paper figures)
                # sees exactly which cells drove the MIN metric.
                val_record["per_hw_feasibility"] = {
                    f"eta={eta:.4f},omega={omega:.4f}": _feasibility.get((eta, omega))
                    for (eta, omega) in per_hw_per_gate
                }
                val_record["min_over_feasible_cells"] = combined_noisy_min
                val_record["n_feasible_cells"] = len(_feasible_cells)
                val_record["n_total_cells"] = len(combined_per_hw)
            log["val_checkpoints"].append(val_record)
            per_gate_msg = "  ".join(
                f"{name}:n={v['noisy_F_mean']:.4f}/c={v['clean_F_mean']:.4f}"
                for name, v in per_gate_val.items()
            )
            if getattr(args, "val_T_grid", None):
                per_T_msg = "  ".join(
                    f"T{int(_T)}={val_record['per_T_combined'][str(_T)]:.4f}"
                    for _T in args.val_T_grid
                )
                print(
                    f"[val ] step {step:>4d}  min-T={combined_noisy:.4f}  "
                    f"({per_T_msg})  anchor: {per_gate_msg}"
                )
            elif getattr(args, "val_hw_grid", None):
                # per-cell combined values sorted for a deterministic line;
                # infeasible cells marked with a trailing "*" so the operator
                # sees at a glance which cells were excluded from the MIN.
                _feas = val_record.get("per_hw_feasibility", {})
                _cell_str = "  ".join(
                    f"{key}={val:.4f}{'' if _feas.get(key, {}).get('cell_feasible', True) else '*'}"
                    for key, val in sorted(val_record["per_hw_combined"].items())
                )
                _n_feas = val_record.get("n_feasible_cells")
                _n_tot = val_record.get("n_total_cells")
                print(
                    f"[val ] step {step:>4d}  min-hw(feas {_n_feas}/{_n_tot})="
                    f"{combined_noisy:.4f}  ({_cell_str})  anchor: {per_gate_msg}"
                )
            else:
                print(f"[val ] step {step:>4d}  {per_gate_msg}  combined_n={combined_noisy:.4f}")
            if combined_noisy > best_val_combined:
                best_val_combined = combined_noisy
                best_val_step = step
                best_params = jax.tree_util.tree_map(jnp.asarray, params)
                save_jax_fno_checkpoint(best_params, fno_config, args.out)
                print(
                    f"[val ] new best! combined_noisy_F_mean={best_val_combined:.4f} "
                    f"@ step {step}  saved to {args.out}"
                )
            args.log.write_text(json.dumps(log, indent=2))

    final_out = args.out.with_name(args.out.stem + "_final.zip")
    save_jax_fno_checkpoint(params, fno_config, final_out)
    print(
        f"\n[unified] training done.  best combined_noisy_F_mean={best_val_combined:.4f} "
        f"@ step {best_val_step}\n  best ckpt: {args.out}\n  final ckpt: {final_out}"
    )
    log["best_val_combined_noisy_F"] = best_val_combined
    log["best_val_step"] = best_val_step
    args.log.write_text(json.dumps(log, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--env-yaml", type=Path, default=PROJECT_ROOT / "configs" / "env" / "cd.yaml"
    )
    parser.add_argument(
        "--fixture-glob",
        type=str,
        default=str(PROJECT_ROOT / "tests" / "fixtures" / "CD" / "CD_*.json"),
        help="only used to pull the 49-midpoint α grid; no training on demos.",
    )
    parser.add_argument("--gamma", type=float, default=18.0)
    parser.add_argument(
        "--duration-us",
        type=float,
        default=None,
        help=(
            "Total pulse duration in microseconds. If set, num_intervals is kept "
            "fixed (from env yaml) and interval_size is rescaled to duration/num_intervals. "
            "amp_bound is auto-scaled so amp_bound * interval_size (the maximum drive "
            "area per timestep) is preserved, keeping any α achievable at the default T "
            "still achievable at the new T.  Applied UNIFORMLY across all unified gates."
        ),
    )
    # ---- v1-realistic per-gate T + amp overrides (2026-08-20, see PER_GATE_
    # T_PATCH.md).  All default to None → falls through to --duration-us
    # scalar → falls through to yaml-native.  Bit-exact-default when all
    # left at None (verified by test_per_gate_T_default_bit_exact.py).
    parser.add_argument(
        "--duration-us-cd",
        type=float,
        default=None,
        help="Per-gate T override for CD (µs); overrides --duration-us for CD only.",
    )
    parser.add_argument(
        "--duration-us-cs",
        type=float,
        default=None,
        help="Per-gate T override for CS (µs); overrides --duration-us for CS only.",
    )
    parser.add_argument(
        "--duration-us-cr",
        type=float,
        default=None,
        help="Per-gate T override for CR (µs); overrides --duration-us for CR only.",
    )
    parser.add_argument(
        "--amp-bound-cd",
        type=float,
        default=None,
        help=(
            "Per-gate amp_bound OVERRIDE for CD (rad/µs); applied AFTER the amp·dt "
            "rescale so it replaces the derived value.  Useful for v1-realistic "
            "regimes where the yaml-native rescale doesn't give the desired amp "
            "(e.g. CS T=1300 wants amp=0.1 rad/µs, not the rescale's ~0.23)."
        ),
    )
    parser.add_argument(
        "--amp-bound-cs",
        type=float,
        default=None,
        help="Per-gate amp_bound override for CS (rad/µs); see --amp-bound-cd help.",
    )
    parser.add_argument(
        "--amp-bound-cr",
        type=float,
        default=None,
        help="Per-gate amp_bound override for CR (rad/µs); see --amp-bound-cd help.",
    )
    parser.add_argument("--n-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-smooth", type=float, default=0.0)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument(
        "--alpha-low", type=float, default=0.05, help="lower bound of training α distribution"
    )
    parser.add_argument("--alpha-high", type=float, default=0.50)
    parser.add_argument(
        "--val-alpha-indices",
        type=str,
        default="0,12,24,36,48",
        help="midpoint indices used as fixed held-out validation set",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "fno_cd_end2end_lindblad.zip",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=PROJECT_ROOT / "analysis" / "fno_end2end" / "train_log.json",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help=(
            "If set, warm-start the FNO from this pickle checkpoint instead of random "
            "init. Architecture (c_in/c_out/width/modes/n_layers) must match. The "
            "optimizer state is still initialized fresh on the loaded params. Used "
            "for sweep variants where cold-start optimization fails — biases the run "
            "toward the source-γ solution; see analysis/fno_end2end/sweep_init_choice.md."
        ),
    )
    # ----- γ-conditioned pilot (phase-2, 2026-07-27) + LF-FNO (phase-2 §3.3, 2026-08-06) -----
    parser.add_argument(
        "--model-type",
        choices=("fno", "fno_gamma_conditioned", "lf_fno"),
        default="fno",
        help=(
            "fno (default) is the plain FNO trained at a single --gamma. "
            "fno_gamma_conditioned adds one input channel for γ_norm and "
            "samples γ ~ U[--gamma-low, --gamma-high] per batch element, "
            "so one trained model works across the whole γ range.  "
            "lf_fno keeps the plain FNO architecture but adds "
            "λ_amp‖pulse‖² + λ_fock·penalty(⟨n⟩(t) > N_bound) to the loss "
            "— Phase-2 DESIGN.md §3.3."
        ),
    )
    # ----- LF-FNO knobs (only used when --model-type lf_fno) -----
    parser.add_argument(
        "--lambda-amp",
        type=float,
        default=1e-3,
        help=(
            "Weight on the amplitude penalty term λ_amp · mean_t(pulse²).  "
            "Default 1e-3 acts as a mild safety net: FNO-direct's natural "
            "pulse rms ≈ 0.006 → mean_t(pulse²) ≈ 4e-5, so the penalty is "
            "≈ 4e-8 (six orders of magnitude below the fidelity term) unless "
            "the pulse blows up, at which point it starts pulling back.  "
            "DESIGN.md §4 Step C1 sweeps this over {0, 1e-4, 1e-3, 1e-2}."
        ),
    )
    parser.add_argument(
        "--lambda-fock",
        type=float,
        default=1e-2,
        help=(
            "Weight on the Fock-excursion penalty λ_fock · mean_t "
            "(max(⟨n⟩(t) - N_bound, 0))².  Default 1e-2 kicks in only when "
            "the trajectory transiently populates Fock levels above N_bound "
            "— FNO-direct's max ⟨n⟩ ≈ 0.05 at α = 0.25 (fock_excursion.md) "
            "puts it well below any reasonable N_bound, so a well-trained "
            "run pays essentially zero Fock penalty.  If the optimizer "
            "drifts toward BC-refine's regime (max ⟨n⟩ ≈ 12), the "
            "quadratic penalty grows fast and pulls back hard.  "
            "DESIGN.md §4 Step C2 sweeps this over {0, 1e-3, 1e-2, 1e-1}."
        ),
    )
    parser.add_argument(
        "--n-bound",
        type=float,
        default=3.0,
        help=(
            "Threshold Fock level for the LF penalty: only ⟨n⟩(t) above this "
            "counts.  Default 3.0 sits well above FNO-direct's natural "
            "max ⟨n⟩ ≈ 0.05 and well below BC-refine's ≈ 12 — a comfortable "
            "'stay in the low-Fock manifold' bound.  DESIGN.md §4 Step C3 "
            "sweeps this over {1, 2, 3, 5, ∞}."
        ),
    )
    # ----- FNO architecture knobs (defaults match the plain FNO-direct baseline) -----
    parser.add_argument(
        "--width",
        type=int,
        default=64,
        help=(
            "FNO channel width. Default 64 matches the plain FNO-direct "
            "baseline (jid266056: 553k params).  Compact LF-FNO ablation "
            "(DESIGN.md §6 deployability route) uses width=24."
        ),
    )
    parser.add_argument(
        "--n-layers",
        type=int,
        default=4,
        help=(
            "FNO spectral-conv block count. Default 4 matches the plain "
            "FNO-direct baseline.  Compact LF-FNO uses n_layers=3."
        ),
    )
    parser.add_argument(
        "--modes",
        type=int,
        default=16,
        help=(
            "FNO spectral-conv modes (rFFT modes kept per block).  Default 16 "
            "matches the plain FNO-direct baseline.  DESIGN.md §3.2 t-FNO "
            "would have varied this; §3.2 is FALSIFIED by Step A "
            "(step_a_rfft_comb.md, on-comb = 29.97%%) so we keep it at 16 "
            "for the compact LF-FNO ablation."
        ),
    )
    parser.add_argument(
        "--gamma-low",
        type=float,
        default=0.0,
        help="γ_hz lower bound of the training distribution (fno_gamma_conditioned only)",
    )
    parser.add_argument(
        "--gamma-high",
        type=float,
        default=40.0,
        help="γ_hz upper bound of the training distribution (fno_gamma_conditioned only)",
    )
    parser.add_argument(
        "--warm-start",
        type=Path,
        default=None,
        help=(
            "Pickle checkpoint used to warm-start a fno_gamma_conditioned model. "
            "May be either a plain-FNO checkpoint (lift-conv weight gets zero-padded "
            "for the new γ channel) or another γ-conditioned checkpoint (direct copy). "
            "For --model-type fno this arg is ignored — use --init-checkpoint instead."
        ),
    )
    parser.add_argument(
        "--eval-gamma-sweep",
        action="store_true",
        help=(
            "After training, run held-out eval at γ ∈ {0, 2, 6, 18, 40} Hz using the "
            "best-val-noisy-F checkpoint and dump per-γ fidelity to "
            "<out.parent>/eval_gamma_sweep.json. fno_gamma_conditioned only "
            "(plain FNO isn't γ-conditioned; would just report identical results)."
        ),
    )
    # ----- Phase-4 unified all-gate model (analysis/phase4_unified/DESIGN.md) -----
    parser.add_argument(
        "--unified-mode",
        action="store_true",
        help=(
            "Train one FNO across all three gates (CD, CS, CR) with a "
            "gate-one-hot appended to obs (c_in 69 → 72).  Per-step: "
            "stratified batch = (--batch-per-gate) × 3, one loss-grad per gate "
            "(closed over the gate's Hamiltonian), grads averaged across gates. "
            "Requires --model-type lf_fno.  Ignores --env-yaml, --fixture-glob, "
            "--alpha-low/--alpha-high, --batch-size, --init-checkpoint, "
            "--warm-start, --eval-gamma-sweep.  Per-gate defaults come from "
            "UNIFIED_GATE_SPEC in this file."
        ),
    )
    parser.add_argument(
        "--unified-gates",
        type=str,
        default="CD,CS,CR",
        help=(
            "Comma-separated ordered list of gates for --unified-mode.  Default "
            "'CD,CS,CR' matches the design's 3-way; a 2-gate subset ('CD,CS') "
            "trains fewer physics rollouts but keeps the one-hot layout at "
            "UNIFIED_ONEHOT_DIM=3 (unused slot stays zero) so the c_in shape "
            "remains 72 and any resulting ckpt is forward-compatible with a "
            "later full 3-gate ckpt."
        ),
    )
    parser.add_argument(
        "--batch-per-gate",
        type=int,
        default=2,
        help=(
            "Batch size PER GATE in --unified-mode; total batch = value × "
            "n_gates.  Default 2 (× 3 gates = 6 total) — matches the per-gate "
            "compact recipe's batch=2 for per-gate parity.  Ignored outside "
            "--unified-mode; use --batch-size there."
        ),
    )
    # ----- Phase-5 device-aware v0 (analysis/phase5_device_aware/DESIGN.md) -----
    parser.add_argument(
        "--unified-gamma-cond",
        action="store_true",
        help=(
            "Extend --unified-mode to also condition on γ_hz per sample "
            "(Phase-5 v0 device-aware).  Appends one γ_norm channel to "
            "obs after the gate one-hot (c_in 72 → 73) and samples γ_hz "
            "~ U[--gamma-low, --gamma-high] independently per sample "
            "per gate at training time.  Reuses --gamma-low/--gamma-high "
            "for the sampling range (default [0, 40] Hz).  Requires "
            "--unified-mode and --model-type lf_fno.  Val runs at the "
            "single --gamma anchor (default 18) for stable ckpt "
            "selection; γ-generalization tested at eval-only time via "
            "slurm/eval_fno_unified.slurm with different EVAL_GAMMA."
        ),
    )
    # ----- Phase-5 device-aware v1 (analysis/phase5_device_aware/V1_SCOPE.md) -----
    parser.add_argument(
        "--unified-T-cond",
        action="store_true",
        help=(
            "Extend --unified-gamma-cond to ALSO condition on T (gate "
            "duration µs) per sample (Phase-5 v1 device-aware).  Appends "
            "one T_norm channel after γ_norm (c_in 73 → 74) and samples "
            "T ~ U[--T-low, --T-high] independently per sample per gate. "
            "dt = T / num_intervals and amp_bound = orig_amp * orig_dt "
            "/ dt are computed per sample and threaded as JIT args into "
            "make_loss_grad_lf(per_sample_T=True).  Requires "
            "--unified-gamma-cond and --model-type lf_fno.  Val runs at "
            "the single (--gamma, --duration-us) anchor for stable ckpt "
            "selection; (γ, T)-generalization tested at eval-only time."
        ),
    )
    parser.add_argument(
        "--T-low",
        type=float,
        default=100.0,
        help=(
            "Lower bound of the training-time T (µs) uniform sampling "
            "distribution for --unified-T-cond.  Default 100 µs excludes "
            "the T=75 non-monotone pathology (Phase-3 duration_sweep) "
            "per V1_SCOPE.md §5."
        ),
    )
    parser.add_argument(
        "--T-high",
        type=float,
        default=300.0,
        help=(
            "Upper bound of the training-time T (µs) uniform sampling "
            "distribution for --unified-T-cond.  Default 300 µs matches "
            "the Phase-0 baseline; combined with T-low=100 this covers "
            "cycles 1-3 of the Δ · T = 2π drift cycle at Sydney's "
            "Δ = 0.0628 rad/µs (per V1_SCOPE.md §5 + §7 R2)."
        ),
    )
    parser.add_argument(
        "--amp-penalty-basis",
        choices=("pulse", "normalized"),
        default="pulse",
        help=(
            "Basis for the amp + smoothness penalty terms (V1_POSTMORTEM.md "
            "§9 Option 2 / §13, Cause-B fix).  Default 'pulse' preserves "
            "v0's shipped recipe byte-for-byte: penalties on `pulses = "
            "amp_bound * tanh(raw)`, so they scale with amp_bound² across T "
            "under amp·dt-invariance (the 9× asymmetry that made CD collapse "
            "first in v1 wide-T runs).  'normalized' computes penalties on "
            "the amp_bound-normalized pulse (equivalent to `tanh(raw)`) — "
            "removes the T-dependent asymmetry.  Bit-exact regression "
            "verified for the default by "
            "analysis/phase5_device_aware/test_amp_penalty_basis_invariance.py."
        ),
    )
    parser.add_argument(
        "--multi-scalar-gamma",
        action="store_true",
        help=(
            "Multi-scalar γ encoding (V1_POSTMORTEM.md §15.4/§15.5 mechanism "
            "fix — 2026-08-09).  When ON, appends 4 extra "
            "Fourier-basis channels — sin(π γ_n), cos(π γ_n), sin(2π γ_n), "
            "cos(2π γ_n) — after the T_norm channel in obs.  γ_norm itself "
            "remains at its existing position, so warm-start-from-prior "
            "checkpoints is preserved (extras are appended AT END, pad path "
            "adds columns only).  Requires --unified-gamma-cond.  Default OFF "
            "preserves current obs layout byte-for-byte.  Bit-exact regression "
            "verified by analysis/phase5_device_aware/"
            "test_multi_scalar_encoding_invariance.py."
        ),
    )
    parser.add_argument(
        "--multi-scalar-T",
        action="store_true",
        help=(
            "Multi-scalar T encoding (V1_POSTMORTEM.md §15.4/§15.5 mechanism "
            "fix).  Same idea as --multi-scalar-gamma but for T_norm.  4 Fourier "
            "extras appended AFTER γ-extras (if present) or AFTER T_norm.  "
            "Requires --unified-T-cond.  Default OFF preserves current obs "
            "layout byte-for-byte."
        ),
    )
    parser.add_argument(
        "--film-conditioning",
        action="store_true",
        help=(
            "FiLM (Feature-wise Linear Modulation) conditioning per V1_POST"
            "MORTEM.md §19 (Option C, 2026-08-11).  Adds a small MLP that "
            "reads (γ_norm, T_norm) and produces (scale, shift) affine "
            "parameters per FNO block, applied to the hidden state before "
            "GELU.  Requires --unified-mode + --unified-gamma-cond + "
            "--unified-T-cond.  Default OFF preserves v0/v1 recipe byte-"
            "for-byte.  Identity-at-init (--film-init-scale 0.0, default) "
            "means step-0 forward is bit-identical to the underlying FNO "
            "trunk — verified by "
            "analysis/phase5_device_aware/test_film_identity_at_init.py."
        ),
    )
    parser.add_argument(
        "--film-hidden-dim",
        type=int,
        default=64,
        help=(
            "FiLM MLP hidden width (V1_POSTMORTEM.md §19.2).  Only used "
            "when --film-conditioning is on.  Default 64 gives ~9.5k FiLM "
            "params at v0's width=24/n_layers=3 — ~16 %% of v0's total."
        ),
    )
    parser.add_argument(
        "--film-init-scale",
        type=float,
        default=0.0,
        help=(
            "Init scale for the FiLM MLP's FINAL-linear weights (V1_POST"
            "MORTEM.md §19.3).  Default 0.0 = strict identity: FiLM path "
            "reproduces the underlying FNO forward pass byte-for-byte at "
            "step 0, so warm-start-from-v0r preserves val_anchor = v0r's "
            "shipped 0.83.  Non-zero (> 0.0) lets FiLM contribute a small "
            "perturbation at step 0 — analogous to "
            "--warm-start-new-channel-init-scale for lift-conv pad."
        ),
    )
    parser.add_argument(
        "--film-inputs",
        choices=("raw", "multi_scalar"),
        default="raw",
        help=(
            "FiLM conditioning-vector shape (V1_POSTMORTEM.md §19.2).  "
            "'raw' (default) feeds (γ_norm, T_norm) directly to the FiLM "
            "MLP — cond_dim = 2, ~9.5k FiLM params.  'multi_scalar' "
            "expands each scalar via the same 4-basis Fourier encoding as "
            "--multi-scalar-{gamma,T} — cond_dim = 8, ~10k FiLM params.  "
            "'raw' is the natural first cut per §19.2 (the FiLM MLP's "
            "nonlinearity can learn its own basis).  Composes with "
            "--film-include-gate: raw+gate → cond_dim=5, multi_scalar+gate "
            "→ cond_dim=11 (see §19.11)."
        ),
    )
    parser.add_argument(
        "--drift-phase-channel",
        action="store_true",
        help=(
            "Append drift-phase (sin, cos) as 2 extra obs channels — the "
            "Path (i) Option B fix per V1_POSTMORTEM §20.6.  Drift phase = Δ · T "
            "(rad) computed per sample from the env's delta_rad_per_us "
            "and the sample's T_us.  2π-periodic sin/cos encoding is "
            "smooth across the integer-cycle wrap-around.  Channels "
            "appended AT END of obs so warm-start-from-v0r stays a "
            "prefix.  Requires --unified-mode + --unified-gamma-cond + "
            "--unified-T-cond (drift phase only informative when T "
            "varies).  Default OFF preserves v0/v1 recipe byte-for-byte "
            "— bit-exact verified by "
            "analysis/phase5_device_aware/test_drift_phase_channel_"
            "default_bit_exact.py."
        ),
    )
    parser.add_argument(
        "--film-include-gate",
        action="store_true",
        help=(
            "Append the UNIFIED_ONEHOT_DIM=3 gate one-hot to the FiLM "
            "conditioning vector (V1_POSTMORTEM.md §19.11).  Composes with "
            "--film-inputs: raw+gate → cond_dim=5, multi_scalar+gate → "
            "cond_dim=11.  Fixes the gate-blind-FiLM problem diagnosed in "
            "§19.10 (jid274046: same (scale, shift) affine applied to all "
            "three gates → FiLM tunes to CD's gradient, pushes CR out of "
            "basin).  With the one-hot, the FiLM MLP can produce different "
            "(scale, shift) per gate at the same (γ, T).  Requires "
            "--film-conditioning and --unified-mode.  Default OFF "
            "reproduces jid274046 bit-for-bit if needed."
        ),
    )
    parser.add_argument(
        "--val-T-grid",
        type=str,
        default="",
        help=(
            "Comma-separated T (µs) grid for multi-point val eval "
            "(V1_POSTMORTEM §20.9.2, 2026-08-14).  Default '' = OFF: val "
            "runs at the single --duration-us anchor and best-ckpt selects "
            "on that single-T combined_noisy_F_mean (byte-for-byte identical "
            "to the pre-flag path; verified by test_val_T_grid_default_bit_"
            "exact.py).  When set (e.g. '80,100,120'): val runs at every "
            "T in the grid, per-T combined = mean over gates of noisy_F_"
            "mean, and best-ckpt selects on MIN over T (min > mean because "
            "mean lets a collapsed edge-T hide behind a strong anchor).  "
            "--duration-us must be in the grid; all Ts must sit inside "
            "[--T-low, --T-high].  Requires --unified-T-cond.  The extra "
            "eval cost is len(grid) × the anchor eval — with default 5 α "
            "midpoints per gate this is ~2× wall for a 3-point grid."
        ),
    )
    # ----- Phase-5 v1 hw-cond (2026-08-15 scope change): superseded
    # flexible-T with hardware-parameter (η, Ω) conditioning at fixed
    # T = 100 µs.  Per V1_POSTMORTEM §20.9.3 / paper/OUTLINE.md §7.5 note.
    parser.add_argument(
        "--hw-cond",
        action="store_true",
        help=(
            "Enable hardware-parameter conditioning: 2 new obs channels "
            "(η_norm, Ω_norm) appended AT END of the obs stack, per-sample "
            "η ~ U[--eta-low, --eta-high] and Ω ~ U[--omega-low, --omega-"
            "high] threaded through the per-gate Hamiltonian coupling.  "
            "Interpretation A confirmed 2026-08-15: Ω is a DIMENSIONLESS "
            "scale factor on the baseline amp_bound (Ω_center=1 ↔ current "
            "amp_bound = 3.0 rad/µs at T = 100).  Per-gate H1 exponent on "
            "(η / η_ref) at η_ref=0.083 (Sydney yaml native): CD → 0 (η-"
            "independent per cd_v1); CR → 1 (g_eff = η); CS → 2 (g = η²/4).  "
            "Applied as a per-sample pulse-multiplier before propagate_"
            "lindblad (mathematically equivalent to rebuilding H1 per "
            "sample, ~100× faster; equivalence proved by test_hw_cond_"
            "pulse_multiplier_equivalence.py).  Default OFF preserves "
            "prior recipes byte-for-byte (test_hw_cond_default_bit_exact.py).  "
            "Requires --unified-mode + --unified-gamma-cond.  Incompatible "
            "with --unified-T-cond in v1 scope (T fixed at 100 µs)."
        ),
    )
    parser.add_argument(
        "--eta-low",
        type=float,
        default=0.05,
        help="η lower bound of the hw-cond training distribution (default 0.05).",
    )
    parser.add_argument(
        "--eta-high",
        type=float,
        default=0.15,
        help="η upper bound of the hw-cond training distribution (default 0.15).",
    )
    parser.add_argument(
        "--eta-ref",
        type=float,
        default=0.083,
        help=(
            "Reference η at which the frozen H1 tensors were built (Sydney "
            "yaml native).  Per-sample H1 rescaling uses (η_sample / η_ref)^p "
            "per gate exponent.  Default 0.083 matches configs/env/*.yaml."
        ),
    )
    parser.add_argument(
        "--omega-low",
        type=float,
        default=0.5,
        help=(
            "Ω lower bound of the hw-cond training distribution (dimensionless "
            "scale factor on baseline amp_bound).  Default 0.5 = 17 %% of Sydney "
            "Ωj under the paper's §7.5.2 amp disclosure."
        ),
    )
    parser.add_argument(
        "--omega-high",
        type=float,
        default=2.0,
        help=(
            "Ω upper bound of the hw-cond training distribution.  Default 2.0 "
            "= 68 %% of Sydney Ωj under the paper's §7.5.2 amp disclosure."
        ),
    )
    parser.add_argument(
        "--val-hw-grid",
        type=str,
        default="",
        help=(
            "Semicolon-separated 2-list 'eta_list;omega_list' where each is a "
            "comma-separated float list.  E.g. '0.05,0.083,0.15;0.5,1.0,2.0' → "
            "3 × 3 = 9-cell (η, Ω) val grid at γ = --gamma.  Default '' = OFF "
            "(anchor-only val at η_ref, Ω=1).  When set: val runs at every "
            "grid cell, per-cell combined = mean over gates of noisy_F_mean, "
            "best-ckpt selects on MIN over cells.  Reuses the multi-val "
            "machinery from --val-T-grid (§20.9.2).  Requires --hw-cond.  "
            "(η_ref, 1.0) MUST be present in the grid — provides the "
            "anchor per_gate row for schema compatibility with the "
            "extractor and downstream tools."
        ),
    )
    parser.add_argument(
        "--hw-loss-cell-weights",
        action="store_true",
        help=(
            "Enable per-sample loss weight based on the (η, Ω) region "
            "(2026-08-16 targeted-resume fix for jid274825's weak corner "
            "cell (η=0.15, Ω=0.5)).  Boost weight (see --hw-cell-weight-value) "
            "applied to samples with (η ≥ 0.12 AND Ω ≤ 0.75); 1.0 elsewhere.  "
            "BINNED (not smooth): matches spec literally; no gradient "
            "discontinuity since the weight is per-sample not per-timestep.  "
            "Per-batch normalization: w_norm = w / w.mean() so mean(w_norm) "
            "= 1.0 exactly per batch, preserving lr semantics.  Applied to "
            "the fidelity term ONLY (not λ_amp / λ_fock / λ_smooth "
            "regularizers — weighting them would distort the global reg "
            "scale per cell).  Requires --hw-cond.  Default OFF preserves "
            "the pre-flag recipe byte-for-byte (proved by test_hw_cond_"
            "default_bit_exact.py).  Even when this flag IS on, the boost "
            "multiplier defaults to 1.0 (--hw-cell-weight-value default), "
            "so the composite recipe is still a no-op unless the user opts "
            "into a > 1.0 boost value."
        ),
    )
    parser.add_argument(
        "--hw-cell-weight-value",
        type=float,
        default=1.0,
        help=(
            "Boost multiplier for the --hw-loss-cell-weights boost region "
            ".  Default 1.0 = OFF-equivalent "
            "semantics even when --hw-loss-cell-weights is set (uniform "
            "weights → normalized to 1.0 → loss unchanged, mult by 1.0 is "
            "IEEE-754 identity).  Set > 1.0 to boost the (η ≥ 0.12 AND "
            "Ω ≤ 0.75) region.  Recommended first value: 3.0 (slurm/"
            "resume_fno_v1_hwcond_cellweight.slurm ships this).  Guardrail: "
            "value must be ≥ 0.0.  Ignored when --hw-loss-cell-weights is "
            "off."
        ),
    )
    parser.add_argument(
        "--gate-loss-weights",
        type=str,
        default="",
        help=(
            "Comma-separated per-gate loss multipliers, e.g. 'CD:1,CS:1,"
            "CR:1.5'.  Multiplicative with --hw-loss-cell-weights (if both, "
            "sample_weight × gate_weight is the total per-sample scale).  "
            "Aggregation: total_grads = Σ w_gate · g_grads / Σ w_gate.  "
            "Default '' (or explicit 'CD:1,CS:1,CR:1') = OFF; all weights "
            "= 1.0 exactly reproduces the pre-flag aggregation (mult by "
            "1.0 is IEEE-754 identity).  Requires --unified-mode.  Names "
            "must be a subset of --unified-gates; missing gates default "
            "to 1.0.  Negative weights rejected."
        ),
    )
    parser.add_argument(
        "--hw-obs-effective",
        action="store_true",
        help=(
            "Report the Ω_norm obs channel as the EFFECTIVE (post-HW_AMP_CAP-"
            "clamp) drive per gate, not the nominal sampled Ω (2026-08-16 "
            "fix for a stuck corner cell (η=0.15, Ω=2)).  "
            "Motivation: under --hw-cond alone, obs sends Ω_norm from the "
            "raw sampled Ω, but for cells where the raw eff amp_bound "
            "(3.0·Ω·(η/η_ref)^exp) exceeds HW_AMP_CAP=6.0 rad/µs the "
            "trainer silently clamps the physics-side drive — the obs "
            "signal LIES to the model about the actual drive strength it "
            "receives.  Under this flag: per-gate Ω_norm = "
            "2·(Ω_eff - Ω_low)/(Ω_high - Ω_low) - 1 where Ω_eff = "
            "min(3.0·Ω·(η/η_ref)^exp, 6.0) / (3.0·(η/η_ref)^exp) is the "
            "Ω that the physics actually delivers after clamp.  Since the "
            "exponent differs per gate (CD 0, CR 1, CS 2), Ω_norm becomes "
            "a per-gate scalar computed at build_obs_batch time — the "
            "obs channel-count is unchanged (still +2 for hw: η, Ω); the "
            "gate one-hot channel already lets the model disambiguate.  "
            "Requires --hw-cond.  Default OFF preserves the pre-flag "
            "recipe byte-for-byte (proved by test_hw_cond_default_bit_"
            "exact.py Test 12).  Warm-starting a --hw-obs-effective=True "
            "run from a --hw-obs-effective=False ckpt is supported (no "
            "c_in change, same direct-copy path); the trainer prints a "
            "warning at load-time noting the semantic shift so the "
            "operator sees it."
        ),
    )
    parser.add_argument(
        "--warm-start-new-channel-init-scale",
        type=float,
        default=0.0,
        help=(
            "Init scale for new-channel columns of lift-conv when warm-"
            "starting a wider-c_in FNO from a narrower-c_in ckpt (V1_POST"
            "MORTEM.md §14.6 warm-start-trap fix).  Default 0.0 preserves "
            "the exact-zero pad (byte-for-byte identical to all previous "
            "warm-starts; verified by test_warm_start_pad_v1.py).  Non-zero "
            "(> 0.0) uses `fresh_lift_w[:, N_src:] * scale` — fresh init "
            "columns from He-uniform (std ≈ √(1/fan_in) ≈ 0.116 at c_in=74) "
            "scaled by this factor.  Breaks the gradient-starvation trap "
            "(zero column → zero gradient at step 1 → T_norm never learned "
            "→ compromise-pulse basin).  Recommended first value: 0.1 (10 %% "
            "of fresh init magnitude — strong enough for gradient, small "
            "enough to preserve source basin's step-1 output within ~10 %% "
            "perturbation per hidden unit)."
        ),
    )
    args = parser.parse_args()
    if args.warm_start_new_channel_init_scale < 0.0:
        parser.error(
            f"--warm-start-new-channel-init-scale must be non-negative; "
            f"got {args.warm_start_new_channel_init_scale}"
        )
    if getattr(args, "film_conditioning", False):
        # Guardrail: FiLM only makes sense in the v1 unified γ+T regime.
        if not args.unified_mode:
            parser.error("--film-conditioning requires --unified-mode.")
        if not args.unified_gamma_cond:
            parser.error("--film-conditioning requires --unified-gamma-cond.")
        if not args.unified_T_cond:
            parser.error("--film-conditioning requires --unified-T-cond (v1 γ+T regime only).")
        if args.film_init_scale < 0.0:
            parser.error(f"--film-init-scale must be non-negative; got {args.film_init_scale}")
        if args.film_hidden_dim < 1:
            parser.error(f"--film-hidden-dim must be ≥ 1; got {args.film_hidden_dim}")
    elif getattr(args, "film_include_gate", False):
        # --film-include-gate only meaningful when FiLM is on.
        parser.error("--film-include-gate requires --film-conditioning.")
    if getattr(args, "drift_phase_channel", False):
        # Guardrail: drift phase only informative when T varies per sample
        # (v1 γ+T regime).  Fixed-T runs would have drift_phase constant.
        if not args.unified_mode:
            parser.error("--drift-phase-channel requires --unified-mode.")
        if not args.unified_gamma_cond:
            parser.error("--drift-phase-channel requires --unified-gamma-cond.")
        if not args.unified_T_cond:
            parser.error(
                "--drift-phase-channel requires --unified-T-cond "
                "(drift phase only informative when T varies)."
            )
    # --val-T-grid (V1_POSTMORTEM §20.9.2): parse "80,100,120" → [80.0, 100.0, 120.0]
    # OR keep default None (OFF, bit-exact single-T-anchor path).
    raw_val_T_grid = getattr(args, "val_T_grid", "") or ""
    if raw_val_T_grid.strip():
        try:
            parsed = [float(t.strip()) for t in raw_val_T_grid.split(",") if t.strip()]
        except ValueError as e:
            parser.error(
                f"--val-T-grid must be comma-separated floats; got {raw_val_T_grid!r} ({e})"
            )
        if not parsed:
            parser.error(f"--val-T-grid is empty after parse: {raw_val_T_grid!r}")
        if not args.unified_T_cond:
            parser.error(
                "--val-T-grid requires --unified-T-cond (multi-point T val is "
                "only meaningful when the model is T-conditioned)."
            )
        # Anchor must be present (schema requires per_gate at anchor for
        # extractor + downstream tool compatibility).
        if float(args.duration_us) not in parsed:
            parser.error(
                f"--val-T-grid ({parsed}) must include the --duration-us anchor "
                f"({float(args.duration_us)}); anchor drives per_gate schema."
            )
        # All Ts in training range.
        for T in parsed:
            if not (args.T_low <= T <= args.T_high):
                parser.error(
                    f"--val-T-grid entry T={T} is outside [--T-low, --T-high] "
                    f"= [{args.T_low}, {args.T_high}] — val at that T would be "
                    "extrapolation."
                )
        args.val_T_grid = parsed
    else:
        args.val_T_grid = None
    # --hw-cond guardrails (2026-08-15 scope pivot).
    if getattr(args, "hw_cond", False):
        if not args.unified_mode:
            parser.error("--hw-cond requires --unified-mode.")
        if not args.unified_gamma_cond:
            parser.error(
                "--hw-cond requires --unified-gamma-cond "
                "(γ conditioning stays under v1 hw-cond scope)."
            )
        if args.unified_T_cond:
            parser.error(
                "--hw-cond is incompatible with --unified-T-cond in v1 scope "
                ".  "
                "Flexible-T deferred to v2 per paper/OUTLINE.md §7.5 note."
            )
        if not (0.0 < args.eta_low < args.eta_high):
            parser.error(
                f"--eta-low ({args.eta_low}) must be > 0 and < --eta-high ({args.eta_high})."
            )
        if not (0.0 < args.omega_low < args.omega_high):
            parser.error(
                f"--omega-low ({args.omega_low}) must be > 0 and "
                f"< --omega-high ({args.omega_high})."
            )
        if not (args.eta_low <= args.eta_ref <= args.eta_high):
            parser.error(
                f"--eta-ref ({args.eta_ref}) must sit inside [--eta-low, --eta-high] "
                f"= [{args.eta_low}, {args.eta_high}]."
            )
    if getattr(args, "hw_obs_effective", False) and not getattr(args, "hw_cond", False):
        parser.error(
            "--hw-obs-effective requires --hw-cond (there is no Ω_norm channel to modify "
            "outside the hw-cond obs stack)."
        )
    if getattr(args, "hw_loss_cell_weights", False) and not getattr(args, "hw_cond", False):
        parser.error(
            "--hw-loss-cell-weights requires --hw-cond (the (η, Ω) region rule only "
            "applies when per-sample η, Ω are being sampled)."
        )
    if getattr(args, "hw_cell_weight_value", 1.0) < 0.0:
        parser.error(f"--hw-cell-weight-value must be ≥ 0.0; got {args.hw_cell_weight_value}.")
    # --gate-loss-weights parse + validation.
    raw_gate_lw = getattr(args, "gate_loss_weights", "") or ""
    args.gate_loss_weights_parsed = None
    if raw_gate_lw.strip():
        if not args.unified_mode:
            parser.error("--gate-loss-weights requires --unified-mode.")
        parsed: dict = {}
        for token in raw_gate_lw.split(","):
            token = token.strip()
            if not token:
                continue
            if ":" not in token:
                parser.error(
                    f"--gate-loss-weights token {token!r} must be 'GATE:weight' "
                    f"(got {raw_gate_lw!r})"
                )
            key, val = token.split(":", 1)
            key = key.strip()
            if key not in UNIFIED_GATE_SPEC:
                parser.error(
                    f"--gate-loss-weights unknown gate {key!r}; "
                    f"must be a subset of {sorted(UNIFIED_GATE_SPEC)}"
                )
            try:
                w = float(val.strip())
            except ValueError as e:
                parser.error(f"--gate-loss-weights weight for {key!r} not a float: {e}")
            if w < 0.0:
                parser.error(f"--gate-loss-weights weight for {key!r} must be ≥ 0 (got {w})")
            parsed[key] = w
        args.gate_loss_weights_parsed = parsed
    # --val-hw-grid parsing + guardrails.
    raw_val_hw_grid = getattr(args, "val_hw_grid", "") or ""
    if raw_val_hw_grid.strip():
        if not getattr(args, "hw_cond", False):
            parser.error("--val-hw-grid requires --hw-cond.")
        if ";" not in raw_val_hw_grid:
            parser.error(
                "--val-hw-grid must be 'eta_list;omega_list' with a semicolon; "
                f"got {raw_val_hw_grid!r}"
            )
        parts = raw_val_hw_grid.split(";")
        if len(parts) != 2:
            parser.error(
                "--val-hw-grid must have exactly one semicolon separating "
                f"eta_list and omega_list; got {raw_val_hw_grid!r}"
            )
        try:
            eta_list = [float(x.strip()) for x in parts[0].split(",") if x.strip()]
            omega_list = [float(x.strip()) for x in parts[1].split(",") if x.strip()]
        except ValueError as e:
            parser.error(f"--val-hw-grid could not parse floats: {e}")
        if not eta_list or not omega_list:
            parser.error(
                f"--val-hw-grid needs at least one η and one Ω after parse: {raw_val_hw_grid!r}"
            )
        for e in eta_list:
            if not (args.eta_low <= e <= args.eta_high):
                parser.error(
                    f"--val-hw-grid η entry {e} is outside [--eta-low, --eta-high] "
                    f"= [{args.eta_low}, {args.eta_high}] — val would extrapolate."
                )
        for o in omega_list:
            if not (args.omega_low <= o <= args.omega_high):
                parser.error(
                    f"--val-hw-grid Ω entry {o} is outside [--omega-low, --omega-high] "
                    f"= [{args.omega_low}, {args.omega_high}] — val would extrapolate."
                )
        if args.eta_ref not in eta_list:
            parser.error(
                f"--val-hw-grid ({eta_list}) must include the --eta-ref anchor "
                f"({args.eta_ref}); anchor drives per_gate schema."
            )
        if 1.0 not in omega_list:
            parser.error(
                f"--val-hw-grid ({omega_list}) must include Ω=1.0 anchor; "
                "anchor drives per_gate schema."
            )
        args.val_hw_grid = (eta_list, omega_list)
    else:
        args.val_hw_grid = None

    # v1-realistic per-gate T + amp guardrail: the per-gate flags only make
    # sense in --unified-mode (single-gate mode has one gate to size T for,
    # and that's just --duration-us).  Fail loud if user mixes them.
    if not args.unified_mode and (_any_per_gate_T_set(args) or _any_per_gate_amp_set(args)):
        raise SystemExit(
            "--duration-us-<gate> / --amp-bound-<gate> require --unified-mode "
            "(single-gate mode should use --duration-us / --env-yaml amp_bound "
            "directly).  See PER_GATE_T_PATCH.md."
        )

    # Phase-4 unified path: early dispatch, single-gate main below is untouched.
    if args.unified_mode:
        _unified_main(args)
        return

    # ----- γ-conditioned pilot: auto-set default output dir if user didn't override -----
    # Env yaml basename → gate slug: cd.yaml → cd, qcm.yaml → cr, cs.yaml → cs.
    # Anything else falls through to the yaml stem verbatim (e.g. a custom
    # `foo.yaml` becomes `fno_foo_gamma_conditioned_v0`).
    _default_out_str = str(PROJECT_ROOT / "checkpoints" / "fno_cd_end2end_lindblad.zip")
    _gate_slug = {"cd": "cd", "qcm": "cr", "cs": "cs"}.get(args.env_yaml.stem, args.env_yaml.stem)
    if args.model_type == "fno_gamma_conditioned" and str(args.out) == _default_out_str:
        args.out = (
            PROJECT_ROOT
            / "benchmark"
            / "checkpoints"
            / f"fno_{_gate_slug}_gamma_conditioned_v0"
            / "ckpt_best.zip"
        )
        print(f"[gamma-conditioned] auto-set --out to {args.out}")
    if args.model_type == "lf_fno" and str(args.out) == _default_out_str:
        args.out = (
            PROJECT_ROOT / "benchmark" / "checkpoints" / f"fno_{_gate_slug}_lf_v0" / "ckpt_best.zip"
        )
        print(f"[lf_fno] auto-set --out to {args.out}")
    if args.model_type == "lf_fno" and args.warm_start is not None:
        raise SystemExit(
            "--warm-start is only used by --model-type fno_gamma_conditioned. "
            "LF-FNO trains cold-start; use --init-checkpoint if you really need "
            "a plain-FNO warm-start (not the recommended launch protocol)."
        )
    if args.model_type == "lf_fno" and args.eval_gamma_sweep:
        raise SystemExit(
            "--eval-gamma-sweep is only used by --model-type fno_gamma_conditioned "
            "(the pulse doesn't depend on γ for lf_fno; sweeping would produce "
            "identical pulses).  Use scripts/benchmark_architectures.py --eval-only "
            "with --eval-gamma <γ> for the per-γ eval."
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)

    cfg = _load_env_cfg(args.env_yaml)
    if args.duration_us is not None:
        # Preserve num_intervals (and thus FNO input shape); rescale dt and amp_bound
        # together so the per-timestep drive ceiling (amp_bound * dt) is invariant.
        orig_dt = cfg.interval_size
        orig_amp = cfg.amp_bound
        new_dt = float(args.duration_us) / cfg.num_intervals
        new_amp = orig_amp * orig_dt / new_dt
        cfg.interval_size = new_dt
        cfg.amp_bound = new_amp
        print(
            f"--duration-us={args.duration_us} µs  (num_intervals={cfg.num_intervals})\n"
            f"  interval_size: {orig_dt:.4f} → {new_dt:.4f} µs\n"
            f"  amp_bound:     {orig_amp:.4f} → {new_amp:.4f} rad/µs  "
            f"(invariant amp·dt = {orig_amp * orig_dt:.4f} rad)"
        )
    env = QCMEnv(cfg)
    H_d, (H1, H2), _ = build_hamiltonian(cfg.hamiltonian_model, **_ham_kwargs(cfg))
    target_phi_fixed = float(getattr(cfg, "target_phi", 0.0))

    # Build the fixed validation gate-param set from the 49-midpoint grid.
    # The key in each demo's `params` dict is gate-specific (theta/alpha/r);
    # GATE_PARAM_BY_TARGET maps the target to that key.
    param_kwarg = GATE_PARAM_BY_TARGET[cfg.target_name]
    demos = load_pulse_library(args.fixture_glob)
    demos.sort(key=lambda p: p.params[param_kwarg])
    train_grid = np.array([p.params[param_kwarg] for p in demos], dtype=np.float64)
    mid = 0.5 * (train_grid[:-1] + train_grid[1:])
    val_idx = [int(s) for s in args.val_alpha_indices.split(",")]
    val_alphas = np.array([mid[i] for i in val_idx], dtype=np.float64)

    # Figure out c_in by building a single obs sequence.
    sample_obs = build_obs_sequence(env, float(val_alphas[0]))
    c_in = sample_obs.shape[-1]
    print(
        f"FNO end2end Lindblad training: gate={cfg.target_name} (param={param_kwarg})  "
        f"γ={args.gamma} Hz  batch={args.batch_size}  n_steps={args.n_steps}  "
        f"lr={args.lr}  λ_smooth={args.lambda_smooth}  "
        f"{param_kwarg} ~ U[{args.alpha_low}, {args.alpha_high}]  c_in={c_in}"
    )
    print(f"validation {param_kwarg} (held-out): {val_alphas}")

    rng = jax.random.PRNGKey(args.seed)
    params_rng, sample_rng = jax.random.split(rng)

    if args.model_type == "fno_gamma_conditioned":
        params, fno_config = FNOGammaConditioned.init_params(
            params_rng,
            c_in_base=c_in,
            c_out=2,
            width=args.width,
            modes=args.modes,
            n_layers=args.n_layers,
            gamma_range=(args.gamma_low, args.gamma_high),
        )
        print(
            f"FNOGammaConditioned params: {n_params(params)}   "
            f"c_in_base={c_in} → internal c_in={c_in + 1}   "
            f"width={args.width}  modes={args.modes}  n_layers={args.n_layers}   "
            f"γ_hz ~ U[{args.gamma_low}, {args.gamma_high}]"
        )
    else:
        params, fno_config = init_params(
            params_rng,
            c_in=c_in,
            c_out=2,
            width=args.width,
            modes=args.modes,
            n_layers=args.n_layers,
        )
        print(
            f"FNO params: {n_params(params)}  "
            f"width={args.width}  modes={args.modes}  n_layers={args.n_layers}"
        )

    if args.init_checkpoint is not None:
        if args.model_type == "fno_gamma_conditioned":
            raise SystemExit(
                "--init-checkpoint is for plain FNO only. For fno_gamma_conditioned "
                "use --warm-start (which zero-pads the lift-conv γ column)."
            )
        print(f"warm-start: loading FNO params from {args.init_checkpoint}")
        ckpt_params, ckpt_config = load_jax_fno_checkpoint(args.init_checkpoint)
        if ckpt_config != fno_config:
            raise SystemExit(
                f"--init-checkpoint architecture mismatch:\n"
                f"  checkpoint reports: {ckpt_config}\n"
                f"  current run needs:  {fno_config}\n"
                f"Likely cause: env yaml differs from the one used to train the "
                f"checkpoint, changing the obs-sequence channel count (c_in)."
            )
        params = ckpt_params
        print(
            "WARNING: warm-started run is BIASED toward the source-γ solution.\n"
            "  See analysis/fno_end2end/sweep_init_choice.md for the rationale."
        )

    if args.warm_start is not None:
        if args.model_type != "fno_gamma_conditioned":
            raise SystemExit(
                "--warm-start is for --model-type fno_gamma_conditioned only. "
                "For plain FNO use --init-checkpoint."
            )
        print(f"warm-start: loading source params from {args.warm_start}")
        src_params, src_config = load_jax_fno_checkpoint(args.warm_start)
        params = warm_start_pad_lift(
            params,
            src_params,
            src_config,
            new_channel_init_scale=args.warm_start_new_channel_init_scale,
        )
        print(
            f"warm-start OK. source gamma_conditioned="
            f"{bool(src_config.get('gamma_conditioned'))}. "
            f"Lift-conv γ channel zero-padded so γ has NO effect at step 0; "
            f"training will populate the padded column."
        )

    # Global-norm clipping bounds the per-step parameter update magnitude.
    # Without it, the optimizer gets stuck at cold start when γ is small: the
    # loss landscape sharpens (less decoherence smoothing), early gradients
    # spike, Adam's first sign(grad) step lands the FNO in a bad basin that
    # the optimizer never escapes. γ=18 worked by luck — the dissipator
    # smoothed the gradients enough that the cold-start basin wasn't a trap.
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr))
    opt_state = optimizer.init(params)

    if args.model_type == "fno_gamma_conditioned":
        loss_grad = make_loss_grad_gamma_conditioned(
            H_d,
            H1,
            H2,
            cfg.interval_size,
            cfg.cutoff,
            cfg.amp_bound,
            args.lambda_smooth,
            fno_config["modes"],
        )
    elif args.model_type == "lf_fno":
        rho_init_lf = _lf_initial_rho(cfg.cutoff, cfg.target_name, dtype=H_d.dtype)
        print(
            f"[lf_fno] loss knobs: λ_amp={args.lambda_amp}  λ_fock={args.lambda_fock}  "
            f"N_bound={args.n_bound}   (init state: |+⟩_q ⊗ |0⟩_osc, dim={2 * cfg.cutoff})"
        )
        loss_grad = make_loss_grad_lf(
            H_d,
            H1,
            H2,
            cfg.interval_size,
            args.gamma,
            cfg.cutoff,
            cfg.amp_bound,
            args.lambda_smooth,
            args.lambda_amp,
            args.lambda_fock,
            args.n_bound,
            rho_init_lf,
            fno_config["modes"],
            amp_penalty_basis=args.amp_penalty_basis,
        )
    else:
        loss_grad = make_loss_grad(
            H_d,
            H1,
            H2,
            cfg.interval_size,
            args.gamma,
            cfg.cutoff,
            cfg.amp_bound,
            args.lambda_smooth,
            fno_config["modes"],
        )

    log = {
        "args": {
            "model_type": args.model_type,
            "gamma": args.gamma,
            "gamma_low": args.gamma_low if args.model_type == "fno_gamma_conditioned" else None,
            "gamma_high": args.gamma_high if args.model_type == "fno_gamma_conditioned" else None,
            "duration_us": args.duration_us,
            "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
            "warm_start": str(args.warm_start) if args.warm_start else None,
            "effective_interval_size": cfg.interval_size,
            "effective_amp_bound": cfg.amp_bound,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "lambda_smooth": args.lambda_smooth,
            "lambda_amp": args.lambda_amp if args.model_type == "lf_fno" else None,
            "lambda_fock": args.lambda_fock if args.model_type == "lf_fno" else None,
            "n_bound": args.n_bound if args.model_type == "lf_fno" else None,
            "val_every": args.val_every,
            "alpha_low": args.alpha_low,
            "alpha_high": args.alpha_high,
            "val_alpha_indices": val_idx,
            "val_alphas": val_alphas.tolist(),
            "seed": args.seed,
            "eval_gamma_sweep": bool(args.eval_gamma_sweep),
        },
        "n_params": n_params(params),
        "fno_config": fno_config,
        "train_steps": [],
        "val_checkpoints": [],
    }

    best_val_noisy = -float("inf")
    best_val_step = 0
    best_params = params
    t_start = time.perf_counter()

    np_rng = np.random.default_rng(args.seed)
    for step in range(1, args.n_steps + 1):
        # Sample α batch
        alphas_b = np_rng.uniform(args.alpha_low, args.alpha_high, size=args.batch_size)
        # γ-conditioned: sample a γ_hz per batch element (spec: U[gamma_low, gamma_high])
        gammas_b: np.ndarray | None = None
        if args.model_type == "fno_gamma_conditioned":
            gammas_b = np_rng.uniform(args.gamma_low, args.gamma_high, size=args.batch_size).astype(
                np.float64
            )
        # Build obs and U_target batch
        obs_arr = build_obs_batch(env, alphas_b)
        U_target_batch = jnp.stack(
            [
                build_target(
                    cfg.target_name,
                    cutoff=cfg.cutoff,
                    dtype=jnp.complex128,
                    **_target_kwargs(cfg.target_name, float(a), target_phi_fixed),
                )
                for a in alphas_b
            ]
        )
        obs_j = jnp.asarray(obs_arr)

        if args.model_type == "fno_gamma_conditioned":
            gamma_hz_j = jnp.asarray(gammas_b)
            gamma_norm_j = (gamma_hz_j - 20.0) / 20.0
            (loss, fids), grads = loss_grad(params, obs_j, U_target_batch, gamma_hz_j, gamma_norm_j)
        else:
            (loss, fids), grads = loss_grad(params, obs_j, U_target_batch)
        loss.block_until_ready()
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)

        loss_f = float(loss)
        mean_f = float(jnp.mean(fids))
        elapsed = time.perf_counter() - t_start
        step_log: dict = {
            "step": int(step),
            "loss": loss_f,
            "mean_noisy_F_train": mean_f,
            "alphas_sampled": alphas_b.tolist(),
            "elapsed_s": elapsed,
        }
        if gammas_b is not None:
            step_log["gammas_sampled"] = gammas_b.tolist()
            step_log["gamma_mean"] = float(np.mean(gammas_b))
            step_log["gamma_std"] = float(np.std(gammas_b, ddof=1)) if len(gammas_b) > 1 else 0.0
        log["train_steps"].append(step_log)
        if step <= 5 or step % 25 == 0:
            gamma_msg = ""
            if gammas_b is not None:
                gamma_msg = (
                    f"  γ mean={float(np.mean(gammas_b)):.2f} "
                    f"std={float(np.std(gammas_b, ddof=1)) if len(gammas_b) > 1 else 0.0:.2f}"
                )
            print(
                f"[train] step {step:>4d}/{args.n_steps}  loss={loss_f:+.4f}  "
                f"mean train F={mean_f:.4f}{gamma_msg}  elapsed={elapsed:.1f}s"
            )

        if step % args.val_every == 0 or step == args.n_steps:
            if args.model_type == "fno_gamma_conditioned":
                val = eval_held_out_gamma_conditioned(
                    params,
                    fno_config["modes"],
                    env,
                    val_alphas,
                    H_d,
                    H1,
                    H2,
                    cfg.cutoff,
                    cfg.interval_size,
                    args.gamma,  # validate at --gamma (default 18) for a stable target
                    cfg.amp_bound,
                    cfg.target_name,
                    target_phi_fixed,
                )
            else:
                val = eval_held_out(
                    params,
                    fno_config["modes"],
                    env,
                    val_alphas,
                    H_d,
                    H1,
                    H2,
                    cfg.cutoff,
                    cfg.interval_size,
                    args.gamma,
                    cfg.amp_bound,
                    cfg.target_name,
                    target_phi_fixed,
                )
            val["step"] = int(step)
            val["elapsed_s"] = elapsed
            log["val_checkpoints"].append(val)
            print(
                f"[val ] step {step:>4d}  noisy_F mean={val['noisy_F_mean']:.4f}  "
                f"min={val['noisy_F_min']:.4f}  max={val['noisy_F_max']:.4f}  "
                f"clean_F mean={val['clean_F_mean']:.4f}"
            )
            if val["noisy_F_mean"] > best_val_noisy:
                best_val_noisy = val["noisy_F_mean"]
                best_val_step = step
                best_params = jax.tree_util.tree_map(jnp.asarray, params)
                save_jax_fno_checkpoint(best_params, fno_config, args.out)
                print(
                    f"[val ] new best! noisy_F_mean={best_val_noisy:.4f} @ step {step}  "
                    f"saved to {args.out}"
                )
            # Flush log to disk after each validation
            args.log.write_text(json.dumps(log, indent=2))

    # Final save (last params, alongside best)
    final_out = args.out.with_name(args.out.stem + "_final.zip")
    save_jax_fno_checkpoint(params, fno_config, final_out)
    print(
        f"\ntraining done. best val noisy_F_mean={best_val_noisy:.4f} @ step {best_val_step}\n"
        f"best ckpt: {args.out}\nfinal ckpt: {final_out}"
    )

    # also compute a final clean trace_F / process_F on val for the report
    if args.model_type == "fno_gamma_conditioned":
        final_val = eval_held_out_gamma_conditioned(
            params,
            fno_config["modes"],
            env,
            val_alphas,
            H_d,
            H1,
            H2,
            cfg.cutoff,
            cfg.interval_size,
            args.gamma,
            cfg.amp_bound,
            cfg.target_name,
            target_phi_fixed,
        )
    else:
        final_val = eval_held_out(
            params,
            fno_config["modes"],
            env,
            val_alphas,
            H_d,
            H1,
            H2,
            cfg.cutoff,
            cfg.interval_size,
            args.gamma,
            cfg.amp_bound,
            cfg.target_name,
            target_phi_fixed,
        )
    print(f"final-step val: {final_val}")
    log["final_val"] = final_val
    log["best_val_noisy_F"] = best_val_noisy
    log["best_val_step"] = best_val_step
    args.log.write_text(json.dumps(log, indent=2))

    # ----- γ-sweep post-training eval (fno_gamma_conditioned only) -----
    if args.eval_gamma_sweep:
        if args.model_type != "fno_gamma_conditioned":
            print(
                "[gamma-sweep] skipped: --eval-gamma-sweep requires "
                "--model-type fno_gamma_conditioned; running plain FNO would "
                "produce identical results across γ."
            )
        else:
            gamma_grid = [0.0, 2.0, 6.0, 18.0, 40.0]
            print(
                f"\n[gamma-sweep] loading best-val ckpt from {args.out} and "
                f"evaluating at γ ∈ {gamma_grid}"
            )
            best_ckpt_params, best_ckpt_config = load_jax_fno_checkpoint(args.out)
            sweep_out: dict = {"gamma_grid": gamma_grid, "per_gamma": {}}
            for gh in gamma_grid:
                v = eval_held_out_gamma_conditioned(
                    best_ckpt_params,
                    best_ckpt_config["modes"],
                    env,
                    val_alphas,
                    H_d,
                    H1,
                    H2,
                    cfg.cutoff,
                    cfg.interval_size,
                    gh,
                    cfg.amp_bound,
                    cfg.target_name,
                    target_phi_fixed,
                )
                sweep_out["per_gamma"][str(gh)] = v
                print(
                    f"[gamma-sweep] γ={gh:>5.1f}  noisy_F mean={v['noisy_F_mean']:.4f} "
                    f"min={v['noisy_F_min']:.4f} max={v['noisy_F_max']:.4f}  "
                    f"clean_F mean={v['clean_F_mean']:.4f}"
                )
            sweep_path = args.out.parent / "eval_gamma_sweep.json"
            sweep_path.write_text(json.dumps(sweep_out, indent=2))
            print(f"[gamma-sweep] wrote {sweep_path}")


if __name__ == "__main__":
    # process_fidelity import is unused but kept for future inclusion in eval if needed
    _ = process_fidelity
    main()
