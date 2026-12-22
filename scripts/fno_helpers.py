"""Shared helpers for FNO training + inference.

Used by scripts/train_fno.py and scripts/eval_refine.py (when --model fno).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# torch and FNO1d are deferred to the functions that actually need them so that
# pure-numpy callers (e.g. build_obs_sequence) can import this module on envs
# that don't have torch installed (notably the JAX-only env). The
# TYPE_CHECKING guard exposes FNO1d to static analyzers without a runtime import.
if TYPE_CHECKING:
    from models.fno import FNO1d

# Per-target → which kwarg name the env expects for the gate parameter.
GATE_PARAM_BY_TARGET = {
    "conditional_rotation": "theta",
    "conditional_rotation_z": "theta",
    "conditional_displacement": "alpha",
    "conditional_squeezing": "r",
}


def build_obs_sequence(env, gate_param: float) -> np.ndarray:
    """Return (T, c_in) obs sequence for one gate_param via env._build_obs at each t.

    Mutates env state (sets _t_idx 0..T-1). The caller should reset the env afterward
    if it needs to step through the pulse.
    """
    cfg = env.cfg
    param_name = GATE_PARAM_BY_TARGET[cfg.target_name]
    reset_kwargs = {
        "delta": cfg.delta_rad_per_us,
        "interval_size": cfg.interval_size,
        "eta": cfg.eta,
        "phi0": cfg.phi0,
        param_name: float(gate_param),
    }
    env.reset_with_params(**reset_kwargs)
    obs_seq = []
    for t in range(cfg.num_intervals):
        env._t_idx = t
        obs_seq.append(env._build_obs())
    return np.stack(obs_seq).astype(np.float32)


def build_demo_obs_sequence(env, pulse_params: dict, pulse_dt: float) -> np.ndarray:
    """Like build_obs_sequence but reads device params + gate param from a demo's params dict.

    Used during training when each demo carries its own (delta, eta, phi0, gate_param).
    """
    cfg = env.cfg
    param_name = GATE_PARAM_BY_TARGET[cfg.target_name]
    if param_name not in pulse_params:
        raise KeyError(f"demo missing {param_name!r} key for target {cfg.target_name}")
    reset_kwargs: dict = {
        "delta": pulse_params["delta_rad_per_us"],
        "interval_size": pulse_dt,
        param_name: float(pulse_params[param_name]),
    }
    for key in ("eta", "phi0"):
        if key in pulse_params:
            reset_kwargs[key] = pulse_params[key]
    env.reset_with_params(**reset_kwargs)
    obs_seq = []
    for t in range(cfg.num_intervals):
        env._t_idx = t
        obs_seq.append(env._build_obs())
    return np.stack(obs_seq).astype(np.float32)


def save_fno_checkpoint(model: FNO1d, out_path: Path, gate: str, loss_type: str) -> None:
    """Save FNO state_dict + reconstruction metadata to `out_path` (.zip)."""
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_kwargs": {
                "c_in": model.c_in,
                "c_out": model.c_out,
                "width": model.width,
                "modes": model.modes,
                "n_layers": model.n_layers,
            },
            "gate": gate,
            "loss_type": loss_type,
        },
        str(out_path),
    )


def load_fno_checkpoint(path: Path, device: str = "cpu") -> tuple[FNO1d, dict]:
    """Return (model, metadata) for the FNO checkpoint at `path`."""
    import torch

    from models.fno import FNO1d

    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    model = FNO1d(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def fno_predict_pulse(model: FNO1d, env, gate_param: float, amp_bound: float) -> np.ndarray:
    """Run the FNO once on the obs sequence for `gate_param`; return the predicted
    physical pulse (rad/µs), shape (T, 2). Applies tanh to the raw FNO output and
    scales by amp_bound (matching the post-tanh deployment path).
    """
    import torch

    obs_seq = build_obs_sequence(env, gate_param)
    x = torch.as_tensor(obs_seq[None], dtype=torch.float32)
    with torch.no_grad():
        y = model(x)[0]  # (T, 2) raw
    return (amp_bound * torch.tanh(y)).cpu().numpy().astype(np.float64)
