"""HyPulse JSON pulse I/O.

Loads pulses produced by HyPulse's qutip-qtrl GRAPE pipeline and exposes them as
`PulseSample`s whose conventions match the JAX simulator in `qctrl.physics`.

Dispatches on `hamiltonian.model`:
  - eq2_cr_v1 (CR): channels {u1_sx_X, u2_sy_Qphi0}; gate.params.theta;
    hamiltonian.params has eta, g_eff, phi0, n_max.
  - cd_v1 (CD): channels {Omega_x, Omega_p}; gate.params.alpha_re/alpha_im
    (v1: alpha_im must be 0); hamiltonian.params has only Delta; n_max defaults to 15.
  - cs_v1 (CS): channels {Omega_y, Omega_x} (Omega_y FIRST per HyPulse spec);
    gate.params.r/phi (v1: phi typically 0); hamiltonian.params has eta/eta_sq/g_eff;
    n_max defaults to 15. CS uses optimizer.result.final_fidelity (vs CR/CD's "fidelity").
"""

from __future__ import annotations

import copy
import glob
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Per-model channel keys, in the order the qctrl propagator expects them
# (i.e. controls[:, 0] -> H1, controls[:, 1] -> H2 in the corresponding cd_v1/cs_v1 builder).
_CHANNEL_KEYS_BY_MODEL: dict[str, tuple[str, str]] = {
    "eq2_cr_v1": ("u1_sx_X", "u2_sy_Qphi0"),
    "cd_v1": ("Omega_x", "Omega_p"),
    "cs_v1": ("Omega_y", "Omega_x"),  # Omega_y FIRST (matches HyPulse hamiltonian.controls)
}
_PREFERRED_CHANNEL_KEYS: tuple[str, str] = _CHANNEL_KEYS_BY_MODEL["eq2_cr_v1"]

# CD and CS don't carry n_max in their JSONs (Sydney calibration default).
_DEFAULT_CUTOFF = 15


@dataclass(frozen=True)
class PulseSample:
    controls: np.ndarray  # (N, 2), float64, rad/us
    t_edges: np.ndarray  # (N+1,), float64, us
    dt: float
    params: dict
    reported_fidelity: float | None
    source_path: Path | None
    raw_meta: dict
    model_name: str = "eq2_cr_v1"


# ---- low-level helpers ----


def _resolve_channel_keys(channels: dict, model: str = "eq2_cr_v1") -> tuple[str, str]:
    if len(channels) < 2:
        raise ValueError(f"Need at least 2 channels, found {sorted(channels)}")
    expected = _CHANNEL_KEYS_BY_MODEL.get(model, _PREFERRED_CHANNEL_KEYS)
    if all(k in channels for k in expected):
        return expected
    keys = sorted(channels)
    return keys[0], keys[1]


def _resolve_delta(gate_params: dict, ham_params: dict) -> float:
    if "Delta_rad_per_us" in ham_params:
        return float(ham_params["Delta_rad_per_us"])
    if "Delta_rad_per_s" in ham_params:
        return float(ham_params["Delta_rad_per_s"]) * 1e-6
    if "Delta_rad_per_us" in gate_params:
        return float(gate_params["Delta_rad_per_us"])
    if "Delta_rad_per_s" in gate_params:
        return float(gate_params["Delta_rad_per_s"]) * 1e-6
    raise KeyError("No Delta_rad_per_{us,s} in hamiltonian.params or gate.params")


def _resolve_eta(ham_params: dict) -> float:
    if "eta" in ham_params:
        return float(ham_params["eta"])
    if "g" in ham_params:
        return float(ham_params["g"])
    raise KeyError("No 'eta' (or legacy 'g') in hamiltonian.params")


def _resolve_phi0(gate_params: dict, ham_params: dict) -> float:
    if "phi0" in gate_params:
        return float(gate_params["phi0"])
    if "phi0" in ham_params:
        return float(ham_params["phi0"])
    raise KeyError("No phi0 in gate.params or hamiltonian.params")


def _resolve_amp_bound(gate_params: dict) -> float | None:
    if "amp_bound_rad_per_us" in gate_params:
        return float(gate_params["amp_bound_rad_per_us"])
    if "amp_bound" in gate_params:
        return float(gate_params["amp_bound"])
    return None


def _resolve_unit_chan(raw: dict) -> str:
    """Channel-units string. Handles two HyPulse forms:
    - units.channels = "rad/us"          (CR, CD)
    - units.<channel> = "rad/us" each    (CS — per-channel keys)
    """
    units = raw.get("units", {})
    if "channels" in units:
        return units["channels"]
    # Per-channel form: pick any non-time entry; default if none.
    for key, val in units.items():
        if key != "t":
            return val
    return "rad/us"


def _resolve_reported_fidelity(raw: dict) -> float | None:
    optimizer = raw.get("optimizer", {})
    result = optimizer.get("result", {}) if isinstance(optimizer, dict) else {}
    if not isinstance(result, dict):
        return None
    # CR/CD use 'fidelity'; CS uses 'final_fidelity'.
    for key in ("fidelity", "final_fidelity"):
        if key in result:
            return float(result[key])
    return None


def _cutoff_with_default(raw: dict) -> int:
    """Read n_max from hamiltonian.n_max or hamiltonian.params.n_max; default to 15."""
    ham = raw["hamiltonian"]
    cutoff_raw = ham.get("n_max", ham.get("params", {}).get("n_max"))
    if cutoff_raw is None:
        return _DEFAULT_CUTOFF
    return int(cutoff_raw)


# ---- per-model parameter parsers ----


def _parse_params_eq2_cr_v1(raw: dict) -> dict:
    gate_params = raw["gate"].get("params", {})
    ham_params = raw["hamiltonian"].get("params", {})

    ham_n_max = raw["hamiltonian"].get("n_max", ham_params.get("n_max"))
    if ham_n_max is None:
        raise KeyError("eq2_cr_v1 requires n_max in hamiltonian or hamiltonian.params")

    delta = _resolve_delta(gate_params, ham_params)
    eta = _resolve_eta(ham_params)
    phi0 = _resolve_phi0(gate_params, ham_params)

    if "theta" not in gate_params:
        warnings.warn("gate.params.theta missing; defaulting to 0.0", stacklevel=3)
    theta = float(gate_params.get("theta", 0.0))

    return {
        "cutoff": int(ham_n_max),
        "delta_rad_per_us": delta,
        "eta": eta,
        "g_eff": eta,
        "phi0": phi0,
        "theta": theta,
        "amp_bound": _resolve_amp_bound(gate_params),
    }


def _parse_params_cd_v1(raw: dict) -> dict:
    gate_params = raw["gate"].get("params", {})
    ham_params = raw["hamiltonian"].get("params", {})

    delta = _resolve_delta(gate_params, ham_params)
    alpha_re = float(gate_params.get("alpha_re", 0.0))
    alpha_im = float(gate_params.get("alpha_im", 0.0))
    if alpha_im != 0.0:
        raise ValueError(f"cd_v1 v1 supports only real alpha; got alpha_im={alpha_im}")

    return {
        "cutoff": _cutoff_with_default(raw),
        "delta_rad_per_us": delta,
        "alpha_re": alpha_re,
        "alpha_im": alpha_im,
        "alpha": alpha_re,  # convenience alias for the BC/env path
        "amp_bound": _resolve_amp_bound(gate_params),
    }


def _parse_params_cs_v1(raw: dict) -> dict:
    gate_params = raw["gate"].get("params", {})
    ham_params = raw["hamiltonian"].get("params", {})

    delta = _resolve_delta(gate_params, ham_params)
    if "eta" not in ham_params and "eta_sq" not in ham_params:
        # Try gate.params as fallback (HyPulse copies device params there too).
        ham_params = {
            **ham_params,
            **{k: v for k, v in gate_params.items() if k in ("eta", "eta_sq", "g_eff")},
        }
    eta = float(ham_params["eta"]) if "eta" in ham_params else float(ham_params["eta_sq"]) ** 0.5
    eta_sq = float(ham_params.get("eta_sq", eta * eta))
    g_eff = float(ham_params.get("g_eff", eta_sq / 2.0))
    r = float(gate_params.get("r", 0.0))
    phi = float(gate_params.get("phi", 0.0))

    return {
        "cutoff": _cutoff_with_default(raw),
        "delta_rad_per_us": delta,
        "eta": eta,
        "eta_sq": eta_sq,
        "g_eff": g_eff,
        "r": r,
        "phi": phi,
        "amp_bound": _resolve_amp_bound(gate_params),
    }


_PARAM_PARSERS = {
    "eq2_cr_v1": _parse_params_eq2_cr_v1,
    "cd_v1": _parse_params_cd_v1,
    "cs_v1": _parse_params_cs_v1,
}

_EXPECTED_GATE_NAME_BY_MODEL = {
    "eq2_cr_v1": "CR",
    "cd_v1": "CD",
    "cs_v1": "CS",
}


# ---- top-level loader ----


def load_hypulse_json(path) -> PulseSample:
    path = Path(path)
    raw = json.loads(path.read_text())

    for key in ("channels", "t", "gate", "hamiltonian"):
        if key not in raw:
            raise ValueError(f"HyPulse JSON missing required top-level key {key!r}")

    model = raw["hamiltonian"].get("model", "eq2_cr_v1")
    if model not in _PARAM_PARSERS:
        raise ValueError(
            f"unknown hamiltonian.model {model!r}; " f"available: {sorted(_PARAM_PARSERS)}"
        )

    unit_chan = _resolve_unit_chan(raw)
    if unit_chan not in ("rad/us", "rad/s"):
        raise ValueError(f"channel units must be 'rad/us' or 'rad/s', got {unit_chan!r}")

    channels = raw["channels"]
    k1, k2 = _resolve_channel_keys(channels, model=model)
    c1 = np.asarray(channels[k1], dtype=np.float64)
    c2 = np.asarray(channels[k2], dtype=np.float64)
    if c1.shape != c2.shape or c1.ndim != 1:
        raise ValueError(f"Channel shape mismatch: {c1.shape} vs {c2.shape}")

    if unit_chan == "rad/s":
        c1 = c1 * 1e-6
        c2 = c2 * 1e-6

    t_edges = np.asarray(raw["t"], dtype=np.float64)
    n_slots = len(c1)
    if len(t_edges) != n_slots + 1:
        raise ValueError(
            f"len(t)={len(t_edges)} but channels have {n_slots} slots; expected {n_slots + 1}"
        )

    dt = float((t_edges[-1] - t_edges[0]) / n_slots)
    diffs = np.diff(t_edges)
    if float(np.max(np.abs(diffs - dt))) > 1e-9:
        raise ValueError("t_edges not uniformly spaced (max deviation > 1e-9 us)")

    controls = np.stack([c1, c2], axis=1)

    expected_name = _EXPECTED_GATE_NAME_BY_MODEL.get(model)
    actual_name = raw["gate"].get("name")
    if expected_name and actual_name != expected_name:
        warnings.warn(
            f"gate.name = {actual_name!r} (expected {expected_name!r} for model={model!r}); "
            f"loading anyway",
            stacklevel=2,
        )

    params = _PARAM_PARSERS[model](raw)

    amp_bound = params.get("amp_bound")
    if amp_bound is not None:
        max_amp = float(np.max(np.abs(controls)))
        if max_amp > amp_bound * 1.001:
            warnings.warn(
                f"amplitude {max_amp:.6g} exceeds amp_bound {amp_bound:.6g} (>0.1% over)",
                stacklevel=2,
            )

    return PulseSample(
        controls=controls,
        t_edges=t_edges,
        dt=dt,
        params=params,
        reported_fidelity=_resolve_reported_fidelity(raw),
        source_path=path,
        raw_meta=raw,
        model_name=model,
    )


def save_hypulse_json(sample: PulseSample, path) -> None:
    """Round-trip a PulseSample to JSON, preserving fields kept in raw_meta.

    Channel keys are chosen by `sample.model_name` (canonical for each Hamiltonian
    family). Units format is preserved verbatim from raw_meta — single-key
    `units.channels` for CR/CD, per-channel `units.Omega_y/Omega_x` for CS.
    A `meta.regenerated_by = "qctrl"` marker is added.
    """
    data = copy.deepcopy(sample.raw_meta)
    data["t"] = sample.t_edges.tolist()
    keys = _CHANNEL_KEYS_BY_MODEL.get(sample.model_name, _PREFERRED_CHANNEL_KEYS)
    data["channels"] = {
        keys[0]: sample.controls[:, 0].tolist(),
        keys[1]: sample.controls[:, 1].tolist(),
    }
    data.setdefault("units", {}).setdefault("t", "us")
    data.setdefault("meta", {})["regenerated_by"] = "qctrl"
    Path(path).write_text(json.dumps(data, indent=2))


def load_pulse_library(glob_pattern: str) -> list[PulseSample]:
    paths = sorted(glob.glob(glob_pattern))
    return [load_hypulse_json(p) for p in paths]
