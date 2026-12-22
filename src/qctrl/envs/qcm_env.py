"""Gymnasium environment for the qubit-oscillator gate (QCM = qubit-cavity-mode).

Phase 1 (default): a single fixed gate (HyPulse CR), no domain randomization.
Phase 2 hooks: per-axis randomization flags. Production deployment turns on
randomize_theta only; device params (delta, eta, phi0) stay fixed at the
Sydney calibration values.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces

from qctrl.physics import build_hamiltonian, build_target, process_fidelity, trace_fidelity


@dataclass
class QCMEnvConfig:
    # Hilbert space
    cutoff: int = 15

    # Pulse timing (matches HyPulse CR_ded6e0fbc9.json)
    num_intervals: int = 200
    interval_size: float = 1.5  # us
    amp_bound: float = 1.0  # rad/us

    # Hamiltonian model: which physics builder to dispatch to (qctrl.physics.HAMILTONIAN_REGISTRY).
    # Independent of target_name: a research config could pair an unusual (model, target).
    # Typical combos: eq2_cr_v1+conditional_rotation, cd_v1+conditional_displacement,
    # cs_v1+conditional_squeezing.
    hamiltonian_model: str = "eq2_cr_v1"

    # Target gate.  Per-target nominal value + range live alongside; the active gate
    # parameter is selected by `target_name` at reset time.  See `_resolve_gate_param`.
    target_name: str = "conditional_rotation"
    target_theta: float = 0.382123
    target_alpha: float = 0.25  # CD nominal
    target_r: float = 0.25  # CS nominal
    target_phi: float = 0.0  # CS-specific squeezing angle (auxiliary; v1 demos all use 0)

    # Nominal device params (Sydney calibration)
    delta_rad_per_us: float = 0.06283185307179587
    eta: float = 0.083
    phi0: float = 1.5707963267948966  # pi/2

    # Per-axis domain randomization. Production deployment: ONLY randomize_theta = True
    # (phi0, eta, delta are fixed by the Sydney calibration; the trained model serves
    # pulses for arbitrary theta at fixed device params).
    randomize_theta: bool = False
    randomize_alpha: bool = False
    randomize_r: bool = False
    randomize_delta: bool = False
    randomize_eta: bool = False
    randomize_phi0: bool = False
    randomize_interval: bool = False
    delta_range: tuple[float, float] = (0.03, 0.10)
    eta_range: tuple[float, float] = (0.06, 0.10)
    phi0_range: tuple[float, float] = (0.0, 6.283185307179586)
    theta_range: tuple[float, float] = (0.1, 1.5)
    alpha_range: tuple[float, float] = (0.05, 0.50)
    r_range: tuple[float, float] = (0.05, 0.50)
    interval_size_range: tuple[float, float] = (1.0, 2.0)

    # Reward shaping
    terminal_bonus: bool = True
    reward_scale: float = 1.0

    n_fourier_features: int = 16  # K_t; time Fourier dims = 2*K_t (sin + cos)
    n_theta_fourier_features: int = 16  # K_th; theta Fourier dims = 2*K_th (sin + cos)

    seed: int | None = None


class QCMEnv(gym.Env):
    """Hybrid qubit-cavity-mode RL environment.

    Time index t/N is encoded with K_t sinusoidal Fourier features (default 16, 32 dims).
    Theta is also Fourier-expanded with K_th features (default 8, 16 dims) so a single
    actor can fit pulses across the demo corpus's theta range without spectral bias
    smoothing them together. Device params (delta, eta, phi0) stay as raw normalized
    scalars since the action is smooth in those.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: QCMEnvConfig):
        super().__init__()
        self.cfg = config
        self.dim = 2 * config.cutoff
        self.n_controls = 2

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        # Obs layout: [t_norm, sin/cos(pi*k*t_norm) for k=1..K_t,
        #              theta_norm, sin/cos(pi*k*theta_norm) for k=1..K_th,
        #              delta_norm, eta_norm, phi0_norm]
        # Total dims: 1 + 2*K_t + 1 + 2*K_th + 3 = 5 + 2*(K_t + K_th).
        # Bounds widened to [-2, 2] so reset_with_params can pass values outside the
        # randomization range without violating the space.
        K_t = config.n_fourier_features
        K_th = config.n_theta_fourier_features
        self._obs_dim = 5 + 2 * (K_t + K_th)
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(self._obs_dim,), dtype=np.float32
        )

        self._t_idx: int = 0
        self._actions: list[np.ndarray] = []
        self._U_running: np.ndarray | None = None
        self._U_target: np.ndarray | None = None
        self._H_d = self._H1 = self._H2 = None
        self._delta = self._eta = self._phi0 = self._theta = self._dt = None
        self._phi: float = 0.0  # CS-only auxiliary squeeze angle (target arg)
        self._prev_F: float = 0.0
        self._np_random = np.random.default_rng(config.seed)

    # ---- helpers ----
    def _normalize(self, val: float, lo: float, hi: float) -> float:
        if hi == lo:
            return 0.0
        return float(2.0 * (val - lo) / (hi - lo) - 1.0)

    def _build_obs(self) -> np.ndarray:
        cfg = self.cfg
        K_t = cfg.n_fourier_features
        K_th = cfg.n_theta_fourier_features

        # Time-Fourier
        t_norm = (self._t_idx / cfg.num_intervals) * 2.0 - 1.0
        ks_t = np.arange(1, K_t + 1, dtype=np.float32)
        ft_sin = np.sin(np.pi * ks_t * t_norm)
        ft_cos = np.cos(np.pi * ks_t * t_norm)

        # Gate-param Fourier (same pi-scaling, so k=1 spans gp_norm in [-1, 1]).
        # _theta is the universal slot for the active gate parameter (theta/alpha/r);
        # the normalization range follows target_name via _active_gate_range().
        theta_norm = self._normalize(self._theta, *self._active_gate_range())
        ks_th = np.arange(1, K_th + 1, dtype=np.float32)
        fth_sin = np.sin(np.pi * ks_th * theta_norm)
        fth_cos = np.cos(np.pi * ks_th * theta_norm)

        return np.concatenate(
            [
                np.array([t_norm], dtype=np.float32),
                ft_sin.astype(np.float32),
                ft_cos.astype(np.float32),
                np.array([theta_norm], dtype=np.float32),
                fth_sin.astype(np.float32),
                fth_cos.astype(np.float32),
                np.array(
                    [
                        self._normalize(self._delta, *cfg.delta_range),
                        self._normalize(self._eta, *cfg.eta_range),
                        self._normalize(self._phi0, *cfg.phi0_range),
                    ],
                    dtype=np.float32,
                ),
            ],
            axis=0,
        )

    # ---- gate-family helpers ----
    _GATE_PARAM_NAME = {
        "conditional_rotation": "theta",
        "conditional_rotation_z": "theta",
        "conditional_displacement": "alpha",
        "conditional_squeezing": "r",
    }

    def _active_gate_range(self) -> tuple[float, float]:
        """Return (lo, hi) range for the active gate parameter (used for obs normalization)."""
        name = self.cfg.target_name
        if name in ("conditional_rotation", "conditional_rotation_z"):
            return self.cfg.theta_range
        if name == "conditional_displacement":
            return self.cfg.alpha_range
        if name == "conditional_squeezing":
            return self.cfg.r_range
        raise ValueError(f"unknown target_name {name!r}")

    def _resolve_initial_gate_param(self) -> float:
        """Pick gate-param value at reset time, honoring the corresponding randomize flag."""
        cfg = self.cfg
        name = cfg.target_name
        if name in ("conditional_rotation", "conditional_rotation_z"):
            return (
                float(self._np_random.uniform(*cfg.theta_range))
                if cfg.randomize_theta
                else cfg.target_theta
            )
        if name == "conditional_displacement":
            return (
                float(self._np_random.uniform(*cfg.alpha_range))
                if cfg.randomize_alpha
                else cfg.target_alpha
            )
        if name == "conditional_squeezing":
            return float(self._np_random.uniform(*cfg.r_range)) if cfg.randomize_r else cfg.target_r
        raise ValueError(f"unknown target_name {name!r}")

    def _rebuild_physics(self) -> None:
        # ---- Hamiltonian: dispatch on hamiltonian_model ----
        ham_kwargs: dict = {
            "cutoff": self.cfg.cutoff,
            "delta": self._delta,
            "dtype": jnp.complex128,
        }
        if self.cfg.hamiltonian_model == "eq2_cr_v1":
            ham_kwargs["g_eff"] = self._eta
            ham_kwargs["phi0"] = self._phi0
        elif self.cfg.hamiltonian_model in ("cs_v1", "cd_v2"):
            ham_kwargs["eta"] = self._eta
        # cd_v1 needs only cutoff + delta; builder swallows extras via **ignored.
        H_d, (H1, H2), _ = build_hamiltonian(self.cfg.hamiltonian_model, **ham_kwargs)
        self._H_d, self._H1, self._H2 = H_d, H1, H2

        # ---- Target: dispatch on target_name ----
        # self._theta is the universal active-gate-param slot (theta/alpha/r);
        # self._phi is the auxiliary squeeze angle (CS-only, default 0).
        param_name = self._GATE_PARAM_NAME.get(self.cfg.target_name)
        if param_name is None:
            raise ValueError(f"unknown target_name {self.cfg.target_name!r}")
        target_kwargs: dict = {param_name: self._theta}
        if self.cfg.target_name == "conditional_squeezing":
            target_kwargs["phi"] = self._phi
        self._U_target = np.asarray(
            build_target(
                self.cfg.target_name,
                cutoff=self.cfg.cutoff,
                dtype=jnp.complex128,
                **target_kwargs,
            ),
            dtype=np.complex128,
        )

    # ---- gym API ----
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._np_random = np.random.default_rng(seed)

        cfg = self.cfg
        self._delta = (
            float(self._np_random.uniform(*cfg.delta_range))
            if cfg.randomize_delta
            else cfg.delta_rad_per_us
        )
        self._eta = float(self._np_random.uniform(*cfg.eta_range)) if cfg.randomize_eta else cfg.eta
        self._phi0 = (
            float(self._np_random.uniform(*cfg.phi0_range)) if cfg.randomize_phi0 else cfg.phi0
        )
        self._theta = self._resolve_initial_gate_param()
        self._phi = float(cfg.target_phi)  # CS auxiliary; not currently randomized
        self._dt = (
            float(self._np_random.uniform(*cfg.interval_size_range))
            if cfg.randomize_interval
            else cfg.interval_size
        )

        self._rebuild_physics()
        self._t_idx = 0
        self._actions = []
        self._U_running = np.eye(self.dim, dtype=np.complex128)
        self._prev_F = float(trace_fidelity(self._U_running, self._U_target))
        return self._build_obs(), {}

    def reset_with_params(
        self,
        *,
        delta=None,
        eta=None,
        phi0=None,
        theta=None,
        alpha=None,
        r=None,
        phi=None,
        interval_size=None,
        seed=None,
    ):
        """Deterministic reset for inference / verification / replay.

        Provide exactly one of `theta`, `alpha`, `r` matching the active `target_name`.
        Other physical params (`delta`, `eta`, `phi0`, `phi`, `interval_size`) are
        optional — missing values fall back to the env config (`self.cfg`).
        `phi` is the CS auxiliary squeeze angle (defaults to 0; ignored by other targets).
        """
        if seed is not None:
            self._np_random = np.random.default_rng(seed)

        provided = [v for v in (theta, alpha, r) if v is not None]
        if len(provided) != 1:
            raise ValueError(
                f"Provide exactly one of theta/alpha/r; got {len(provided)} non-None values"
            )

        self._delta = float(delta) if delta is not None else self.cfg.delta_rad_per_us
        self._eta = float(eta) if eta is not None else self.cfg.eta
        self._phi0 = float(phi0) if phi0 is not None else self.cfg.phi0
        self._theta = float(provided[0])  # _theta is the universal active-gate-param slot
        self._phi = float(phi) if phi is not None else 0.0
        self._dt = float(interval_size) if interval_size is not None else self.cfg.interval_size

        self._rebuild_physics()
        self._t_idx = 0
        self._actions = []
        self._U_running = np.eye(self.dim, dtype=np.complex128)
        self._prev_F = float(trace_fidelity(self._U_running, self._U_target))
        return self._build_obs(), {}

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.shape != (2,):
            raise ValueError(f"Expected action shape (2,), got {a.shape}")
        a = np.clip(a, -1.0, 1.0)
        u = a * self.cfg.amp_bound  # physical controls (rad/us)
        self._actions.append(u.astype(np.float64))

        H_t = self._H_d + u[0] * self._H1 + u[1] * self._H2
        U_step = np.asarray(jax.scipy.linalg.expm(-1j * H_t * self._dt), dtype=np.complex128)
        self._U_running = U_step @ self._U_running

        self._t_idx += 1
        terminated = self._t_idx >= self.cfg.num_intervals
        truncated = False

        F_now = float(trace_fidelity(self._U_running, self._U_target))
        reward = (F_now - self._prev_F) * self.cfg.reward_scale
        self._prev_F = F_now

        info: dict = {}
        if terminated:
            if self.cfg.terminal_bonus:
                reward += F_now * self.cfg.reward_scale
            info = {
                "trace_fidelity": F_now,
                "process_fidelity": float(process_fidelity(self._U_running, self._U_target)),
                "controls": np.array(self._actions),
                "delta": self._delta,
                "eta": self._eta,
                "phi0": self._phi0,
                "theta": self._theta,  # back-compat alias for the active gate parameter
                "gate_param": self._theta,
                "gate_param_name": self._GATE_PARAM_NAME[self.cfg.target_name],
                "interval_size": self._dt,
                "num_intervals": self._t_idx,
                "total_time": self._t_idx * self._dt,
                "target_name": self.cfg.target_name,
            }

        return self._build_obs(), float(reward), terminated, truncated, info

    def render(self):
        return None

    def close(self):
        return None
