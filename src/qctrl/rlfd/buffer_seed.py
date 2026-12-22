"""Seed an SB3 replay buffer with HyPulse demonstration pulses."""

from __future__ import annotations

import numpy as np

from .pulse_io import PulseSample


def seed_buffer_from_pulses(
    model,
    env,
    pulses: list[PulseSample],
    noise_std: float = 0.0,
    n_replicas: int = 1,
    verbose: bool = True,
) -> dict:
    """Replay each demonstration through env.step, push (obs, action, reward, next_obs, done)
    transitions into model.replay_buffer.

    For each pulse, n_replicas trajectories are recorded:
      - Replica 0: zero-noise replay (the exact demonstration). Always included.
      - Replicas 1..n_replicas-1: noise_std Gaussian noise added to actions, clipped to [-1, 1].

    Returns a dict of summary stats over terminal trace fidelities.
    """
    if n_replicas < 1:
        raise ValueError(f"n_replicas must be >= 1, got {n_replicas}")

    rng = np.random.default_rng()
    n_transitions = 0
    terminal_fids: list[float] = []

    for pulse in pulses:
        actions_clean = (pulse.controls / env.cfg.amp_bound).astype(np.float32)
        n_steps = actions_clean.shape[0]

        for replica in range(n_replicas):
            obs, _ = env.reset_with_params(
                delta=pulse.params["delta_rad_per_us"],
                eta=pulse.params["eta"],
                phi0=pulse.params["phi0"],
                theta=pulse.params["theta"],
                interval_size=pulse.dt,
            )
            info: dict = {}
            for t in range(n_steps):
                action = actions_clean[t]
                if replica > 0 and noise_std > 0:
                    action = action + rng.normal(0.0, noise_std, action.shape).astype(np.float32)
                action = np.clip(action, -1.0, 1.0).astype(np.float32)

                next_obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)

                # SB3 replay buffer expects (n_envs, *) shapes; here n_envs=1.
                model.replay_buffer.add(
                    obs[None],
                    next_obs[None],
                    action[None],
                    np.array([reward], dtype=np.float32),
                    np.array([done]),
                    [info],
                )
                obs = next_obs
                n_transitions += 1

            terminal_fids.append(float(info.get("trace_fidelity", 0.0)))

    fids = np.array(terminal_fids, dtype=np.float64)
    result = {
        "n_pulses": len(pulses),
        "n_replicas": n_replicas,
        "n_transitions_added": n_transitions,
        "mean_terminal_trace_F": float(fids.mean()),
        "std_terminal_trace_F": float(fids.std()),
        "min_terminal_trace_F": float(fids.min()),
        "max_terminal_trace_F": float(fids.max()),
    }
    if verbose:
        print(
            f"[seed_buffer] pulses={result['n_pulses']} replicas={n_replicas} "
            f"transitions={n_transitions} "
            f"F_mean={result['mean_terminal_trace_F']:.6f} "
            f"F_min={result['min_terminal_trace_F']:.6f}"
        )
    return result
