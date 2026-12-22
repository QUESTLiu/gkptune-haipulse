"""Full model with a smooth (continuous) tone envelope, plus helpers shared by the checks.

exact.ExactSim keeps the envelope constant per slot (staircase). Here the envelope A_k(t) is a
function of time, evaluated at every integrator sub-step (the lab sends the smooth envelope).
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "analysis/exact_ham"))
import exact  # noqa: E402


class SmoothSim(exact.ExactSim):
    def outputs_fn(self, Afuns):
        """Afuns: list of callables t (array, us) -> (len(t), nk) complex tone amplitudes."""
        fB = []
        for Af in Afuns:
            A = np.asarray(Af(self.tb), np.complex128) * self.rescale[None, :]
            fB.append(np.sum(A * self.ph_k, axis=1))
        return np.asarray(self._prop(jnp.asarray(np.stack(fB))))


def slot_mid(Af, T, n):
    """Envelope sampled at n slot midpoints -> (n, nk), and dt."""
    dt = T / n
    return Af((np.arange(n) + 0.5) * dt), dt
