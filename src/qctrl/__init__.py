"""Simulation and pulse-synthesis code for hybrid qubit-oscillator gates and GKP error correction."""

import jax

# Enable 64-bit so the complex128 verification path actually uses double precision
# instead of being silently downgraded to complex64.
jax.config.update("jax_enable_x64", True)

__version__ = "0.1.0"
