"""Reinforcement Learning from Demonstration (RLfD) primitives."""

from .buffer_seed import seed_buffer_from_pulses
from .pulse_io import PulseSample, load_hypulse_json, load_pulse_library, save_hypulse_json

# `behavior_clone` lives in .bc_pretrain, which imports torch. We expose it
# via PEP 562 __getattr__ so JAX-only consumers (e.g. the end-to-end Lindblad
# training script) can import this package without a torch dependency.

__all__ = [
    "PulseSample",
    "behavior_clone",
    "load_hypulse_json",
    "load_pulse_library",
    "save_hypulse_json",
    "seed_buffer_from_pulses",
]


def __getattr__(name):
    if name == "behavior_clone":
        from .bc_pretrain import behavior_clone

        return behavior_clone
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
