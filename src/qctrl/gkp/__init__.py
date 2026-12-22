"""Single-mode finite-energy square GKP code (independent of the FNO).

``control.py``: drift estimation from syndromes + closed loop (M3); ``schedule.py``:
wall-clock time model for probes and recompilation (M3/M4); ``loop.py``: closed calibration
loop for the stabilizer CD (GKP plan step 5, compiler interface ``compile_cd``).

See ``states.py`` for the displacement / lattice conventions and ``ec.py`` for ideal
error correction (Gaussian shift noise, Steane-type syndromes, nearest-lattice decoder).
"""

from . import control, ec, loop, rounds, schedule
from .states import (
    CD_BETA_STAB,
    LOGICAL_ALPHA,
    LOGICAL_LABELS,
    SQRT_PI,
    STAB_ALPHA,
    annihilation,
    binned_paulis,
    code_summary,
    displacement,
    displacement_unitary,
    expect,
    gkp_basis,
    gkp_position_wavefunction,
    gkp_state,
    gkp_unnormalized,
    hermite_functions,
    logical_paulis,
    mean_photon,
    number_op,
    stabilizers,
    tail_weight,
)

__all__ = [
    "control",
    "loop",
    "ec",
    "schedule",
    "rounds",
    "CD_BETA_STAB",
    "LOGICAL_ALPHA",
    "LOGICAL_LABELS",
    "SQRT_PI",
    "STAB_ALPHA",
    "annihilation",
    "binned_paulis",
    "code_summary",
    "displacement",
    "displacement_unitary",
    "expect",
    "gkp_basis",
    "gkp_position_wavefunction",
    "gkp_state",
    "gkp_unnormalized",
    "hermite_functions",
    "logical_paulis",
    "mean_photon",
    "number_op",
    "stabilizers",
    "tail_weight",
]
