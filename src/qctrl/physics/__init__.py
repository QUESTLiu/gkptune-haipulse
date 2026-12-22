"""Physics primitives for the hybrid qubit-oscillator system."""

from .hamiltonian import (
    HAMILTONIAN_REGISTRY,
    build_hamiltonian,
    build_model,
    build_model_cd_v1,
    build_model_cd_v2,
    build_model_cs_v1,
)
from .metrics import (
    avg_gate_fidelity,
    infidelity,
    leakage_to_high_fock,
    process_fidelity,
    subspace_target,
    subspace_trace_fidelity,
    trace_fidelity,
)
from .operators import HybridOps, build_ops, control_h2
from .propagate import propagate, propagate_trace
from .targets import (
    TARGET_REGISTRY,
    build_target,
    conditional_displacement,
    conditional_rotation,
    conditional_rotation_z,
    conditional_squeezing,
)

__all__ = [
    "HAMILTONIAN_REGISTRY",
    "TARGET_REGISTRY",
    "HybridOps",
    "avg_gate_fidelity",
    "build_hamiltonian",
    "build_model",
    "build_model_cd_v1",
    "build_model_cd_v2",
    "build_model_cs_v1",
    "build_ops",
    "build_target",
    "conditional_displacement",
    "conditional_rotation",
    "conditional_rotation_z",
    "conditional_squeezing",
    "control_h2",
    "infidelity",
    "leakage_to_high_fock",
    "process_fidelity",
    "propagate",
    "propagate_trace",
    "subspace_target",
    "subspace_trace_fidelity",
    "trace_fidelity",
]
