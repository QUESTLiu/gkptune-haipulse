"""One pulse compiler for CD, CR, CS on multi-ion multi-mode traps (closed, told hw).

    from qctrl.compiler import compile_gate, make_trap
    res = compile_gate(make_trap("axial", 3, 0, 0, 2 * 3.14159 * 1.7, 0.05), "CD", 0.3, T=100.0)

See api.py for the call, configs/compiler/default.yaml for the settings.
"""

from .api import Compiler, CompileResult, ToldHW, compile_gate, load_config
from .trap import Trap, make_trap, sample_trap

__all__ = [
    "CompileResult",
    "Compiler",
    "ToldHW",
    "Trap",
    "compile_gate",
    "load_config",
    "make_trap",
    "sample_trap",
]
