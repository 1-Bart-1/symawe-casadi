"""Wings, their aerodynamics and the solver, on the compiled library."""

from .library import cross as jit_cross
from .library import dot as jit_dot
from .library import norm as jit_norm

__all__ = ["jit_cross", "jit_dot", "jit_norm"]
