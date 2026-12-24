"""Kite systems from awesIO structure documents, flown, linearized and trimmed by the compiled
library `symawe_casadi`.

Arrays hold one row per point, segment, panel or other component.
"""

from .library import LibraryError, VortexSettings
from .model import Model
from .system import System, read_system
from .wing import Wing

__all__ = ["LibraryError", "Model", "System", "VortexSettings", "Wing", "read_system"]
