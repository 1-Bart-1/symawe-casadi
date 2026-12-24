"""Kite systems from awesIO structure documents, flown, linearized and put in balance by the
compiled library `symawe_casadi`.

Arrays hold one row per point, segment, panel or other component.
"""

from .library import LibraryError, VortexSettings
from .model import Model, RightHandSide
from .system import System, project_file, read_project, read_system, tube_mass

__all__ = ["LibraryError", "Model", "RightHandSide", "System", "VortexSettings", "project_file",
           "read_project", "read_system", "tube_mass"]
