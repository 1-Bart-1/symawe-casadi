"""Wings and bridles from YAML files."""

import numpy as np
import yaml

from .AirfoilAerodynamics import AirfoilAerodynamics
from .WingGeometry import Wing


def table(entry):
    """The rows of a table of `headers` and `data`, each by header."""
    return [dict(zip(entry["headers"], row)) for row in entry["data"]]


def read_wing(path, n_panels, spanwise_panel_distribution="uniform", ml_models_dir=None):
    """The wing of the tables `wing_sections` and `wing_airfoils` of a file."""
    with open(path) as file:
        config = yaml.safe_load(file)
    airfoils = config["wing_airfoils"]
    for needed in ("alpha_range", "reynolds"):
        if needed not in airfoils:
            raise ValueError(
                f"Missing required '{needed}' in 'wing_airfoils' section of YAML config.")
    rows = table(airfoils)
    if ml_models_dir is None and any(row["type"] == "masure_regression" for row in rows):
        raise ValueError("ml_models_dir must be provided for masure_regression.")
    polars = AirfoilAerodynamics.from_yaml_entry_batch(
        airfoil_ids=[row["airfoil_id"] for row in rows],
        airfoil_types=[row["type"] for row in rows],
        airfoil_params_list=[row["info_dict"] for row in rows],
        alpha_range=airfoils["alpha_range"], reynolds=airfoils["reynolds"], file_path=path,
        ml_models_dir=ml_models_dir)
    wing = Wing(n_panels=n_panels, spanwise_panel_distribution=spanwise_panel_distribution)
    for row in table(config["wing_sections"]):
        edges = ([row[f"{edge}_{axis}"] for axis in "xyz"] for edge in ("LE", "TE"))
        wing.add_section(*edges, polars[row["airfoil_id"]])
    return wing


def read_bridles(path):
    """The bridle lines of a file, each as [first end, second end, diameter]."""
    with open(path) as file:
        structure = yaml.safe_load(file)
    points = {0: structure.get("bridle_point_node", [0.0, 0.0, 0.0])}
    for group in ("wing_particles", "bridle_particles"):
        points |= {int(row[0]): row[1:4] for row in structure[group]["data"]}
    points = {number: np.array(point, float) for number, point in points.items()}
    missing = sorted(set(range(max(points) + 1)) - set(points))
    if missing:
        raise ValueError(f"Particles missing coordinates for ids: {missing}")
    headers = structure["bridle_lines"]["headers"]
    diameter = headers.index("d" if "d" in headers else "diameter")
    diameters = {row[0]: row[diameter] for row in structure["bridle_lines"]["data"]}
    lines = []
    for name, *ends in structure["bridle_connections"]["data"]:
        if name not in diameters:
            raise KeyError(f"Connection '{name}' not found in bridle_lines. "
                           "Add it there (with diameter 'd') or rename to match.")
        # over a pulley a line runs on to a third point
        lines += [[points[int(one)], points[int(other)], diameters[name]]
                  for one, other in zip(ends, ends[1:])]
    return lines
