"""Polars of airfoils from the models a wing's file can name."""

import hashlib
import json
import logging
import pickle
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import airfoil

MASURE_MODELS = {1e6: "ET_re1e6.pkl", 5e6: "ET_re5e6.pkl", 2e7: "ET_re2e7.pkl"}
MASURE_INPUTS = ("t", "eta", "kappa", "delta", "lambda", "phi")


class AirfoilAerodynamics:
    """The polar of one airfoil: `alpha` [rad], `CL`, `CD` and `CM`. Made by `from_yaml_entry`."""

    _masure_model_cache = {}
    _cached_types = ("masure_regression", "neuralfoil")

    def __init__(self):
        raise RuntimeError("Use AirfoilAerodynamics.from_yaml_entry(...) to instantiate.")

    @classmethod
    def from_yaml_entry(cls, airfoil_type, airfoil_params, alpha_range=None, reynolds=None,
                        file_path=None, ml_models_dir=None):
        """The polar of an airfoil at the angles `alpha_range` [deg] (first, last, step).

        `airfoil_type` and the keys of `airfoil_params` are "inviscid"; "breukels_regression"
        with `t` and `kappa`; "polars" with `csv_file_path`; "neuralfoil" with `dat_file_path`
        and optionally `model_size`, `xtr_lower`, `xtr_upper` and `n_crit`; or
        "masure_regression" with `t`, `eta`, `kappa`, `delta`, `lambda` and `phi`, whose models
        lie in `ml_models_dir`. Paths are relative to the folder of `file_path`.
        """
        self = object.__new__(cls)
        self.source = airfoil_type.lower()
        if self.source not in ("inviscid", "breukels_regression", "polars", "neuralfoil",
                               "masure_regression"):
            raise ValueError(f"Unknown airfoil type: {airfoil_type}")
        if self.source in ("polars", "neuralfoil") and file_path is None:
            raise ValueError(f"file_path must be provided for airfoil type '{self.source}'.")
        degrees = None if alpha_range is None else angles(alpha_range)
        self.alpha = None if degrees is None else np.deg2rad(degrees)
        if self.source == "inviscid":
            self.CL = 2 * np.pi * self.alpha
            self.CD, self.CM = np.zeros((2, len(degrees)))
        elif self.source == "breukels_regression":
            self.CL, self.CD, self.CM = airfoil.breukels(airfoil_params["t"],
                                                         airfoil_params["kappa"], self.alpha)
        elif self.source == "polars":
            self._read_polar(Path(file_path).parent / airfoil_params["csv_file_path"])
        elif self.source == "neuralfoil":
            network = airfoil.network(airfoil_params.get("model_size", "xxxlarge"))
            found = network.evaluate_contour(
                airfoil.read_contour(Path(file_path).parent / airfoil_params["dat_file_path"]),
                self.alpha, reynolds, n_crit=airfoil_params.get("n_crit", 9),
                xtr_upper=airfoil_params.get("xtr_upper", 0.01),
                xtr_lower=airfoil_params.get("xtr_lower", 0.01))
            self.CL, self.CD, self.CM = found["cl"], found["cd"], found["cm"]
        else:
            own = [airfoil_params[name] for name in MASURE_INPUTS]
            model = cls._load_masure_regression_model(reynolds, ml_models_dir)
            self.CD, self.CL, self.CM = model.predict(
                np.column_stack([np.tile(own, (len(degrees), 1)), degrees])).T
        return self

    def _read_polar(self, path):
        """Take the columns of a CSV file, at the file's own angles where none were asked for."""
        table = pd.read_csv(path)
        found = table["alpha"].to_numpy(float)
        if np.max(np.abs(found)) > 2 * np.pi:
            found = np.deg2rad(found)
        if self.alpha is None:
            self.alpha = found
        self.CL, self.CD, self.CM = (
            np.interp(self.alpha, found, table[column_like(table, name)])
            for name in ("cl", "cd", "cm"))

    def to_polar_array(self):
        """Columns of angle of attack [rad], lift, drag and moment coefficient."""
        return np.column_stack([self.alpha, self.CL, self.CD, self.CM])

    @classmethod
    def from_yaml_entry_batch(cls, airfoil_ids, airfoil_types, airfoil_params_list,
                              alpha_range=None, reynolds=None, file_path=None,
                              ml_models_dir=None):
        """`to_polar_array` of each airfoil by its id. With `ml_models_dir` the polars of the
        slow models are kept there for the day."""
        if not len(airfoil_ids) == len(airfoil_types) == len(airfoil_params_list):
            raise ValueError("All input lists must have the same length")
        kept = None
        if ml_models_dir is not None and any(kind.lower() in cls._cached_types
                                             for kind in airfoil_types):
            folder = cls._get_cache_dir(ml_models_dir)
            cls._cleanup_old_cache_files(folder)
            asked = json.dumps([airfoil_ids, airfoil_types, airfoil_params_list, alpha_range,
                                reynolds, str(file_path)], sort_keys=True)
            digest = hashlib.sha256(asked.encode()).hexdigest()[:16]
            kept = folder / f"aerodynamic_cache_{today()}_{digest}.pkl"
            if kept.exists():
                return pickle.loads(kept.read_bytes())
        polars = {
            name: cls.from_yaml_entry(kind, given, alpha_range, reynolds, file_path,
                                      ml_models_dir).to_polar_array()
            for name, kind, given in zip(airfoil_ids, airfoil_types, airfoil_params_list)}
        if kept is not None:
            kept.write_bytes(pickle.dumps(polars))
        return polars

    @classmethod
    def _load_masure_regression_model(cls, reynolds, ml_models_dir):
        if reynolds in cls._masure_model_cache:
            return cls._masure_model_cache[reynolds]
        if reynolds not in MASURE_MODELS:
            raise ValueError(f"No model available for Re={reynolds}. Available: 5e6, 1e6, 2e7")
        if ml_models_dir is None:
            raise ValueError("ml_models_dir must be provided for masure_regression.")
        path = Path(ml_models_dir) / MASURE_MODELS[reynolds]
        if not path.exists():
            raise FileNotFoundError(f"Model file {path} not found; the README says where the "
                                    "regression models are downloaded.")
        with warnings.catch_warnings(), path.open("rb") as file:
            warnings.filterwarnings("ignore", category=UserWarning)
            model = update_estimator(pickle.load(file))
        cls._masure_model_cache[reynolds] = model
        return model

    @staticmethod
    def _get_cache_dir(ml_models_dir):
        folder = Path(ml_models_dir) / "cache"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @staticmethod
    def _cleanup_old_cache_files(cache_dir):
        """Remove the polars kept on another day."""
        for path in Path(cache_dir).glob("aerodynamic_cache_*.pkl"):
            if path.name.split("_")[2] != today():
                path.unlink()
                logging.info("Removed old cache file: %s", path.name)


def today():
    return datetime.now().strftime("%Y%m%d")


def angles(alpha_range):
    first, last, step = alpha_range
    return np.arange(first, last + step, step, dtype=float)


def column_like(table, name):
    return next(column for column in table.columns if name in column.lower())


def update_estimator(model):
    """Give the trees of a model written by an older scikit-learn what a newer one reads."""
    steps = getattr(model, "named_steps", {}).values() or getattr(model, "estimators_", [])
    for part in steps:
        update_estimator(part)
    if not hasattr(model, "monotonic_cst"):
        model.monotonic_cst = None
    if not hasattr(model, "_support_missing_values"):
        model._support_missing_values = lambda X: False
    return model
