"""Store the networks of the installed `neuralfoil` package, uncompressed, with their licence.

    python vsm/reference/store_neuralfoil.py

The arrays and their names are those of the package.
"""

import shutil
from importlib.metadata import files
from pathlib import Path

import neuralfoil
import numpy as np

STORE = Path(__file__).parents[1] / "data" / "neuralfoil"

STORE.mkdir(parents=True, exist_ok=True)
for path in (Path(neuralfoil.__file__).parent / "nn_weights_and_biases").glob("*.npz"):
    np.savez(STORE / path.name, **np.load(path))
licence = next(file for file in files("neuralfoil") if file.name.startswith("LICENSE"))
shutil.copyfile(licence.locate(), STORE / "LICENSE")
