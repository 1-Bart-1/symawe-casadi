"""The wake behind the panels."""

import numpy as np

from .Filament import SemiInfiniteFilament


class Wake:
    def __init__(self):
        raise RuntimeError("Use Wake.frozen_wake(...) static method.")

    @staticmethod
    def frozen_wake(va_distribution, panels):
        """Let each of the `panels` leave its wake along its own row of `va_distribution`."""
        va_distribution = np.asarray(va_distribution, float)
        if va_distribution.shape != (len(panels), 3):
            raise ValueError(
                f"va_distribution must be shape ({len(panels)}, 3), got {va_distribution.shape}")
        speeds = np.linalg.norm(va_distribution, axis=1)
        if np.any(speeds <= 0.0):
            raise ValueError("Every panel needs a non-zero apparent velocity.")
        for panel, va, speed in zip(panels, va_distribution, speeds):
            if len(panel.filaments) not in (3, 5):
                raise ValueError("The panel has an unexpected number of filaments")
            panel.filaments[3:] = [SemiInfiniteFilament(start, va / speed, speed, direction)
                                   for start, direction in ((panel.TE_point_1, 1),
                                                            (panel.TE_point_2, -1))]
        return panels
