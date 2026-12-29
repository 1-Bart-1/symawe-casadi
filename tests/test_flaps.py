import numpy as np

from symawe_casadi import VortexSettings

DELTAS = np.array([-0.4, -0.1, 0.0, 0.3])
CIRCULATION = VortexSettings(relaxation=0.1, rtol=1e-12, max_iterations=20000)
FLAPS = [dict(name=f"flap{k}", wing="wing", type="KINEMATIC", points=[f"rib{k}_0"],
              flap_points=[f"rib{k}_{j}" for j in (0, 1, "te")]) for k in range(3)]
