"""The kite of two plates as a rigid wing, linearized where it flies steadily: the matrices
A, B, C and D of a state-space model from the winch's torque to the heading, the angle of
attack and the force at the winch."""

from pathlib import Path

import numpy as np

from symawe_casadi import Model, VortexSettings, read_project

system = read_project(Path(__file__).parent / "data" / "2plate_kite" / "rigid_system.yaml")
model = Model(system, VortexSettings(of=system))
p = model.parameters()
x = model.find_steady_state(model.state(), p)

torque = model.part(np.arange(model.n_parameters), "p.torque").ravel()
by_state, by_parameters = model.linearize(x, p)
outputs = model.linearize(x, p, "heading", "angle_of_attack", "winch_force")
A, B = by_state.toarray(), by_parameters.toarray()[:, torque]
C, D = outputs[0].toarray(), outputs[1].toarray()[:, torque]
growth = np.linalg.eigvals(A).real.max()
print(f"{len(A)} states, {B.shape[1]} input, {len(C)} outputs; "
      f"with the winch free its fastest mode grows at {growth:.3f} 1/s")
