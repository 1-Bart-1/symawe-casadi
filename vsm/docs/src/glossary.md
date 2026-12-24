# Glossary

| Term | Meaning |
|:---|:---|
| VSM | Vortex Step Method: a lifting line method that solves the circulation at three quarters of the chord |
| LLT | Lifting line theory, which solves it at the quarter chord |
| AIC | Aerodynamic influence coefficients: the velocity that unit circulation on each panel induces at each control point |
| Section | Airfoil shape with its polar at one place along the span |
| Unrefined section | A section as given. Loads of the panels are also summed back to these. |
| Refined section | A section between two panels, interpolated from the unrefined ones |
| Panel | The surface between two refined sections, with one circulation |
| Polar | Lift, drag and moment coefficients over the angle of attack |
| `_dist`, `_unrefined_dist` | One value per panel, one per unrefined section |
| `alpha` ``\alpha`` | Angle of attack [rad] |
| `beta` ``\beta`` | Sideslip angle [rad] |
| `delta` ``\delta`` | Deflection of the trailing edge against the chord, down where positive [rad] |
| `theta` ``\theta`` | Twist of a section, nose up where positive [rad] |
| `gamma` ``\Gamma`` | Circulation [m²/s] |
| `mu` ``\mu`` | Dynamic viscosity [N·s/m²] |
| `cl`, `cd`, `cs`, `cm` | Lift, drag, side force and pitching moment coefficients |
