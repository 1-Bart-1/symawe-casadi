/// The rigidities of inflated tubes and how they soften, from the tube's size, pressure and
/// fabric.
#pragma once

#include <functional>
#include <map>

#include "system.hpp"

namespace symawe {

/// Mass [kg] of the fabric of a tube of a `radius` and `length` [m], of `areal_density` [kg/m^2].
double tube_mass(double radius, double length, double areal_density);

/// An inflated tube of a `radius` [m] at a `pressure` [Pa], by the constants C1 to C19 of
/// Breukels' 2011 fits.
struct InflatedTube {
    double radius, pressure;
    std::vector<double> constants;
};

/// The stiffnesses of a tube EA, GA [N], GJ and EI [N m^2] as it begins to deform.
struct TubeStiffness {
    double axial, shear, torsion, bending;
};

/// By Breukels' fits; throws outside the range they were made in.
TubeStiffness breukels_stiffness(const InflatedTube &tube);

/// The stiffness EI [N m^2] of a tube whose fabric has the `membrane_stiffness` [N/m].
double fabric_bending_stiffness(const InflatedTube &tube, double membrane_stiffness);

/// By a fabric of `membrane_stiffness` [N/m] and, in torsion, by Breukels' fit.
TubeStiffness membrane_stiffness(const InflatedTube &tube, double membrane_stiffness);

/// Breukels' torsion law.
SofteningLaw breukels_torsion_law(const InflatedTube &tube);

/// The bending law of Breukels' cantilever: its curve, saturating without a collapse, or a power
/// law from half its collapse moment to that.
SofteningLaw saturating_bending_law(const InflatedTube &tube);
SofteningLaw breukels_bending_law(const InflatedTube &tube);

/// The power law nearest to the wrinkled section of Comer and Levy, for a bending stiffness
/// `bending` [N m^2] before the fabric wrinkles.
SofteningLaw comer_levy_bending_law(const InflatedTube &tube, double bending);

/// The laws that a document may name for the torsion of a tube and for its bending, `linear`
/// among them; `bending` [N m^2] is the stiffness before the fabric wrinkles.
using LawOf = std::function<SofteningLaw(const InflatedTube &)>;
std::map<std::string, LawOf> torsion_laws();
std::map<std::string, LawOf> bending_laws(double bending);

/// The moment [N m] at each of the `strains` [1/m] of a mode that resists with the `rigidity`
/// [N m^2] at first and softens by `law`.
Eigen::ArrayXd law_moment(double rigidity, const SofteningLaw &law,
                          const Eigen::ArrayXd &strains);

/// The tip force [N] of Breukels' cantilever of 1 m of `tube` at each of its tip's
/// `deflections` [m], and the deflection at which it collapses.
Eigen::ArrayXd breukels_tip_force(const InflatedTube &tube, const Eigen::ArrayXd &deflections);
double breukels_collapse(const InflatedTube &tube);

} // namespace symawe
