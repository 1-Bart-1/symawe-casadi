/// Files of airfoils: contours, polars and the pressure on their surface, as VortexStepMethod.jl
/// writes them. Angles are in degrees there and in radians here.
#pragma once

#include <string>
#include <vector>

#include "section_aero.hpp"

namespace vsm {

/// Coefficients of an airfoil over angle of attack and trailing edge deflection.
struct PolarTable {
    VectorXd alpha, delta; ///< [rad], ascending
    MatrixXd cl, cd, cm;   ///< (angles, deflections)

    /// The coefficients at other angles of attack and deflections: linear in between, and going on
    /// so beyond the outermost deflections. Beyond the outermost angles lift and moment stay as
    /// they are, and the drag goes on linearly, not below zero.
    PolarTable at(const VectorXd &alpha, const VectorXd &delta) const;
    /// `share` of this table and the rest of `other`, on the angles of both.
    PolarTable blended(const PolarTable &other, double share) const;
};

/// The different ones of `angles` [rad], rising; those closer than round-off are one.
VectorXd different_angles(std::vector<double> angles);

/// The coefficients of a polar in `path`, .arrow or else CSV with a line of names, in any order:
/// `alpha`, `cl`, `cd` and `cm`, or names that hold these as `CmPitch` does, and, for a table over
/// deflections, `delta`. What is not a number
/// is filled in from its neighbours, or left out where there is one deflection.
PolarTable read_polar(const std::string &path);

/// The coefficients of three CSV files, each a matrix with the deflections in its first line, as
/// δ=5.0°, and the angle of attack before each row, as α=2.0°.
PolarTable read_polar_matrices(const std::string &cl, const std::string &cd,
                               const std::string &cm);

/// The nodes of a .dat file, its lines that begin with two numbers.
Contour read_contour(const std::string &path);

/// The surface of the airfoil of `contour`, a .dat file with further ones beside it for its
/// deflections, as wing_d5.dat and wing_dm2p5.dat, whose pressure and friction coefficients are
/// in the tables `cp` and `cf`: `alpha`, `delta` and a column per node.
SectionAero read_surface(const std::string &contour, const std::string &cp,
                         const std::string &cf);

} // namespace vsm
