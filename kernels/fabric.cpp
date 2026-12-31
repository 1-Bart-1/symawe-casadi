/// The kernel of the canopy's fabric.
#include "components.hpp"
#include "kernel.hpp"

namespace symawe {

using namespace vsm;
namespace {

using namespace physics;

/// What a triangle of fabric pulls on its corners with and weighs on each, and the lower and
/// the higher principal membrane force in it.
const Define face{{
    "face",
    {{"pos_1", 3}, {"pos_2", 3}, {"pos_3", 3}, {"vel_1", 3}, {"vel_2", 3}, {"vel_3", 3},
     {"rest_lengths", 3}, {"stiffness"}, {"poisson_ratio"}, {"damping"}, {"areal_density"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        FabricTriangle fabric{q["rest_lengths"], q["stiffness"], q["poisson_ratio"],
                              q["damping"]};
        SX pos = horzcat(q["pos_1"], q["pos_2"], q["pos_3"]);
        SX vel = horzcat(q["vel_1"], q["vel_2"], q["vel_3"]);
        SX forces = fabric.corner_forces(pos, vel);
        SX moved = SX::sym("moved", 3, 3);
        SX strain_rate = SX::substitute(SX::jtimes(fabric.strain(moved), moved, vel), moved, pos);
        auto [lower, higher] = principal_values(fabric.tension(fabric.strain(pos), strain_rate));
        return {{"force_1", column(forces, 0)},
                {"force_2", column(forces, 1)},
                {"force_3", column(forces, 2)},
                {"corner_mass", q["areal_density"] * fabric.rest_area() / 3},
                {"tension", vertcat(lower, higher)}};
    }}};

} // namespace
} // namespace symawe
