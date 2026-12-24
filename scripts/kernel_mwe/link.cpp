/// The one kernel of the chain: a spring-damper link between two point masses.
#include "kernel.hpp"

using namespace symawe;

const Define chain_link{{
    "link",
    {{"pos_a", 3}, {"pos_b", 3}, {"vel_a", 3}, {"vel_b", 3}},
    {{"rest_length"}, {"stiffness"}, {"damping"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX delta = q["pos_b"] - q["pos_a"];
        SX length = norm_2(delta);
        SX unit = delta / length;
        SX tension = q["stiffness"] * (length - q["rest_length"])
                     + q["damping"] * dot(q["vel_b"] - q["vel_a"], unit);
        return {{"pull", tension * unit}}; // on point a; point b gets minus it
    }}};
