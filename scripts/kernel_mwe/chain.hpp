/// A chain of point masses hanging from an anchor.
#pragma once

#include "link.h"
#include "network.hpp"

/// `n` links between point masses, link k joining point k to point k + 1, point 0 the anchor.
inline symawe::Network chain(int n) {
    using namespace symawe;
    constexpr double REST_LENGTH = 1, STIFFNESS = 1e4, DAMPING = 50, MASS = 0.1;
    const Vector3d GRAVITY(0, 0, -9.81);
    Indices first = range(n), second = range(n, 1);
    Network net;
    for (const char *name : {"x.pos", "x.vel", "d.pos", "d.vel"})
        net.add_field(name, 3, n, {}, Order::COLUMNS);
    net.add_field("pos", 3, n + 1);
    net.add_field("vel", 3, n + 1);
    net.copy("pos", second, "x.pos");
    net.copy("vel", second, "x.vel");
    net.copy("d.pos", first, "x.vel");
    net.add_field("force", 3, n + 1, (MASS * GRAVITY).replicate(1, n + 1));
    net.apply(kernel_link, n,
              {{"pos_a", {"pos", first}}, {"pos_b", {"pos", second}},
               {"vel_a", {"vel", first}}, {"vel_b", {"vel", second}}},
              {{"rest_length", REST_LENGTH}, {"stiffness", STIFFNESS}, {"damping", DAMPING}},
              {{"pull", {{"force", first}, {"force", second, -1.0}}}});
    Combination accelerations;
    for (int k = 0; k < n; k++) accelerations.push_back({k + 1, k, 1 / MASS});
    net.combine("d.vel", "force", accelerations);
    return net;
}
