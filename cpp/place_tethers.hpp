/// Putting the tethers of a kite system at the lengths and tensions they start with.
#pragma once

#include <optional>
#include <vector>

#include "system.hpp"

namespace symawe {

/// What a tether starts with: the length it is placed at, and either its tension there or its
/// rest length over that length. Its rest length is as its segments have it where nothing is
/// given, and the placed length where only that is.
struct TetherStart {
    std::optional<double> stretched_length; ///< [m]
    std::optional<double> force;            ///< [N]
    std::optional<double> stretch_frac;
};

/// Place every tether of `system` as the one of `starts` for it says.
///
/// Its end that is not held, a fixed or winch point or one on a fixed body, moves along the
/// tether with all that hangs from it. Tethers that reach the same points are placed together,
/// at their mean length.
void place_tethers(KiteSystem &system, const std::vector<TetherStart> &starts);

} // namespace symawe
