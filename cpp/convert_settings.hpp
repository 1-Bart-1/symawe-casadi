/// A settings file of KiteUtils.jl and a structure document as the files this library reads.
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace symawe {

/// The segment that sets the depower, and its lengths [m] at 0 % and at 100 %.
struct DepowerTape {
    std::string segment;
    double released, pulled;
};

struct Converted {
    std::string settings, structure; ///< the two documents this library reads
    std::string told; ///< a line `section key: what` per key that was moved or dropped
};

/// The settings and the structure document that this library reads, from those of KiteUtils.jl.
/// What the settings say of the structure goes into the cells it leaves empty: the kite's mass,
/// spread over the points of a wing that has no mass of its own, the drag coefficient and
/// damping of its lines, the drum and drive of its winches, the polar of a wing of flat plates,
/// and the lengths of the `tape`.
Converted convert_settings(std::string_view settings, std::string_view structure,
                           const std::optional<DepowerTape> &tape);

} // namespace symawe
