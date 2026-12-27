/// Arrays that hold numbers and then their derivatives in directions, slab by slab.
#pragma once

#include <vector>

#include "vortex_step_method.h"

namespace vsm {

/// The directions derivatives are taken in. An array lies in slabs: its values, then its
/// derivatives in each of the `first` directions, and then all of these slabs again for each of
/// the `second` directions.
using Directions = vsm_directions;

inline int slab_count(Directions directions) {
    return (1 + directions.first) * (1 + directions.second);
}

/// Zeros for `count` columns of `size` numbers and their derivatives.
inline std::vector<double> slabs(int size, int count, Directions directions) {
    return std::vector<double>(size_t(size) * count * slab_count(directions), 0.0);
}

/// Call `action(slab, one, other)` for every slab `one` of a factor and slab `other` of another
/// whose product is part of `slab` of the product of the two.
template <typename Action>
void for_products(Directions directions, Action &&action) {
    int inner = 1 + directions.first;
    for (int second = 0; second <= directions.second; second++)
        for (int first = 0; first < inner; first++) {
            int slab = second * inner + first;
            action(slab, 0, slab);
            if (slab) action(slab, slab, 0);
            if (first && second) {
                action(slab, first, second * inner);
                action(slab, second * inner, first);
            }
        }
}

} // namespace vsm
