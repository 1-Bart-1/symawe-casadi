/// Kernels over arrays of a caller, with directional derivatives.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "network.hpp"

namespace vsm {

/// What a kernel reads of an array of `count` columns of `size` numbers, that is followed by
/// as many again for each direction: its own column for each instance, or those of `columns`.
struct Given {
    const double *data;
    int size, count;
    Indices columns;
    bool varies = true; ///< whether derivatives follow the values
};

/// Where a kernel adds its output, times a weight for each instance.
struct Added {
    double *data;
    int size, count;
    Indices columns;
    std::vector<double> weights = {1};
};

/// Evaluate `kernel` over `n` instances and in `n_directions`, adding to what the outputs hold.
void add_kernel(const compiled_kernel &kernel, int n, int n_directions,
                const std::map<std::string, Given> &inputs,
                const std::map<std::string, Constant> &constants,
                const std::map<std::string, Added> &outputs);

/// Zeros for `count` columns of `size` numbers and their derivatives.
inline std::vector<double> slabs(int size, int count, int n_directions) {
    return std::vector<double>(size_t(size) * count * (1 + n_directions), 0.0);
}

} // namespace vsm
