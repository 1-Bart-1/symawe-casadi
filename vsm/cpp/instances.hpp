/// Kernels over arrays of a caller, with first and second derivatives in directions.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "directions.hpp"
#include "network.hpp"

namespace vsm {

/// A kernel and, for second derivatives, the kernel of its derivative in a direction.
struct DifferentiableKernel {
    const compiled_kernel &values, &tangent;
};

/// What a kernel reads of an array of `count` columns of `size` numbers in slabs: its own column
/// for each instance, or those of `columns`.
struct Given {
    const double *data;
    int size, count;
    Indices columns;
};

/// Where a kernel adds its output, times a weight for each instance.
struct Added {
    double *data;
    int size, count;
    Indices columns;
    std::vector<double> weights = {1};
};

/// Evaluate `kernel` over `n` instances and in `directions`, adding to what the outputs hold.
void add_kernel(const DifferentiableKernel &kernel, int n, Directions directions,
                const std::map<std::string, Given> &inputs,
                const std::map<std::string, Constant> &constants,
                const std::map<std::string, Added> &outputs);

/// Every one of `n_points` points with every one of `n_rings` rings, the ring running first.
struct PointsAndRings {
    Indices point, ring;

    PointsAndRings(int n_points, int n_rings) {
        for (int i = 0; i < n_points; i++)
            for (int j = 0; j < n_rings; j++) point.push_back(i), ring.push_back(j);
    }
    int count() const { return point.size(); }
};

} // namespace vsm
