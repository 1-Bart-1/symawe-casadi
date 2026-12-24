/// Kernels over arrays of a caller, with first and second derivatives in directions.
#pragma once

#include <map>
#include <span>
#include <string>
#include <vector>

#include "directions.hpp"
#include "network.hpp"

namespace vsm {

/// A kernel and, for second derivatives, the kernel of its derivative in a direction. `far` has
/// the kernel's inputs and outputs and then `is_far`: its values are the kernel's in the
/// instances where that is not zero, for less work.
struct DifferentiableKernel {
    const compiled_kernel &values, &tangent;
    const compiled_kernel *far = nullptr;
};

/// What a kernel reads of an array of `count` columns of `size` numbers in slabs: its own column
/// for each instance, or those of `columns`, which outlive the kernel's evaluation.
struct Given {
    const double *data;
    int size, count;
    std::span<const int> columns;
};

/// Where a kernel adds its output, times a weight for each instance.
struct Added {
    double *data;
    int size, count;
    std::span<const int> columns;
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
        point.reserve(size_t(n_points) * n_rings), ring.reserve(point.capacity());
        for (int i = 0; i < n_points; i++)
            for (int j = 0; j < n_rings; j++) point.push_back(i), ring.push_back(j);
    }
    int count() const { return point.size(); }
};

} // namespace vsm
