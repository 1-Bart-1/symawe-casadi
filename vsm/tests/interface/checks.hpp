/// What the tests through the C functions share: a count of the checks that fail, and numbers.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "vortex_step_method.h"

using Numbers = std::vector<double>;

inline int n_failed = 0;

inline void check(bool holds, const char *what) {
    if (holds) return;
    n_failed++;
    std::cout << "FAILED: " << what << "\n";
}

/// Throw the message of a function of the library that failed.
inline void checked(int status) {
    if (status) throw std::runtime_error(vsm_last_error());
}

/// The largest difference between two arrays, infinite where they are not as long.
inline double gap(const Numbers &one, const Numbers &other) {
    double largest = one.size() == other.size() ? 0 : INFINITY;
    for (std::size_t k = 0; k < one.size() && k < other.size(); k++)
        largest = std::max(largest, std::abs(one[k] - other[k]));
    return largest;
}

/// Run `tests` one after the other; how many checks failed.
inline int run(std::initializer_list<std::function<void()>> tests) {
    for (const auto &test : tests) {
        try {
            test();
        } catch (const std::exception &error) {
            check(false, error.what());
        }
    }
    return n_failed;
}
