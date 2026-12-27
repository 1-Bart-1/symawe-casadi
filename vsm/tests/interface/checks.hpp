/// What the tests through the C functions share: a count of the checks that fail, and numbers.
#pragma once

#include <algorithm>
#include <array>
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
    std::cout << "FAILED: " << what << std::endl;
}

/// Throw the message of a function of the library that failed.
inline void checked(int status) {
    if (status) throw std::runtime_error(vsm_last_error());
}

/// The largest difference between two arrays, infinite where they are not as long or one has
/// something that is not a number.
inline double gap(const Numbers &one, const Numbers &other) {
    double largest = one.size() == other.size() ? 0 : INFINITY;
    for (std::size_t k = 0; k < one.size() && k < other.size(); k++)
        if (!(std::abs(one[k] - other[k]) <= largest))
            largest = std::isnan(one[k] - other[k]) ? INFINITY : std::abs(one[k] - other[k]);
    return largest;
}

/// The arrays of `n` panels, empty or as the library lays them between sections.
struct PanelArrays {
    std::array<Numbers, 11> arrays;
    vsm_panels view;

    explicit PanelArrays(int n) {
        std::array<double *, 11> at;
        for (int k = 0; k < 11; k++) { // of which two hold a number of each panel, not a vector
            arrays[k].resize(k == 3 || k == 4 ? n : 3 * n);
            at[k] = arrays[k].data();
        }
        view = {at[0], at[1], at[2], at[3], at[4], at[5], at[6], at[7], at[8], at[9], at[10]};
    }
    PanelArrays(const Numbers &le, const Numbers &te, double aero_centre = 0.25,
                double control_point = 0.75)
        : PanelArrays(int(le.size() / 3) - 1) {
        checked(vsm_make_panels(size(), {0, 0}, le.data(), te.data(), aero_centre, control_point,
                                &view));
    }
    PanelArrays(PanelArrays &&) = default;

    int size() const { return int(arrays[3].size()); }
};

/// Run `tests` one after the other; how many checks failed.
inline int run(std::initializer_list<std::function<void()>> tests) {
    for (const auto &test : tests) {
        std::cerr << "starting a test" << std::endl;
        try {
            test();
        } catch (const std::exception &error) {
            check(false, error.what());
        }
    }
    return n_failed;
}
