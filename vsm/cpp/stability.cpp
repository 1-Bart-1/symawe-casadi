/// How the loads of wings change with the way they fly, and the angles they trim at.
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

#include "errors.hpp"
#include "jet.hpp"
#include "vortex_step_method.h"

namespace vsm {
namespace {

using Array = std::vector<double>;

constexpr int N_WAYS = 5; ///< alpha, beta and the three rates
constexpr int PITCHING = 4; ///< the pitching moment among the six coefficients

/// Wings and settings without derivatives as they go with zero ones in `n_directions`.
class StillWings {
public:
    StillWings(const vsm_wings &from, const vsm_wing_settings &with, int n_directions)
        : wings(from), settings(with), slabs(1 + n_directions) {
        const vsm_panels &own = *from.panels;
        size_t n = from.n, points = 3 * n;
        panels = {wide(own.x, points),         wide(own.y, points),
                  wide(own.z, points),         wide(own.chord, n),
                  wide(own.width, n),          wide(own.aero_centre, points),
                  wide(own.control_point, points), wide(own.bound_1, points),
                  wide(own.bound_2, points),   wide(own.te_1, points),
                  wide(own.te_2, points)};
        size_t n_cables = from.n_cables;
        wings.panels = &panels;
        wings.corners = nullptr;
        wings.trailing_edge = wide(from.trailing_edge, points + 3 * size_t(from.n_wings));
        wings.area = wide(from.area, 1), wings.chord = wide(from.chord, 1);
        wings.cable_1 = wide(from.cable_1, 3 * n_cables);
        wings.cable_2 = wide(from.cable_2, 3 * n_cables);
        wings.cable_diameter = wide(from.cable_diameter, n_cables);
        settings.core_fraction = wide(with.core_fraction, 1);
        settings.stall_viscosity = wide(with.stall_viscosity, 1);
        settings.rho = wide(with.rho, 1), settings.viscosity = wide(with.viscosity, 1);
        settings.moment_point = wide(with.moment_point, 3);
    }
    StillWings(const StillWings &) = delete;

    vsm_wings wings;
    vsm_wing_settings settings;

private:
    double *wide(const double *from, size_t count) {
        if (!from) return nullptr;
        Array &own = kept.emplace_back(count * slabs);
        std::copy_n(from, count, own.begin());
        return own.data();
    }

    int slabs;
    std::deque<Array> kept;
    vsm_panels panels;
};

/// The six coefficients of wings in a condition, a slab each for the values and the first
/// `n_ways` of the derivatives, whose rates are over 2 speed / `lengths`.
Array coefficients(const StillWings &still, const vsm_condition &condition, int n_ways,
                   const std::array<double, 3> &lengths, double *circulation,
                   vsm_circulation_report &report) {
    Directions directions{n_ways, 0};
    int n = still.wings.n, slabs = 1 + n_ways;
    auto seeded = [&](double value, int way) {
        Array number(slabs);
        number[0] = value;
        if (way >= 0 && way < n_ways) number[1 + way] = 1;
        return number;
    };
    Array wind(3 * slabs), rates(3 * slabs), about(3 * slabs);
    if (vsm_wind(directions, seeded(condition.speed, -1).data(), seeded(condition.alpha, 0).data(),
                 seeded(condition.beta, 1).data(), wind.data()))
        throw std::invalid_argument(last_error());
    std::copy_n(condition.rates, 3, rates.begin()), std::copy_n(condition.about, 3, about.begin());
    for (int axis = 0; axis < 3 && 2 + axis < n_ways; axis++)
        rates[3 * (3 + axis) + axis] = 2 * condition.speed / lengths[axis];
    vsm_onset onset{1, wind.data(), rates.data(), about.data(), nullptr, nullptr};
    Array own(n * slabs), alpha = own, speed = own, velocity(3 * n * slabs);
    std::copy_n(circulation, n, own.begin());
    vsm_wing_state state{own.data(), alpha.data(), speed.data(), velocity.data()};
    Array force(3 * slabs), moment = force;
    vsm_wing_loads loads{};
    loads.force_coefficient = force.data(), loads.moment_coefficient = moment.data();
    if (vsm_solve_wings(directions, &still.wings, &onset, &still.settings, &state, &loads,
                        &report))
        throw std::invalid_argument(last_error());
    if (report.converged) std::copy_n(own.begin(), n, circulation);
    Array found;
    for (int slab = 0; slab < slabs; slab++)
        for (const Array *part : {&force, &moment})
            found.insert(found.end(), &(*part)[3 * slab], &(*part)[3 * slab] + 3);
    return found;
}

} // namespace
} // namespace vsm

using namespace vsm;

int vsm_wing_derivatives(const vsm_wings *wings, const vsm_wing_settings *settings,
                         const vsm_condition *condition, double span, double chord,
                         double *circulation, double *values, double *derivatives,
                         vsm_circulation_report *report) {
    return guarded([&] {
        if (!(condition->speed > 0 && span > 0 && chord > 0))
            throw std::invalid_argument("speed, span and chord are positive");
        StillWings still(*wings, *settings, N_WAYS);
        Array found = coefficients(still, *condition, N_WAYS, {span, chord, span}, circulation,
                                   *report);
        std::copy_n(found.begin(), 6, values);
        std::copy(found.begin() + 6, found.end(), derivatives);
    });
}

int vsm_trim_angles(const vsm_wings *wings, const vsm_wing_settings *settings,
                    const vsm_condition *condition, int n_alpha, const double *alpha,
                    double tolerance, double *circulation, double *pitching, int *count,
                    double *trim, double *slope) {
    return guarded([&] {
        if (!(tolerance > 0)) throw std::invalid_argument("the tolerance is positive");
        if (!std::is_sorted(alpha, alpha + n_alpha))
            throw std::invalid_argument("the angles of attack ascend");
        StillWings still(*wings, *settings, 0), moving(*wings, *settings, 1);
        auto at = [&](double angle, const StillWings &own, int n_ways) {
            vsm_condition there = *condition;
            there.alpha = angle;
            vsm_circulation_report report;
            Array found = coefficients(own, there, n_ways, {1, 1, 1}, circulation, report);
            if (!report.converged)
                throw std::runtime_error("the solve at an angle of attack of "
                                         + std::to_string(angle) + " rad did not converge");
            return found;
        };
        for (int i = 0; i < n_alpha; i++) pitching[i] = at(alpha[i], still, 0)[PITCHING];
        *count = 0;
        for (int i = 0; i + 1 < n_alpha; i++) {
            bool is_nose_down = pitching[i] < 0;
            if (is_nose_down == (pitching[i + 1] < 0)) continue;
            double low = alpha[i], high = alpha[i + 1];
            while (high - low > tolerance) {
                double middle = (low + high) / 2;
                if (middle == low || middle == high) break;
                ((at(middle, still, 0)[PITCHING] < 0) == is_nose_down ? low : high) = middle;
            }
            trim[*count] = (low + high) / 2;
            slope[*count] = at(trim[*count], moving, 1)[6 + PITCHING];
            ++*count;
        }
    });
}
