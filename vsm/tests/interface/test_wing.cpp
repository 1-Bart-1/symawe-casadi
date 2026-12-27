/// Whole wings through the C functions: the inflow to their panels, their size, and their loads
/// added up, against what is worked out by hand, and the derivatives against differences.
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>

#include "checks.hpp"
#include "vortex_step_method.h"

namespace {

using Vector = std::array<double, 3>;

constexpr double ROUNDING = 1e-12;
constexpr vsm_directions NONE = {0, 0};

Numbers wind_at(double speed, double alpha, double beta) {
    Numbers wind(3);
    checked(vsm_wind(NONE, &speed, &alpha, &beta, wind.data()));
    return wind;
}

void check_the_wind() {
    Numbers wind = wind_at(12, 0.3, 0.2);
    check(std::abs(std::hypot(wind[0], wind[1], wind[2]) - 12) < ROUNDING,
          "the wind has the speed asked for at an angle of attack with sideslip");
    check(std::abs(std::atan2(wind[2], wind[0]) - 0.3) < ROUNDING,
          "the wind has the angle of attack asked for with sideslip");
    check(std::abs(std::asin(wind[1] / 12) - 0.2) < ROUNDING,
          "the wind has the sideslip asked for");
}

void check_the_order_of_sections() {
    // round an arc with its tips upright, where z alone gives no order
    Numbers sorted, le(21);
    for (int k = 0; k < 7; k++) {
        double angle = 1.5 - k * 3.0 / 6;
        for (double number : {0.1 * k, 4 * std::sin(angle), 4 * std::cos(angle)})
            sorted.push_back(number);
    }
    std::vector<int> mixed = {3, 0, 6, 2, 5, 1, 4}, order(7);
    for (int k = 0; k < 7; k++) std::copy_n(&sorted[3 * mixed[k]], 3, &le[3 * k]);
    Vector left = {0, 1, 0}, right = {0, -1, 0};
    auto places = [&](const Vector &spanwise) {
        checked(vsm_order_sections(7, le.data(), spanwise.data(), order.data()));
        std::vector<int> found;
        for (int i : order) found.push_back(mixed[i]);
        return found;
    };
    check(places(left) == std::vector<int>{0, 1, 2, 3, 4, 5, 6},
          "sections given in any order are put in that along the wing");
    check(places(right) == std::vector<int>{6, 5, 4, 3, 2, 1, 0},
          "the first section is the farthest along the direction of the span");
    check(vsm_order_sections(3, Numbers(9, 1.0).data(), left.data(), order.data()) == -1,
          "sections that coincide are refused");
}

void check_the_inflow() {
    // turning about z at 2 rad/s through (1, 0, 0): a point 3 m along y from there moves at -6 x
    Numbers point = {1, 3, 0, 2, 0, 5}, wind = {10, 0, 1}, each = {10, 0, 1, 0, 4, 0}, found(6);
    Vector rates = {0, 0, 2}, about = {1, 0, 0};
    checked(vsm_inflow(2, NONE, point.data(), 1, wind.data(), rates.data(), about.data(),
                       found.data()));
    check(gap(found, {16, 0, 1, 10, -2, 1}) < ROUNDING,
          "a point of a turning body meets the wind less its own velocity");
    checked(vsm_inflow(2, NONE, point.data(), 2, each.data(), rates.data(), about.data(),
                       found.data()));
    check(gap(found, {16, 0, 1, 0, 2, 0}) < ROUNDING, "each point meets a wind of its own");
    check(vsm_inflow(3, NONE, point.data(), 2, each.data(), rates.data(), about.data(),
                     found.data()) == -1,
          "two winds for three points are refused");
}

void check_the_mean_wind() {
    Numbers chord = {1, 2}, width = {3, 0.5}, wind(3);
    checked(vsm_mean_wind(2, NONE, Numbers{3, 0, 4, 3, 0, 4}.data(), chord.data(), width.data(),
                          wind.data()));
    check(gap(wind, {3, 0, 4}) < ROUNDING, "the mean of one wind is that wind");
    checked(vsm_mean_wind(2, NONE, Numbers{2, 0, 0, 6, 0, 0}.data(), chord.data(), width.data(),
                          wind.data()));
    check(gap(wind, {std::sqrt((3 * 4 + 1 * 36) / 4.0), 0, 0}) < ROUNDING,
          "the mean wind has the mean dynamic pressure over the area");
    check(vsm_mean_wind(2, NONE, Numbers{1, 0, 0, -3, 0, 0}.data(), chord.data(), width.data(),
                        wind.data()) == -1,
          "winds that cancel over the area have no mean and are refused");
}

void check_the_size() {
    // two bays of 2 m, the second one going down at 45 degrees
    double drop = std::sqrt(2.0), area;
    Numbers le = {0, 2, 0, 0, 0, 0, 0, -drop, -drop}, te = {1, 2, 0, 1, 0, 0, 1, -drop, -drop};
    Vector up = {0, 0, 3}, along = {0, -5, 0};
    checked(vsm_wing_area(3, NONE, le.data(), te.data(), nullptr, &area));
    check(std::abs(area - 4) < ROUNDING, "the surface of a bent wing is that of its bays");
    checked(vsm_wing_area(3, NONE, le.data(), te.data(), up.data(), &area));
    check(std::abs(area - 2 - drop) < ROUNDING, "the projected area is what is seen from above");
    double extent;
    checked(vsm_extent(3, NONE, le.data(), along.data(), &extent));
    check(std::abs(extent - 2 - drop) < ROUNDING, "the span is measured along its direction");
}

void check_the_sum_of_loads() {
    Numbers point = {0, 1, 0, 0, -1, 0}, force = {0, 0, 5, 1, 0, 3}, own = {0, 1, 0, 0, 2, 0};
    Numbers total(3), moment(3);
    Vector about = {0, 0, 0}, elsewhere = {0, 1, 0};
    checked(vsm_sum_loads(2, NONE, point.data(), force.data(), own.data(), about.data(),
                          total.data(), moment.data()));
    check(gap(total, {1, 0, 8}) < ROUNDING, "the forces of the panels add up");
    check(gap(moment, {2, 3, 1}) < ROUNDING, "their moments add up with those of their own");
    checked(vsm_sum_loads(2, NONE, point.data(), force.data(), nullptr, elsewhere.data(),
                          total.data(), moment.data()));
    check(gap(moment, {-6, 0, 2}) < ROUNDING, "the moment is about the point asked for");
}

void check_the_load_components() {
    Vector spanwise = {0, 1, 0};
    Numbers inflow = {3, 0, 4}, force = {1, 2, 3}, lift(1), drag(1), side(1);
    auto split = [&] {
        return vsm_load_components(1, NONE, force.data(), inflow.data(), spanwise.data(),
                                   lift.data(), drag.data(), side.data());
    };
    checked(split());
    check(std::abs(drag[0] - (3 + 12) / 5.0) < ROUNDING, "drag is the force along the inflow");
    check(std::abs(lift[0] - (-4 + 9) / 5.0) < ROUNDING, "lift is square to the inflow and span");
    check(std::abs(std::hypot(lift[0], drag[0], side[0]) - std::sqrt(14.0)) < ROUNDING,
          "lift, drag and side force make up the whole force");
    inflow = {0, 7, 0};
    check(split() == -1, "an inflow along the span, which gives lift no direction, is refused");
}

void check_the_centre_of_pressure() {
    // two panels side by side in the plane z = 1, over x from 0 to 1 and y from 0 to 4
    Numbers corners = {0, 0, 1, 1, 0, 1, 1, 2, 1, 0, 2, 1, 0, 2, 1, 1, 2, 1, 1, 4, 1, 0, 4, 1};
    Vector acts_at = {0.3, 2.9, 1}, force = {0.5, 0.2, 10}, about = {1, 2, 3}, centre;
    auto moment_at = [&](const Vector &place) {
        Vector arm = {place[0] - about[0], place[1] - about[1], place[2] - about[2]};
        return Vector{arm[1] * force[2] - arm[2] * force[1], arm[2] * force[0] - arm[0] * force[2],
                      arm[0] * force[1] - arm[1] * force[0]};
    };
    auto found = [&](const Vector &moment) {
        checked(vsm_centre_of_pressure(2, NONE, corners.data(), force.data(), moment.data(),
                                       about.data(), centre.data()));
        return Numbers(centre.begin(), centre.end());
    };
    check(gap(found(moment_at(acts_at)), {0.3, 2.9, 1}) < 1e-11,
          "the centre of pressure is where the force acts on the wing");
    check(std::isnan(found(moment_at({3, 2.9, 1}))[0]),
          "a force that acts beside the wing has no centre of pressure on it");
    force = {0, 0, 0};
    check(std::isnan(found({0, 0, 0})[0]), "no force has no centre of pressure");
}

void check_the_centres_of_the_panels() {
    // one panel with its chord along x and its aerodynamic centre at a quarter of its 2 m
    Vector x = {1, 0, 0}, y = {0, 1, 0}, z = {0, 0, 1}, from = {0.5, 0, 0}, about = {0, 0, 0};
    double chord = 2;
    vsm_panels panel = {};
    panel.x = x.data(), panel.y = y.data(), panel.z = z.data(), panel.chord = &chord;
    panel.aero_centre = from.data();
    auto found = [&](Vector force, Vector moment) {
        Numbers centre(3);
        checked(vsm_panel_centres_of_pressure(1, NONE, &panel, 0.25, force.data(),
                                              moment.data(), about.data(), centre.data()));
        return centre;
    };
    check(gap(found({1, 0, 10}, {0, -8, 0}), {0.8, 0, 0}) < ROUNDING,
          "a panel's centre of pressure is where its force has its pitching moment");
    check(gap(found({0, 0, 10}, {0, -80, 0}), {2, 0, 0}) < ROUNDING,
          "a panel's centre of pressure stays on its chord");
    check(gap(found({0, 0, 0}, {0, 1, 0}), {0.5, 0, 0}) < ROUNDING,
          "a panel without force has its centre of pressure at the aerodynamic centre");
}

void check_the_elliptic_circulation() {
    // a wing over y from 10 to 14, with a point in its middle, one halfway out and one beyond
    Numbers edge = {0, 10, 0, 0, 14, 0, 1, 10, 0, 1, 14, 0}, found(3);
    Numbers point = {0.7, 12, 0, 0.7, 13, 5, 0.7, 15, 0};
    Vector spanwise = {0, 2, 0}, along_nothing = {0, 0, 1};
    checked(vsm_elliptic_circulation(3, point.data(), 4, edge.data(), spanwise.data(), 6,
                                     found.data()));
    check(gap(found, {6, 6 * std::sqrt(0.75), 0}) < ROUNDING,
          "the circulation starts on an ellipse over the wing, wherever that is");
    check(vsm_elliptic_circulation(3, point.data(), 4, edge.data(), along_nothing.data(), 6,
                                   found.data()) == -1,
          "a wing without span is refused");
}

/// First and second derivatives of `values`, which fills its `n_out` outputs from the `inputs`
/// with their slabs, along one direction and then another, against differences.
void check_derivatives(const char *what, const Numbers &inputs, int n_out,
                       const std::function<Numbers(const Numbers &, vsm_directions)> &values) {
    constexpr double STEP = 1e-5;
    size_t n = inputs.size();
    Numbers first(n), second(n);
    for (size_t k = 0; k < n; k++) first[k] = std::sin(k + 1.0), second[k] = std::cos(2.0 * k);
    auto packed = [&](double shift, bool twice) {
        Numbers slabs;
        for (size_t k = 0; k < n; k++) slabs.push_back(inputs[k] + shift * second[k]);
        slabs.insert(slabs.end(), first.begin(), first.end());
        if (!twice) return slabs;
        slabs.insert(slabs.end(), second.begin(), second.end());
        slabs.resize(4 * n, 0.0);
        return slabs;
    };
    auto shifted = [&](double shift) {
        Numbers moved(n);
        for (size_t k = 0; k < n; k++) moved[k] = inputs[k] + shift * first[k];
        return values(moved, NONE);
    };
    Numbers found = values(packed(0, true), {1, 1});
    Numbers above = shifted(STEP), below = shifted(-STEP);
    Numbers slope_above = values(packed(STEP, false), {1, 0});
    Numbers slope_below = values(packed(-STEP, false), {1, 0});
    double first_gap = 0, second_gap = 0, scale = 1;
    for (int k = 0; k < n_out; k++) {
        scale = std::max({scale, std::abs(found[n_out + k]), std::abs(found[3 * n_out + k])});
        first_gap = std::max(first_gap, std::abs(found[n_out + k]
                                                 - (above[k] - below[k]) / (2 * STEP)));
        second_gap = std::max(second_gap,
                              std::abs(found[3 * n_out + k]
                                       - (slope_above[n_out + k] - slope_below[n_out + k])
                                             / (2 * STEP)));
    }
    if (first_gap < 1e-7 * scale && second_gap < 1e-7 * scale) return;
    n_failed++;
    std::cout << "FAILED: the derivatives of " << what << " are those of its values: "
              << first_gap / scale << ", " << second_gap / scale << "\n";
}

int slab_count(vsm_directions directions) {
    return (1 + directions.first) * (1 + directions.second);
}

/// The slabs of the `size` inputs from `start` on out of those of all of them.
Numbers part(const Numbers &inputs, vsm_directions directions, int start, int size) {
    int n_slabs = slab_count(directions), n = inputs.size() / n_slabs;
    Numbers found;
    for (int slab = 0; slab < n_slabs; slab++)
        found.insert(found.end(), inputs.begin() + slab * n + start,
                     inputs.begin() + slab * n + start + size);
    return found;
}

void check_all_derivatives() {
    check_derivatives("the wind", {12, 0.3, 0.2}, 3, [](const Numbers &x, vsm_directions d) {
        Numbers out(3 * slab_count(d));
        checked(vsm_wind(d, part(x, d, 0, 1).data(), part(x, d, 1, 1).data(),
                         part(x, d, 2, 1).data(), out.data()));
        return out;
    });
    check_derivatives("the inflow", {1, 3, 0.5, 10, 0, 1, 0.1, 0.2, 2, 1, 0, 0.3}, 3,
                      [](const Numbers &x, vsm_directions d) {
        Numbers out(3 * slab_count(d));
        checked(vsm_inflow(1, d, part(x, d, 0, 3).data(), 1, part(x, d, 3, 3).data(),
                           part(x, d, 6, 3).data(), part(x, d, 9, 3).data(), out.data()));
        return out;
    });
    check_derivatives("the mean wind", {9, 1, 2, 11, -1, 3, 1.2, 0.8, 0.5, 0.7}, 3,
                      [](const Numbers &x, vsm_directions d) {
        Numbers out(3 * slab_count(d));
        checked(vsm_mean_wind(2, d, part(x, d, 0, 6).data(), part(x, d, 6, 2).data(),
                              part(x, d, 8, 2).data(), out.data()));
        return out;
    });
    check_derivatives("the sum of loads", {0, 1, 0, 0, -1, 0, 1, 2, 5, 1, 0, 3, 0.1, 0.2, 0.3}, 3,
                      [](const Numbers &x, vsm_directions d) {
        Numbers force(3 * slab_count(d)), moment = force;
        checked(vsm_sum_loads(2, d, part(x, d, 0, 6).data(), part(x, d, 6, 6).data(), nullptr,
                              part(x, d, 12, 3).data(), force.data(), moment.data()));
        return moment;
    });
    // two bent and tapered bays between three sections
    const Numbers edges = {0.1, 2, 0.3, 0,   0, 0,   0.2, -1.5, -1,
                           1,   2, 0.2, 1.2, 0, 0.1, 0.9, -1.4, -1};
    for (bool is_flat : {true, false})
        check_derivatives(is_flat ? "the projected area" : "the area", edges, 1,
                          [is_flat](const Numbers &x, vsm_directions d) {
            Numbers area(slab_count(d));
            Vector normal = {0.1, 0, 1};
            checked(vsm_wing_area(3, d, part(x, d, 0, 9).data(), part(x, d, 9, 9).data(),
                                  is_flat ? normal.data() : nullptr, area.data()));
            return area;
        });
    check_derivatives("the span", edges, 1, [](const Numbers &x, vsm_directions d) {
        Numbers extent(slab_count(d));
        Vector along = {0, 1, 0.2};
        checked(vsm_extent(6, d, x.data(), along.data(), extent.data()));
        return extent;
    });
    check_derivatives("the centre of pressure",
                      {0, 0, 1, 1, 0, 1.1, 1, 2, 1, 0, 2, 1, 0.5, 0.2, 10, 9, -6, 0.3, 0, 0, 0.2},
                      3, [](const Numbers &x, vsm_directions d) {
        Numbers centre(3 * slab_count(d));
        checked(vsm_centre_of_pressure(1, d, part(x, d, 0, 12).data(), part(x, d, 12, 3).data(),
                                       part(x, d, 15, 3).data(), part(x, d, 18, 3).data(),
                                       centre.data()));
        check(std::isfinite(centre[0]), "the force acts on the panel");
        return centre;
    });
    check_derivatives("a panel's centre of pressure",
                      {1, 0, 0.1, 0, 1, 0, 0.5, 0, 0, 2, 1, 0.3, 10, 0.2, -8, 0.1, 0, 0.1, 0.2}, 3,
                      [](const Numbers &x, vsm_directions d) {
        Numbers centre(3 * slab_count(d)), axis = part(x, d, 0, 3), span = part(x, d, 3, 3);
        Numbers from = part(x, d, 6, 3), chord = part(x, d, 9, 1);
        vsm_panels panel = {};
        panel.x = axis.data(), panel.y = span.data(), panel.aero_centre = from.data();
        panel.chord = chord.data();
        checked(vsm_panel_centres_of_pressure(1, d, &panel, 0.25, part(x, d, 10, 3).data(),
                                              part(x, d, 13, 3).data(), part(x, d, 16, 3).data(),
                                              centre.data()));
        return centre;
    });
    check_derivatives("lift", {1, 2, 3, 9, 1, 2}, 1, [](const Numbers &x, vsm_directions d) {
        Numbers lift(slab_count(d)), drag = lift, side = lift;
        Vector spanwise = {0, 1, 0.1};
        checked(vsm_load_components(1, d, part(x, d, 0, 3).data(), part(x, d, 3, 3).data(),
                                    spanwise.data(), lift.data(), drag.data(), side.data()));
        return lift;
    });
}

} // namespace

int main() {
    return run({check_the_wind, check_the_order_of_sections, check_the_inflow,
                check_the_mean_wind, check_the_size, check_the_sum_of_loads,
                check_the_load_components, check_the_centre_of_pressure,
                check_the_centres_of_the_panels, check_the_elliptic_circulation,
                check_all_derivatives});
}
