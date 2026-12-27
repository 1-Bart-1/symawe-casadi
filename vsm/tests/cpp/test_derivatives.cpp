/// The library's first and second derivatives, from the sections of a wing, its inflow, polars and
/// settings to its loads, against differences of its values and of its first derivatives.
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "vortex_step_method.h"

namespace {

using Numbers = std::vector<double>;

constexpr int N = 10, N_COEFFICIENTS = 101;
constexpr vsm_directions NONE = {0, 0}, ONE = {1, 0}, TWICE = {1, 1};

int slab_count(vsm_directions directions) {
    return (1 + directions.first) * (1 + directions.second);
}

void check(int status) {
    if (status) throw std::runtime_error(vsm_last_error());
}

enum class Legs { STRAIGHT, SQUARE, STREAMWISE };

struct Case {
    std::string name;
    double incidence, viscosity, stall_angle;
    bool tabulated;
    Legs legs;
};

/// Everything a wing's loads depend on, by name, each with its derivatives in slabs.
using Given = std::map<std::string, Numbers>;

double lift(double alpha) { return alpha < 0.25 ? 2 * M_PI * alpha : 1.5708 - 4 * (alpha - 0.25); }

Given given_for(const Case &wing) {
    Given given;
    for (int k = 0; k <= N; k++) {
        double y = 4 - 0.8 * k, z = -0.08 * y * y;
        for (double value : {0.03 * y * y, y, z}) given["le"].push_back(value);
        for (double value : {1.0 + 0.02 * y, y, z - 0.03}) given["te"].push_back(value);
        given["diameter"].push_back(0.01 + 0.001 * k);
    }
    for (int k = 0; k < N; k++)
        for (double value : {10 * std::cos(wing.incidence), 0.6, 10 * std::sin(wing.incidence)})
            given["inflow"].push_back(value);
    Numbers cl = {0.3, 5.5, -2.0}, cd = {0.01, 0.02, 0.9}, cm = {-0.05, -0.1, 0.2};
    if (wing.tabulated) {
        cl.clear(), cd.clear(), cm.clear();
        for (int k = 0; k < N_COEFFICIENTS; k++) {
            double alpha = (k - 40) * 0.0123;
            cl.push_back(lift(alpha));
            cd.push_back(0.01 + 0.5 * alpha * alpha);
            cm.push_back(-0.05 - 0.1 * alpha);
        }
    }
    given["cl"] = cl, given["cd"] = cd, given["cm"] = cm;
    given["core"] = {0.05};
    given["viscosity factor"] = {wing.viscosity};
    given["rho"] = {1.225};
    given["mu"] = {1.8e-5};
    return given;
}

/// `one` with the slabs of `other` behind, or `one` + `times` `other`.
Numbers joined(Numbers one, const Numbers &other) {
    one.insert(one.end(), other.begin(), other.end());
    return one;
}
Given joined(Given one, const Given &other) {
    for (auto &[name, values] : one) values = joined(values, other.at(name));
    return one;
}
Given shifted(Given one, const Given &other, double times) {
    for (auto &[name, values] : one)
        for (size_t k = 0; k < values.size(); k++) values[k] += times * other.at(name)[k];
    return one;
}

/// Every result of a wing solved in its flow, by name.
std::map<std::string, Numbers> solve(const Case &wing, vsm_directions directions, Given given) {
    std::map<std::string, Numbers> found;
    int n_slabs = slab_count(directions);
    auto place = [&](const std::string &name, int size) {
        found[name].assign(size_t(size) * n_slabs, 0.0);
        return found[name].data();
    };
    auto numbers = [&](const std::string &name) { return given.at(name).data(); };
    vsm_panels panels{place("x", 3 * N), place("y", 3 * N), place("z", 3 * N), place("chord", N),
                      place("width", N), place("aero centre", 3 * N),
                      place("control point", 3 * N), place("bound 1", 3 * N),
                      place("bound 2", 3 * N), place("te 1", 3 * N), place("te 2", 3 * N)};
    check(vsm_make_panels(N, directions, numbers("le"), numbers("te"), 0.25, 0.75, &panels));
    const double *inflow = numbers("inflow"), *core = numbers("core"), *rho = numbers("rho");
    Numbers uniform;
    for (int slab = 0; slab < n_slabs; slab++)
        uniform.insert(uniform.end(), inflow + 3 * N * slab, inflow + 3 * N * slab + 3);
    if (wing.legs != Legs::STRAIGHT)
        check(vsm_turn_legs(N, directions, numbers("te"), 0.25, 0.75,
                            wing.legs == Legs::STREAMWISE ? uniform.data() : nullptr, &panels));

    double *induction = place("induction", 3 * N * N), *quarter = place("quarter", 3 * N * N),
           *curved = place("curved bound", 3 * N * N);
    check(vsm_induction(VSM_WITHOUT_OWN_2D, N, N, directions, panels.control_point, &panels,
                        inflow, core, induction));
    check(vsm_induction(VSM_WITHOUT_BOUND, N, N, directions, panels.aero_centre, &panels, inflow,
                        core, quarter));
    check(vsm_curved_bound_induction(N, directions, &panels, inflow, 0.25, core, 0, nullptr,
                                     nullptr, curved));

    int n_coefficients = given.at("cl").size() / n_slabs;
    Numbers grid;
    for (int k = 0; k < n_coefficients; k++) grid.push_back((k - 40) * 0.0123);
    std::vector<vsm_polar> polars(
        N, {n_coefficients, slab_count(directions) > 1, wing.tabulated ? grid.data() : nullptr,
            numbers("cl"), numbers("cd"), numbers("cm"), wing.stall_angle});
    vsm_wing_flow flow{induction, inflow, panels.x, panels.z, panels.chord, panels.width,
                       polars.data(), numbers("viscosity factor")};
    vsm_circulation_settings settings;
    vsm_default_circulation_settings(VSM_ONE_LOOP, &settings);
    settings.loop = VSM_NEWTON;
    settings.tolerance = 1e-13;
    vsm_circulation_report report;
    double *circulation = place("circulation", N), *alpha = place("alpha", N),
           *speed = place("speed", N);
    check(vsm_solve_circulation(N, directions, &flow, &settings, circulation, alpha, speed,
                                &report));
    if (!report.converged) throw std::runtime_error("the circulation did not converge");

    auto moved = [&](int n_points, const double *matrix, Numbers velocity) {
        check(vsm_add_induced(n_points, N, directions, matrix, circulation, velocity.data()));
        return velocity;
    };
    Numbers far(inflow, inflow + 3 * N * n_slabs);
    double *direction = place("direction", N), *direction_speed = place("direction speed", N);
    check(vsm_section_flow(N, directions, moved(N, curved, moved(N, quarter, far)).data(),
                           panels.x, panels.z, direction, direction_speed));
    vsm_section_loads loads{place("cl", N), place("cd", N), place("cm", N),
                            place("friction drag", N), place("friction span", N),
                            place("force", 3 * N), place("moment", 3 * N)};
    check(vsm_make_section_loads(N, directions, &panels, polars.data(), alpha, speed, direction,
                                 moved(N, induction, far).data(), alpha, rho, numbers("mu"),
                                 &loads));
    double *leg = place("leg", 3 * (N + 1)), *point = place("leg point", 3 * (N + 1)),
           *at_legs = place("induction at legs", 3 * N * (N + 1));
    check(vsm_legs(N, directions, &panels, 2.0 / 3, leg, point));
    check(vsm_induction(VSM_WHOLE, N + 1, N, directions, point, &panels, inflow, core, at_legs));
    check(vsm_leg_forces(N, directions, leg, inflow,
                         moved(N + 1, at_legs, Numbers(3 * (N + 1) * n_slabs, 0.0)).data(),
                         circulation, rho, place("leg force", 3 * (N + 1))));
    check(vsm_trefftz_drag(N, directions, panels.te_1, panels.te_2, uniform.data(), circulation,
                           rho, place("Trefftz drag", 1)));
    Numbers cable_flow;
    for (int slab = 0; slab < n_slabs; slab++)
        for (int k = 0; k <= N; k++)
            for (int axis = 0; axis < 3; axis++)
                cable_flow.push_back(uniform[3 * slab + axis]);
    check(vsm_cable_drag(N + 1, directions, numbers("le"), numbers("te"), numbers("diameter"),
                         cable_flow.data(), 1.1, 0.02, rho, place("cable drag", 3 * (N + 1))));
    return found;
}

int failures = 0;

/// The last `up.size()` slabs' worth of `with` against the difference of `up` and `down`.
void compare(const std::string &name, const Numbers &with, const Numbers &up, const Numbers &down,
             double step) {
    size_t n = up.size();
    double worst = 0, largest = 1e-9;
    for (size_t k = 0; k < n; k++) {
        double difference = (up[k] - down[k]) / (2 * step);
        worst = std::max(worst, std::fabs(with[with.size() - n + k] - difference));
        largest = std::max(largest, std::fabs(difference));
    }
    if (worst / largest < 1e-6) return;
    std::cerr << name << ": off by " << worst / largest << "\n";
    failures++;
}

void check_wing(const Case &wing) {
    std::mt19937 random(7);
    std::uniform_real_distribution<double> uniform(-1, 1);
    Given given = given_for(wing);
    auto any_direction = [&] {
        Given by = given;
        for (auto &[name, values] : by) {
            double size = 0;
            for (double value : values) size = std::max(size, std::fabs(value));
            for (double &value : values) value = std::min(size, 1.0) * uniform(random);
        }
        return by;
    };
    Given one = any_direction(), other = any_direction(), both = any_direction();
    const double step = 1e-6;
    auto first = solve(wing, ONE, joined(given, one));
    auto up = solve(wing, NONE, shifted(given, one, step)),
         down = solve(wing, NONE, shifted(given, one, -step));
    for (auto &[name, values] : first)
        compare(wing.name + ", " + name, values, up[name], down[name], step);

    Given along = joined(given, one), across = joined(other, both);
    auto second = solve(wing, TWICE, joined(along, across));
    up = solve(wing, ONE, shifted(along, across, step));
    down = solve(wing, ONE, shifted(along, across, -step));
    for (auto &[name, values] : second)
        compare(wing.name + " twice, " + name, values, up[name], down[name], step);
}

} // namespace

int main() {
    for (const Case &wing :
         {Case{"polynomial", 0.08, 0, 0, false, Legs::STRAIGHT},
          Case{"polynomial past stall", 0.7, 0, 0.35, false, Legs::STRAIGHT},
          Case{"attached", 0.08, 0, 0, true, Legs::SQUARE},
          Case{"streamwise", 0.08, 0, 0, true, Legs::STREAMWISE},
          Case{"stalled", 0.45, 0.035, 0, true, Legs::STRAIGHT}})
        try {
            check_wing(wing);
        } catch (const std::exception &error) {
            std::cerr << wing.name << ": " << error.what() << "\n";
            failures++;
        }
    return failures != 0;
}
