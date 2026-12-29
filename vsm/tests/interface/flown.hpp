/// Wings of the C++ package solved with all that the C functions find of them, tables of stored
/// numbers and the wings that several tests fly.
#pragma once

#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#include "checks.hpp"
#include "vortex_step_method.hpp"

using namespace vortex_step_method;

constexpr double PI = 3.14159265358979323846, DEGREE = PI / 180;

/// Whether each of the `found` numbers is finite and within `tolerance` of the `expected` one.
inline bool within(const Numbers &found, const Numbers &expected, double tolerance) {
    for (const Numbers *numbers : {&found, &expected})
        for (double number : *numbers)
            if (!std::isfinite(number)) return false;
    return gap(found, expected) <= tolerance;
}

/// The largest size among the numbers.
inline double largest(const Numbers &numbers) {
    double found = 0;
    for (double number : numbers) found = std::max(found, std::abs(number));
    return found;
}

/// Whether they are within `share` of the largest `expected` one.
inline bool agree(const Numbers &found, const Numbers &expected, double share) {
    return within(found, expected, share * largest(expected));
}

inline Numbers sum(Numbers one, const Numbers &other, double times = 1) {
    for (size_t k = 0; k < one.size(); k++) one[k] += times * other.at(k);
    return one;
}
inline Numbers times(double factor, Numbers numbers) {
    for (double &number : numbers) number *= factor;
    return numbers;
}
inline Numbers part(const Numbers &numbers, size_t first, size_t count) {
    return Numbers(numbers.begin() + first, numbers.begin() + first + count);
}
inline double dot(const double *one, const double *other) {
    return one[0] * other[0] + one[1] * other[1] + one[2] * other[2];
}
inline Vector cross(const double *one, const double *other) {
    return {one[1] * other[2] - one[2] * other[1], one[2] * other[0] - one[0] * other[2],
            one[0] * other[1] - one[1] * other[0]};
}
/// The lines of a file.
inline std::vector<std::string> lines_of(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::vector<std::string> lines;
    for (std::string line; std::getline(file, line);) lines.push_back(line);
    return lines;
}

/// The rows of a CSV or YAML file that hold nothing but numbers.
inline std::vector<Numbers> rows_of(const std::string &path) {
    std::vector<Numbers> rows;
    for (std::string line : lines_of(path)) {
        if (size_t open = line.find("- ["); open != std::string::npos)
            line = line.substr(open + 3, line.find(']') - open - 3);
        Numbers row;
        std::istringstream cells(line);
        bool is_numeric = !line.empty();
        for (std::string cell; is_numeric && std::getline(cells, cell, ',');) {
            char *end = nullptr;
            row.push_back(std::strtod(cell.c_str(), &end));
            is_numeric = end != cell.c_str() && *end == '\0';
        }
        if (is_numeric) rows.push_back(row);
    }
    return rows;
}

/// The value at `x` between the points (`from`, `to`) with `from` ascending, level beyond them.
inline double between(const Numbers &from, const Numbers &to, double x) {
    if (x <= from.front()) return to.front();
    if (x >= from.back()) return to.back();
    size_t k = std::upper_bound(from.begin(), from.end(), x) - from.begin();
    return to[k - 1] + (to[k] - to[k - 1]) * (x - from[k - 1]) / (from[k] - from[k - 1]);
}

/// The numbers of a file whose lines hold a case, the name of a quantity and its values.
class Stored {
public:
    explicit Stored(const std::string &path) {
        for (const std::string &line : lines_of(path)) {
            size_t name = line.find(','), values = line.find(',', name + 1);
            std::istringstream cells(line.substr(values + 1));
            Numbers &own = numbers[line.substr(0, values)];
            for (std::string cell; std::getline(cells, cell, ',');)
                own.push_back(std::strtod(cell.c_str(), nullptr));
        }
    }
    const Numbers &operator()(const std::string &wing, const std::string &quantity) const {
        return numbers.at(wing + "," + quantity);
    }

private:
    std::map<std::string, Numbers> numbers;
};

/// The polar with a lift of 2 pi `alpha` over 25 degrees to either side, and the given `cd`, `cm`.
inline Polar straight_polar(double cd = 0, double cm = 0) {
    Polar polar = Polar::inviscid(range(-25 * DEGREE, 25 * DEGREE, 50));
    polar.cd.assign(51, cd), polar.cm.assign(51, cm);
    return polar;
}

/// A rectangular wing over y from `-span / 2` to `span / 2` with its leading edge on x = 0.
inline Wing plate(const Polar &polar, double span, const Paneling &paneling, double chord = 1) {
    return Wing({{{0, span / 2, 0}, {chord, span / 2, 0}, polar},
                 {{0, -span / 2, 0}, {chord, -span / 2, 0}, polar}}, paneling);
}

/// A wing of the edges (3, sections) as they are given, with one `polar`.
inline Wing wing_between(const Numbers &le, const Numbers &te, const Polar &polar) {
    std::vector<Section> sections;
    for (size_t k = 0; k < le.size(); k += 3)
        sections.push_back({{le[k], le[k + 1], le[k + 2]}, {te[k], te[k + 1], te[k + 2]}, polar});
    return Wing(sections, {.n_panels = int(sections.size()) - 1, .spacing = VSM_SPLIT});
}

/// The polar of a plate with an inflatable leading edge, which stalls.
inline Polar stalling_polar() { return Polar::breukels(0.1, 0, range(-PI, PI, 3600)); }

/// `wing` moved by `by`.
inline Wing moved(Wing wing, const Vector &by) {
    for (Numbers *edge : {&wing.le, &wing.te})
        for (size_t k = 0; k < edge->size(); k++) (*edge)[k] += by[k % 3];
    return wing;
}

/// The settings that VortexStepMethod.jl solves with by default.
inline Settings as_julia() {
    Settings settings = {.loops = loops(VSM_AS_JULIA), .turns_at_aero_centre = false,
                         .with_leg_forces = false};
    settings.loops.max_iterations = settings.loops.anderson_iterations = 1500;
    settings.loops.newton_iterations = 200;
    settings.loops.tolerance = settings.loops.atol = 1e-5;
    settings.loops.smallest_circulation = 1e-3;
    settings.loops.relaxation = 0.03;
    return settings;
}

/// `settings` with another `loop` and `tolerance`.
inline Settings with_loop(Settings settings, vsm_loop loop, double tolerance) {
    settings.loops.loop = loop, settings.loops.tolerance = tolerance;
    return settings;
}

/// What the panels of wings meet: one wind or one of each, and the rates of the wings.
struct Wind {
    Numbers velocity;
    Numbers rates = {0, 0, 0}, about = {0, 0, 0};
    Numbers pitch_rate = {}; ///< of each panel, empty for that of `rates`

    static Wind at(double speed, double alpha, double beta = 0) {
        Numbers velocity(3);
        checked(vsm_wind({0, 0}, &speed, &alpha, &beta, velocity.data()));
        return {velocity};
    }
    vsm_onset view() const {
        return {int(velocity.size() / 3), velocity.data(), rates.data(), about.data(),
                pitch_rate.empty() ? nullptr : pitch_rate.data(), nullptr};
    }
};

/// All that is found of wings solved, as `vsm_wing_state` and `vsm_wing_loads` name it.
struct Flown {
    vsm_circulation_report report;
    Numbers circulation, alpha, speed, velocity, inflow, direction, cl, cd, cm;
    Numbers section_force, section_moment, force, moment, leg_force, leg_point;
    Numbers cable_force, cable_point, total_force, total_moment, wind;
    Numbers force_coefficient, moment_coefficient, lift, drag, side;
    Numbers own_lift, own_drag, own_side, induced_drag, centre_of_pressure, centres_of_pressure;
};

/// Solve `body` in `wind` from the circulation `start` on, by default none.
inline Flown fly(const Body &body, const Wind &wind, const Settings &settings = {},
                 const Numbers &start = {}) {
    Flown found = {};
    vsm_onset onset = wind.view();
    vsm_wing_settings with = settings.view();
    body.view([&](const vsm_wings &wings) {
        auto sized = [](Numbers &numbers, int size) {
            numbers.assign(size, 0.0);
            return numbers.data();
        };
        int n = wings.n, n_legs = n + wings.n_wings;
        vsm_wing_state state = {sized(found.circulation, n), sized(found.alpha, n),
                                sized(found.speed, n), sized(found.velocity, 3 * n)};
        std::copy(start.begin(), start.end(), found.circulation.begin());
        vsm_wing_loads loads = {
            sized(found.inflow, 3 * n), sized(found.direction, n), sized(found.cl, n),
            sized(found.cd, n), sized(found.cm, n), sized(found.section_force, 3 * n),
            sized(found.section_moment, 3 * n), sized(found.force, 3 * n),
            sized(found.moment, 3 * n), sized(found.leg_force, 3 * n_legs),
            sized(found.leg_point, 3 * n_legs), sized(found.cable_force, 3 * wings.n_cables),
            sized(found.cable_point, 3 * wings.n_cables), sized(found.total_force, 3),
            sized(found.total_moment, 3), sized(found.wind, 3), sized(found.force_coefficient, 3),
            sized(found.moment_coefficient, 3), sized(found.lift, 1), sized(found.drag, 1),
            sized(found.side, 1), sized(found.own_lift, n), sized(found.own_drag, n),
            sized(found.own_side, n), sized(found.induced_drag, 1),
            sized(found.centre_of_pressure, 3), sized(found.centres_of_pressure, 3 * n)};
        checked(vsm_solve_wings({0, 0}, &wings, &onset, &with, &state, &loads, &found.report));
    });
    return found;
}

/// The panels of a body in a wind, to write out what its circulation has to fulfil.
struct PanelFlow {
    int n;
    Numbers x, y, z, chord, width, aero_centre, inflow, induction;
    std::vector<Polar> polars;

    PanelFlow(const Body &body, const Wind &wind, bool at_aero_centre = false,
                 double core_fraction = 0.05) {
        body.view([&](const vsm_wings &wings) {
            n = wings.n;
            const vsm_panels &panels = *wings.panels;
            auto taken = [&](const double *from, int size) { return Numbers(from, from + size); };
            x = taken(panels.x, 3 * n), y = taken(panels.y, 3 * n), z = taken(panels.z, 3 * n);
            chord = taken(panels.chord, n), width = taken(panels.width, n);
            aero_centre = taken(panels.aero_centre, 3 * n);
            for (int k = 0; k < n; k++) {
                const vsm_polar &own = wings.polars[k];
                polars.push_back({taken(own.alpha, own.n), taken(own.cl, own.n),
                                  taken(own.cd, own.n), taken(own.cm, own.n)});
            }
            inflow.resize(3 * n), induction.resize(3 * n * n);
            vsm_onset onset = wind.view();
            checked(vsm_inflow(n, {0, 0}, panels.control_point, onset.n_winds, onset.wind,
                               onset.rates, onset.about, inflow.data()));
            checked(at_aero_centre
                        ? vsm_aero_centre_induction(n, wings.n_wings, wings.wing_panels, {0, 0},
                                                    &panels, wings.aero_centre, inflow.data(),
                                                    &core_fraction, 1, induction.data())
                        : vsm_induction(VSM_WITHOUT_OWN_2D, n, n, {0, 0}, panels.control_point,
                                        &panels, inflow.data(), &core_fraction,
                                        induction.data()));
        });
    }

    /// Angle of attack [rad] and speed across the span of the inflow with what `circulation`
    /// induces.
    std::pair<Numbers, Numbers> at(const Numbers &circulation) const {
        Numbers alpha, speed;
        for (int k = 0; k < n; k++) {
            Vector velocity;
            for (int axis = 0; axis < 3; axis++) {
                velocity[axis] = inflow[3 * k + axis];
                for (int i = 0; i < n; i++)
                    velocity[axis] += induction[i + n * (k + n * axis)] * circulation[i];
            }
            double along = dot(velocity.data(), &x[3 * k]), up = dot(velocity.data(), &z[3 * k]);
            alpha.push_back(std::atan2(up, along)), speed.push_back(std::hypot(along, up));
        }
        return {alpha, speed};
    }

    /// The circulation 1/2 V c cl that the lift asks for.
    Numbers asked(const Numbers &alpha, const Numbers &speed) const {
        Numbers found;
        for (int k = 0; k < n; k++)
            found.push_back(0.5 * speed[k] * chord[k]
                            * between(polars[k].alpha, polars[k].cl, alpha[k]));
        return found;
    }

    /// The largest of `circulation` less that its own flow asks for, over the largest.
    double residual(const Numbers &circulation) const {
        auto [alpha, speed] = at(circulation);
        Numbers wanted = asked(alpha, speed);
        return within(circulation, wanted, INFINITY)
                   ? gap(circulation, wanted) / largest(circulation) : INFINITY;
    }
};
