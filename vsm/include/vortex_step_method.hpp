/// The Vortex-Step-Method in C++: wings of sections with polars, solved in a wind. A header alone
/// over the C functions of `vortex_step_method.h` and `vsm_airfoil.h`, which do all the work, so
/// that any compiler of C++20 goes with the library as it is shipped. What is not wrapped here is
/// there: `Body::view`, `Settings::view` and `NeuralFoil::get` give what these functions take.
///
///     namespace vsm = vortex_step_method;
///     vsm::Polar polar = vsm::Polar::read("polar.csv");
///     vsm::Wing wing({{{0, 5, 0}, {1, 5, 0}, polar}, {{0, -5, 0}, {1, -5, 0}, polar}});
///     vsm::Solution found = vsm::solve(vsm::Body({wing}), {.speed = 20, .alpha = 0.1});
///
/// Lengths are in metres, angles in radians and forces in newtons; x is along the chord, y along
/// the span and z up.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vortex_step_method.h"
#include "vsm_airfoil.h"

namespace vortex_step_method {

using Vector = std::array<double, 3>;
using Numbers = std::vector<double>;

/// What the library refuses, with its reason.
struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Throw where a C function returned the `status` of a failure.
inline void check(int status) {
    if (status) throw Error(vsm_last_error());
}

/// Vectors one after the other, as the C functions take them.
inline Numbers flat(const std::vector<Vector> &vectors) {
    Numbers numbers;
    for (const Vector &vector : vectors)
        numbers.insert(numbers.end(), vector.begin(), vector.end());
    return numbers;
}

/// Numbers from `first` to `last` in as many equal steps.
inline Numbers range(double first, double last, int steps) {
    Numbers numbers(steps + 1);
    for (int k = 0; k <= steps; k++) numbers[k] = first + (last - first) * k / steps;
    return numbers;
}

/// An airfoil as nodes over its chord, from the trailing edge over the upper side and back.
struct Contour {
    Numbers x, y;

    /// The nodes of a .dat file.
    static Contour read(const std::string &path) {
        int count = 0;
        check(vsm_read_contour(path.c_str(), 0, &count, nullptr, nullptr));
        Contour found = {Numbers(count), Numbers(count)};
        check(vsm_read_contour(path.c_str(), count, &count, found.x.data(), found.y.data()));
        return found;
    }

    /// Moved, turned and scaled to a chord from (0, 0) to (1, 0).
    Contour normalized(vsm_chord chord = VSM_FOREMOST_TO_REAREST) const {
        Contour found = *this;
        check(vsm_normalize_contour(size(), x.data(), y.data(), chord, found.x.data(),
                                    found.y.data(), nullptr));
        return found;
    }

    int size() const { return int(x.size()); }
};

inline vsm_shrink_wrap_settings default_shrink_wrap() {
    vsm_shrink_wrap_settings settings;
    vsm_default_shrink_wrap_settings(&settings);
    return settings;
}

/// The closed contour that a ball rolling around a cloud of points leaves.
inline Contour shrink_wrap(const Contour &points,
                           const vsm_shrink_wrap_settings &settings = default_shrink_wrap()) {
    Contour found = {Numbers(2 * settings.n_points - 1), Numbers(2 * settings.n_points - 1)};
    check(vsm_shrink_wrap(points.size(), points.x.data(), points.y.data(), &settings,
                          found.x.data(), found.y.data()));
    return found;
}

/// Coefficients of lift, drag and moment over ascending angles of attack [rad].
struct Polar {
    Numbers alpha, cl, cd, cm;

    /// The polar of a CSV or .arrow file with the columns alpha [deg], cl, cd and cm.
    static Polar read(const std::string &path) {
        vsm_polar_table *table = nullptr;
        check(vsm_read_polar(path.c_str(), &table));
        return taken(table);
    }

    /// Lift by the slope 2 pi, without drag or moment.
    static Polar inviscid(const Numbers &alpha = range(-0.5, 0.5, 20)) {
        double factors[6] = {0, 2 * 3.14159265358979323846, 0, 0, 0, 0};
        return polynomial(2, factors, HUGE_VAL, alpha);
    }

    /// Breukels' regression for a leading edge tube of the diameter `t` and the camber `kappa`,
    /// both over the chord.
    static Polar breukels(double t, double kappa, const Numbers &alpha = range(-1, 1, 114)) {
        double factors[12];
        check(vsm_breukels_polynomial(t, kappa, factors));
        return polynomial(4, factors, 3.14159265358979323846 / 9, alpha);
    }

    /// LeadingFoil's, from computed flows about airfoils with an inflated leading edge.
    static Polar leadingfoil(const vsm_inflatable_profile &profile, double reynolds,
                             const Numbers &alpha = range(-1, 1, 114)) {
        Numbers none(alpha.size());
        Polar found = {alpha, none, none, none};
        vsm_sweep out = {};
        out.cl = found.cl.data(), out.cd = found.cd.data(), out.cm = found.cm.data();
        check(vsm_sweep_leadingfoil(&profile, reynolds, int(alpha.size()), alpha.data(), &out));
        return found;
    }

    /// `share` of this one and the rest of `other`, on the angles of both.
    Polar blended(const Polar &other, double share) const {
        vsm_polar_grid one = grid(), another = other.grid();
        vsm_polar_table *table = nullptr;
        check(vsm_blend_polars(&one, &another, share, &table));
        return taken(table);
    }

    vsm_polar_grid grid() const {
        static const double none = 0;
        return {int(alpha.size()), 1, alpha.data(), &none, cl.data(), cd.data(), cm.data()};
    }

private:
    static Polar taken(vsm_polar_table *table) {
        std::unique_ptr<vsm_polar_table, void (*)(vsm_polar_table *)> own(table,
                                                                          vsm_free_polar_table);
        vsm_polar_grid grid;
        check(vsm_grid_of(table, &grid));
        if (grid.n_delta != 1) throw Error("a polar over deflections is no polar of one section");
        auto column = [&](const double *from) { return Numbers(from, from + grid.n_alpha); };
        return {column(grid.alpha), column(grid.cl), column(grid.cd), column(grid.cm)};
    }

    static Polar polynomial(int n_powers, const double *factors, double stall_angle,
                            const Numbers &alpha) {
        Numbers none(alpha.size());
        Polar found = {alpha, none, none, none};
        check(vsm_stalling_polynomial(int(alpha.size()), {0, 0}, n_powers, factors, stall_angle,
                                      alpha.data(), found.cl.data(), found.cd.data(),
                                      found.cm.data()));
        return found;
    }
};

inline vsm_sweep_settings default_sweep() {
    vsm_sweep_settings settings;
    vsm_default_sweep_settings(&settings);
    return settings;
}

/// A network that gives the polar of an airfoil.
class NeuralFoil {
public:
    /// The network `model_size`, "xxsmall" to "xxxlarge", of the files in `directory`.
    explicit NeuralFoil(const std::string &directory, const std::string &model_size = "xxxlarge")
        : network(nullptr, vsm_free_neuralfoil) {
        vsm_neuralfoil *loaded = nullptr;
        check(vsm_load_neuralfoil(directory.c_str(), model_size.c_str(), &loaded));
        network.reset(loaded);
    }

    /// The polar of a contour at a Reynolds number.
    Polar polar(const Contour &contour, double reynolds,
                const Numbers &alpha = range(-0.35, 0.35, 40),
                const vsm_sweep_settings &settings = default_sweep()) const {
        double undeflected = 0;
        Numbers none(alpha.size());
        Polar found = {alpha, none, none, none};
        vsm_sweep out = {};
        out.cl = found.cl.data(), out.cd = found.cd.data(), out.cm = found.cm.data();
        check(vsm_sweep_section(network.get(), contour.size(), contour.x.data(), contour.y.data(),
                                int(alpha.size()), alpha.data(), 1, &undeflected, reynolds,
                                &settings, &out));
        return found;
    }

    const vsm_neuralfoil *get() const { return network.get(); }

private:
    std::unique_ptr<vsm_neuralfoil, void (*)(vsm_neuralfoil *)> network;
};

/// A section of a wing, from its leading to its trailing edge.
struct Section {
    Vector le, te;
    Polar polar;
};

/// How a wing is divided into panels.
struct Paneling {
    int n_panels = 20;
    vsm_spacing spacing = VSM_UNIFORM;
    double billowing = 0; ///< share by which trailing edges are shorter than the arcs they bend to
    Vector spanwise = {0, 1, 0}; ///< what lift is square to
};

/// A wing as the sections between its panels and the polar of each panel.
class Wing {
public:
    /// The wing through the `given` sections, in any order.
    explicit Wing(const std::vector<Section> &given, const Paneling &paneling = {})
        : spanwise(paneling.spanwise), le(3 * paneling.n_panels + 3), te(le) {
        int n = int(given.size());
        std::vector<Vector> front, rear;
        for (const Section &section : given) front.push_back(section.le);
        std::vector<int> order(n), left(paneling.n_panels + 1);
        check(vsm_order_sections(n, flat(front).data(), spanwise.data(), order.data()));
        front.clear();
        for (int k : order) front.push_back(given[k].le), rear.push_back(given[k].te);
        Vector up = {0, 0, 1};
        check(vsm_wing_area(n, {0, 0}, flat(front).data(), flat(rear).data(), up.data(), &area));
        Numbers weight(left.size());
        check(vsm_refine(n, flat(front).data(), flat(rear).data(), paneling.n_panels,
                         paneling.spacing, paneling.billowing, le.data(), te.data(), left.data(),
                         weight.data()));
        auto polar_at = [&](int k) {
            const Polar &one = given[order[left[k]]].polar;
            return one.blended(given[order[std::min(left[k] + 1, n - 1)]].polar, weight[k]);
        };
        Polar before = polar_at(0);
        for (int k = 1; k <= paneling.n_panels; k++) {
            Polar next = polar_at(k);
            polars.push_back(before.blended(next, 0.5));
            before = std::move(next);
        }
    }

    int n_panels() const { return int(polars.size()); }

    Vector spanwise;
    double area = 0; ///< between the edges of the sections given, seen along z
    Numbers le, te; ///< (3, n_panels + 1)
    std::vector<Polar> polars;
};

/// A line under the wings that carries drag.
struct Cable {
    Vector lower, upper;
    double diameter;
};

/// Where the trailed vortices run on the wing.
enum class Legs {
    along_ribs,
    square,    ///< to the bound vortex
    downstream ///< along the mean inflow
};

/// Where the vortices of wings lie, over the chord, and what hangs under them.
struct Layout {
    double aero_centre = 0.25, control_point = 0.75;
    Legs legs = Legs::along_ribs;
    std::vector<Cable> cables = {};
    double cable_drag = 1.1, cable_friction = 0.01;
};

/// Wings that fly together.
class Body {
public:
    explicit Body(const std::vector<Wing> &wings, const Layout &layout = {})
        : layout(layout), area(0), chord(0) {
        for (const Wing &wing : wings) {
            counts.push_back(wing.n_panels()), area += wing.area;
            trailing_edge.insert(trailing_edge.end(), wing.te.begin(), wing.te.end());
            spanwise.insert(spanwise.end(), wing.spanwise.begin(), wing.spanwise.end());
            polars.insert(polars.end(), wing.polars.begin(), wing.polars.end());
        }
        for (int k = 0; k < N_ARRAYS; k++)
            arrays[k].resize(k == CHORD || k == WIDTH ? n_panels() : 3 * n_panels());
        int first = 0;
        for (const Wing &wing : wings) {
            int n = wing.n_panels();
            vsm_panels own = panels(first);
            check(vsm_make_panels(n, {0, 0}, wing.le.data(), wing.te.data(), layout.aero_centre,
                                  layout.control_point, &own));
            if (layout.legs == Legs::square)
                check(vsm_turn_legs(n, {0, 0}, wing.te.data(), layout.aero_centre,
                                    layout.control_point, nullptr, &own));
            for (int k = 0; k < n; k++)
                for (const double *corner : {&wing.le[3 * k], &wing.te[3 * k], &wing.te[3 * k + 3],
                                             &wing.le[3 * k + 3]})
                    corners.insert(corners.end(), corner, corner + 3);
            first += n;
            edges.insert(edges.end(), wing.le.begin(), wing.le.end());
            edges.insert(edges.end(), wing.te.begin(), wing.te.end());
        }
        chord = *std::max_element(arrays[CHORD].begin(), arrays[CHORD].end());
        for (const Cable &cable : layout.cables) {
            lower.insert(lower.end(), cable.lower.begin(), cable.lower.end());
            upper.insert(upper.end(), cable.upper.begin(), cable.upper.end());
            diameters.push_back(cable.diameter);
        }
    }

    int n_panels() const { return int(polars.size()); }
    int n_wings() const { return int(counts.size()); }

    /// How far the wings reach along the span of the first.
    double span() const {
        double found = 0;
        check(vsm_extent(int(edges.size() / 3), {0, 0}, edges.data(), spanwise.data(), &found));
        return found;
    }

    /// Call `action` with the wings as the C functions take them, which holds as long as it runs.
    template <typename Action>
    void view(Action &&action) const {
        std::vector<vsm_polar> tables;
        for (const Polar &polar : polars)
            tables.push_back({int(polar.alpha.size()), 0, polar.alpha.data(), polar.cl.data(),
                              polar.cd.data(), polar.cm.data(), 0});
        vsm_panels own = panels(0);
        vsm_wings wings = {n_panels(), int(counts.size()), counts.data(), &own, tables.data(),
                           corners.data(),
                           layout.legs == Legs::downstream ? trailing_edge.data() : nullptr,
                           layout.aero_centre, layout.control_point, spanwise.data(), &area,
                           &chord, int(diameters.size()), lower.data(), upper.data(),
                           diameters.data(), layout.cable_drag, layout.cable_friction};
        action(wings);
    }

    Layout layout;
    double area, chord; ///< that coefficients are over, by default all wings' and the longest

private:
    enum { CHORD = 3, WIDTH = 4, N_ARRAYS = 11 }; ///< places in `vsm_panels`

    vsm_panels panels(int first) const {
        std::array<double *, N_ARRAYS> at;
        for (int k = 0; k < N_ARRAYS; k++)
            at[k] = const_cast<double *>(arrays[k].data())
                    + (k == CHORD || k == WIDTH ? first : 3 * first);
        return {at[0], at[1], at[2], at[3], at[4], at[5], at[6], at[7], at[8], at[9], at[10]};
    }

    std::vector<int> counts;
    std::array<Numbers, N_ARRAYS> arrays;
    Numbers trailing_edge, spanwise, corners, edges, lower, upper, diameters;
    std::vector<Polar> polars;
};

/// The loops that solve the circulation, one after the other as in one of the older packages or
/// one alone.
inline vsm_circulation_settings loops(vsm_sequence sequence = VSM_AS_PYTHON) {
    vsm_circulation_settings settings;
    vsm_default_circulation_settings(sequence, &settings);
    return settings;
}

/// How wings are solved; `loops.at_aero_centre` makes it a lifting line.
struct Settings {
    vsm_circulation_settings loops = vortex_step_method::loops();
    double core_fraction = 0.05;     ///< of the bound vortices over their length
    double stall_viscosity = 0;      ///< factor of the artificial one, 0.035 for that of Li et al.
    double rho = 1.225, viscosity = 1.81e-5; ///< of the air [kg/m^3], [Pa s]
    Vector moment_point = {0, 0, 0};
    bool turns_at_aero_centre = true; ///< whether forces follow the flow there
    bool with_leg_forces = true;      ///< on the vortices along the chord
    bool with_span_friction = false;
    bool with_pitching = false;       ///< the moment of a section that turns about the span

    /// The settings as the C functions take them, which holds as long as this does.
    vsm_wing_settings view() const {
        return {loops, &core_fraction, &stall_viscosity, &rho, &viscosity, moment_point.data(),
                turns_at_aero_centre, with_leg_forces, with_span_friction, with_pitching};
    }
};

/// A wind of `speed` [m/s] at the angles of attack and sideslip, on a body that turns at `rates`
/// [rad/s] about a point.
struct Flight {
    double speed = 0, alpha = 0, beta = 0;
    Vector rates = {0, 0, 0}, about = {0, 0, 0};
    std::vector<Vector> winds = {}; ///< in place of the speed and angles, one or one of each panel
    Numbers pitch_rates = {};       ///< of each panel, in place of that of `rates`

    /// The flight of a wing that is one body in one wind.
    vsm_condition view() const {
        if (!winds.empty() || !pitch_rates.empty())
            throw Error("stability and trims are of one wind, by its speed and angles, and of a "
                        "body that turns as a whole");
        return {speed, alpha, beta, {rates[0], rates[1], rates[2]},
                {about[0], about[1], about[2]}};
    }
};

/// What is found of wings in a wind. Moments are about `Settings::moment_point`.
struct Solution {
    vsm_circulation_report report;
    Vector force, moment, wind;               ///< of all [N], [N m], and the wind they are over
    Vector force_coefficient, moment_coefficient;
    double lift, drag, side;                  ///< of `force` [N]
    double induced_drag;                      ///< in the far wake [N], NaN of a body that turns
    Vector centre_of_pressure;                ///< NaN where there is none
    Numbers circulation, alpha, speed;        ///< of the panels [m^2/s], [rad], [m/s]
    Numbers cl, cd, cm;                       ///< of the panels, by their polars
    Numbers panel_force, panel_moment;        ///< (3, panels)
    Numbers panel_lift, panel_drag, panel_side; ///< coefficients of the sections, without legs
    Numbers panel_centres_of_pressure;        ///< (3, panels)
    Numbers inflow;                           ///< (3, panels) [m/s] without what vortices induce
    Numbers velocity;                         ///< (3, panels) [m/s] where the wings are solved
    Numbers leg_force, leg_point;             ///< (3, panels + wings) from tip to tip of each
    Numbers cable_force, cable_point;         ///< (3, cables)

    bool converged() const { return report.converged; }
};

/// Solve wings from the circulation `start` on, by default none.
inline Solution solve(const Body &body, const Flight &flight, const Settings &settings = {},
                      const Numbers &start = {}) {
    size_t n = body.n_panels(), n_sections = n + body.n_wings();
    size_t n_cables = body.layout.cables.size(), n_winds = std::max<size_t>(flight.winds.size(), 1);
    if (!start.empty() && start.size() != n) throw Error("the circulation is one of each panel");
    if (n_winds != 1 && n_winds != n) throw Error("the winds are one or one of each panel");
    if (!flight.pitch_rates.empty() && flight.pitch_rates.size() != n)
        throw Error("the pitch rates are one of each panel");
    Numbers none(n), vectors(3 * n);
    Solution found = {};
    found.circulation = start.empty() ? none : start;
    for (Numbers *own : {&found.alpha, &found.speed, &found.cl, &found.cd, &found.cm,
                         &found.panel_lift, &found.panel_drag, &found.panel_side})
        *own = none;
    for (Numbers *own : {&found.panel_force, &found.panel_moment, &found.inflow, &found.velocity,
                         &found.panel_centres_of_pressure})
        *own = vectors;
    found.leg_force = found.leg_point = Numbers(3 * n_sections);
    found.cable_force = found.cable_point = Numbers(3 * n_cables);
    Numbers wind = flat(flight.winds);
    if (wind.empty()) {
        wind.resize(3);
        check(vsm_wind({0, 0}, &flight.speed, &flight.alpha, &flight.beta, wind.data()));
    }
    vsm_onset onset = {int(n_winds), wind.data(), flight.rates.data(), flight.about.data(),
                       flight.pitch_rates.empty() ? nullptr : flight.pitch_rates.data(), nullptr};
    vsm_wing_state state = {found.circulation.data(), found.alpha.data(), found.speed.data(),
                            found.velocity.data()};
    vsm_wing_loads loads = {};
    loads.inflow = found.inflow.data();
    loads.cl = found.cl.data(), loads.cd = found.cd.data(), loads.cm = found.cm.data();
    loads.force = found.panel_force.data(), loads.moment = found.panel_moment.data();
    loads.total_force = found.force.data(), loads.total_moment = found.moment.data();
    loads.wind = found.wind.data(), loads.force_coefficient = found.force_coefficient.data();
    loads.moment_coefficient = found.moment_coefficient.data();
    loads.lift = &found.lift, loads.drag = &found.drag, loads.side = &found.side;
    loads.induced_drag = &found.induced_drag;
    loads.centre_of_pressure = found.centre_of_pressure.data();
    loads.centres_of_pressure = found.panel_centres_of_pressure.data();
    loads.own_lift = found.panel_lift.data(), loads.own_drag = found.panel_drag.data();
    loads.own_side = found.panel_side.data();
    loads.leg_force = found.leg_force.data(), loads.leg_point = found.leg_point.data();
    loads.cable_force = found.cable_force.data(), loads.cable_point = found.cable_point.data();
    vsm_wing_settings with = settings.view();
    body.view([&](const vsm_wings &wings) {
        check(vsm_solve_wings({0, 0}, &wings, &onset, &with, &state, &loads, &found.report));
    });
    return found;
}

using Coefficients = std::array<double, 6>; ///< of force and then moment along x, y and z

/// How the coefficients of wings change with the angles [1/rad] and the rates, these over twice
/// the speed by the span, the chord and the span.
struct Stability {
    Coefficients value;
    Coefficients by_alpha, by_beta, by_roll, by_pitch, by_yaw;
    bool converged;
};

inline Stability stability(const Body &body, const Flight &flight, const Settings &settings = {}) {
    Stability found;
    std::array<double, 30> slopes;
    Numbers circulation(body.n_panels());
    vsm_condition condition = flight.view();
    vsm_wing_settings with = settings.view();
    vsm_circulation_report report;
    body.view([&](const vsm_wings &wings) {
        check(vsm_wing_derivatives(&wings, &with, &condition, body.span(), body.chord,
                                   circulation.data(), found.value.data(), slopes.data(),
                                   &report));
    });
    const double *from = slopes.data();
    for (Coefficients *way : {&found.by_alpha, &found.by_beta, &found.by_roll, &found.by_pitch,
                              &found.by_yaw})
        std::copy_n(from, 6, way->begin()), from += 6;
    found.converged = report.converged;
    return found;
}

/// An angle of attack at which wings do not pitch.
struct Trim {
    double alpha;
    double slope; ///< of the pitching moment's coefficient [1/rad], negative where it is stable
};

/// The trims between neighbours of the ascending angles `alpha`, with the other numbers of
/// `flight`. Throws where a solve does not converge.
inline std::vector<Trim> trims(const Body &body, const Flight &flight, const Numbers &alpha,
                               const Settings &settings = {}, double tolerance = 1e-5) {
    Numbers circulation(body.n_panels()), pitching(alpha.size()), angle(pitching), slope(pitching);
    vsm_condition condition = flight.view();
    vsm_wing_settings with = settings.view();
    int count = 0;
    body.view([&](const vsm_wings &wings) {
        check(vsm_trim_angles(&wings, &with, &condition, int(alpha.size()), alpha.data(),
                              tolerance, circulation.data(), pitching.data(), &count,
                              angle.data(), slope.data()));
    });
    std::vector<Trim> found;
    for (int k = 0; k < count; k++) found.push_back({angle[k], slope[k]});
    return found;
}

} // namespace vortex_step_method
