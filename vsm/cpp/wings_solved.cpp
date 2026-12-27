/// Wings solved from their panels and the wind to their loads, by the C functions of each step,
/// which carry derivatives in directions.
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "errors.hpp"
#include "jet_vector.hpp"

namespace vsm {
namespace {

using Array = std::vector<double>;
using Indices = std::vector<int>;

/// Throw what a C function reports of a call that failed.
void must(int status) {
    if (status) throw std::invalid_argument(last_error());
}

/// The columns `own` of an array of `count` columns of `size` numbers, in every slab.
Array taken(const double *from, int size, int count, const Indices &own, Directions directions) {
    Array found(size_t(size) * own.size() * slab_count(directions));
    auto to = found.begin();
    for (int slab = 0; slab < slab_count(directions); slab++)
        for (int column : own)
            to = std::copy_n(from + size * (size_t(slab) * count + column), size, to);
    return found;
}

void copy_out(const Array &found, double *to) {
    if (to) std::copy(found.begin(), found.end(), to);
}

/// Panels with arrays of their own.
struct OwnPanels {
    OwnPanels(const vsm_panels &from, int count, const Indices &own, Directions directions) {
        auto vectors = [&](const double *data) { return taken(data, 3, count, own, directions); };
        auto numbers = [&](const double *data) { return taken(data, 1, count, own, directions); };
        arrays = {vectors(from.x),           vectors(from.y),       vectors(from.z),
                  numbers(from.chord),       numbers(from.width),   vectors(from.aero_centre),
                  vectors(from.control_point), vectors(from.bound_1), vectors(from.bound_2),
                  vectors(from.te_1),        vectors(from.te_2)};
    }
    vsm_panels view() {
        auto at = [&](int k) { return arrays[k].data(); };
        return {at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7), at(8), at(9), at(10)};
    }

    std::vector<Array> arrays;
};

Indices all(int n) {
    Indices every(n);
    std::iota(every.begin(), every.end(), 0);
    return every;
}

/// The panels of each wing along its span, the second end of each at the first of the next.
std::vector<Indices> rows_of(int n, int n_wings, const int *wing_panels, const vsm_panels &panels) {
    if (n < 1 || n_wings < 1 || std::accumulate(wing_panels, wing_panels + n_wings, 0) != n)
        throw std::invalid_argument("the panels of the wings do not add up to all of them");
    std::vector<Indices> rows;
    for (int wing = 0, first = 0; wing < n_wings; first += wing_panels[wing++]) {
        if (wing_panels[wing] < 1) throw std::invalid_argument("a wing has no panels");
        Indices &own = rows.emplace_back(wing_panels[wing]);
        std::iota(own.begin(), own.end(), first);
        if (own.size() == 1) continue;
        auto gap = [&](const double *one, const double *next) {
            Eigen::Map<const Vector3d> end(one + 3 * first), start(next + 3 * first + 3);
            return (end - start).norm();
        };
        if (gap(panels.bound_1, panels.bound_2) < gap(panels.bound_2, panels.bound_1))
            std::ranges::reverse(own);
    }
    return rows;
}

Array rings(vsm_rings kind, const double *point, int n_points, const vsm_panels &panels, int n,
            const double *inflow, const double *core_fraction, Directions directions) {
    Array found(size_t(3) * n_points * n * slab_count(directions));
    must(vsm_induction(kind, n_points, n, directions, point, &panels, inflow, core_fraction,
                       found.data()));
    return found;
}

/// What `vsm_curved_bound_induction` gave last on this thread for the wing number `wing` of a call,
/// found again where its panels have changed. The inflow counts only within the vortices' cores
/// and is not compared.
const Array &curved_bound(size_t wing, OwnPanels &own, int count, double aero_centre,
                          const double *inflow, const double *core_fraction,
                          Directions directions) {
    struct Known {
        std::vector<Array> panels;
        Array core_fraction;
        double aero_centre;
        Directions directions;
        Array induction;
    };
    thread_local std::vector<Known> wings;
    if (wings.size() <= wing) wings.resize(wing + 1);
    Known &known = wings[wing];
    Array core(core_fraction, core_fraction + slab_count(directions));
    if (known.panels != own.arrays || known.core_fraction != core
        || known.aero_centre != aero_centre || known.directions.first != directions.first
        || known.directions.second != directions.second) {
        Array found(size_t(3) * count * count * slab_count(directions));
        vsm_panels panels = own.view();
        must(vsm_curved_bound_induction(count, directions, &panels, inflow, aero_centre,
                                        core_fraction, 0, nullptr, nullptr, found.data()));
        known = {own.arrays, core, aero_centre, directions, std::move(found)};
    }
    return known.induction;
}

/// What `vsm_aero_centre_induction` gives.
Array at_aero_centres(int n, const std::vector<Indices> &rows, const vsm_panels &panels,
                      double aero_centre, const double *inflow, const double *core_fraction,
                      bool with_shape, Directions directions) {
    Array found;
    if (rows.size() > 1)
        found = rings(VSM_WHOLE, panels.aero_centre, n, panels, n, inflow, core_fraction,
                      directions);
    for (size_t wing = 0; wing < rows.size(); wing++) {
        const Indices &own = rows[wing];
        int count = own.size();
        OwnPanels alone(panels, n, own, directions);
        vsm_panels row = alone.view();
        Array wakes = taken(inflow, 3, n, own, directions);
        Array within = rings(VSM_WITHOUT_BOUND, row.aero_centre, count, row, count, wakes.data(),
                             core_fraction, directions);
        if (with_shape) {
            const Array &added = curved_bound(wing, alone, count, aero_centre, wakes.data(),
                                              core_fraction, directions);
            for (size_t k = 0; k < within.size(); k++) within[k] += added[k];
        }
        if (rows.size() == 1 && own.front() <= own.back()) return within;
        found.resize(size_t(3) * n * n * slab_count(directions));
        auto from = within.begin();
        for (int block = 0; block < 3 * slab_count(directions); block++)
            for (int point : own)
                for (int ring : own)
                    found[size_t(n) * (size_t(n) * block + point) + ring] = *from++;
    }
    return found;
}

/// Wings in a wind, and how they are solved.
template <int Size>
class Flight {
public:
    Flight(Slabs<Size> numbers, const vsm_wings &wings, const vsm_onset &onset,
           const vsm_wing_settings &settings)
        : numbers(numbers), directions(numbers.directions), wings(wings),
          onset(onset), settings(settings), n(wings.n),
          rows(rows_of(n, wings.n_wings, wings.wing_panels, *wings.panels)),
          moved(*wings.panels, n, all(n), directions), panels(moved.view()),
          inflow(slabs(3, n, directions)) {
        if (onset.inflow) std::copy_n(onset.inflow, inflow.size(), inflow.begin());
        else
            must(vsm_inflow(n, directions, panels.control_point, onset.n_winds, onset.wind,
                            onset.rates, onset.about, inflow.data()));
        if (wings.trailing_edge) turn_legs();
    }

    /// Solve for the circulation from that in `state` on and fill the rest of it.
    void solve(const vsm_wing_state &state, vsm_circulation_report &report) {
        Array induction = settings.loops.at_aero_centre
                              ? at_centres(false)
                              : induced_at(VSM_WITHOUT_OWN_2D, panels.control_point, n);
        Array none(slab_count(directions));
        vsm_wing_flow flow{induction.data(), inflow.data(), panels.x,     panels.z,
                           panels.chord,     panels.width,  wings.polars,
                           settings.stall_viscosity ? settings.stall_viscosity : none.data()};
        must(vsm_solve_circulation(n, directions, &flow, &settings.loops, state.circulation,
                                   state.alpha, state.speed, &report));
        std::copy(inflow.begin(), inflow.end(), state.velocity);
        must(vsm_add_induced(n, n, directions, induction.data(), state.circulation,
                             state.velocity));
    }

    void load(const vsm_wing_state &state, const vsm_wing_loads &out) {
        copy_out(inflow, out.inflow);
        load_sections(state, out);
        force = section_force, moment = about_point(section_moment);
        if (settings.with_leg_forces) load_legs(state, out);
        copy_out(force, out.force), copy_out(moment, out.moment);
        find_wind(out);
        add_up(out);
        find_shares(out);
        find_centres(out);
        if (out.induced_drag) find_induced_drag(state, out.induced_drag);
    }

private:
    /// Let the legs of the vortices follow the mean inflow, where it lets them reach the edge.
    void turn_legs() {
        constexpr double STILL = 1e-3; // of the panels' speed, a mean without a direction
        JetVector<Size> sum = numbers.zeros();
        double speeds = 0;
        for (int i = 0; i < n; i++) {
            JetVector<Size> own = numbers.vector(inflow.data(), n, i);
            sum = sum + own, speeds += own.value().norm();
        }
        if (sum.value().norm() < STILL * speeds) return;
        Array mean = slabs(3, 1, directions);
        numbers.write(sum * (1.0 / n), mean.data(), 1, 0);
        OwnPanels turned = moved;
        vsm_panels into = turned.view();
        for (int wing = 0; wing < wings.n_wings; wing++) {
            const Indices &own = rows[wing];
            int count = own.size(), first = own.front() < own.back() || count == 1
                                                ? own.front() + wing : own.back() + wing;
            Indices sections(count + 1);
            std::iota(sections.begin(), sections.end(), first);
            if (own.front() > own.back()) std::ranges::reverse(sections);
            Array te = taken(wings.trailing_edge, 3, n + wings.n_wings, sections, directions);
            OwnPanels alone(into, n, own, directions);
            vsm_panels row = alone.view();
            if (vsm_turn_legs(count, directions, te.data(), wings.aero_centre,
                              wings.control_point, mean.data(), &row))
                return;
            put(row.te_1, into.te_1, own), put(row.te_2, into.te_2, own);
            put(row.control_point, into.control_point, own);
        }
        moved = std::move(turned), panels = moved.view();
    }

    /// Put `size` numbers `from` each of the panels `own` to those of all.
    void put(const double *from, double *to, const Indices &own, int size = 3) const {
        for (int slab = 0; slab < slab_count(directions); slab++)
            for (int column : own)
                std::copy_n(from, size, to + size * (size_t(slab) * n + column)), from += size;
    }

    Array induced_at(vsm_rings kind, const double *point, int n_points) const {
        return rings(kind, point, n_points, panels, n, inflow.data(), settings.core_fraction,
                     directions);
    }

    Array at_centres(bool with_shape) const {
        return at_aero_centres(n, rows, panels, wings.aero_centre, inflow.data(),
                               settings.core_fraction, with_shape, directions);
    }

    void load_sections(const vsm_wing_state &state, const vsm_wing_loads &out) {
        Array turned(state.alpha, state.alpha + n * slab_count(directions));
        if (settings.turns_at_aero_centre && !settings.loops.at_aero_centre) {
            Array velocity = inflow, speed = turned, induction = at_centres(true);
            must(vsm_add_induced(n, n, directions, induction.data(), state.circulation,
                                 velocity.data()));
            must(vsm_section_flow(n, directions, velocity.data(), panels.x, panels.z,
                                  turned.data(), speed.data()));
        }
        copy_out(turned, out.direction);
        Array pitching;
        if (settings.with_pitching) pitching = pitch_rates();
        Array cl(turned.size()), cd = cl, cm = cl, friction = cl, along = cl;
        section_force = slabs(3, n, directions), section_moment = section_force;
        vsm_section_loads found{cl.data(),    cd.data(),            cm.data(), friction.data(),
                                along.data(), section_force.data(), section_moment.data()};
        must(vsm_make_section_loads(n, directions, &panels, wings.polars, state.alpha, state.speed,
                                    turned.data(),
                                    settings.with_span_friction ? state.velocity : nullptr,
                                    pitching.empty() ? nullptr : pitching.data(), settings.rho,
                                    settings.viscosity, &found));
        for (size_t k = 0; k < cd.size(); k++) cd[k] += friction[k];
        copy_out(cl, out.cl), copy_out(cd, out.cd), copy_out(cm, out.cm);
        copy_out(section_force, out.section_force), copy_out(section_moment, out.section_moment);
    }

    /// The rate [rad/s] that each panel turns at about its own span.
    Array pitch_rates() const {
        if (onset.pitch_rate)
            return {onset.pitch_rate, onset.pitch_rate + n * slab_count(directions)};
        Array found = slabs(1, n, directions);
        JetVector<Size> rates = numbers.vector(onset.rates, 1, 0);
        for (int i = 0; i < n; i++)
            numbers.write(dot(rates, numbers.vector(panels.y, n, i)), found.data(), n, i);
        return found;
    }

    /// The moments of the sections about the point that all are about.
    Array about_point(Array moments) const {
        JetVector<Size> point = numbers.vector(settings.moment_point, 1, 0);
        for (int i = 0; i < n; i++) {
            JetVector<Size> arm = numbers.vector(panels.aero_centre, n, i) - point;
            numbers.write(numbers.vector(moments.data(), n, i)
                              + cross(arm, numbers.vector(section_force.data(), n, i)),
                          moments.data(), n, i);
        }
        return moments;
    }

    /// Add the forces on the legs of the vortices, half to each panel beside.
    void load_legs(const vsm_wing_state &state, const vsm_wing_loads &out) {
        int n_sections = n + wings.n_wings;
        JetVector<Size> about = numbers.vector(settings.moment_point, 1, 0);
        double along = (wings.control_point - wings.aero_centre) / (1 - wings.aero_centre);
        for (int wing = 0; wing < wings.n_wings; wing++) {
            const Indices &own = rows[wing];
            int count = own.size();
            OwnPanels alone(panels, n, own, directions);
            vsm_panels row = alone.view();
            Array leg = slabs(3, count + 1, directions), point = leg, induced = leg, on_leg = leg;
            must(vsm_legs(count, directions, &row, along, leg.data(), point.data()));
            Array induction = induced_at(VSM_WHOLE, point.data(), count + 1);
            must(vsm_add_induced(count + 1, n, directions, induction.data(), state.circulation,
                                 induced.data()));
            must(vsm_leg_forces(count, directions, leg.data(),
                                taken(inflow.data(), 3, n, own, directions).data(),
                                induced.data(),
                                taken(state.circulation, 1, n, own, directions).data(),
                                settings.rho, on_leg.data()));
            int first = std::min(own.front(), own.back()) + wing;
            bool runs_on = own.front() <= own.back();
            for (int k = 0; k <= count; k++) {
                JetVector<Size> load = numbers.vector(on_leg.data(), count + 1, k);
                JetVector<Size> at = numbers.vector(point.data(), count + 1, k);
                JetVector<Size> turning = cross(at - about, load);
                int before = std::max(k - 1, 0), after = std::min(k, count - 1);
                for (int beside : {own[before], own[after]}) { // twice the one at a tip
                    add(load * 0.5, force, beside);
                    add(turning * 0.5, moment, beside);
                }
                int section = first + (runs_on ? k : count - k);
                if (out.leg_force) numbers.write(load, out.leg_force, n_sections, section);
                if (out.leg_point) numbers.write(at, out.leg_point, n_sections, section);
            }
        }
    }

    void add(const JetVector<Size> &more, Array &to, int panel) const {
        numbers.write(numbers.vector(to.data(), n, panel) + more, to.data(), n, panel);
    }

    void find_wind(const vsm_wing_loads &out) {
        wind = slabs(3, 1, directions);
        if (onset.n_winds == 1) std::copy_n(onset.wind, wind.size(), wind.begin());
        else
            must(vsm_mean_wind(n, directions, onset.wind, panels.chord, panels.width,
                               wind.data()));
        if (!(std::hypot(wind[0], wind[1], wind[2]) > 0))
            throw std::invalid_argument("there is no wind that coefficients could be over");
        copy_out(wind, out.wind);
    }

    /// The loads of the cables and the sums of all.
    void add_up(const vsm_wing_loads &out) {
        int n_cables = wings.n_cables;
        JetVector<Size> forces = numbers.zeros(), moments = forces;
        JetVector<Size> about = numbers.vector(settings.moment_point, 1, 0);
        for (int i = 0; i < n; i++) {
            forces = forces + numbers.vector(force.data(), n, i);
            moments = moments + numbers.vector(moment.data(), n, i);
        }
        if (n_cables) {
            Array middle = slabs(3, n_cables, directions), met = middle, on_cable = middle;
            for (size_t k = 0; k < middle.size(); k++)
                middle[k] = 0.5 * (wings.cable_1[k] + wings.cable_2[k]);
            Array still = slabs(3, 1, directions);
            must(vsm_inflow(n_cables, directions, middle.data(), 1, wind.data(),
                            onset.n_winds == 1 ? onset.rates : still.data(), onset.about,
                            met.data()));
            must(vsm_cable_drag(n_cables, directions, wings.cable_1, wings.cable_2,
                                wings.cable_diameter, met.data(), wings.cable_cd, wings.cable_cf,
                                settings.rho, on_cable.data()));
            for (int i = 0; i < n_cables; i++) {
                JetVector<Size> own = numbers.vector(on_cable.data(), n_cables, i);
                forces = forces + own;
                moments =
                    moments + cross(numbers.vector(middle.data(), n_cables, i) - about, own);
            }
            copy_out(on_cable, out.cable_force), copy_out(middle, out.cable_point);
        }
        total_force = slabs(3, 1, directions), total_moment = total_force;
        numbers.write(forces, total_force.data(), 1, 0);
        numbers.write(moments, total_moment.data(), 1, 0);
        copy_out(total_force, out.total_force), copy_out(total_moment, out.total_moment);
        JetVector<Size> flow = numbers.vector(wind.data(), 1, 0);
        Jet<Size> load = dot(flow, flow) * numbers.number(settings.rho, 1, 0) * 0.5
                     * numbers.number(wings.area, 1, 0);
        Jet<Size> per_force = load.inverse(), per_moment =
                                              (load * numbers.number(wings.chord, 1, 0)).inverse();
        if (out.force_coefficient) numbers.write(forces * per_force, out.force_coefficient, 1, 0);
        if (out.moment_coefficient)
            numbers.write(moments * per_moment, out.moment_coefficient, 1, 0);
    }

    /// Lift, drag and side force of the whole in the one wind, and coefficients of each panel in
    /// its own.
    void find_shares(const vsm_wing_loads &out) const {
        if (out.lift || out.drag || out.side) {
            Array lift = slabs(1, 1, directions), drag = lift, side = lift;
            must(vsm_load_components(1, directions, total_force.data(), wind.data(),
                                     wings.spanwise, lift.data(), drag.data(), side.data()));
            copy_out(lift, out.lift), copy_out(drag, out.drag), copy_out(side, out.side);
        }
        if (!out.own_lift && !out.own_drag && !out.own_side) return;
        Array lift = slabs(1, n, directions), drag = lift, side = lift;
        for (int wing = 0; wing < wings.n_wings; wing++) {
            const Indices &own = rows[wing];
            int count = own.size();
            Array load = taken(section_force.data(), 3, n, own, directions);
            Array flow = taken(inflow.data(), 3, n, own, directions);
            Array up = slabs(1, count, directions), along = up, across = up;
            must(vsm_load_components(count, directions, load.data(), flow.data(),
                                     wings.spanwise + 3 * wing, up.data(), along.data(),
                                     across.data()));
            put(up.data(), lift.data(), own, 1), put(along.data(), drag.data(), own, 1);
            put(across.data(), side.data(), own, 1);
        }
        Jet<Size> half_rho = numbers.number(settings.rho, 1, 0) * 0.5;
        for (int i = 0; i < n; i++) {
            JetVector<Size> flow = numbers.vector(inflow.data(), n, i);
            Jet<Size> per = (dot(flow, flow) * half_rho * numbers.number(panels.chord, n, i)
                         * numbers.number(panels.width, n, i)).inverse();
            for (Array *share : {&lift, &drag, &side})
                numbers.write(numbers.number(share->data(), n, i) * per, share->data(), n, i);
        }
        copy_out(lift, out.own_lift), copy_out(drag, out.own_drag), copy_out(side, out.own_side);
    }

    void find_centres(const vsm_wing_loads &out) const {
        if (out.centre_of_pressure && wings.corners)
            must(vsm_centre_of_pressure(n, directions, wings.corners, total_force.data(),
                                        total_moment.data(), settings.moment_point,
                                        out.centre_of_pressure));
        if (out.centres_of_pressure)
            must(vsm_panel_centres_of_pressure(n, directions, &panels, wings.aero_centre,
                                               force.data(), moment.data(), settings.moment_point,
                                               out.centres_of_pressure));
    }

    void find_induced_drag(const vsm_wing_state &state, double *drag) const {
        if (onset.n_winds == 1 && std::all_of(onset.rates, onset.rates + 3,
                                              [](double rate) { return rate == 0; }))
            must(vsm_trefftz_drag(n, directions, panels.te_1, panels.te_2, onset.wind,
                                  state.circulation, settings.rho, drag));
        else
            std::fill_n(drag, slab_count(directions), std::numeric_limits<double>::quiet_NaN());
    }

    Slabs<Size> numbers;
    Directions directions;
    const vsm_wings &wings;
    const vsm_onset &onset;
    const vsm_wing_settings &settings;
    int n;
    std::vector<Indices> rows;
    OwnPanels moved; ///< the panels, their legs turned where they follow the inflow
    vsm_panels panels;
    Array inflow;
    Array section_force, section_moment, force, moment, wind, total_force, total_moment;
};

} // namespace
} // namespace vsm

using namespace vsm;

int vsm_aero_centre_induction(int n, int n_wings, const int *wing_panels,
                              vsm_directions directions, const vsm_panels *panels,
                              double aero_centre, const double *inflow,
                              const double *core_fraction, int with_shape, double *induction) {
    return guarded([&] {
        copy_out(at_aero_centres(n, rows_of(n, n_wings, wing_panels, *panels), *panels,
                                 aero_centre, inflow, core_fraction, with_shape, directions),
                 induction);
    });
}

int vsm_load_wings(vsm_directions directions, const vsm_wings *wings, const vsm_onset *onset,
                   const vsm_wing_settings *settings, const vsm_wing_state *state,
                   const vsm_wing_loads *loads) {
    return guarded([&] {
        with_slabs(directions, [&](const auto &numbers) {
            Flight(numbers, *wings, *onset, *settings).load(*state, *loads);
        });
    });
}

int vsm_solve_wings(vsm_directions directions, const vsm_wings *wings, const vsm_onset *onset,
                    const vsm_wing_settings *settings, const vsm_wing_state *state,
                    const vsm_wing_loads *loads, vsm_circulation_report *report) {
    return guarded([&] {
        with_slabs(directions, [&](const auto &numbers) {
            Flight flight(numbers, *wings, *onset, *settings);
            flight.solve(*state, *report);
            flight.load(*state, *loads);
        });
    });
}
