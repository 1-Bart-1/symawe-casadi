/// Wings solved as a whole through the C functions: what a solve has to give whatever the wing,
/// and its derivatives against differences.
#include <array>

#include "checks.hpp"
#include "vortex_step_method.h"

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr int N = 12;

/// A swept, tapered wing with dihedral over y from 4 to -4 about `middle`, `n` panels of a thin
/// airfoil with drag, its arrays with as many `slabs` of which all but the first are zero.
struct Wing {
    int n, slabs;
    Numbers le, te, corners, trailing_edge, alpha, cl, cd, cm;
    std::array<Numbers, 11> arrays;
    vsm_panels panels;
    std::vector<vsm_polar> polars;

    explicit Wing(int n_wings = 1, int slabs = 1, double apart = 0, double pitch = 0)
        : n(n_wings * N), slabs(slabs) {
        for (int k : {0, 1, 2, 5, 6, 7, 8, 9, 10}) arrays[k].assign(3 * n * slabs, 0.0);
        for (int k : {3, 4}) arrays[k].assign(n * slabs, 0.0);
        corners.assign(12 * n * slabs, 0.0);
        trailing_edge.assign(3 * (n + n_wings) * slabs, 0.0);
        for (int wing = 0; wing < n_wings; wing++) lay(wing, wing * apart, pitch);
        for (int k = 0; k <= 60; k++) {
            alpha.push_back((k - 30) * PI / 60);
            cl.push_back(2 * PI * std::sin(alpha.back()));
            cd.push_back(0.01 + 0.1 * alpha.back() * alpha.back());
            cm.push_back(-0.05);
        }
        polars.assign(n, {61, 0, alpha.data(), cl.data(), cd.data(), cm.data(), 0});
        panels = view(0);
    }
    Wing(const Wing &) = delete;

    vsm_panels view(int first) {
        std::array<double *, 11> at;
        for (int k = 0; k < 11; k++) at[k] = &arrays[k][k == 3 || k == 4 ? first : 3 * first];
        return {at[0], at[1], at[2], at[3], at[4], at[5], at[6], at[7], at[8], at[9], at[10]};
    }

private:
    void lay(int wing, double aside, double pitch) {
        Numbers front, rear;
        for (int k = 0; k <= N; k++) {
            double y = 4 - 8.0 * k / N, chord = 1.2 - 0.1 * std::abs(y);
            for (double number : {0.2 * std::abs(y), y + aside, 0.1 * std::abs(y)})
                front.push_back(number);
            rear.insert(rear.end(), {front[3 * k] + chord * std::cos(pitch), y + aside,
                                     front[3 * k + 2] - chord * std::sin(pitch)});
        }
        vsm_panels own = view(wing * N);
        checked(vsm_make_panels(N, {0, 0}, front.data(), rear.data(), 0.25, 0.75, &own));
        std::copy(rear.begin(), rear.end(), &trailing_edge[3 * wing * (N + 1)]);
        for (int i = 0; i < N; i++) {
            double *to = &corners[12 * (wing * N + i)];
            for (const double *from : {&front[3 * i], &rear[3 * i], &rear[3 * i + 3],
                                       &front[3 * i + 3]})
                to = std::copy_n(from, 3, to);
        }
    }
};

/// All that is found of a solve.
struct Found {
    Numbers circulation, alpha, speed, velocity, direction, force, moment, leg_force, section_force;
    Numbers total_force, total_moment, coefficient, moment_coefficient, lift, drag, side;
    Numbers induced_drag, centre, wind;
    vsm_circulation_report report;
};

/// How a wing is flown: wind and rates, the point it turns about and that of its moments.
struct Condition {
    Numbers wind = {15, 1, 2}, rates = {0, 0, 0}, about = {0.3, 0, 0};
    int with_leg_forces = 1, turns_at_aero_centre = 1;
    bool with_cables = false, follows_wind = false;
};

/// Solve with `directions`, along which the wind and then the rates move by `moves` (6, first).
Found solved(Wing &wing, const Condition &condition, vsm_directions directions = {0, 0},
             const Numbers &moves = {}) {
    int slabs = wing.slabs, n = wing.n, n_wings = n / N;
    auto constant = [&](Numbers values) {
        values.resize(values.size() * slabs);
        return values;
    };
    Numbers wind = constant(condition.wind), rates = constant(condition.rates);
    for (int k = 0; k < directions.first; k++) {
        std::copy_n(&moves[6 * k], 3, &wind[3 * (k + 1)]);
        std::copy_n(&moves[6 * k + 3], 3, &rates[3 * (k + 1)]);
    }
    Numbers about = constant(condition.about), area = constant({6.4}), chord = constant({1.0});
    Numbers core = constant({0.05}), rho = constant({1.2}), viscosity = constant({1.8e-5});
    Numbers spanwise = {0, 1, 0, 0, 1, 0};
    Numbers low = constant({0, 0, -5}), high = constant({0, 0, 0}), diameter = constant({0.01});
    std::vector<int> wing_panels(n_wings, N);
    vsm_wings wings = {n, n_wings, wing_panels.data(), &wing.panels, wing.polars.data(),
                       wing.corners.data(),
                       condition.follows_wind ? wing.trailing_edge.data() : nullptr, 0.25, 0.75,
                       spanwise.data(), area.data(), chord.data(), condition.with_cables,
                       low.data(), high.data(), diameter.data(), 1.1, 0.01};
    vsm_onset onset = {1, wind.data(), rates.data(), about.data(), nullptr, nullptr};
    vsm_wing_settings settings = {};
    vsm_default_circulation_settings(VSM_AS_PYTHON, &settings.loops);
    settings.loops.loop = VSM_NEWTON;
    settings.loops.tolerance = 1e-12;
    settings.core_fraction = core.data(), settings.rho = rho.data();
    settings.viscosity = viscosity.data(), settings.moment_point = about.data();
    settings.turns_at_aero_centre = condition.turns_at_aero_centre;
    settings.with_leg_forces = condition.with_leg_forces;
    auto numbers = [&](int size) { return Numbers(size * slabs); };
    Found found = {numbers(n), numbers(n), numbers(n), numbers(3 * n), numbers(n), numbers(3 * n),
                   numbers(3 * n), numbers(3 * (n + n_wings)), numbers(3 * n), numbers(3),
                   numbers(3), numbers(3), numbers(3), numbers(1), numbers(1), numbers(1),
                   numbers(1), numbers(3), numbers(3), {}};
    vsm_wing_state state = {found.circulation.data(), found.alpha.data(), found.speed.data(),
                            found.velocity.data()};
    vsm_wing_loads loads = {};
    loads.direction = found.direction.data(), loads.force = found.force.data();
    loads.moment = found.moment.data(), loads.leg_force = found.leg_force.data();
    loads.section_force = found.section_force.data();
    loads.total_force = found.total_force.data(), loads.total_moment = found.total_moment.data();
    loads.force_coefficient = found.coefficient.data();
    loads.moment_coefficient = found.moment_coefficient.data();
    loads.lift = found.lift.data(), loads.drag = found.drag.data(), loads.side = found.side.data();
    loads.induced_drag = found.induced_drag.data(), loads.wind = found.wind.data();
    loads.centre_of_pressure = found.centre.data();
    checked(vsm_solve_wings(directions, &wings, &onset, &settings, &state, &loads, &found.report));
    return found;
}

double sum_of(const Numbers &vectors, int axis) {
    double sum = 0;
    for (size_t k = axis; k < vectors.size(); k += 3) sum += vectors[k];
    return sum;
}

void check_the_sums() {
    Wing wing;
    Found found = solved(wing, {});
    check(found.report.converged, "a wing in attached flow is solved");
    Numbers sums = {sum_of(found.force, 0), sum_of(found.force, 1), sum_of(found.force, 2)};
    check(gap(sums, found.total_force) < 1e-9, "the forces of the panels add up to the total");
    double pull = sum_of(found.force, 2) - sum_of(found.section_force, 2);
    check(std::abs(pull - sum_of(found.leg_force, 2)) < 1e-9,
          "the panels share the forces on all the legs");
    double squares = 0, total = 0;
    for (double part : {found.lift[0], found.drag[0], found.side[0]}) squares += part * part;
    for (double part : found.total_force) total += part * part;
    check(std::abs(squares / total - 1) < 1e-12, "lift, drag and side force make up the total");
}

void check_the_symmetry() {
    Wing wing;
    Condition ahead, mirrored;
    ahead.wind = {15, 2, 2}, mirrored.wind = {15, -2, 2};
    ahead.rates = {0.3, 0.1, 0.2}, mirrored.rates = {-0.3, 0.1, -0.2};
    Found one = solved(wing, ahead), other = solved(wing, mirrored);
    Numbers force = one.total_force, moment = one.total_moment;
    force[1] *= -1, moment[0] *= -1, moment[2] *= -1;
    check(gap(force, other.total_force) < 1e-7 && gap(moment, other.total_moment) < 1e-7,
          "a symmetric wing in the mirrored flow has the mirrored loads");
    Found level = solved(wing, {{15, 0, 2}});
    check(std::abs(level.total_force[1]) < 1e-9 && std::abs(level.total_moment[0]) < 1e-9,
          "a symmetric wing flying straight has no side force and does not roll");
    check(std::abs(level.centre[1]) < 1e-9 && level.centre[0] > 0 && level.centre[0] < 2,
          "its centre of pressure lies in its middle");
}

void check_wings_far_apart() {
    Wing alone, both(2, 1, 4000);
    Condition condition;
    condition.about = {0, 0, 0};
    Found one = solved(alone, condition), two = solved(both, condition);
    check(std::abs(two.total_force[2] / one.total_force[2] - 2) < 1e-5,
          "two wings far apart carry twice what one does");
    Wing near(2, 1, 8.5);
    check(solved(near, condition).total_force[2] > 2.001 * one.total_force[2],
          "two wings side by side carry more, each in the other's upwash");
}

void check_turning_and_cables() {
    Wing wing;
    Condition turning;
    turning.rates = {0, 0, 0.5};
    Found still = solved(wing, {}), turned = solved(wing, turning);
    check(gap(still.wind, {15, 1, 2}) == 0 && gap(turned.wind, still.wind) == 0,
          "coefficients of a turning wing are over the wind it was given");
    check(std::isnan(turned.induced_drag[0]) && std::isfinite(still.induced_drag[0]),
          "the drag of the far wake is found only of a wing that does not turn");
    Condition bare, hung;
    bare.wind = hung.wind = {15, 1, 0}, hung.with_cables = true;
    double added = solved(wing, hung).total_force[0] - solved(wing, bare).total_force[0];
    double expected = 0.5 * 1.2 * 1.1 * 5 * 0.01 * 15 * std::hypot(15, 1);
    check(std::abs(added / expected - 1) < 1e-9, "a cable adds its drag to the total");
}

void check_legs_that_follow_the_wind() {
    Wing wing;
    Condition ribs, follows;
    ribs.wind = follows.wind = {15, 0, 0.5}, follows.follows_wind = true;
    Found one = solved(wing, ribs), other = solved(wing, follows);
    check(std::abs(other.total_force[2] / one.total_force[2] - 1) < 0.02
              && other.total_force != one.total_force,
          "legs along the wind change the loads a little where the ribs lie nearly along it");
}

/// The total force, moment and coefficients of a found solve at `slab`.
Numbers totals(const Found &found, int slab = 0) {
    Numbers all;
    for (const Numbers *part : {&found.total_force, &found.total_moment, &found.coefficient,
                                &found.moment_coefficient})
        all.insert(all.end(), part->begin() + 3 * slab, part->begin() + 3 * slab + 3);
    for (const Numbers *part : {&found.lift, &found.drag, &found.side})
        all.push_back((*part)[slab]);
    return all;
}

void check_derivatives(const char *what, bool follows_wind, int n_wings) {
    constexpr double STEP = 1e-4;
    Wing plain(n_wings, 1, 9), wing(n_wings, 7, 9);
    Condition condition;
    condition.rates = {0.1, 0.2, 0.3}, condition.with_cables = true;
    condition.follows_wind = follows_wind;
    Numbers moves(36);
    for (int k = 0; k < 6; k++) moves[7 * k] = 1;
    Found exact = solved(wing, condition, {6, 0}, moves);
    double off = 0;
    for (int k = 0; k < 6; k++) {
        Condition ahead = condition, behind = condition;
        double &up = k < 3 ? ahead.wind[k] : ahead.rates[k - 3];
        double &down = k < 3 ? behind.wind[k] : behind.rates[k - 3];
        up += STEP, down -= STEP;
        Numbers high = totals(solved(plain, ahead)), low = totals(solved(plain, behind));
        Numbers slope = totals(exact, k + 1);
        for (size_t i = 0; i < slope.size(); i++)
            off = std::max(off, std::abs((high[i] - low[i]) / (2 * STEP) - slope[i])
                                    / (1 + std::abs(slope[i])));
    }
    check(off < 1e-6, what);
}

void check_all_derivatives() {
    check_derivatives("the loads move with wind and rates as differences do", false, 1);
    check_derivatives("so do those of two wings", false, 2);
    check_derivatives("so do those of legs that follow the wind", true, 1);
}

} // namespace

int main() {
    return run({check_the_sums, check_the_symmetry, check_wings_far_apart,
                check_turning_and_cables, check_legs_that_follow_the_wind,
                check_all_derivatives});
}
