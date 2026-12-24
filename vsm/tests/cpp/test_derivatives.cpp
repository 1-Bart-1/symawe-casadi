/// The library's derivatives in a direction, from the sections of a wing and its inflow to its
/// loads, against differences of its values.
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "vortex_step_method.h"

namespace {

using Numbers = std::vector<double>;

void check(int status) {
    if (status) throw std::runtime_error(vsm_last_error());
}

/// Every array of a wing solved in its flow, its sections `le` and `te` and `inflow` with
/// `n_directions` after the values.
struct Solved {
    Numbers arrays[11], induction, quarter, curved, circulation, alpha, speed, direction,
        direction_speed, loads[7], leg, leg_point, at_legs, leg_force;

    Solved(int n, int nd, const Numbers &le, const Numbers &te, const Numbers &inflow,
           const std::vector<vsm_polar> &polars, double viscosity) {
        int slabs = 1 + nd;
        for (int k = 0; k < 11; k++) arrays[k].resize((k == 3 || k == 4 ? 1 : 3) * n * slabs);
        vsm_panels panels;
        double **places[] = {&panels.x, &panels.y, &panels.z, &panels.chord, &panels.width,
                             &panels.aero_centre, &panels.control_point, &panels.bound_1,
                             &panels.bound_2, &panels.te_1, &panels.te_2};
        for (int k = 0; k < 11; k++) *places[k] = arrays[k].data();
        check(vsm_make_panels(n, nd, le.data(), te.data(), 0.25, 0.75, &panels));
        for (Numbers *matrix : {&induction, &quarter, &curved}) matrix->resize(3 * n * n * slabs);
        check(vsm_induction(VSM_WITHOUT_OWN_2D, n, n, nd, panels.control_point, &panels,
                            inflow.data(), 0.05, induction.data()));
        check(vsm_induction(VSM_WITHOUT_BOUND, n, n, nd, panels.aero_centre, &panels,
                            inflow.data(), 0.05, quarter.data()));
        check(vsm_curved_bound_induction(n, nd, &panels, inflow.data(), 0.25, 0.05,
                                         curved.data()));
        for (size_t k = 0; k < quarter.size(); k++) quarter[k] += curved[k];

        vsm_wing_flow flow{induction.data(), inflow.data(), panels.x, panels.z, panels.chord,
                           panels.width, polars.data()};
        vsm_circulation_settings settings;
        vsm_default_circulation_settings(&settings);
        settings.loop = VSM_NEWTON;
        settings.tolerance = 1e-13;
        settings.viscosity = viscosity;
        for (Numbers *scalars : {&circulation, &alpha, &speed, &direction, &direction_speed})
            scalars->resize(n * slabs);
        vsm_circulation_report report;
        check(vsm_solve_circulation(n, nd, &flow, &settings, circulation.data(), alpha.data(),
                                    speed.data(), &report));
        if (!report.converged) throw std::runtime_error("the circulation did not converge");

        Numbers velocity = moved(n, nd, n, quarter, inflow);
        check(vsm_section_flow(n, nd, velocity.data(), panels.x, panels.z, direction.data(),
                               direction_speed.data()));
        Numbers whole = moved(n, nd, n, induction, inflow);
        for (int k = 0; k < 7; k++) loads[k].resize((k > 4 ? 3 : 1) * n * slabs);
        vsm_section_loads out{loads[0].data(), loads[1].data(), loads[2].data(), loads[3].data(),
                              loads[4].data(), loads[5].data(), loads[6].data()};
        check(vsm_make_section_loads(n, nd, &panels, polars.data(), alpha.data(), speed.data(),
                                     direction.data(), whole.data(), alpha.data(), 1.225, 1.8e-5,
                                     &out));
        for (Numbers *vectors : {&leg, &leg_point, &leg_force})
            vectors->resize(3 * (n + 1) * slabs);
        check(vsm_legs(n, nd, &panels, 2.0 / 3, leg.data(), leg_point.data()));
        at_legs.resize(3 * n * (n + 1) * slabs);
        check(vsm_induction(VSM_WHOLE, n + 1, n, nd, leg_point.data(), &panels, inflow.data(),
                            0.05, at_legs.data()));
        Numbers induced = moved(n, nd, n + 1, at_legs, Numbers(3 * (n + 1) * slabs, 0.0));
        check(vsm_leg_forces(n, nd, leg.data(), inflow.data(), induced.data(),
                             circulation.data(), 1.225, leg_force.data()));
    }

    /// `far` plus what the circulation induces through `matrix` at `points` points.
    Numbers moved(int n, int nd, int points, const Numbers &matrix, Numbers far) const {
        for (int slab = 0; slab <= nd; slab++)
            for (int axis = 0; axis < 3; axis++)
                for (int i = 0; i < points; i++)
                    for (int ring = 0; ring < n; ring++) {
                        size_t at = size_t(axis) * points * n + i * n + ring;
                        double &sum = far[3 * (slab * points + i) + axis];
                        sum += matrix[at] * circulation[slab * n + ring];
                        if (slab)
                            sum += matrix[at + size_t(slab) * 3 * points * n] * circulation[ring];
                    }
        return far;
    }
};

double lift(double alpha) { return alpha < 0.25 ? 2 * M_PI * alpha : 1.5708 - 4 * (alpha - 0.25); }

int failures = 0;

void compare(const std::string &name, const Numbers &with, const Numbers &up, const Numbers &down,
             double step) {
    size_t n = up.size();
    double worst = 0, largest = 1e-9;
    for (size_t k = 0; k < n; k++) {
        double difference = (up[k] - down[k]) / (2 * step);
        worst = std::max(worst, std::fabs(with[n + k] - difference));
        largest = std::max(largest, std::fabs(difference));
    }
    if (worst / largest < 1e-6) return;
    std::cerr << name << ": off by " << worst / largest << "\n";
    failures++;
}

void check_wing(const std::string &name, double incidence, double viscosity, bool tabulated) {
    const int n = 10;
    const double step = 1e-6;
    std::mt19937 random(7);
    std::uniform_real_distribution<double> uniform(-1, 1);
    Numbers le, te, inflow;
    for (int k = 0; k <= n; k++) {
        double y = 4 - 0.8 * k, z = -0.08 * y * y;
        for (double value : {0.03 * y * y, y, z}) le.push_back(value);
        for (double value : {1.0 + 0.02 * y, y, z - 0.03}) te.push_back(value);
    }
    for (int k = 0; k < n; k++)
        for (double value : {10 * std::cos(incidence), 0.6, 10 * std::sin(incidence)})
            inflow.push_back(value);
    Numbers grid, cl, cd, cm;
    if (tabulated)
        for (int k = -40; k <= 60; k++) {
            grid.push_back(k * 0.0123);
            cl.push_back(lift(grid.back()));
            cd.push_back(0.01 + grid.back() * grid.back());
            cm.push_back(-0.1 * grid.back());
        }
    else
        cl = {0.1, 6, 0, -8}, cd = {0.01, 0, 1.2, 0}, cm = {-0.05, 0.1, 0, 0};
    std::vector<vsm_polar> polars(n, {int(cl.size()), 0, tabulated ? grid.data() : nullptr,
                                      cl.data(), cd.data(), cm.data()});
    auto shifted = [&](const Numbers &values, const Numbers &by, double times) {
        Numbers sum = values;
        for (size_t k = 0; k < values.size(); k++) sum[k] += times * by[k];
        return sum;
    };
    Numbers by_le, by_te, by_inflow;
    for (size_t k = 0; k < le.size(); k++) by_le.push_back(uniform(random));
    for (size_t k = 0; k < te.size(); k++) by_te.push_back(uniform(random));
    for (size_t k = 0; k < inflow.size(); k++) by_inflow.push_back(uniform(random));
    auto solve_at = [&](double times) {
        return Solved(n, 0, shifted(le, by_le, times), shifted(te, by_te, times),
                      shifted(inflow, by_inflow, times), polars, viscosity);
    };
    auto joined = [](Numbers values, const Numbers &more) {
        values.insert(values.end(), more.begin(), more.end());
        return values;
    };
    Solved with(n, 1, joined(le, by_le), joined(te, by_te), joined(inflow, by_inflow), polars,
                viscosity);
    Solved up = solve_at(step), down = solve_at(-step);
    compare(name + " width", with.arrays[4], up.arrays[4], down.arrays[4], step);
    compare(name + " control point", with.arrays[6], up.arrays[6], down.arrays[6], step);
    compare(name + " induction", with.induction, up.induction, down.induction, step);
    compare(name + " curved bound", with.quarter, up.quarter, down.quarter, step);
    compare(name + " circulation", with.circulation, up.circulation, down.circulation, step);
    compare(name + " alpha", with.alpha, up.alpha, down.alpha, step);
    compare(name + " speed", with.speed, up.speed, down.speed, step);
    compare(name + " force", with.loads[5], up.loads[5], down.loads[5], step);
    compare(name + " moment", with.loads[6], up.loads[6], down.loads[6], step);
    compare(name + " leg force", with.leg_force, up.leg_force, down.leg_force, step);
}

} // namespace

int main() {
    check_wing("polynomial", 0.08, 0, false);
    check_wing("attached", 0.08, 0, true);
    check_wing("stalled", 0.45, 0.035, true);
    return failures != 0;
}
