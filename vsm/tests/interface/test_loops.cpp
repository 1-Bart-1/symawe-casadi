/// The loops that solve the circulation of wings: that each finds a circulation whose lift agrees
/// with the polars, in attached flow and past stall, and says how it went.
#include <Eigen/Dense>
#include <random>

#include "flown.hpp"

namespace {

using Matrix = Eigen::MatrixXd;

/// The mean size of the second differences along the span, and its share of the largest.
double roughness(const Numbers &circulation) {
    double total = 0;
    for (size_t k = 2; k < circulation.size(); k++)
        total += std::abs(circulation[k - 2] - 2 * circulation[k - 1] + circulation[k]);
    return total / (circulation.size() - 2);
}
double sawtooth(const Numbers &circulation) {
    return roughness(circulation) / largest(circulation);
}

/// A lift of 2 pi alpha up to 10 degrees that falls by 2 per radian beyond, with drag.
Polar falling_polar(int steps = 50) {
    Polar polar = {range(-10 * DEGREE, 40 * DEGREE, steps), {}, Numbers(steps + 1, 0.01),
                   Numbers(steps + 1)};
    for (double alpha : polar.alpha)
        polar.cl.push_back(2 * PI * std::min(alpha, 10 * DEGREE)
                           - 2 * std::max(alpha - 10 * DEGREE, 0.0));
    return polar;
}

Body falling_wing(int n_panels) {
    return Body({plate(falling_polar(), 8, {.n_panels = n_panels})});
}
Body straight_wing() { return Body({plate(straight_polar(), 4, {.n_panels = 4})}); }

/// A long wing whose sections stall as those with an inflatable leading edge do.
Body stalling_wing() { return Body({plate(stalling_polar(), 20, {.n_panels = 20})}); }

/// A wing of four panels past whose polar's last angle the lift is level.
Body short_wing() {
    Polar polar = {{-10 * DEGREE, 0, 10 * DEGREE}, {0.1, 1, 1.8}, {0.02, 0.01, 0.025},
                   {-0.01, 0, 0.01}};
    return Body({plate(polar, 2, {.n_panels = 4, .spacing = VSM_COSINE})});
}

Settings relaxed(double relaxation, double tolerance = 1e-8, Settings settings = {}) {
    settings.loops.relaxation = relaxation, settings.loops.tolerance = tolerance;
    return settings;
}
Settings newton(double tolerance = 1e-8) { return with_loop({}, VSM_NEWTON, tolerance); }
Settings viscous(Settings settings = {}) {
    settings.stall_viscosity = 0.035;
    return settings;
}

// ---- Attached flow ----

void check_that_loops_agree() {
    Body body = straight_wing(), wing = stalling_wing();
    Wind wind = Wind::at(10, 5 * DEGREE), steep = Wind::at(10, 8 * DEGREE);
    double load = 0.5 * 1.225 * 100 * 4;
    for (double viscosity : {0.0, 0.035}) {
        Settings slow = relaxed(0.01), quick = newton();
        slow.stall_viscosity = quick.stall_viscosity = viscosity;
        Flown base = fly(body, wind, slow), found = fly(body, wind, quick);
        check(base.report.converged && found.report.converged
                  && agree(found.circulation, base.circulation, 2e-6)
                  && std::abs(found.lift[0] - base.lift[0]) < 1e-5 * load,
              "Newton's method finds the circulation of the relaxed loop");
        check(found.report.iterations <= 10
                  && 20 * found.report.iterations < base.report.iterations,
              "in a twentieth of its iterations and ten at most");
    }
    Flown base = fly(body, wind, relaxed(0));
    Flown mixed = fly(body, wind, with_loop({}, VSM_ANDERSON, 1e-8));
    check(mixed.report.converged && within(mixed.circulation, base.circulation, 1e-5)
              && std::abs(mixed.lift[0] - base.lift[0]) < 1e-5 * load
              && mixed.report.iterations < base.report.iterations,
          "the accelerated loop finds it in fewer iterations than the relaxed one");
    Settings settings = relaxed(0.03, 1e-9, as_julia());
    Flown expected = fly(wing, steep, settings);
    check(expected.report.converged, "the relaxed loop converges closely");
    for (const Settings &other : {with_loop(settings, VSM_NEWTON, 1e-9),
                                  with_loop(settings, VSM_ANDERSON, 1e-9),
                                  relaxed(0, 1e-9, settings)}) {
        Flown found = fly(wing, steep, other);
        check(found.report.converged && agree(found.circulation, expected.circulation, 1e-7),
              "every loop finds the attached circulation");
    }
}

void check_flows_and_settings() {
    Body body = straight_wing();
    Numbers lift;
    for (double alpha : {-5.0, 0.0, 5.0, 10.0, 15.0}) {
        Flown found = fly(body, Wind::at(10, alpha * DEGREE));
        check(found.report.converged, "attached flow is solved at every angle");
        lift.push_back(found.lift[0]);
        check(found.lift[0] * alpha > 0 || (alpha == 0 && std::abs(found.lift[0]) < 1e-9),
              "lift has the sign of the angle of attack");
    }
    check(std::is_sorted(lift.begin(), lift.end(), std::less_equal<>()),
          "lift grows with the angle of attack");
    Wind wind = Wind::at(10, 5 * DEGREE), turning = wind;
    turning.rates = {0, 0, 0.1};
    check(fly(body, turning).report.converged, "a turning wing is solved");
    Settings settings;
    for (double core : {1e-6, 1e-4, 1e-2}) {
        settings.core_fraction = core;
        check(fly(body, wind, settings).report.converged, "every core of the vortices is solved");
    }
    for (double tolerance : {1e-3, 1e-5, 1e-7})
        check(fly(body, wind, relaxed(0, tolerance)).report.converged,
              "every tolerance is reached");
}

/// The limit 2 / (1 + n / (4 aspect) slope) of Li, Gaunaa, Pirrung and Lonbaek (TORQUE 2026,
/// Eq. 11) for a lifting line, which is half of that with the control points behind.
void check_the_relaxation() {
    Body body = straight_wing();
    Wind wind = Wind::at(10, 5 * DEGREE);
    double limit = 2 / (1 + 0.25 * 4 / 4 * 2 * PI);
    Settings settings;
    Flown found = fly(body, wind, settings);
    check(found.report.converged && std::abs(found.report.relaxation / (0.4 * limit) - 1) < 1e-12,
          "the relaxation is 0.8 of the largest that is stable");
    settings.loops.at_aero_centre = 1;
    check(std::abs(fly(body, wind, settings).report.relaxation / (0.8 * limit) - 1) < 1e-12,
          "that of a lifting line is twice as large");
    settings = relaxed(0.02, 1e-6);
    Flown given = fly(body, wind, settings);
    check(given.report.relaxation == 0.02 && agree(given.circulation, found.circulation, 1e-4),
          "one that is given is taken and finds the same");
    settings = as_julia();
    Flown slow = fly(stalling_wing(), Wind::at(10, 8 * DEGREE), settings);
    settings.loops.relaxation = 0;
    Flown quick = fly(stalling_wing(), Wind::at(10, 8 * DEGREE), settings);
    check(slow.report.converged && quick.report.converged && quick.report.relaxation > 0.03
              && quick.report.relaxation < 1
              && 2 * quick.report.iterations < slow.report.iterations,
          "the stable relaxation takes less than half the iterations of a small one");
    Body narrow({plate(straight_polar(), 8, {.n_panels = 40, .spacing = VSM_COSINE})});
    Flown tips = fly(narrow, wind, as_julia());
    check(tips.report.converged
              && agree(tips.total_force,
                       fly(narrow, wind, with_loop(as_julia(), VSM_NEWTON, 1e-5)).total_force,
                       1e-4),
          "tip panels 80 times narrower than the chord converge by default");
}

void check_the_residual() {
    Body body({plate(falling_polar(), 8, {.n_panels = 16})});
    Wind wind = Wind::at(10, 6 * DEGREE);
    PanelFlow flow(body, wind);
    double loose = flow.residual(fly(body, wind, relaxed(0.01)).circulation);
    double close = flow.residual(fly(body, wind, with_loop(relaxed(0.01), VSM_NEWTON, 1e-8))
                                     .circulation);
    check(close < 1e-8 && close < 1e-2 * loose,
          "Newton's method stops on the residual, the relaxed loop on its step");
    for (const Numbers &velocity : {Numbers{10, 0, 0}, Numbers{10, 0, 5}}) {
        Flown found = fly(short_wing(), {velocity}, as_julia());
        check(found.report.converged
                  && PanelFlow(short_wing(), {velocity}).residual(found.circulation) < 1e-5,
              "an unrelaxed tolerance is on the residual, attached and past stall");
    }
}

// ---- Where it starts ----

void check_the_start() {
    Body body = straight_wing();
    Wind wind = Wind::at(10, 5 * DEGREE);
    Flown found = fly(body, wind, newton());
    Flown again = fly(body, wind, newton(), found.circulation);
    check(again.report.converged && again.report.iterations == 0 && again.report.evaluations == 1
              && within(again.circulation, found.circulation, 1e-12),
          "a circulation that solves the wing is left as it is");
    Wing wing = plate(straight_polar(), 4, {.n_panels = 6});
    Body pair({wing, moved(wing, {0, -5, 0})});
    Numbers ellipses;
    PanelFlow flow(Body({wing}), wind);
    for (int k = 0; k < 6; k++)
        ellipses.push_back(std::sqrt(1 - std::pow(flow.aero_centre[3 * k + 1] / 2, 2)));
    ellipses.insert(ellipses.end(), ellipses.begin(), ellipses.end());
    Wind along = {{10, 0, 1}};
    Flown cold = fly(pair, along, as_julia()), warm = fly(pair, along, as_julia(), ellipses);
    check(cold.report.converged && warm.report.converged
              && agree(warm.circulation, cold.circulation, 1e-4),
          "two wings from ellipses and from rest have one circulation");
}

/// Past stall the plain loop has a sawtooth from rest and a smooth answer from a level start.
void check_that_an_answer_is_kept() {
    Body body = stalling_wing();
    Wind wind = Wind::at(10, 18 * DEGREE);
    Settings settings = as_julia();
    Numbers rough = fly(body, wind, settings).circulation;
    Numbers smooth = fly(body, wind, settings, Numbers(20, largest(rough))).circulation;
    check(!within(smooth, rough, 1), "past stall there are two answers");
    settings.loops.max_iterations = 2;
    for (const Numbers &answer : {rough, smooth}) {
        Flown found = fly(body, wind, settings, answer);
        check(found.report.converged && agree(found.circulation, answer, 1e-4),
              "a solve that starts at an answer stays there");
    }
}

// ---- Past stall ----

void check_newton_past_stall() {
    Body body = falling_wing(10);
    Wind wind = Wind::at(10, 18 * DEGREE);
    Settings settings = relaxed(0.01);
    settings.loops.max_iterations = 2000;
    check(!fly(body, wind, settings).report.converged, "past stall a relaxed loop may fail");
    Flown found = fly(body, wind, newton());
    check(found.report.converged && PanelFlow(body, wind).residual(found.circulation) < 1e-8,
          "where Newton's method finds an answer");
    Wind steep = {{10, 0, 5}};
    Flown one = fly(short_wing(), steep, as_julia());
    Settings by_newton = as_julia();
    by_newton.loops.loop = VSM_NEWTON;
    Flown other = fly(short_wing(), steep, by_newton);
    check(one.report.converged && other.report.converged
              && agree(other.circulation, one.circulation, 1e-3),
          "both find the same on a polar that is level past stall");
    Flown plain = fly(Body({plate(stalling_polar(), 4, {.n_panels = 4})}),
                      Wind::at(10, 21 * DEGREE), as_julia());
    check(plain.report.converged && std::abs(plain.total_force[2] / 193.8067138678243 - 1) < 1e-4
              && std::abs(plain.circulation[0] / 6.219536397440051 - 1) < 1e-4,
          "just past stall the usual tolerance gives the Python package's answer");
}

/// Thin-airfoil lift up to 15 degrees, blended over 10 into a flat plate's, over the full circle.
Polar full_circle_polar() {
    constexpr double STALL = 15 * DEGREE;
    Polar polar = {range(-PI, PI, 360), {}, {}, Numbers(361)};
    for (double alpha : polar.alpha) {
        double size = std::abs(alpha), normal = 1.98 * std::sin(alpha);
        double blend = std::clamp((size - STALL) / (10 * DEGREE), 0.0, 1.0);
        polar.cl.push_back(size <= STALL ? 2 * PI * alpha
                                         : (1 - blend) * std::copysign(2 * PI * STALL, alpha)
                                               + blend * normal * std::cos(alpha));
        polar.cd.push_back(0.01 + 0.02 * std::min(alpha * alpha, STALL * STALL)
                           + blend * normal * std::sin(alpha));
    }
    return polar;
}

void check_physical_answers() {
    Body body({plate(full_circle_polar(), 10, {.n_panels = 20})});
    Settings settings = as_julia();
    settings.loops.loop = VSM_NEWTON;
    for (double alpha : {16.0, 20.0, 30.0}) {
        Wind wind = Wind::at(10, alpha * DEGREE);
        Numbers physical = fly(body, wind, as_julia()).circulation;
        Flown found = fly(body, wind, settings, physical);
        check(found.report.converged && PanelFlow(body, wind).residual(found.circulation)
                                            < 1e-5 + 1e-5 / largest(found.circulation),
              "Newton's method solves a wing whose polar goes round");
        Flown back = fly(body, wind, settings, times(-300, physical));
        check(back.report.converged && largest(back.circulation) < 1.3 * largest(physical),
              "from far off it finds back to a physical answer");
    }
    Polar strong = {{-PI, 0, PI}, {12, 12, 12}, {0, 0, 0}, {0, 0, 0}};
    Flown turned = fly(Body({plate(strong, 4, {.n_panels = 4})}), {{10, 0, 0}},
                       with_loop(as_julia(), VSM_ANDERSON, 1e-5));
    check(!turned.report.converged && !turned.report.physical,
          "a circulation that turns the inflow around does not count");
}

// ---- Artificial viscosity ----

/// The matrix I - mu L that the smoothed circulation takes to what the lift asks for: L has the
/// second differences along the span and vanishes at the tips (Li et al. 2026, Eq. 15), mu is
/// -0.035 area slope / width^2 where the lift falls (Eq. 16), once a panel is past stall.
Matrix smoothing(const PanelFlow &flow, const Numbers &alpha, double least, double most) {
    int n = flow.n;
    Matrix second = Matrix::Zero(n, n), matrix = Matrix::Identity(n, n);
    for (int k = 0; k < n; k++) {
        if (k > 0) second(k, k - 1) = k == n - 1 ? 4.0 / 3 : 1;
        if (k < n - 1) second(k, k + 1) = k == 0 ? 4.0 / 3 : 1;
        second(k, k) = k == 0 || k == n - 1 ? -4 : -2;
    }
    bool stalled = false;
    double area = 0;
    for (int k = 0; k < n; k++) {
        stalled = stalled || alpha[k] < least || alpha[k] > most;
        area += flow.chord[k] * flow.width[k];
    }
    for (int k = 0; stalled && k < n; k++) {
        const Polar &own = flow.polars[k];
        double step = 0.5 * DEGREE;
        double slope = (between(own.alpha, own.cl, alpha[k] + step)
                        - between(own.alpha, own.cl, alpha[k] - step)) / (2 * step);
        matrix.row(k) -= std::max(0.0, -0.035 * area * slope / (flow.width[k] * flow.width[k]))
                         * second.row(k);
    }
    return matrix;
}

/// What the library asks for at `alpha` with speeds from 9 to 11 m/s.
Numbers asked(const PanelFlow &flow, const Numbers &alpha, double viscosity) {
    Numbers speed = range(9, 11, flow.n - 1), found(flow.n);
    std::vector<vsm_polar> polars;
    for (const Polar &own : flow.polars)
        polars.push_back({int(own.alpha.size()), 0, own.alpha.data(), own.cl.data(),
                          own.cd.data(), own.cm.data(), 0});
    vsm_wing_flow given = {flow.induction.data(), flow.inflow.data(), flow.x.data(),
                           flow.z.data(), flow.chord.data(), flow.width.data(), polars.data(),
                           &viscosity};
    checked(vsm_target_circulation(flow.n, &given, alpha.data(), speed.data(), found.data()));
    return found;
}

void check_the_smoothing() {
    Wind wind = Wind::at(10, 18 * DEGREE);
    PanelFlow flow(falling_wing(12), wind);
    std::mt19937 random(7);
    std::uniform_real_distribution<double> any(-15 * DEGREE, 45 * DEGREE); // beyond the polar
    for (int sample = 0; sample < 3; sample++) {
        Numbers alpha(12);
        for (double &angle : alpha) angle = any(random);
        Matrix matrix = smoothing(flow, alpha, -10 * DEGREE, 10 * DEGREE);
        check((matrix - Matrix::Identity(12, 12)).norm() > 0, "the sample is past stall");
        Numbers plain = asked(flow, alpha, 0);
        Eigen::VectorXd dense = matrix.partialPivLu().solve(
            Eigen::Map<const Eigen::VectorXd>(plain.data(), 12));
        Numbers found = asked(flow, alpha, 0.035), expected(dense.data(), dense.data() + 12);
        bool holds = true;
        for (int k = 0; k < 12; k++)
            holds = holds && std::abs(found[k] - expected[k])
                                 <= 1e-12 + 1e-10 * std::abs(expected[k]);
        check(holds, "past stall the viscosity smooths the circulation along the span");
    }
    Numbers attached(12, 3 * DEGREE);
    check(asked(flow, attached, 0.035) == asked(flow, attached, 0),
          "attached circulation is not smoothed");
    Polar bump = Polar::inviscid(range(-10 * DEGREE, 30 * DEGREE, 40));
    bump.cl[15] += 0.2;
    PanelFlow behind(Body({plate(bump, 8, {.n_panels = 8})}), wind);
    Numbers past(8, 8 * DEGREE);
    check(asked(behind, past, 0.035) == asked(behind, past, 0),
          "past a bump of the polar, where lift grows again, there is no smoothing either");
}

void check_viscosity_past_stall() {
    Body body = falling_wing(20);
    Wind attached = Wind::at(10, 5 * DEGREE), stalled = Wind::at(10, 18 * DEGREE);
    Flown plain = fly(body, attached), with = fly(body, attached, viscous());
    check(plain.report.converged && plain.circulation == with.circulation,
          "the viscosity changes nothing in attached flow");
    check(fly(body, stalled, viscous()).report.converged
              && sawtooth(fly(body, stalled, viscous()).circulation) < 0.05,
          "past stall it leaves a smooth circulation");
    Flown found = fly(body, stalled, viscous(newton()));
    Flown base = fly(body, stalled, viscous(relaxed(0)));
    check(found.report.converged && base.report.converged && sawtooth(found.circulation) < 0.05
              && agree(found.circulation, base.circulation, 2e-6),
          "both loops find the same smooth circulation");
    PanelFlow flow(body, stalled);
    auto [alpha, speed] = flow.at(found.circulation);
    Eigen::VectorXd left = smoothing(flow, alpha, -10 * DEGREE, 10 * DEGREE)
                           * Eigen::Map<const Eigen::VectorXd>(found.circulation.data(), 20);
    check(agree(Numbers(left.data(), left.data() + 20), flow.asked(alpha, speed), 1e-8),
          "it solves the equation of the smoothed circulation");
    Body wing = stalling_wing();
    Numbers rough = fly(wing, stalled, as_julia()).circulation;
    Flown smoothed = fly(wing, stalled, viscous(as_julia()));
    check(smoothed.report.converged && roughness(smoothed.circulation) < 0.1 * roughness(rough),
          "it takes nine tenths of a sawtooth away");
    check(fly(wing, attached, viscous(as_julia())).circulation
              == fly(wing, attached, as_julia()).circulation,
          "nor does it change an attached wing with an inflatable leading edge");
}

/// Case b of Li et al. 2026: a flat wing of the aspect ratio 10 whose lift falls by pi a radian,
/// its trailed vortices alone and speeds that the induced velocity does not change.
void check_the_unstable_case_of_li() {
    constexpr int N = 50;
    constexpr double CHORD = 2, WIDTH = 10 * CHORD / N, SPEED = 1, ANGLE = 5 * DEGREE;
    Numbers induction(3 * N * N), inflow, x, z, chord(N, CHORD), width(N, WIDTH);
    for (int k = 0; k < N; k++) {
        for (double number : {SPEED * std::cos(ANGLE), 0.0, SPEED * std::sin(ANGLE)})
            inflow.push_back(number);
        for (double number : {1.0, 0.0, 0.0}) x.push_back(number);
        for (double number : {0.0, 0.0, 1.0}) z.push_back(number);
        for (int i = 0; i < N; i++)
            induction[i + N * (k + 2 * N)] = 1 / (PI * WIDTH) / (4.0 * (i - k) * (i - k) - 1);
    }
    Polar falling = {{ANGLE - 2, ANGLE - 1, ANGLE + 1}, {0, 1 + PI, 1 - PI}, Numbers(3),
                     Numbers(3)};
    std::vector<vsm_polar> polars(N, {3, 0, falling.alpha.data(), falling.cl.data(),
                                      falling.cd.data(), falling.cm.data(), 0});
    double viscosity = 0;
    vsm_wing_flow flow = {induction.data(), inflow.data(), x.data(), z.data(), chord.data(),
                          width.data(), polars.data(), &viscosity};
    vsm_circulation_settings settings = loops(VSM_ONE_LOOP);
    settings.max_iterations = 20000, settings.damped = 0, settings.relaxation = 0.1;
    Numbers circulation(N), alpha(N), speed(N);
    vsm_circulation_report report;
    auto solve_from_rest = [&] {
        circulation.assign(N, 0);
        checked(vsm_solve_circulation(N, {0, 0}, &flow, &settings, circulation.data(),
                                      alpha.data(), speed.data(), &report));
    };
    solve_from_rest();
    check(!report.converged, "without viscosity the relaxed loop does not converge past stall");
    viscosity = 0.035, settings.relaxation = 0.5;
    solve_from_rest();
    check(report.converged && sawtooth(circulation) < 0.02,
          "with it, it converges to a smooth circulation at half the step");
}

// ---- How it went ----

void check_the_report() {
    Body body = straight_wing(), wing = stalling_wing();
    Wind wind = Wind::at(10, 5 * DEGREE);
    Settings settings = newton();
    settings.loops.newton_iterations = 0;
    Flown failed = fly(body, wind, settings);
    check(!failed.report.converged && failed.report.loop == VSM_NEWTON,
          "a loop out of iterations says so");
    settings.loops.falls_back = 1;
    Flown after = fly(body, wind, settings);
    check(after.report.converged && after.report.loop == VSM_RELAXED,
          "or the relaxed loop runs after it");
    settings = as_julia(), settings.loops.max_iterations = 1;
    Flown cut = fly(wing, {{10, 0, 0}}, settings);
    check(!cut.report.converged && cut.report.iterations == 1,
          "one iteration does not solve a wing");
    settings = as_julia();
    Wind onset = Wind::at(10, 15 * DEGREE); // of stall, where a small step gets nowhere
    Flown patient = fly(wing, onset, settings);
    check(patient.report.iterations == 1500 && !patient.report.stagnated,
          "a loop that gets nowhere goes on to its last iteration");
    settings.loops.patience = 50;
    Flown stopped = fly(wing, onset, settings);
    check(stopped.report.stagnated && !stopped.report.converged
              && stopped.report.iterations < patient.report.iterations,
          "unless it is to stop where the change no longer falls");
}

/// Sections with their polars on two grids of angles give the circulation of one grid.
void check_polars_on_other_angles() {
    std::vector<Section> one, two;
    for (int k = 0; k <= 8; k++) {
        double y = k - 4.0;
        Polar coarse = falling_polar();
        Polar fine = {range(-10 * DEGREE, 40 * DEGREE, 100), {}, {}, {}};
        for (double alpha : fine.alpha) {
            fine.cl.push_back(between(coarse.alpha, coarse.cl, alpha));
            fine.cd.push_back(0.01), fine.cm.push_back(0);
        }
        one.push_back({{0, y, 0}, {1, y, 0}, coarse});
        two.push_back({{0, y, 0}, {1, y, 0}, k % 2 ? fine : coarse});
    }
    Wind wind = Wind::at(10, 6 * DEGREE);
    Flown shared = fly(Body({Wing(one, {.n_panels = 8})}), wind, newton(1e-10));
    Flown mixed = fly(Body({Wing(two, {.n_panels = 8})}), wind, newton(1e-10));
    check(shared.report.converged && mixed.report.converged
              && agree(mixed.circulation, shared.circulation, 1e-6),
          "polars on different angles are solved as on the same ones");
}

} // namespace

int main() {
    return run({check_that_loops_agree, check_flows_and_settings, check_the_relaxation,
                check_the_residual, check_the_start, check_that_an_answer_is_kept,
                check_newton_past_stall, check_physical_answers, check_the_smoothing,
                check_viscosity_past_stall, check_the_unstable_case_of_li, check_the_report,
                check_polars_on_other_angles});
}
