/// The wing a model flies, by a table, by one over the deflection too and by samples of its own:
/// its circulation against that of the C functions, and its derivatives against differences of its
/// values.
#include <cmath>
#include <iostream>

#include "vortex_step_method.h"
#include "vortex_wing.hpp"

using namespace vsm;

namespace {

constexpr int N = 12;

MatrixXd in_every_panel(const std::vector<double> &coefficients) {
    return Eigen::Map<const Eigen::RowVectorXd>(coefficients.data(), coefficients.size())
        .replicate(N, 1);
}

struct Tabulated {
    std::vector<double> alpha, cl, cd, cm;

    /// Lift that falls past `stall` [rad].
    explicit Tabulated(double stall = INFINITY) {
        for (int k = -20; k <= 20; k++) {
            alpha.push_back(0.05 * k);
            double past = std::max(std::fabs(alpha.back()) - stall, 0.0);
            cl.push_back(2 * M_PI * std::sin(alpha.back()) * (1 - 2.5 * past));
            cd.push_back(0.01 + alpha.back() * alpha.back());
            cm.push_back(-0.1 * alpha.back());
        }
    }
};

WingFlow curved_wing_in(double incidence) {
    WingFlow flow{Matrix3Xd(3, N + 1), Matrix3Xd(3, N + 1), Matrix3Xd(3, N)};
    for (int k = 0; k <= N; k++) {
        double y = 4 - 8.0 * k / N, z = -0.08 * y * y;
        flow.le.col(k) << 0.03 * y * y, y, z;
        flow.te.col(k) << 1 + 0.02 * y, y, z - 0.03;
    }
    for (int k = 0; k < N; k++)
        flow.inflow.col(k) << 10 * std::cos(incidence), 0.6 + 0.01 * k, 10 * std::sin(incidence);
    return flow;
}

/// The circulation that the C functions find, and with a `centre_velocity` to fill what it
/// induces at the aerodynamic centres, the bound vortex curved as it is.
VectorXd by_the_c_functions(const WingFlow &flow, const Tabulated &polar,
                            bool lifting_line = false, double viscosity = 0,
                            MatrixXd *centre_velocity = nullptr) {
    std::vector<MatrixXd> arrays(11, MatrixXd(3, N));
    vsm_panels panels;
    double **places[] = {&panels.x, &panels.y, &panels.z, &panels.chord, &panels.width,
                         &panels.aero_centre, &panels.control_point, &panels.bound_1,
                         &panels.bound_2, &panels.te_1, &panels.te_2};
    for (int k = 0; k < 11; k++) *places[k] = arrays[k].data();
    std::vector<double> induction(3 * N * N);
    std::vector<vsm_polar> polars(N, {int(polar.alpha.size()), 0, polar.alpha.data(),
                                      polar.cl.data(), polar.cd.data(), polar.cm.data()});
    vsm_circulation_settings settings;
    vsm_default_circulation_settings(&settings);
    settings.loop = VSM_NEWTON;
    settings.tolerance = 1e-13;
    vsm_circulation_report report;
    double core = 0.05;
    VectorXd circulation = VectorXd::Zero(N), alpha(N), speed(N);
    int failed = vsm_make_panels(N, {}, flow.le.data(), flow.te.data(), 0.25, 0.75, &panels);
    failed |= vsm_induction(lifting_line ? VSM_WITHOUT_BOUND : VSM_WITHOUT_OWN_2D, N, N, {},
                            lifting_line ? panels.aero_centre : panels.control_point, &panels,
                            flow.inflow.data(), &core, induction.data());
    vsm_wing_flow given{induction.data(), flow.inflow.data(), panels.x, panels.z, panels.chord,
                        panels.width, polars.data(), viscosity > 0 ? &viscosity : nullptr};
    failed |= vsm_solve_circulation(N, {}, &given, &settings, circulation.data(), alpha.data(),
                                    speed.data(), &report);
    if (failed) throw std::runtime_error(vsm_last_error());
    if (!report.converged) throw std::runtime_error("the circulation did not converge");
    if (centre_velocity) {
        std::vector<double> curved(3 * N * N);
        failed = vsm_induction(VSM_WITHOUT_BOUND, N, N, {}, panels.aero_centre, &panels,
                               flow.inflow.data(), &core, induction.data());
        failed |= vsm_curved_bound_induction(N, {}, &panels, flow.inflow.data(), 0.25, &core,
                                             curved.data());
        *centre_velocity = MatrixXd::Zero(3, N);
        for (const std::vector<double> *part : {&induction, &curved})
            failed |= vsm_add_induced(N, N, {}, part->data(), circulation.data(),
                                      centre_velocity->data());
        if (failed) throw std::runtime_error(vsm_last_error());
    }
    return circulation;
}

VectorXd solved(VortexWing &wing, const WingFlow &flow, const LiftSampler &sample = {}) {
    wing.solve(flow, sample);
    MatrixXd velocity = wing.induced_velocity(), weights = wing.chord_weights();
    VectorXd all(7 * N);
    all << velocity.reshaped(), weights.reshaped(), wing.induced_gap().reshaped();
    return all;
}

int failures = 0;

void expect_below(const std::string &what, double found, double limit) {
    if (found < limit) return;
    std::cerr << what << ": " << found << " is not below " << limit << "\n";
    failures++;
}

void check_derivatives(const std::string &name, VortexWing &wing, WingFlow flow,
                       const LiftSampler &sample = {}) {
    solved(wing, flow, sample);
    MatrixXd sensitivity = wing.sensitivity();
    const double step = 1e-5;
    int column = 0;
    auto check = [&](double &number) {
        double before = number;
        number = before + step;
        VectorXd up = solved(wing, flow, sample);
        number = before - step;
        VectorXd difference = (up - solved(wing, flow, sample)) / (2 * step);
        number = before;
        expect_below(name + ", derivative to number " + std::to_string(column),
                     (sensitivity.col(column) - difference).cwiseAbs().maxCoeff(),
                     1e-6 * std::max(1.0, difference.cwiseAbs().maxCoeff()));
        column++;
    };
    for (Matrix3Xd *part : {&flow.le, &flow.te, &flow.inflow})
        for (double &number : part->reshaped()) check(number);
    for (double &number : flow.deflection) check(number);
    expect_below(name + ", columns left", sensitivity.cols() - column, 1);
}

} // namespace

int main() {
    Tabulated polar;
    VortexSettings settings{.relaxation = 0.1, .rtol = 1e-14, .max_iterations = 100000};
    auto plan = std::make_shared<const VortexPlan>(
        LiftTable{polar.alpha, in_every_panel(polar.cl)}, settings);
    VortexWing wing(plan);
    WingFlow flow = curved_wing_in(0.12);
    solved(wing, flow);
    VectorXd expected = by_the_c_functions(flow, polar);
    expect_below("circulation", (wing.circulation - expected).cwiseAbs().maxCoeff(), 1e-10);

    check_derivatives("a table", wing, flow);

    MatrixXd table = in_every_panel(polar.cl), over_deflections(N, 3 * table.cols());
    std::vector<double> deflections = {-0.2, 0.1, 0.4};
    for (int k = 0; k < 3; k++)
        over_deflections.middleCols(k * table.cols(), table.cols()) =
            table.array() * (1 + 0.2 * deflections[k]) + 2.5 * deflections[k];
    VortexWing flapped(std::make_shared<const VortexPlan>(
        LiftTable{polar.alpha, over_deflections, deflections}, settings));
    WingFlow deflected = flow;
    deflected.deflection = VectorXd::Zero(N);
    solved(flapped, deflected);
    expect_below("circulation at no deflection",
                 (flapped.circulation - expected).cwiseAbs().maxCoeff(), 1e-10);
    deflected.deflection = VectorXd::LinSpaced(N, -0.15, 0.33);
    check_derivatives("a table over the deflection", flapped, deflected);

    LiftSampler sample = [&](const VectorXd &) -> SampledLift {
        return {Eigen::Map<const VectorXd>(polar.alpha.data(), polar.alpha.size())
                    .replicate(1, N),
                table.transpose()};
    };
    VortexWing sampling(
        std::make_shared<const VortexPlan>(LiftTable{{}, MatrixXd(N, 0)}, settings));
    solved(sampling, flow, sample);
    expect_below("circulation by samples",
                 (sampling.circulation - expected).cwiseAbs().maxCoeff(), 1e-10);
    check_derivatives("samples", sampling, flow, sample);

    VortexSettings on_the_line = settings;
    on_the_line.lifting_line = true;
    VortexWing line(std::make_shared<const VortexPlan>(plan->lift, on_the_line));
    solved(line, flow);
    expect_below("circulation of a lifting line",
                 (line.circulation - by_the_c_functions(flow, polar, true)).cwiseAbs().maxCoeff(),
                 1e-10);
    check_derivatives("a lifting line", line, flow);

    for (int loop : {VSM_ANDERSON, VSM_NEWTON}) {
        VortexSettings other = settings;
        other.loop = loop;
        VortexWing looped(std::make_shared<const VortexPlan>(plan->lift, other));
        solved(looped, flow);
        expect_below("circulation by loop " + std::to_string(loop),
                     (looped.circulation - expected).cwiseAbs().maxCoeff(), 1e-10);
    }

    Tabulated stalling(0.2);
    WingFlow steep = curved_wing_in(0.3);
    VortexSettings viscous = settings;
    viscous.loop = VSM_NEWTON;
    viscous.viscosity = 0.035;
    auto smoothed_plan = std::make_shared<const VortexPlan>(
        LiftTable{stalling.alpha, in_every_panel(stalling.cl)}, viscous);
    VortexWing smoothed(smoothed_plan);
    solved(smoothed, steep);
    VectorXd rough = by_the_c_functions(steep, stalling);
    VectorXd smooth = by_the_c_functions(steep, stalling, false, viscous.viscosity);
    expect_below("circulation past stall with artificial viscosity",
                 (smoothed.circulation - smooth).cwiseAbs().maxCoeff(), 1e-9);
    expect_below("0.01 less the change of a stalled circulation by the artificial viscosity",
                 0.01 - (smooth - rough).cwiseAbs().maxCoeff(), 0);
    check_derivatives("artificial viscosity past stall", smoothed, steep);
    VortexWing attached(smoothed_plan);
    solved(attached, flow);
    expect_below("circulation before stall with artificial viscosity",
                 (attached.circulation - by_the_c_functions(flow, stalling)).cwiseAbs().maxCoeff(),
                 1e-10);

    VortexSettings at_the_centres = settings;
    at_the_centres.correct_aoa = true;
    VortexWing corrected(std::make_shared<const VortexPlan>(plan->lift, at_the_centres));
    solved(corrected, flow);
    MatrixXd at_centres;
    by_the_c_functions(flow, polar, false, 0, &at_centres);
    MatrixXd found = corrected.induced_velocity() + corrected.induced_gap();
    expect_below("velocity induced at the aerodynamic centres",
                 (found - at_centres).cwiseAbs().maxCoeff(), 1e-9);
    expect_below("0.05 m/s less the gap from the control points to the aerodynamic centres",
                 0.05 - corrected.induced_gap().cwiseAbs().maxCoeff(), 0);
    expect_below("gap of a wing that is not corrected",
                 wing.induced_gap().cwiseAbs().maxCoeff(), 1e-300);
    check_derivatives("the flow at the aerodynamic centres", corrected, flow);

    VortexSettings from_an_ellipse{.relaxation = 1e-9, .rtol = 1e9, .elliptic_start = true};
    VortexWing started(std::make_shared<const VortexPlan>(plan->lift, from_an_ellipse));
    WingFlow straight = flow;
    for (int k = 0; k <= N; k++) {
        straight.le.col(k) << 0, 4 - 8.0 * k / N, 0;
        straight.te.col(k) << 1, 4 - 8.0 * k / N, 0;
    }
    started.solve(straight);
    for (int k = 0; k < N; k++) {
        double place = (k + 0.5) / N - 0.5;
        expect_below("the elliptic circulation a solve starts from, panel " + std::to_string(k),
                     std::fabs(started.circulation[k] - std::sqrt(1 - 4 * place * place)), 1e-6);
    }

    VortexWing hurried(std::make_shared<const VortexPlan>(plan->lift,
                                                          VortexSettings{.max_iterations = 2}));
    try {
        hurried.solve(flow);
        expect_below("iterations of a wing that runs out of them", 3, 3);
    } catch (const std::runtime_error &) {
    }
    return failures != 0;
}
