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

/// The lift `table` of every panel at each of the `deflections` [rad] in turn.
MatrixXd over_deflections(const MatrixXd &table, const std::vector<double> &deflections) {
    MatrixXd all(N, deflections.size() * table.cols());
    for (size_t k = 0; k < deflections.size(); k++)
        all.middleCols(k * table.cols(), table.cols()) =
            table.array() * (1 + 0.2 * deflections[k]) + 2.5 * deflections[k];
    return all;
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

/// A wing in its flow as the C functions take it.
struct GivenToC {
    GivenToC(const WingFlow &flow, const Tabulated &polar, bool lifting_line, double viscosity)
        : arrays(11, MatrixXd(3, N)), induction(3 * N * N),
          polars(N, {int(polar.alpha.size()), 0, polar.alpha.data(), polar.cl.data(),
                     polar.cd.data(), polar.cm.data()}),
          viscosity(viscosity) {
        double **places[] = {&panels.x, &panels.y, &panels.z, &panels.chord, &panels.width,
                             &panels.aero_centre, &panels.control_point, &panels.bound_1,
                             &panels.bound_2, &panels.te_1, &panels.te_2};
        for (int k = 0; k < 11; k++) *places[k] = arrays[k].data();
        int failed = vsm_make_panels(N, {}, flow.le.data(), flow.te.data(), 0.25, 0.75, &panels);
        failed |= vsm_induction(lifting_line ? VSM_WITHOUT_BOUND : VSM_WITHOUT_OWN_2D, N, N, {},
                                lifting_line ? panels.aero_centre : panels.control_point,
                                &panels, flow.inflow.data(), &core, induction.data());
        if (failed) throw std::runtime_error(vsm_last_error());
        wing = {induction.data(), flow.inflow.data(), panels.x, panels.z, panels.chord,
                panels.width, polars.data(), viscosity > 0 ? &this->viscosity : nullptr};
    }
    GivenToC(const GivenToC &) = delete;

    /// How a solve from no circulation with `settings` went, and the `circulation` it found.
    vsm_circulation_report solve(const vsm_circulation_settings &settings,
                                 VectorXd &circulation) const {
        vsm_circulation_report report;
        VectorXd alpha(N), speed(N);
        circulation = VectorXd::Zero(N);
        if (vsm_solve_circulation(N, {}, &wing, &settings, circulation.data(), alpha.data(),
                                  speed.data(), &report))
            throw std::runtime_error(vsm_last_error());
        return report;
    }

    std::vector<MatrixXd> arrays;
    vsm_panels panels;
    std::vector<double> induction;
    std::vector<vsm_polar> polars;
    double viscosity, core = 0.05;
    vsm_wing_flow wing;
};

vsm_circulation_settings settings_as(int sequence) {
    vsm_circulation_settings settings;
    vsm_default_circulation_settings(sequence, &settings);
    return settings;
}

/// The circulation that the C functions find, with a `centre_velocity` to fill what it induces
/// at the aerodynamic centres, the bound vortex curved as it is, and with a `leg_force` to fill
/// the force on the legs to the trailing edge in air of the density 1.
VectorXd by_the_c_functions(const WingFlow &flow, const Tabulated &polar,
                            bool lifting_line = false, double viscosity = 0,
                            MatrixXd *centre_velocity = nullptr,
                            MatrixXd *leg_force = nullptr, MatrixXd *induced = nullptr) {
    GivenToC given(flow, polar, lifting_line, viscosity);
    const vsm_panels &panels = given.panels;
    std::vector<double> &induction = given.induction;
    double core = given.core;
    vsm_circulation_settings settings = settings_as(VSM_ONE_LOOP);
    settings.loop = VSM_NEWTON;
    settings.tolerance = 1e-13;
    VectorXd circulation;
    if (!given.solve(settings, circulation).converged)
        throw std::runtime_error("the circulation did not converge");
    int failed = 0;
    if (induced) {
        *induced = MatrixXd::Zero(3, N);
        if (vsm_add_induced(N, N, {}, induction.data(), circulation.data(), induced->data()))
            throw std::runtime_error(vsm_last_error());
    }
    if (centre_velocity) {
        std::vector<double> curved(3 * N * N);
        failed = vsm_induction(VSM_WITHOUT_BOUND, N, N, {}, panels.aero_centre, &panels,
                               flow.inflow.data(), &core, induction.data());
        failed |= vsm_curved_bound_induction(N, {}, &panels, flow.inflow.data(), 0.25, &core,
                                             0, nullptr, nullptr, curved.data());
        *centre_velocity = MatrixXd::Zero(3, N);
        for (const std::vector<double> *part : {&induction, &curved})
            failed |= vsm_add_induced(N, N, {}, part->data(), circulation.data(),
                                      centre_velocity->data());
        if (failed) throw std::runtime_error(vsm_last_error());
    }
    if (leg_force) {
        MatrixXd leg(3, N + 1), point(3, N + 1), induced = MatrixXd::Zero(3, N + 1);
        std::vector<double> at_legs(3 * N * (N + 1));
        const double along = lifting_line ? 0 : 2.0 / 3, rho = 1;
        *leg_force = MatrixXd(3, N + 1);
        failed = vsm_legs(N, {}, &panels, along, leg.data(), point.data());
        failed |= vsm_induction(VSM_WHOLE, N + 1, N, {}, point.data(), &panels,
                                flow.inflow.data(), &core, at_legs.data());
        failed |= vsm_add_induced(N + 1, N, {}, at_legs.data(), circulation.data(),
                                  induced.data());
        failed |= vsm_leg_forces(N, {}, leg.data(), flow.inflow.data(), induced.data(),
                                 circulation.data(), &rho, leg_force->data());
        if (failed) throw std::runtime_error(vsm_last_error());
    }
    return circulation;
}

VectorXd solved(VortexWing &wing, const WingFlow &flow, const LiftSampler &sample = {}) {
    wing.solve(flow, sample);
    MatrixXd velocity = wing.induced_velocity(), weights = wing.chord_weights();
    VectorXd all(10 * N + 3);
    all << velocity.reshaped(), weights.reshaped(), wing.induced_gap().reshaped(),
        wing.leg_force().reshaped();
    return all;
}

int failures = 0;

void expect_below(const std::string &what, double found, double limit) {
    if (found < limit) return;
    std::cerr << what << ": " << found << " is not below " << limit << "\n";
    failures++;
}

void expect(const std::string &what, bool holds) {
    if (holds) return;
    std::cerr << what << " does not hold\n";
    failures++;
}

/// The circulation of a wing with the `lift` in the `flow`, solved as the `settings` say.
VectorXd circulation_by(const VortexSettings &settings, const LiftTable &lift,
                        const WingFlow &flow) {
    VortexWing wing(std::make_shared<const VortexPlan>(lift, settings));
    wing.solve(flow);
    return wing.circulation;
}

/// Why a solve as the `settings` say fails, or nothing where it does not.
std::string failure_of(const VortexSettings &settings, const LiftTable &lift,
                       const WingFlow &flow) {
    try {
        circulation_by(settings, lift, flow);
    } catch (const std::runtime_error &failure) {
        return failure.what();
    }
    return "";
}

/// The key of the entry that the reader of the solver's settings refuses in a `block`.
std::string refused_in(const std::map<std::string, std::string> &block) {
    try {
        solver_settings(block);
    } catch (const RefusedSetting &refused) {
        return refused.key;
    }
    return "";
}

void check_the_loops(const VortexSettings &settings, const LiftTable &lift, const WingFlow &flow,
                     const VectorXd &expected) {
    auto gap_with = [&](const VortexSettings &changed) {
        return (circulation_by(changed, lift, flow) - expected).cwiseAbs().maxCoeff();
    };
    VortexSettings stable = settings, hasty = settings, stuck = settings, impatient = settings;
    stable.relaxation = 0;
    expect_below("circulation at the stable relaxation", gap_with(stable), 1e-10);
    hasty.relaxation = 1.9;
    hasty.max_iterations = 20000;
    expect_below("circulation of a loop run again with less relaxation", gap_with(hasty), 1e-10);
    stuck.loop = VSM_NEWTON;
    stuck.newton_iterations = 1;
    expect_below("circulation of the relaxed loop after Newton's method", gap_with(stuck), 1e-10);
    stuck.newton_falls_back = false;
    expect("Newton's method fails alone", !failure_of(stuck, lift, flow).empty());
    impatient.relaxation = 1e-7;
    impatient.max_iterations = 1000;
    expect("a slow loop runs out of iterations",
           failure_of(impatient, lift, flow).ends_with(" in 1000 iterations"));
    impatient.patience = 4;
    impatient.improvement = 0.5;
    std::string stagnated = failure_of(impatient, lift, flow);
    expect("a loop that no longer improves stops early",
           stagnated.starts_with("the circulation did not converge")
               && !stagnated.ends_with(" in 1000 iterations"));

    // VortexStepMethod.jl 6.3.1: a relaxation of their own for the loops that are not relaxed
    for (int loop : {VSM_ANDERSON, VSM_NEWTON}) {
        VortexSettings alone = hasty;
        alone.loop = loop;
        alone.anderson_falls_back = alone.newton_falls_back = false;
        expect_below("circulation of loop " + std::to_string(loop)
                         + " beside a relaxation too large for the relaxed one",
                     gap_with(alone), 1e-10);
    }
    VortexSettings short_of = settings;
    short_of.loop = VSM_NEWTON;
    short_of.newton_falls_back = false;
    short_of.atol = 0;
    int enough = 1;
    while (short_of.newton_iterations = enough, !failure_of(short_of, lift, flow).empty())
        enough++;
    short_of.newton_iterations = enough - 1;
    expect("Newton's method fails an iteration short of the relative tolerance",
           !failure_of(short_of, lift, flow).empty());
    short_of.atol = VortexSettings{}.atol;
    expect_below("circulation that Newton's method stops at by its absolute tolerance",
                 gap_with(short_of), short_of.atol);
}

/// What `vsm_solve_circulation` does after its first loop, by the settings that the two
/// packages before this one differ in.
void check_the_sequence_of_the_c_function(const Tabulated &polar) {
    const WingFlow flow = curved_wing_in(0.12);
    const GivenToC given(flow, polar, false, 0);
    VectorXd expected, found;
    vsm_circulation_settings exact = settings_as(VSM_ONE_LOOP);
    exact.loop = VSM_NEWTON;
    exact.tolerance = 1e-13;
    expect("Newton's method alone converges", given.solve(exact, expected).converged);
    auto gap = [&] { return (found - expected).cwiseAbs().maxCoeff(); };

    for (int sequence : {VSM_AS_PYTHON, VSM_AS_JULIA}) {
        std::string as = sequence == VSM_AS_PYTHON ? " as Python" : " as Julia";
        vsm_circulation_settings hasty = settings_as(sequence);
        hasty.tolerance = 1e-12;
        hasty.max_iterations = hasty.anderson_iterations = 20000;
        hasty.relaxation = 1.9;
        vsm_circulation_report report = given.solve(hasty, found);
        expect("a relaxed loop that fails runs again" + as,
               report.converged && report.retried && report.relaxation < 0.95);
        expect_below("circulation of the loop run again" + as, gap(), 1e-9);

        hasty.loop = VSM_ANDERSON;
        report = given.solve(hasty, found);
        if (sequence == VSM_AS_JULIA)
            expect("the accelerated loop has a relaxation of its own as Julia",
                   report.converged && report.loop == VSM_ANDERSON && report.relaxation == 0.03);
        else
            expect("the accelerated loop takes the relaxed one's relaxation as Python",
                   report.loop == VSM_ANDERSON && report.relaxation == 1.9);

        vsm_circulation_settings stuck = settings_as(sequence);
        stuck.loop = VSM_NEWTON;
        stuck.tolerance = 1e-12;
        stuck.newton_iterations = 1;
        stuck.max_iterations = 20000;
        report = given.solve(stuck, found);
        expect("Newton's method fails alone" + as, !report.converged && report.loop == VSM_NEWTON);
        stuck.falls_back = 1;
        report = given.solve(stuck, found);
        expect("the relaxed loop follows Newton's method" + as,
               report.converged && report.loop == VSM_RELAXED);
        expect_below("circulation of the relaxed loop after Newton's method" + as, gap(), 1e-9);
    }

    vsm_circulation_settings slow = settings_as(VSM_AS_JULIA);
    slow.relaxation = 1e-3;
    slow.max_iterations = 50;
    expect("a loop that fails at a relaxation of 0.001 is not run again as Julia",
           !given.solve(slow, found).retried);
    slow.retried_above = settings_as(VSM_AS_PYTHON).retried_above;
    expect("and is as Python", given.solve(slow, found).retried);
    vsm_circulation_settings alone = settings_as(VSM_ONE_LOOP);
    alone.relaxation = 1.9;
    expect("one loop alone is not run again",
           !given.solve(alone, found).converged && !given.solve(alone, found).retried);

    WingFlow lull = flow;
    lull.inflow.col(N / 2) *= 0.02;
    const GivenToC induced_more(lull, polar, false, 0);
    for (int sequence : {VSM_AS_PYTHON, VSM_AS_JULIA}) {
        vsm_circulation_settings settings = settings_as(sequence);
        settings.loop = VSM_NEWTON;
        vsm_circulation_report report = induced_more.solve(settings, found);
        bool counts = sequence == VSM_AS_PYTHON;
        expect("a root where a panel induces more than its inflow counts as Python, not as Julia",
               report.converged == counts && report.physical == counts);
    }
}

/// A straight wing whose sections lift so much whatever their angle that its circulation
/// would induce more than the inflow: no wing carries it.
/// A panel in a lull between panels in the wind is induced more than its own inflow: the root
/// is there, as the C functions find it, and is not one to fly by.
void check_that_a_root_is_physical(const VortexSettings &settings, const Tabulated &polar) {
    LiftTable lift{polar.alpha, in_every_panel(polar.cl)};
    for (double lull : {0.5, 0.02}) {
        WingFlow flow = curved_wing_in(0.12);
        flow.inflow.col(N / 2) *= lull;
        MatrixXd induced;
        VectorXd expected = by_the_c_functions(flow, polar, false, 0, nullptr, nullptr, &induced);
        bool is_physical =
            (induced.colwise().norm().array() < flow.inflow.colwise().norm().array()).all();
        expect("a lull of " + std::to_string(lull) + " is physical or not as meant",
               is_physical == (lull == 0.5));
        for (int loop : {VSM_RELAXED, VSM_ANDERSON, VSM_NEWTON}) {
            VortexSettings by_loop = settings;
            by_loop.loop = loop;
            std::string name = "loop " + std::to_string(loop);
            if (is_physical)
                expect_below("circulation with a panel in a slight lull by " + name,
                             (circulation_by(by_loop, lift, flow) - expected).cwiseAbs().maxCoeff(),
                             1e-9);
            else
                expect("a panel induced more than its inflow is refused by " + name,
                       failure_of(by_loop, lift, flow).ends_with("more than the inflow it meets"));
        }
    }
}

void check_the_reader() {
    VortexSettings read = solver_settings(
        {{"aerodynamic_model_type", "LLT"}, {"solver_type", "NONLIN"}, {"max_iterations", "77"},
         {"rtol", "1e-7"}, {"tol_reference_error", "0.002"}, {"relaxation_factor", "null"},
         {"stagnation_patience", "9"}, {"stagnation_rtol", "0.1"}, {"anderson_depth", "3"},
         {"anderson_beta", "0.5"}, {"anderson_fallback_to_base", "true"},
         {"newton_max_iterations", "40"}, {"newton_pseudo_time_step", "0.2"},
         {"newton_fallback_to_base", "false"}, {"is_with_artificial_viscosity", "true"},
         {"artificial_viscosity_factor", "0.05"}, {"type_initial_gamma_distribution", "ELLIPTIC"},
         {"use_gamme_prev", "false"}, {"core_radius_fraction", "0.1"}, {"correct_aoa", "true"},
         {"density", "1.2"}, {"mu", "1.8e-5"}, {"n_panels", "12"},
         {"calc_only_f_and_gamma", "false"}, {"flow_curvature", "false"},
         {"is_with_viscous_drag_correction", "true"},
         {"is_with_attached_trailed_force", "true"}});
    expect("the reader takes every key of a solve",
           read.lifting_line && read.loop == VSM_NEWTON && read.max_iterations == 77
               && read.rtol == 1e-7 && read.smallest_circulation == 0.002 && read.relaxation == 0
               && read.patience == 9 && read.improvement == 0.1 && read.anderson_depth == 3
               && read.anderson_mixing == 0.5 && read.anderson_falls_back
               && read.newton_iterations == 40 && read.pseudo_time_step == 0.2
               && !read.newton_falls_back && read.viscosity == 0.05 && read.elliptic_start
               && !read.from_last && read.core_fraction == 0.1 && read.correct_aoa
               && read.leg_force && read.span_friction == 1.8e-5);
    VortexSettings plain = solver_settings(
        {{"artificial_viscosity_factor", "0.05"}, {"use_gamma_prev", "true"},
         {"use_gamme_prev", "false"}, {"relaxation_factor", "0.2"}});
    expect("a viscosity that is not switched on is none, and the alias of a key gives way",
           plain.viscosity == 0 && plain.from_last && plain.relaxation == 0.2);
    expect("the legs carry no force and the flow along the span no friction unless asked for",
           !plain.leg_force && plain.span_friction == 0
               && solver_settings({{"is_with_viscous_drag_correction", "true"}}).span_friction
                      == 1.81e-5);
    for (const char *key : {"calc_only_f_and_gamma", "flow_curvature"})
        expect(std::string(key) + " is refused when true", refused_in({{key, "true"}}) == key);
    for (auto [key, text] : {std::pair("k2", "0.1"), std::pair("artificial_damping", "false"),
                             std::pair("solver_type", "FAST"), std::pair("rtol", "small"),
                             std::pair("max_iterations", "1.5"), std::pair("gain", "1"),
                             std::pair("correct_aoa", "1")})
        expect(std::string(key) + ": " + text + " is refused", refused_in({{key, text}}) == key);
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

    MatrixXd table = in_every_panel(polar.cl);
    std::vector<double> deflections = {-0.2, 0.1, 0.4};
    VortexWing flapped(std::make_shared<const VortexPlan>(
        LiftTable{polar.alpha, over_deflections(table, deflections), deflections}, settings));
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

    std::vector<double> small = {-0.1, 0.0, 0.1};
    VortexWing flapped_past_stall(std::make_shared<const VortexPlan>(
        LiftTable{stalling.alpha, over_deflections(in_every_panel(stalling.cl), small), small},
        viscous));
    WingFlow steep_and_deflected = steep;
    steep_and_deflected.deflection = VectorXd::Zero(N);
    solved(flapped_past_stall, steep_and_deflected);
    expect_below("circulation past stall with artificial viscosity at no deflection",
                 (flapped_past_stall.circulation - smooth).cwiseAbs().maxCoeff(), 1e-9);
    steep_and_deflected.deflection = VectorXd::LinSpaced(N, -0.03, 0.04);
    check_derivatives("artificial viscosity past stall over the deflection", flapped_past_stall,
                      steep_and_deflected);

    check_the_loops(settings, plan->lift, flow, expected);
    check_that_a_root_is_physical(settings, polar);
    check_the_sequence_of_the_c_function(polar);
    check_the_reader();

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

    for (bool on_a_line : {false, true}) {
        VortexSettings with_legs = on_a_line ? on_the_line : settings;
        with_legs.leg_force = true;
        VortexWing loaded(std::make_shared<const VortexPlan>(plan->lift, with_legs));
        solved(loaded, flow);
        MatrixXd on_legs;
        by_the_c_functions(flow, polar, on_a_line, 0, nullptr, &on_legs);
        std::string name = on_a_line ? "force on the legs of a lifting line" : "force on the legs";
        expect_below(name, (loaded.leg_force() - on_legs).cwiseAbs().maxCoeff(),
                     1e-9 * on_legs.cwiseAbs().maxCoeff());
        expect_below("1 N less the " + name, 1 - on_legs.cwiseAbs().maxCoeff(), 0);
        check_derivatives("the " + name, loaded, flow);
    }
    expect_below("force on the legs of a wing that is not asked for it",
                 wing.leg_force().cwiseAbs().maxCoeff(), 1e-300);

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
