/// The V3 kite in flight, its aerodynamics in each mode, with unsteady effects and linearized.
#include "kites.hpp"

namespace {

const symawe_vortex_settings CIRCULATION = relaxed(0.01);

const V3 &v3() {
    static const V3 logged;
    return logged;
}

struct Point {
    sc::Numbers x, p;
};
Point at_step(const sc::Model &model, int step = 250) {
    return {v3().state(model, step), v3().parameters(model, step)};
}

/// A change of the state that moves all points at one velocity.
sc::Numbers moving_along(const sc::Model &model, unsigned seed) {
    sc::Numbers dx(model.n_states());
    MatrixXd vel = noise(3, 1, seed).replicate(1, model.shape("x.vel").count);
    set_part(model, dx, "x.vel", numbers(vel.reshaped()));
    return dx;
}

void check_held_forces() {
    MatrixXd rates[2], vel[2];
    int k = 0;
    for (const char *mode : {"AeroDirect", "ContinuousAero"}) {
        sc::Model model = v3_with(v3(), mode, {CIRCULATION});
        Point at = at_step(model);
        rates[k] = rate(model, at.x, at.p);
        model.run().abs_tol = model.run().rel_tol = 1e-9;
        model.start(at.x);
        vel[k++] = part_of(model, model.step(0.05, at.p), "x.vel");
    }
    check_close(rates[0], rates[1], 1e-9, 0,
                "held forces are those of the panels at the start of a step");
    double apart = (vel[0] - vel[1]).cwiseAbs().maxCoeff();
    check(1e-4 < apart && apart < 1, "and not over it: " + std::to_string(apart));
}

void check_a_held_force_in_the_turning_frame() {
    sc::Model model = v3_with(v3(), "direct");
    Point at = at_step(model);
    set_part(model, at.p, "p.wind_ground",
             numbers(2 * part_of(model, at.p, "p.wind_ground").reshaped()));
    Fields out = evaluate(model, at.x, at.p, {"p.held_force_le", "strut_force_le"});
    check_close(out["p.held_force_le"], out["strut_force_le"], 1e-7, 0,
                "a held force keeps its value in the turning frame of the wing");
}

void check_the_linearized_circulation() {
    for (const char *mode : {"continuous", "direct"}) {
        sc::Model model = v3_with(v3(), mode, {CIRCULATION});
        Point at = at_step(model);
        sc::Numbers dp(model.n_parameters());
        set_part(model, dp, "p.wind_ground", numbers(noise(3, 1, 2)));
        check_linearized(model, at.x, at.p, moving_along(model, 1), dp,
                         std::string("the rate linearized, aerodynamics ") + mode);
    }
}

void check_what_the_circulation_adds_to_the_derivatives() {
    sc::Model model(v3().system, {CIRCULATION}), held(v3().system);
    Point at = at_step(model);
    sc::Numbers turning = moving_along(model, 0);
    auto [by_state, by_parameters] = model.linearize(at.x, at.p);
    double step = 1e-6;
    VectorXd change = (rate(model, moved(at.x, turning, step), at.p)
                       - rate(model, moved(at.x, turning, -step), at.p)) / (2 * step);
    auto error = [&](const sc::SparseMatrix &slope) {
        return (matrix(slope) * vector(turning) - change).cwiseAbs().maxCoeff();
    };
    double own = error(by_state);
    check(own < 1e-5 * change.cwiseAbs().maxCoeff(),
          "the linearization carries the response of the circulation");
    check(error(held.linearize(at.x, at.p).first) > 100 * own,
          "which one of a held circulation lacks");
    for (const char *wake : {"p.induced_vel", "p.chord_weight"}) {
        sc::Shape shape = model.shape(wake);
        const std::vector<int> &start = by_parameters.column_start;
        check(shape.count > 0 && start[shape.first + shape.size * shape.count]
                                     == start[shape.first],
              std::string("a solved circulation does not hang on ") + wake);
    }
}

void check_the_wake_given_to_a_solved_circulation() {
    sc::Model model(v3().system, {relaxed(0.01, 1e-10)});
    sc::Numbers x = v3().state(model, 250);
    VectorXd without = rate(model, x, v3().parameters(model, 250, false));
    VectorXd with_wake = rate(model, x, v3().parameters(model, 250, true));
    check_close(without, with_wake, 0, 1e-7 * without.cwiseAbs().maxCoeff(),
                "the circulation of a model does not depend on the wake it is given");
}

void check_linearized_outputs() {
    sc::Model model = v3_with(v3(), "continuous", {CIRCULATION});
    std::vector<std::string> fields = {"acc", "turn_acc", "tension", "aero_force_b"};
    Point at = at_step(model);
    double step = 1e-3;
    sc::Numbers dx = moving_along(model, 1);
    Fields ahead = evaluate(model, moved(at.x, dx, step), at.p, fields);
    Fields behind = evaluate(model, moved(at.x, dx, -step), at.p, fields);
    VectorXd found = matrix(model.linearize(at.x, at.p, fields).first) * vector(dx);
    Eigen::Index first = 0;
    for (const std::string &field : fields) {
        Eigen::Index size = ahead[field].size();
        if (first + size > found.size()) return check(false, "an output is linearized in part");
        check_slope(found.segment(first, size), ahead[field].reshaped(), behind[field].reshaped(),
                    step, 1e-5, "the circulation follows in the linearized " + field);
        first += size;
    }
    check(first == found.size(), "the outputs linearized are those named");
}

void check_a_wing_without_aerodynamics() {
    sc::Model model = v3_with(v3(), "none");
    std::vector<std::string> fields = model.fields();
    check(std::find(fields.begin(), fields.end(), "alpha") == fields.end(),
          "a wing without aerodynamics has no angle of attack");
    Point at = at_step(model);
    check(evaluate(model, at.x, at.p, {"aero_force_b"})["aero_force_b"].isZero(0),
          "and no load");
}

void check_a_calm() {
    sc::Model model = v3_with(v3(), "direct", {CIRCULATION});
    Point at = at_step(model);
    set_part(model, at.x, "x.vel", {0});
    set_part(model, at.p, "p.wind_ground", {0});
    check(evaluate(model, at.x, at.p, {"p.held_force_te"})["p.held_force_te"].isZero(0),
          "a wing that holds its forces has none in a calm");
}

void check_an_unknown_mode() {
    check_refused([] { v3_with(v3(), "AeroMagic", {CIRCULATION}); }, "is AeroMagic, none of",
                  "an aero mode that the library does not have");
}

/// Half the change in angle at once, and the rest as 1 - sum A_i exp(-b_i s) builds up over s half
/// chords of travel.
void check_the_lag_of_wagner() {
    sc::Model model = v3_with(v3(), "continuous", {}, {{"unsteady", {{"wagner", true}}}});
    const Eigen::Array2d gains(0.165, 0.335), decay(0.0455, 0.3);
    auto [x, p] = at_step(model);
    std::vector<std::string> fields = {"steady_lag", "wake_deficiency", "alpha",
                                       "effective_alpha", "mean_inflow"};
    Fields before = evaluate(model, x, p, fields);
    set_part(model, x, "x.wake_lag", numbers(before["steady_lag"].reshaped()));
    Fields steady = evaluate(model, x, p, fields);
    check(steady["wake_deficiency"].cwiseAbs().maxCoeff() <= 1e-12, "a steady wing lacks nothing");
    check_close(steady["effective_alpha"], steady["alpha"], 1e-7, 0, "of its angle of attack");

    model.part(p, "p.wind_ground")[2] += 1;
    Fields after = evaluate(model, x, p, fields);
    Eigen::Array2d alpha = after["steady_lag"].reshaped().array() * decay;
    Eigen::Array2d step = alpha - before["steady_lag"].reshaped().array() * decay;
    check(std::abs(step[0]) > 0.01, "a gust changes the angle of attack");
    check_close(after["wake_deficiency"].value(), 0.5 * step[0], 1e-9, 0,
                "half of the change in angle lifts at once");

    // with the wing's motion held, the two lags relax at the rates of the indicial function
    double half_chords = 2 * after["mean_inflow"].norm() / *model.part(p, "p.mean_chord");
    VectorXd lag_rate = part_of(model, numbers(rate(model, x, p)), "x.wake_lag").reshaped();
    check_close(lag_rate, VectorXd(half_chords * step), 1e-9, 0, "the lags relax");
    Eigen::Array2d left = (-decay * 7).exp(); // after 7 half chords
    set_part(model, x, "x.wake_lag", numbers(VectorXd((alpha - step * left) / decay)));
    double lacking = evaluate(model, x, p, {"wake_deficiency"})["wake_deficiency"].value();
    check_close(lacking, step[0] * (gains * left).sum(), 1e-6, 1e-12,
                "the rest builds up by the function of Wagner");
}

/// rho pi c^2/4 per metre of span, c across the span, three quarters of it at the leading edges.
void check_the_air_carried_along() {
    sc::Model plain = v3_with(v3(), "continuous");
    sc::Model model = v3_with(v3(), "continuous", {}, {{"unsteady", {{"apparent_mass", 0.5}}}});
    Fields out = evaluate(model, state(model), parameters(model), {"le_b", "te_b", "panel_rho"});
    MatrixXd quarter = 0.75 * out["le_b"] + 0.25 * out["te_b"], chord = out["te_b"] - out["le_b"];
    double air = 0;
    for (int k = 0; k + 1 < quarter.cols(); k++) {
        Vector3d span = quarter.col(k + 1) - quarter.col(k), along = span.normalized();
        double chords = 0;
        for (int side : {k, k + 1})
            chords += (chord.col(side) - chord.col(side).dot(along) * along).norm();
        air += out["panel_rho"](k) * PI * std::pow(chords / 4, 2) * span.norm();
    }
    VectorXd added = (part_of(model, parameters(model), "p.apparent_mass")
                      - part_of(plain, parameters(plain), "p.apparent_mass")).reshaped();
    check_close(added.sum(), 0.5 * air, 1e-3, 0,
                "a wing carries along the air of a flat plate");
    double leading = 0;
    for (const Json &point : v3().conditions["mesh"]["strut_le"])
        leading += added[point.is_string()
                             ? column_of(plain, "p.apparent_mass", point.get<std::string>())
                             : point.get<int>()];
    check_close(leading, 0.75 * 0.5 * air, 1e-3, 0, "three quarters of it at the leading edges");
}

/// Thin airfoil theory: a quarter-chord moment coefficient of -pi/4 q c/(2 V).
void check_the_curved_flow_of_a_pitching_wing() {
    sc::Model plain = v3_with(v3(), "continuous");
    sc::Model curved = v3_with(v3(), "continuous", {}, {{"unsteady", {{"flow_curvature", true}}}});
    auto [x, p] = at_step(plain);
    double pitch = 0.4;
    Fields out = evaluate(plain, x, p, {"axes", "wing_pos"});
    Vector3d span = out["axes"].reshaped().segment(3, 3), at = out["wing_pos"].reshaped();
    MatrixXd vel = part_of(plain, x, "x.vel"), pos = part_of(plain, x, "x.pos");
    for (int k = 0; k < vel.cols(); k++)
        vel.col(k) += pitch * span.cross(Vector3d(pos.col(k) - at));
    set_part(plain, x, "x.vel", numbers(vel.reshaped()));
    double without = evaluate(plain, x, p, {"aero_moment_b"})["aero_moment_b"](1, 0);
    double with_curvature = evaluate(curved, x, p, {"aero_moment_b"})["aero_moment_b"](1, 0);
    check((with_curvature - without) * pitch < 0,
          "the curved flow of a pitching wing resists its pitching");
}

} // namespace

int main() {
    return run({check_held_forces, check_a_held_force_in_the_turning_frame,
                check_the_linearized_circulation,
                check_what_the_circulation_adds_to_the_derivatives,
                check_the_wake_given_to_a_solved_circulation, check_linearized_outputs,
                check_a_wing_without_aerodynamics, check_a_calm, check_an_unknown_mode,
                check_the_lag_of_wagner, check_the_air_carried_along,
                check_the_curved_flow_of_a_pitching_wing});
}
