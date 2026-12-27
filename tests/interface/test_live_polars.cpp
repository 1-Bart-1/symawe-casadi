/// Wings on the polars that NeuralFoil gives their sections as they bend in flight.
#include <set>

#include "sections.hpp"

namespace {

constexpr double DEGREE = PI / 180;
/// The angles [deg], off the one it is solved for, that a polar is sampled at by default.
const VectorXd OFFSETS = VectorXd::LinSpaced(9, -12, 12);
/// How far [chords] the points of each rib are moved off its chord.
const Eigen::Vector4d BENT(0, 0.03, 0.02, 0);
const std::vector<std::string> PLACES = {"0", "1", "2", "te"};

/// A wing of NACA 0012 sections flown by the pressure on them.
sc::System wing_of(Json mesh = ribbed_mesh(), const char *mode = "pressure") {
    Contour contour = {(0.5 * (1 + around(120).array().cos())).matrix(), MatrixXd(120, 1)};
    for (int k = 0; k < 120; k++) {
        double side = std::sin(around(120)[k]);
        contour.y(k, 0) = ((side > 0) - (side < 0)) * naca_height(contour.x[k]);
    }
    mesh["surface"] = surface_of(contour, VectorXd::Zero(1));
    return system_of(Wing{.mesh = mesh, .stations = chords(), .shape = PRESSED,
                          .conditions = {{"aero_mode", mode}}});
}
sc::Model live_model() {
    sc::System system = wing_of();
    system.use_live_polars(NETWORKS, "large");
    return sc::Model(system, {CIRCULATION});
}

sc::Numbers bent_state(const sc::Model &model, const Eigen::Vector4d &bent = BENT) {
    sc::Numbers x = state(model);
    MatrixXd pos = part_of(model, x, "x.pos");
    for (size_t k = 0; k < RIBS.size(); k++)
        for (int j = 0; j < 4; j++) {
            std::string point = "rib" + std::to_string(k) + "_" + PLACES[j];
            Vector3d moved_to = pos.col(column_of(model, "x.pos", point))
                                + TURNED * Vector3d(0, 0, bent[j] * CHORD);
            set_column(model, x, "x.pos", point, numbers(moved_to));
        }
    return x;
}

/// The angles of attack [rad] that each panel's polar was sampled at, a column per panel, and of
/// each panel all the samples kept of its lift, drag and moment, a column each.
struct Polars {
    MatrixXd angles;
    std::vector<MatrixXd> samples;

    double at(int panel, int which, double alpha) const {
        return interpolate(alpha, numbers(angles.col(panel)),
                           numbers(samples[panel].col(which).head(angles.rows())));
    }
};
Polars polars_of(sc::Model &model, const sc::Numbers &x, const VectorXd &offsets = OFFSETS) {
    Fields out = evaluate(model, x, {}, {"p.live_alpha", "p.live_polars"});
    const MatrixXd &centre = out["p.live_alpha"], &kept = out["p.live_polars"];
    Polars found = {(DEGREE * offsets).replicate(1, centre.size())
                        + centre.replicate(offsets.size(), 1),
                    {}};
    for (const auto &panel : kept.colwise())
        found.samples.push_back(panel.reshaped(kept.rows() / 3, 3));
    return found;
}

/// A wing whose tables are the samples `polars` as they are.
sc::Model tabulated(const Polars &polars) {
    std::set<double> grid(polars.angles.reshaped().begin(), polars.angles.reshaped().end());
    Json mesh = with(ribbed_mesh(), {{"alpha", sc::Numbers(grid.begin(), grid.end())}});
    const char *names[] = {"cl", "cd", "cm"};
    for (int which = 0; which < 3; which++)
        for (size_t panel = 0; panel < polars.samples.size(); panel++) {
            sc::Numbers table;
            for (double alpha : grid) table.push_back(polars.at(int(panel), which, alpha));
            mesh[names[which]][panel] = table;
        }
    return sc::Model(wing_of(mesh), {CIRCULATION});
}
const std::vector<std::string> FORCES = {"panel_force_le", "panel_force_te"};
void check_flown_as_tabulated(sc::Model &model, const sc::Numbers &x, const Polars &polars,
                              const std::string &what) {
    sc::Model tables = tabulated(polars);
    Fields found = evaluate(model, x, {}, FORCES), expected = evaluate(tables, x, {}, FORCES);
    for (const std::string &force : FORCES)
        check_close(found[force], expected[force], 0,
                    1e-6 * expected[force].cwiseAbs().maxCoeff(), what + ": " + force);
}

void check_the_zero_lift_line_of_bent_ribs() {
    sc::Model model = live_model();
    Polars flat = polars_of(model, bent_state(model, Eigen::Vector4d::Zero()));
    Polars bent = polars_of(model, bent_state(model));
    const Eigen::Vector4d places(0, 0.3, 0.6, 1);
    Vector3d slopes = (BENT.tail(3) - BENT.head(3)).cwiseQuotient(places.tail(3) - places.head(3));
    double turn = -slopes[0]; // every kink is a flap, and the chord turns with the first part
    for (int kink : {1, 2}) {
        double angle = std::acos(1 - 2 * places[kink]);
        turn -= (PI - angle + std::sin(angle)) * (slopes[kink] - slopes[kink - 1]) / PI;
    }
    VectorXd attached = DEGREE * VectorXd::LinSpaced(41, -5, 5);
    for (size_t panel = 0; panel < flat.samples.size(); panel++) {
        VectorXd lift(41), more(41);
        for (int k = 0; k < 41; k++) {
            lift[k] = flat.at(int(panel), 0, attached[k]);
            more[k] = bent.at(int(panel), 0, attached[k]) - lift[k];
        }
        double slope = attached.dot(lift) / attached.squaredNorm(); // of the line fitted
        check_close(more.mean() / slope, turn, 0.15, 0,
                    "bending the ribs turns the zero lift line as thin airfoil theory has it");
    }
}

void check_the_pressure_of_bent_sections() {
    sc::Model model = live_model();
    sc::Numbers x = bent_state(model);
    Polars polars = polars_of(model, x);
    Fields out = evaluate(model, x, {}, {"alpha", "p.live_traction", "aero_force_b",
                                         "point_force_b"});
    double lift = 0;
    for (int panel = 0; panel < out["alpha"].size(); panel++)
        lift += polars.at(panel, 0, out["alpha"](panel));
    // the panels share the points of the two ribs at their sides
    check_close(out["p.live_traction"].row(4).sum(), lift, 0.1, 0,
                "the pressure on the bent sections carries their lift");
    check_close(VectorXd(out["point_force_b"].rowwise().sum()),
                VectorXd(out["aero_force_b"].col(0)), 1e-9, 0, "and the points all of the force");
}

void check_tables_of_the_samples() {
    sc::Model model = live_model();
    sc::Numbers x = bent_state(model);
    Polars polars = polars_of(model, x);
    check_flown_as_tabulated(model, x, polars, "live polars fly as tables of their samples do");
    sc::Model tables = tabulated(polars);
    for (const std::string &force : FORCES) {
        MatrixXd found = matrix(model.linearize(x, {}, {force}).first);
        MatrixXd expected = matrix(tables.linearize(x, {}, {force}).first);
        check_close(found, expected, 0, 1e-5 * expected.cwiseAbs().maxCoeff(),
                    "and are linearized as these: " + force);
    }
}

void check_what_was_evaluated_before() {
    sc::Model model = live_model();
    sc::Numbers x = bent_state(model);
    VectorXd first = rate(model, x, {});
    rate(model, state(model), {});
    check(rate(model, x, {}) == first,
          "evaluating a live wing does not depend on what was evaluated before");
}

void check_a_copy() {
    sc::Model model = live_model(), copy = model;
    VectorXd ends[2];
    int which = 0;
    for (sc::Model *one : {&model, &copy}) {
        one->start(bent_state(*one));
        sc::Numbers x;
        for (int k = 0; k < 5; k++) x = one->step(0.01, one->parameters());
        ends[which++] = vector(x);
    }
    check(ends[0] == ends[1], "a copy flies a live wing alike");
    check(ends[0].allFinite(), "and to an end");
}

void check_what_live_polars_need() {
    sc::System system = wing_of(ribbed_mesh(), "continuous");
    check_refused([&] { system.use_live_polars(NETWORKS); }, "flies by the pressure on its surface",
                  "live polars of a wing that has no surface");
    system = wing_of();
    check_refused([&] { system.use_live_polars(NETWORKS, "huge"); }, "nn-huge.npz",
                  "a network that is not there");
    system.use_live_polars(NETWORKS, "xxsmall");
    check_refused([&] { sc::Model model(system); }, "circulation to be solved",
                  "live polars on a given circulation");
}

/// A live model of a wing whose VortexStepMethod settings hold the block `airfoil`.
sc::Model from_files(const Json &block = Json::object()) {
    std::string folder = empty_folder("live_polars");
    Json info = {{"dat_file_path", write_contour(folder, "naca0012.dat", naca(), "NACA 0012")}};
    std::string geometry = write_geometry(folder, airfoil("neuralfoil", info));
    sc::System system = system_of(Wing{.stations = chords(), .shape = PRESSED,
                                       .row = {{"aero_mode", "pressure"}}});
    system.add_mesh(NETWORKS, geometry, write_settings(folder, {{"airfoil", block}}));
    system.use_live_polars(NETWORKS, "large");
    return sc::Model(system, {CIRCULATION});
}

/// Check that the samples of a live polar at `offsets` [deg] have the lift of its network between
/// its `defaults` where these are near, that the last fills all `n_kept`, and that the wing flies
/// by them.
void check_sampled(const Polars &defaults, const VectorXd &offsets, int n_kept,
                   const std::string &what) {
    sc::Model model = from_files({{"live_offsets", numbers(offsets)}});
    Polars found = polars_of(model, {}, offsets);
    int n = int(offsets.size());
    for (size_t panel = 0; panel < found.samples.size(); panel++) {
        const MatrixXd &samples = found.samples[panel];
        if (samples.rows() != n_kept) return check(false, what + " are kept in another number");
        check(samples.bottomRows(n_kept - n) == samples.row(n - 1).replicate(n_kept - n, 1),
              what + ": the last sample fills the rest");
        for (int k = 0; k < n; k++)
            if (std::abs(offsets[k]) < 5)
                check_close(samples(k, 0), defaults.at(int(panel), 0, found.angles(k, panel)),
                            1e-7, 0.02, what + " have the lift of the network");
    }
    check_flown_as_tabulated(model, state(model), found, what + " are flown by");
}

void check_the_airfoil_block() {
    sc::Model model = from_files();
    Polars defaults = polars_of(model, {});
    check_sampled(defaults, VectorXd{{-10, -4, 0, 2, 9}}, 9, "five angles");
    // the angle a panel flies at lies past the ninth sample
    check_sampled(defaults, VectorXd::LinSpaced(13, -20, 4), 17, "thirteen angles");
    check_sampled(defaults, VectorXd::LinSpaced(35, -30, 4), 65, "thirty-five angles");

    auto check_drag = [&](const Json &block, double factor, const std::string &what) {
        sc::Model dragging = from_files(block);
        Polars found = polars_of(dragging, {});
        for (size_t panel = 0; panel < found.samples.size(); panel++)
            check(found.samples[panel](4, 1) > factor * defaults.samples[panel](4, 1), what);
    };
    check_drag({{"xtr_upper", 0.02}, {"xtr_lower", 0.02}}, 1.2,
               "a boundary layer that is turbulent from the nose drags more");
    check_drag({{"n_crit", 3.0}}, 1.02, "and so does one that turns sooner");
    sc::Numbers many;
    for (int k = -33; k < 33; k++) many.push_back(k);
    for (const sc::Numbers &wrong : {sc::Numbers{0, 5}, {-5, 5, 3}, many})
        check_refused([&] { from_files({{"live_offsets", wrong}}); },
                      "live_offsets must be 2 to 65 angles that ascend",
                      std::to_string(wrong.size()) + " wrong offsets");
}

/// The lines of the model's warnings that have `part` in them.
std::vector<std::string> warned(sc::Model &model, const std::string &part) {
    std::istringstream lines(model.warnings());
    std::vector<std::string> found;
    for (std::string line; std::getline(lines, line);)
        if (line.find(part) != std::string::npos) found.push_back(line);
    return found;
}
std::string rounded(double number) {
    char text[32];
    std::snprintf(text, sizeof text, "%.2f", number);
    return text;
}

void check_the_warning_of_little_trust() {
    sc::Model model = live_model();
    sc::Log log = model.keep_log({{"p.live_confidence"}});
    model.step(0.01);
    check(model.warnings().empty(), "a live wing near its given shape warns of nothing");
    check(matrix(log["p.live_confidence"]).minCoeff() > 0.5, "as its network trusts its polars");
    model.start(bent_state(model, 6 * BENT));
    model.fly(2, 0.01);
    MatrixXd trust = matrix(log["p.live_confidence"]);
    double lowest = trust.reshaped(trust.size() / 2, 2).col(0).minCoeff();
    check(lowest < 0.5, "a network does not trust the polars of a section bent far");
    check(warned(model, "trained on")
              == std::vector<std::string>{
                  "the live polars of the wing \"wing\" are of a section far from those their "
                  "network was trained on: it trusts them by " + rounded(lowest) + " of 1"},
          "a live wing warns once of polars its network does not trust");
}

void check_the_warning_of_angles_outside() {
    double reach = 6;
    sc::Model model = from_files({{"live_offsets", {-reach, 0.0, 9.0}}});
    sc::Log log = model.keep_log({{"alpha", "p.live_alpha", "p.live_drift"}});
    model.step(0.01);
    check(model.warnings().empty(), "a live wing at the angles of its polars warns of nothing");
    sc::Component environment = model.system().environment();
    Vector3d wind = vector(environment.numbers("wind_ground"));
    Vector3d pitched = turn_by(-12 * DEGREE * (TURNED * Vector3d::UnitY())) * wind;
    environment.set("wind_ground", numbers(pitched));
    model.fly(2, 0.01);
    MatrixXd off = (matrix(log["alpha"]) - matrix(log["p.live_alpha"])).cwiseAbs();
    MatrixXd by_step = off.reshaped(off.size() / 3, 3);
    VectorXd drift = by_step.colwise().maxCoeff().transpose() / (reach * DEGREE);
    VectorXd found = matrix(log["p.live_drift"]).reshaped();
    // the angles of the solve are those of its own panels, a few tenths of a degree off
    check_close(found, drift, 0.1, 0, "the drift is how far the angles are from those sampled");
    check(found[0] < 1 && 1 < found[1], "a gust drives a wing outside its polars");
    check(warned(model, "outside the angles")
              == std::vector<std::string>{
                  "the wing \"wing\" is solved outside the angles its live polars were sampled at, "
                  "by " + rounded(found[1]) + " of their reach, where it flies their last value"},
          "a live wing warns once of flying outside the angles of its polars");
}

/// A panel of a live wing as another solver is asked for it.
struct Section {
    symawe_live_panel panel;
    VectorXd x, y;

    explicit Section(sc::Model &model, int asked = -1) {
        sc::check(symawe_check_live_polar(model.get(), asked, &panel));
        x.resize(panel.n_nodes), y.resize(panel.n_nodes);
        sc::check(symawe_live_contour(model.get(), x.data(), y.data()));
    }
};

void check_a_section_for_another_solver() {
    sc::Model model = live_model();
    model.start(bent_state(model));
    Section section(model);
    const symawe_live_panel &panel = section.panel;
    double alpha = 2 * DEGREE;
    Vector3d live;
    sc::check(symawe_live_coefficients(model.get(), &alpha, 1, live.data()));

    sc::Numbers x = model.state();
    Fields out = evaluate(model, x, {}, {"alpha", "p.live_confidence", "panel_rho"});
    Polars polars = polars_of(model, x);
    Eigen::Index least;
    double confidence = out["p.live_confidence"].reshaped().minCoeff(&least);
    check(panel.panel == least, "the panel whose polar the network trusts least is looked at");
    check_close(panel.confidence, confidence, 0, 1e-6, "with that trust");
    check_close(panel.alpha, out["alpha"](least), 0, 1e-4, "at the angle it flies at");
    check(panel.alpha > 2.5 * DEGREE, "which is well off zero");
    for (int which = 0; which < 3; which++)
        check_close(live[which], polars.at(int(least), which, alpha), 1e-7, 1e-6,
                    "its coefficients are those of its samples");
    double speed = vector(model.system().environment().numbers("wind_ground")).norm();
    check_close(panel.reynolds, out["panel_rho"](least) * speed * CHORD / 1.81e-5, 0.05, 0,
                "its Reynolds number is that of the wind");
    check(panel.n_crit == 9 && panel.xtr_upper == 1 && panel.xtr_lower == 1,
          "its transition is free");

    model.start(state(model));
    Section flat(model, panel.panel);
    check(flat.panel.panel == panel.panel, "a panel asked for is looked at");
    int upper = panel.n_nodes / 2;
    double lifted = interpolate(0.3, numbers(section.x.head(upper).reverse()),
                                numbers((section.y - flat.y).head(upper).reverse()));
    check_close(lifted, BENT[1], 0.3, 0, "the contour is bent as the rib");
    check_refused([] {
        sc::Model tables(wing_of(), {CIRCULATION});
        Section none(tables);
    }, "does not fly by live polars", "a look at the live polars of a wing on tables");
}

void check_a_look_during_a_flight() {
    sc::Model model = live_model(), unchecked = live_model();
    for (sc::Model *one : {&model, &unchecked}) {
        one->start(bent_state(*one));
        one->step(0.01);
    }
    symawe_live_panel later = Section(model).panel;
    MatrixXd alpha = evaluate(model, model.state(), {}, {"alpha"})["alpha"];
    check_close(later.alpha, alpha(later.panel), 0, 2e-3, "a panel is looked at where it flies");
    check(model.step(0.01) == unchecked.step(0.01), "which leaves the flight alone");
}

} // namespace

int main() {
    return run({check_the_zero_lift_line_of_bent_ribs, check_the_pressure_of_bent_sections,
                check_tables_of_the_samples, check_what_was_evaluated_before, check_a_copy,
                check_what_live_polars_need, check_the_airfoil_block,
                check_the_warning_of_little_trust, check_the_warning_of_angles_outside,
                check_a_section_for_another_solver, check_a_look_during_a_flight});
}
