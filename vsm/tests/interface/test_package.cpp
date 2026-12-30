/// The C++ package against what is known of simple wings, and that it passes on what the C
/// functions say.
#include "checks.hpp"
#include "vortex_step_method.hpp"

namespace vsm = vortex_step_method;

namespace {

constexpr double PI = 3.14159265358979323846;

/// A wing without sweep over y from `-half` to `half`, `chord_at` the share of it from its middle.
template <typename Chord>
vsm::Wing planform(double half, int n_sections, const vsm::Paneling &paneling, Chord &&chord_at) {
    std::vector<vsm::Section> sections;
    for (int k = 0; k < n_sections; k++) {
        double place = std::cos(PI * (k + 0.5) / n_sections), chord = chord_at(place);
        sections.push_back({{-chord / 4, half * place, 0}, {3 * chord / 4, half * place, 0},
                            vsm::Polar::inviscid()});
    }
    std::swap(sections.front(), sections[n_sections / 2]); // in any order
    return vsm::Wing(sections, paneling);
}

vsm::Wing rectangle(double half = 4, int n_panels = 20) {
    vsm::Polar polar = vsm::Polar::inviscid();
    return vsm::Wing({{{0, half, 0}, {1, half, 0}, polar}, {{0, -half, 0}, {1, -half, 0}, polar}},
                     {.n_panels = n_panels});
}

void check_an_elliptic_wing() {
    vsm::Paneling paneling = {.n_panels = 40, .spacing = VSM_SPLIT};
    vsm::Wing wing = planform(5, 41, paneling, [](double place) {
        return std::sqrt(1 - place * place);
    });
    vsm::Body body({wing});
    vsm::Settings lifting_line;
    lifting_line.loops.at_aero_centre = 1;
    vsm::Solution found = vsm::solve(body, {.speed = 20, .alpha = 0.05}, lifting_line);
    double aspect = body.span() * body.span() / body.area;
    double load = 0.5 * 1.225 * 400 * body.area, lift = found.lift / load;
    check(found.converged() && std::abs(lift / (2 * PI * 0.05 / (1 + 2 / aspect)) - 1) < 1e-3,
          "an elliptic wing has the lift of lifting line theory");
    check(std::abs(found.drag / load / (lift * lift / (PI * aspect)) - 1) < 1e-3,
          "and its induced drag");
    check(std::abs(found.induced_drag / found.drag - 1) < 0.03, "as the far wake has it");
}

void check_the_parts_of_a_body() {
    vsm::Wing wing = rectangle();
    check(wing.n_panels() == 20 && std::abs(wing.area - 8) < 1e-12, "a wing has its area");
    vsm::Body body({wing});
    check(std::abs(body.span() - 8) < 1e-12 && std::abs(body.chord - 1) < 1e-12,
          "a body has the span and chord of its wing");
    vsm::Flight flight = {.speed = 15, .alpha = 0.1, .beta = 0.05, .rates = {0.1, 0, 0}};
    vsm::Solution plain = vsm::solve(body, flight);
    vsm::Solution again = vsm::solve(body, flight, {}, plain.circulation);
    check(again.report.iterations < plain.report.iterations
              && std::abs(again.lift / plain.lift - 1) < 1e-4,
          "a solve goes on from a circulation");
    vsm::Body hung({wing}, {.cables = {{{0, 0, -4}, {0, 0, 0}, 0.01}}});
    check(vsm::solve(hung, flight).drag > plain.drag, "a cable has drag");
    for (vsm::Legs legs : {vsm::Legs::square, vsm::Legs::downstream}) {
        double lift = vsm::solve(vsm::Body({wing}, {.legs = legs}), flight).lift;
        check(std::abs(lift / plain.lift - 1) < 0.02, "legs that turn a little change it a little");
    }
}

void check_stability() {
    vsm::Body body({rectangle()});
    vsm::Settings settings = {.moment_point = {-0.2, 0, 0}};
    vsm::Flight flight = {.speed = 15, .alpha = 0.1};
    vsm::Stability found = vsm::stability(body, flight, settings);
    vsm::Solution at = vsm::solve(body, flight, settings);
    check(found.converged && std::abs(found.value[2] - at.force_coefficient[2]) < 1e-5,
          "stability derivatives come with the coefficients");
    check(found.by_alpha[2] > 4 && found.by_alpha[4] < 0 && found.by_pitch[4] < 0
              && std::abs(found.by_roll[3]) > 0.1 && std::abs(found.by_yaw[2]) < 1e-9,
          "a wing held ahead of it is stable and damped");
    std::vector<vsm::Trim> trims = vsm::trims(body, flight, {-0.1, 0.11}, settings);
    check(trims.size() == 1 && std::abs(trims[0].alpha) < 1e-4 && trims[0].slope < 0,
          "an airfoil without moment trims where it has no lift");
}

void check_winds_and_loads() {
    vsm::Wing wing = rectangle(4, 6);
    vsm::Layout layout;
    layout.cables = {{{0.2, 0, -5}, {0.3, 0, -1}, 0.01}};
    vsm::Body body({wing}, layout);
    vsm::Solution found = vsm::solve(body, {.speed = 20, .alpha = 0.1});
    vsm::Vector wind;
    double speed = 20, alpha = 0.1, beta = 0;
    vsm::check(vsm_wind({0, 0}, &speed, &alpha, &beta, wind.data()));
    for (int n_winds : {1, 6}) {
        vsm::Flight blown;
        blown.winds.assign(n_winds, wind);
        vsm::Solution same = vsm::solve(body, blown);
        check(gap(same.circulation, found.circulation) < 1e-12, "a wind may be given as a vector");
    }
    vsm::Vector sum = {};
    for (const Numbers *forces : {&found.panel_force, &found.cable_force})
        for (size_t k = 0; k < forces->size(); k++) sum[k % 3] += (*forces)[k];
    check(found.cable_force.size() == 3 && std::abs(sum[0] - found.force[0]) < 1e-9
              && std::abs(sum[2] - found.force[2]) < 1e-9,
          "the forces of the panels and the cables add up to that of all");
    check(found.leg_force.size() == 21 && found.leg_point[1] * found.leg_point[19] < 0,
          "each section has the force on its legs, from tip to tip");
    vsm::Settings no_legs;
    no_legs.with_leg_forces = false;
    Numbers centres =
        vsm::solve(body, {.speed = 20, .alpha = 0.1}, no_legs).panel_centres_of_pressure;
    for (int k = 0; k < 6; k++)
        check(std::abs(centres[3 * k] - 0.25) < 1e-9,
              "without a moment or legs a section is loaded at a quarter of its chord");
    vsm::Settings pitching;
    pitching.with_pitching = true;
    vsm::Flight turning = {.speed = 20, .alpha = 0.1}, by_panel = turning;
    turning.rates = {0, 2, 0}, by_panel.rates = turning.rates;
    by_panel.pitch_rates = Numbers(6, 2.0);
    vsm::Solution whole = vsm::solve(body, turning, pitching);
    check(gap(vsm::solve(body, by_panel, pitching).cm, whole.cm) < 1e-12,
          "panels that pitch as the wing does are the wing");
    by_panel.pitch_rates[2] = 0;
    check(gap(vsm::solve(body, by_panel, pitching).cm, whole.cm) > 1e-4,
          "each panel pitches at its own rate");
}

void check_what_is_refused() {
    auto refused = [](auto &&action) {
        try {
            action();
        } catch (const vsm::Error &error) {
            return std::string(error.what()) != "";
        }
        return false;
    };
    check(refused([] { vsm::Polar::read("no such file.csv"); }), "a missing file is an error");
    check(refused([] { vsm::Wing({}); }), "so is a wing without sections");
    check(refused([] { vsm::NeuralFoil("nowhere"); }), "so is a network that is not there");
    check(refused([] { vsm::solve(vsm::Body({rectangle()}), {.speed = 15}, {}, {1.0}); }),
          "so is a circulation of another number of panels");
    vsm::Flight gusts;
    gusts.winds = {{10, 0, 1}, {10, 0, 2}};
    check(refused([&] { vsm::solve(vsm::Body({rectangle()}), gusts); }),
          "so are winds of another number of panels");
    check(refused([&] { vsm::stability(vsm::Body({rectangle()}), gusts); }),
          "so is the stability in several winds");
}

void check_airfoils() {
    vsm::NeuralFoil network(std::string(VSM_DATA) + "/neuralfoil", "xxsmall");
    vsm::Contour contour;
    for (int k = 0; k <= 60; k++) {
        double turn = 2 * PI * k / 60, x = 0.5 * (1 + std::cos(turn));
        double half = 0.6 * (0.2969 * std::sqrt(x) - 0.126 * x - 0.3516 * x * x
                             + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
        contour.x.push_back(3 * x), contour.y.push_back(k <= 30 ? 3 * half : -3 * half);
    }
    contour = contour.normalized();
    vsm::Polar polar = network.polar(contour, 1e6);
    check(std::abs(polar.cl[20]) < 0.02 && polar.cd[20] > 0.003 && polar.cd[20] < 0.02
              && polar.cl[26] > 0.5,
          "NeuralFoil gives a symmetric airfoil its lift and drag");
    vsm::Polar kite = vsm::Polar::breukels(0.1, 0.08);
    vsm::Polar half = kite.blended(polar, 0.5);
    check(half.alpha.size() > kite.alpha.size() && half.alpha.front() == -1.0,
          "polars on other angles blend on those of both");
    vsm::Polar inflated = vsm::Polar::leadingfoil({0.1, 0.2, 0.1, -2, 0.2, 0.65}, 5e6, {0, 0.1});
    check(inflated.cl[1] > inflated.cl[0] + 0.3 && inflated.cd[0] > 0 && inflated.cm[0] < 0,
          "LeadingFoil gives an inflated airfoil its lift, drag and moment");
}

} // namespace

int main() {
    return run({check_an_elliptic_wing, check_the_parts_of_a_body, check_winds_and_loads,
                check_stability, check_what_is_refused, check_airfoils});
}
