/// Wings against lifting line theory, flow solvers of the Navier-Stokes equations and the code of
/// the thesis of O. Cayon, all at the settings of that thesis.
#include "flown.hpp"
#include "thesis.hpp"

namespace {

const std::string DATA = VSM_TESTS "/verification_cases/";

/// Lift and drag coefficients of a wing over angles of attack [deg], by the vortex step method and
/// as a lifting line, and the circulations of the latter.
struct Polars {
    Numbers lift, drag, line_lift, line_drag;
    std::vector<Numbers> line_circulation;
};

/// The settings of `as_julia` with `plain` forces, else those of the Python package.
Polars polars_of(const Body &body, const Numbers &angles, double speed, double relaxation,
                 bool plain) {
    Settings settings = plain ? as_julia() : Settings{};
    settings.core_fraction = 1e-20;
    settings.loops.max_iterations = 1500, settings.loops.tolerance = 1e-5;
    settings.loops.relaxation = relaxation;
    Polars found;
    for (double angle : angles)
        for (int at_aero_centre : {0, 1}) {
            settings.loops.at_aero_centre = at_aero_centre;
            Solution own = solve(body, {.speed = speed, .alpha = angle * DEGREE}, settings);
            check(own.converged(), "the wing is solved");
            double load = 0.5 * 1.225 * speed * speed * body.area;
            (at_aero_centre ? found.line_lift : found.lift).push_back(own.lift / load);
            (at_aero_centre ? found.line_drag : found.drag).push_back(own.drag / load);
            if (at_aero_centre) found.line_circulation.push_back(own.circulation);
        }
    return found;
}

/// Column `which` of a table at the `angles` in its first.
Numbers table_at(const std::string &file, const Numbers &angles, int which = 1) {
    Numbers from, to, found;
    for (const Numbers &row : rows_of(DATA + file))
        from.push_back(row.at(0)), to.push_back(row.at(which));
    for (double angle : angles) found.push_back(between(from, to, angle));
    return found;
}

/// What the thesis' code found, kept in tests/data/thesis_solves.csv at commit 9b5bb24 by
/// tests/utils.py::compute_old_for_alpha_range, for the wings below.
const Numbers &thesis_found(const std::string &wing, const std::string &quantity) {
    static const Stored stored(VSM_TESTS "/data/thesis_solves.csv");
    return stored(wing, quantity);
}

void check_the_elliptic_wing() {
    constexpr double SPAN = 15.709, ASPECT = SPAN / (PI / 4);
    auto edges = thesis::elliptical_wing(1, SPAN, 40, thesis::Spacing::cosine);
    Body body({wing_between(edges.le, edges.te, straight_polar())});
    Numbers angles = {3, 9}, lift, drag;
    for (double angle : angles) {
        lift.push_back(2 * PI * angle * DEGREE / (1 + 2 / ASPECT));
        drag.push_back(lift.back() * lift.back() / (PI * ASPECT));
    }
    for (bool plain : {false, true}) {
        Polars found = polars_of(body, angles, 20, 0.05, plain);
        check(within(found.line_lift, lift, 1e-2) && within(found.line_drag, drag, 1e-3),
              "a lifting line has the lift and drag of lifting line theory");
        check(within(found.lift, lift, 1e-1) && within(found.drag, drag, 2e-3),
              "the vortex step method comes close to it");
        check(within(found.lift, found.line_lift, 1e-1)
                  && within(found.drag, found.line_drag, 1e-2),
              "and to the lifting line");
        if (plain) continue;
        check(within(found.lift, thesis_found("elliptic wing", "CL_VSM"), 1e-2),
              "it has the lift of the thesis");
        Numbers circulation = found.line_circulation[0];
        circulation.insert(circulation.end(), found.line_circulation[1].begin(),
                           found.line_circulation[1].end());
        check(within(circulation, thesis_found("elliptic wing", "gamma_LLT"), 1e-1),
              "and the lifting line its circulation");
    }
}

void check_the_curved_wing() {
    auto edges = thesis::curved_wing(2.18, PI / 4, 4.673, 60, thesis::Spacing::linear);
    Body body({wing_between(edges.le, edges.te, Polar::read(DATA + "clarky_polar.csv"))});
    Numbers angles = {9};
    for (bool plain : {false, true}) {
        Polars found = polars_of(body, angles, 20, 0.03, plain);
        check(within(found.lift, table_at("curved_wing_rans.csv", angles), 1e-1)
                  && within(found.drag, table_at("curved_wing_rans.csv", angles, 2), 1e-1),
              "a curved Clark Y wing has the lift and drag of RANS");
        check(within(found.lift, found.line_lift, 2e-1)
                  && within(found.drag, found.line_drag, 4e-2),
              "near those of its lifting line");
        if (plain) continue;
        check(within(found.line_lift, thesis_found("curved wing", "CL_LLT"), 3e-2)
                  && within(found.line_drag, thesis_found("curved wing", "CD_LLT"), 5e-3)
                  && within(found.lift, thesis_found("curved wing", "CL_VSM"), 4e-2),
              "and near those of the thesis");
    }
}

void check_the_rectangular_wing() {
    auto edges = thesis::rectangular_wing(1, 12, 0, 0, 60, thesis::Spacing::linear);
    Polar polar;
    for (const Numbers &row : rows_of(DATA + "naca4415_cfd_polar.csv"))
        polar.alpha.push_back(row.at(0) * DEGREE), polar.cl.push_back(row.at(1));
    polar.cd = polar.cm = Numbers(polar.alpha.size());
    Body body({wing_between(edges.le, edges.te, polar)});
    Numbers angles = {3, 6, 9};
    for (bool plain : {false, true}) {
        Polars found = polars_of(body, angles, 20, 0.03, plain);
        check(within(found.lift, table_at("rectangular_wing_ar12_cfd.csv", angles), 1e-1),
              "a NACA 4415 wing of the aspect ratio 12 has the lift of CFD");
        check(within(found.lift, found.line_lift, 2e-1)
                  && within(found.drag, found.line_drag, 4e-2),
              "near that of its lifting line");
        if (plain) continue;
        check(within(found.line_lift, thesis_found("rectangular wing", "CL_LLT"), 2e-2)
                  && within(found.line_drag, thesis_found("rectangular wing", "CD_LLT"), 2e-3)
                  && within(found.lift, thesis_found("rectangular wing", "CL_VSM"), 4e-2),
              "and near that of the thesis");
    }
}

/// The ten ribs of the TU Delft V3 kite [mm], of which these are at +y, with sections by the
/// regression of Breukels for a tube of 0.1 and a camber of 0.095 chords at the angles `alpha`,
/// each bay in four.
Body v3_kite(const Numbers &alpha) {
    constexpr double RIBS[5][6] = {
        {859.580, 4139.660, 5654.227, 1538.773, 4113.307, 5530.496},
        {-17.623, 3967.978, 6471.622, 1703.467, 3955.506, 6467.819},
        {-237.683, 3134.335, 7476.759, 2002.516, 3116.753, 7454.254},
        {-383.733, 1959.729, 8078.914, 2110.145, 1946.587, 8041.739},
        {-456.562, 664.252, 8339.101, 2158.559, 660.721, 8294.064}};
    Polar polar = Polar::breukels(0.1, 0.095, alpha);
    std::vector<Section> sections;
    for (double side : {1.0, -1.0})
        for (const auto &rib : RIBS)
            sections.push_back({{rib[0] / 1000, side * rib[1] / 1000, rib[2] / 1000},
                                {rib[3] / 1000, side * rib[4] / 1000, rib[5] / 1000}, polar});
    return Body({Wing(sections, {.n_panels = 36, .spacing = VSM_SPLIT})});
}

void check_the_v3_kite() {
    Body coarse = v3_kite(range(-10 * DEGREE, 30 * DEGREE, 40));
    Body fine = v3_kite(range(-80 * DEGREE, 80 * DEGREE, 1600));
    for (bool is_fine : {false, true}) {
        std::string wing = is_fine ? "V3 kite with polars" : "V3 kite";
        Polars found = polars_of(is_fine ? fine : coarse,
                                 is_fine ? Numbers{4, 8} : Numbers{3, 6, 9}, 22, 0.03, false);
        check(within(found.line_lift, thesis_found(wing, "CL_LLT"), 2e-2)
                  && within(found.line_drag, thesis_found(wing, "CD_LLT"), 1.5e-2)
                  && within(found.lift, thesis_found(wing, "CL_VSM"), 2e-2),
              "the V3 kite has nearly the lift and drag of the thesis");
    }
    Numbers angles = {3, 6, 9};
    for (bool plain : {false, true}) {
        Polars found = polars_of(plain ? fine : coarse, angles, 22, 0.03, plain);
        check(within(found.lift, table_at("v3_kite_rans_cl.csv", angles), 1e-1)
                  && within(found.drag, table_at("v3_kite_rans_cd.csv", angles), 1e-1),
              "it has the lift and drag of RANS");
    }
}

} // namespace

int main() {
    return run({check_the_elliptic_wing, check_the_curved_wing, check_the_rectangular_wing,
                check_the_v3_kite});
}
