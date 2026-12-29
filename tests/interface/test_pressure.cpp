/// Wings flown by the pressure on their surface, against the equations of SymbolicAWEModels.jl's
/// pressure.jl node by node.
#include "sections.hpp"

namespace {

Wing pressed(const Json &surface = surface_of(thick_contour()), const char *mode = "pressure") {
    Wing wing = {.mesh = ribbed_mesh(6, mesh_angles(), numbers(DELTA)), .stations = chords(),
                 .shape = PRESSED, .conditions = {{"aero_mode", mode}}};
    wing.mesh["surface"] = surface;
    return wing;
}
/// One whose ribs also have a flap behind their third point.
Wing hinged(const Json &surface = surface_of(thick_contour())) {
    Wing wing = pressed(surface);
    for (const Json &flap : flaps("2")) wing.stations.push_back(flap);
    return wing;
}

/// The surface of the ribs at a deflection of the table, and what follows from its contour alone:
/// how the nodes share a residual force and a couple, and the point nearest to each.
struct Surface {
    const Json &tables;
    int column;
    VectorXd x, dx, dz, share, couple;
    double winding;
    std::vector<int> nearest;
    MatrixXd offsets;

    Surface(const Json &tables, int column) : tables(tables), column(column) {
        x = nodes("x", column);
        VectorXd y = nodes("y", column);
        int n = int(x.size());
        dx = edges(x), dz = edges(y);
        VectorXd rest = edges(nodes("y", 1));
        share = (dx.array().square() + rest.array().square()).sqrt()
                * ((1 - x.array()) / x.array().max(1e-3)).sqrt();
        share /= share.sum();
        VectorXd basis = (2 * (1 - 2 * x.array()).acos()).sin();
        Eigen::Matrix2d sums{{basis.sum(), double(n)}, {x.dot(basis), x.sum()}};
        Eigen::Vector2d factors = sums.inverse() * Eigen::Vector2d(0, -1);
        couple = (factors[0] * basis.array() + factors[1]).matrix();
        double area = 0;
        for (int k = 0; k < n; k++) area += x[k] * y[(k + 1) % n] - x[(k + 1) % n] * y[k];
        winding = area > 0 ? 1 : -1;
        const VectorXd places{{0, 0.3, 0.6, 1}};
        for (int k = 0; k < n; k++) {
            Eigen::Index point;
            (places.array() - x[k]).abs().minCoeff(&point);
            nearest.push_back(int(point));
        }
        offsets.resize(n, 2);
        offsets << x, y;
    }

    VectorXd nodes(const char *name, int delta) const {
        const Json &rib = tables[name][0];
        return VectorXd::NullaryExpr(rib.size(), [&](Eigen::Index node) {
            return rib[node][delta].get<double>();
        });
    }
    static VectorXd edges(const VectorXd &along) {
        Eigen::Index n = along.size();
        return VectorXd::NullaryExpr(n, [&](Eigen::Index k) {
            return 0.5 * (along[(k + 1) % n] - along[(k + n - 1) % n]);
        });
    }
    /// The coefficient `name` on every node at `alpha`, of the ribs by `weights`.
    VectorXd coefficients(const char *name, const Vector3d &weights, double alpha) const {
        return VectorXd::NullaryExpr(x.size(), [&](Eigen::Index node) {
            VectorXd over_alpha = VectorXd::Zero(ALPHA.size());
            for (int rib = 0; rib < 3; rib++)
                for (int k = 0; k < ALPHA.size(); k++)
                    over_alpha[k] += weights[rib]
                                     * tables[name][rib][node][k][column].get<double>();
            return interpolate(alpha, numbers(ALPHA), numbers(over_alpha));
        });
    }
};

/// The force on every node of the surface of panel `k`, a column each, from the fields `out`.
MatrixXd forces_on_nodes(const Fields &out, const Surface &surface, int k, const Vector3d &weights,
                         double chord) {
    Eigen::Matrix<double, 3, 2> le = out["le_b"].middleCols(k, 2);
    Eigen::Matrix<double, 3, 2> te = out["te_b"].middleCols(k, 2);
    Vector3d chordwise = (te - le).rowwise().mean().normalized();
    Eigen::Matrix<double, 3, 2> quarter = 0.75 * le + 0.25 * te;
    Vector3d across = quarter.col(0) - quarter.col(1), spanwise = across.normalized();
    Vector3d normal = chordwise.cross(spanwise);
    double q_area = 0.5 * out["panel_rho"](k) * out["wing_inflow"].col(0).squaredNorm()
                    * across.norm() * chord;
    double alpha = out["alpha"](k);
    VectorXd cp = surface.coefficients("cp", weights, alpha);
    VectorXd cf = surface.coefficients("cf", weights, alpha);
    Vector3d force_le = out["panel_force_le"].col(k), force_te = out["panel_force_te"].col(k);
    int n = int(surface.x.size());
    MatrixXd nodes(3, n), offset(3, n);
    Vector3d moment = Vector3d::Zero();
    for (int node = 0; node < n; node++) {
        double dx = surface.dx[node], dz = surface.dz[node], along = dx >= 0 ? 1 : -1;
        nodes.col(node) = q_area * ((-cp[node] * surface.winding * dz + cf[node] * along * dx)
                                        * chordwise
                                    + (cp[node] * surface.winding * dx + cf[node] * along * dz)
                                          * normal);
        offset.col(node) = chord * (surface.offsets(node, 0) * chordwise
                                    + surface.offsets(node, 1) * normal);
        moment += Vector3d(offset.col(node)).cross(Vector3d(nodes.col(node)));
    }
    Vector3d residual = force_le + force_te - nodes.rowwise().sum();
    Vector3d present = moment + Vector3d(offset * surface.share).cross(residual);
    Vector3d target = (chord * chordwise).cross(force_te);
    double gain = chord * normal.cross(chordwise).dot(spanwise);
    Vector3d couple = (target - present).dot(spanwise) / gain * normal;
    return nodes + residual * surface.share.transpose() + couple * surface.couple.transpose();
}

/// The force on each of the four points of every rib, one rib's after the other.
MatrixXd expected_forces(const Fields &out, const Surface &surface) {
    Json mesh = ribbed_mesh();
    auto place = [&](int section) {
        return mesh["strut_left"][section].get<double>() + 1
               - mesh["strut_weight"][section].get<double>();
    };
    double chord = (out["te_b"].col(0) - out["le_b"].col(0)).norm();
    MatrixXd forces = MatrixXd::Zero(3, 12);
    for (int k = 0; k < out["alpha"].size(); k++) {
        Vector3d weights = Vector3d::Zero();
        for (int section : {k, k + 1})
            for (int rib = 0; rib < 3; rib++)
                weights[rib] += 0.5 * std::max(1 - std::abs(rib - place(section)), 0.0);
        MatrixXd nodes = forces_on_nodes(out, surface, k, weights, chord);
        double centre = 0.5 * (place(k) + place(k + 1));
        int near = int(centre), far = std::min(near + 1, 2);
        for (auto [rib, part] : {std::pair(near, 1 - centre + near), {far, centre - near}})
            for (int node = 0; node < nodes.cols(); node++)
                forces.col(4 * rib + surface.nearest[node]) += part * nodes.col(node);
    }
    return forces;
}

void check_the_pressure_on_points() {
    Json tables = surface_of(thick_contour());
    for (int column : {1, 2})
        for (const auto &vortex : std::vector<std::vector<symawe_vortex_settings>>{
                 {}, {CIRCULATION}}) {
            sc::Model model(system_of(hinged(tables)), vortex);
            sc::Numbers x = with_flaps_at(model, std::vector(3, DELTA[column]), "2");
            Fields out = evaluate(model, x, {}, {"alpha", "le_b", "te_b", "panel_rho",
                                                 "wing_inflow", "panel_force_le",
                                                 "panel_force_te", "point_force_b"});
            MatrixXd expected = expected_forces(out, Surface(tables, column));
            MatrixXd found(3, expected.cols());
            int k = 0;
            for (const char *rib : {"rib0_", "rib1_", "rib2_"})
                for (const char *place : {"0", "1", "2", "te"})
                    found.col(k++) = out["point_force_b"].col(
                        column_of(model, "point_force_b", std::string(rib) + place));
            check_close(found, expected, 1e-7, 1e-9 * expected.cwiseAbs().maxCoeff(),
                        "points take the pressure of their part of the surface");
        }
}

void check_the_sum_of_the_pressure() {
    MatrixXd by_mode[2];
    int k = 0;
    for (const char *mode : {"pressure", "continuous"}) {
        sc::Model model(system_of(pressed(surface_of(thick_contour()), mode)));
        Fields out = evaluate(model, {}, parameters(model, {{"g", {0}}}),
                              {"aero_force_b", "force"});
        Vector3d on_ribs = Vector3d::Zero();
        std::vector<std::string> names = names_of(model, "force");
        for (size_t point = 0; point < names.size(); point++)
            if (names[point].starts_with("rib")) on_ribs += out["force"].col(point);
        by_mode[k++] = out["aero_force_b"];
        check_close(on_ribs, TURNED * Vector3d(out["aero_force_b"].col(0)), 1e-9, 0,
                    std::string("the forces on the ribs' points add up to the wing's, ") + mode);
    }
    check_close(by_mode[0], by_mode[1], 1e-12, 1e-10,
                "the pressure adds up to the force of the panels");
}

void check_a_flat_surface() {
    Contour flat = {VectorXd{{1, 0.6, 0.3, 0, 0.3, 0.6}}, MatrixXd::Zero(6, 3)};
    const int side[] = {0, 1, 1, 0, -1, -1};
    Json surface = surface_of(flat);
    for (int rib = 0; rib < 3; rib++)
        for (int node = 0; node < 6; node++)
            for (int k = 0; k < ALPHA.size(); k++) {
                double cp = -side[node] * 2 * std::sin(ALPHA[k]);
                surface["cp"][rib][node][k] = sc::Numbers(3, cp);
                surface["cf"][rib][node][k] = sc::Numbers(3, 0.01);
            }
    MatrixXd moments[2];
    int k = 0;
    for (const char *mode : {"pressure", "continuous"})
        moments[k++] = evaluate(system_of(pressed(surface, mode)),
                                {"aero_moment_b"})["aero_moment_b"];
    check_close(moments[0], moments[1], 1e-10, 1e-13 * moments[1].cwiseAbs().maxCoeff(),
                "a flat surface whose nodes are the points keeps the moment of the panels");
}

void check_the_linearized_pressure() {
    sc::Model model(system_of(hinged()), {CIRCULATION});
    sc::Numbers dp(model.n_parameters());
    set_part(model, dp, "p.wind_ground", numbers(noise(3, 1, 4)));
    check_linearized(model, with_flaps_at(model, {0.1, -0.05, 0.12}, "2"), model.parameters(),
                     moving_points(model, 2, {"x.pos", "x.vel"}), dp,
                     "a wing flown by pressure linearized through all it holds");
}

void check_a_calm() {
    Wing wing = pressed();
    wing.wind = {0.1, 0, 0};
    sc::Model model(system_of(wing), {symawe_default_vortex_settings()});
    Fields out = evaluate(model, {}, {}, {"p.held_traction", "p.induced_vel"});
    check(out["p.held_traction"].isZero(0) && out["p.induced_vel"].isZero(0),
          "a calm leaves no pattern");
}

void check_what_is_refused() {
    Wing bare = {.mesh = ribbed_mesh(), .conditions = {{"aero_mode", "pressure"}}};
    check_refused([&] { system_of(bare); }, "the surface of its struts' sections",
                  "a wing flown by pressure without a surface");
    Contour far = thick_contour();
    far.y.array() += 3;
    check_refused([&] { sc::Model(system_of(pressed(surface_of(far)))); },
                  "the mesh does not lie on the structure", "a surface far from its points");
}

} // namespace

int main() {
    return run({check_the_pressure_on_points, check_the_sum_of_the_pressure, check_a_flat_surface,
                check_the_linearized_pressure, check_a_calm, check_what_is_refused});
}
