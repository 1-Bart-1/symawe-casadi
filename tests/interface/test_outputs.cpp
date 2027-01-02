/// What a model tells of its wing and tethers: places, rates, angles and loads.
#include "kites.hpp"

namespace {

/// Down the sphere, along the azimuth and radially out at `radial`, a column each.
Matrix3d tangential(const Vector3d &radial) {
    Matrix3d axes;
    axes.col(2) = radial.normalized();
    axes.col(1) = Vector3d::UnitZ().cross(axes.col(2)).normalized();
    axes.col(0) = axes.col(1).cross(axes.col(2));
    return axes;
}

/// The central difference of a `field` along the motion of the model at `x`.
MatrixXd slope(sc::Model &model, const sc::Numbers &x, const sc::Numbers &p,
               const std::string &field) {
    double step = 1e-6;
    VectorXd way = step * rate(model, x, p);
    MatrixXd ahead = evaluate(model, numbers(vector(x) + way), p, {field})[field];
    return (ahead - evaluate(model, numbers(vector(x) - way), p, {field})[field]) / (2 * step);
}

void check_a_flying_wing(sc::Model &model, const sc::Numbers &x, const sc::Numbers &p) {
    Fields out = evaluate(model, x, p, {"wing_pos", "wing_vel", "axes", "omega_b", "elevation",
                                        "azimuth", "distance", "heading", "course", "turn_rate"});
    double elevation = out["elevation"](0), azimuth = out["azimuth"](0);
    Vector3d direction(std::cos(elevation) * std::cos(azimuth),
                       std::cos(elevation) * std::sin(azimuth), std::sin(elevation));
    check_close(out["wing_pos"], out["distance"](0) * direction, 1e-12, 0,
                "a wing is where its spherical coordinates say");

    for (std::string quantity : {"elevation", "azimuth", "distance"})
        check_close(evaluate(model, x, p, {quantity + "_vel"})[quantity + "_vel"],
                    slope(model, x, p, quantity), 1e-6, 0,
                    "the velocity of a wing is the rate of its " + quantity);
    for (auto [quantity, name] : {std::pair("wing_vel", "wing_acc"), {"omega_b", "omega_rate"},
                                  {"vel", "acc"}}) {
        MatrixXd found = evaluate(model, x, p, {name})[name];
        check_close(found, slope(model, x, p, quantity), 0, 1e-5 * found.cwiseAbs().maxCoeff(),
                    std::string(name) + " is the rate of " + quantity);
    }

    Matrix3d tangents = tangential(out["wing_pos"]);
    Matrix3d axes = Eigen::Map<const Matrix3d>(out["axes"].data()); // the wing's, a column each
    Vector3d velocity = out["wing_vel"], nose = -axes.col(0);
    Vector3d zenith = -tangents.col(0), right = -tangents.col(1);
    for (auto [angle, way] : {std::pair("heading", nose), {"course", velocity}})
        check_close(out[angle](0), std::atan2(way.dot(right), way.dot(zenith)), 1e-6, 1e-12,
                    std::string(angle) + " is from zenith to the right as seen from the ground");
    check_close(out["turn_rate"](2), (axes * out["omega_b"].col(0)).dot(tangents.col(2)), 1e-6,
                1e-12, "the turn rate is that about the tether");
}

void check_the_load_of_a_wing(sc::Model &model, const sc::Numbers &x, const sc::Numbers &p) {
    Fields out = evaluate(model, x, p, {"strut_force_le", "strut_force_te", "strut_le", "strut_te",
                                        "aero_force_b", "aero_moment_b"});
    Vector3d force(0, 0, 0), moment(0, 0, 0);
    for (std::string edge : {"le", "te"})
        for (int k = 0; k < out["strut_" + edge].cols(); k++) {
            Vector3d load = out["strut_force_" + edge].col(k);
            force += load;
            moment += Vector3d(out["strut_" + edge].col(k)).cross(load);
        }
    check_close(out["aero_force_b"], force, 1e-7, 0,
                "the aerodynamic force of a wing is that on its points");
    check_close(out["aero_moment_b"], moment, 1e-7, 0, "and so is its moment");
    check(force.norm() > 100, "the wing flies");
}

void check_flying_wings() {
    V3 v3;
    sc::Model kite(v3.system);
    sc::Numbers x = v3.state(kite, 250), p = v3.parameters(kite, 250, true);
    check_a_flying_wing(kite, x, p);
    check_the_load_of_a_wing(kite, x, p);
    sc::Model body(wing_on_a_body(euler(0.3, -0.7, 1.0)));
    check_a_flying_wing(body, state(body, {{"body_vel", {3, -8, 5}}, {"body_omega", {0.5, -1, 2}}}),
                        parameters(body, {{"body_external_moment_b", {5, 3, -4}}}));
}

void check_the_zero_of_the_heading() {
    Vector3d pos(30, 10, 40);
    Matrix3d tangents = tangential(pos), quarter;
    quarter << tangents.col(1), -tangents.col(0), tangents.col(2);
    for (const auto &[axes, heading] : {std::pair(tangents, 0.0), {quarter, PI / 2}})
        check_close(evaluate(wing_on_a_body(Quaterniond(axes), pos), {"heading"})["heading"](0),
                    heading, 1e-6, 1e-9,
                    "a nose down the sphere heads zero and one along the azimuth a quarter turn");
}

void check_the_air_that_meets_a_wing() {
    Fields out = evaluate(wing_on_a_body(), {"angle_of_attack", "side_slip", "apparent_wind_b"},
                          {{"body_vel", {-2, -1, -3}}}, {{"wing_wind_disturbance", {0, 0.5, 0}}});
    check_close(out["apparent_wind_b"], Vector3d(10, 1.5, 3), 1e-6, 1e-12,
                "the air meets a wing by the wind and its own motion");
    check_close(out["angle_of_attack"](0), std::atan2(3, 10), 1e-6, 1e-12,
                "at its angle of attack");
    check_close(out["side_slip"](0), std::atan2(1.5, std::hypot(10, 3)), 1e-6, 1e-12,
                "and side slip");
}

void check_a_tether() {
    Json tether = {{"name", "line"}, {"segments", {"0", "1", "2", "3"}}};
    Fields out = evaluate(system_of(with(hanging_line(4), {{"tethers", {tether}}})),
                          {"stretched_length", "tether_force", "tension"});
    check_close(out["stretched_length"](0), 4 * 1.01, 1e-6, 1e-12,
                "a tether has the length of its segments");
    check_close(out["tether_force"](0), out["tension"].mean(), 1e-6, 1e-12,
                "and their mean tension");
}

} // namespace

int main() {
    return run({check_flying_wings, check_the_zero_of_the_heading,
                check_the_air_that_meets_a_wing, check_a_tether});
}
