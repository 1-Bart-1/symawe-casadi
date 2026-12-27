/// Kites turned to a place of the sky, as a system is placed and as a state is turned.
#include "kites.hpp"

namespace {

constexpr double DEGREE = PI / 180;

MatrixXd distances(const MatrixXd &points) {
    MatrixXd found(points.cols(), points.cols());
    for (int i = 0; i < points.cols(); i++)
        for (int j = 0; j < points.cols(); j++)
            found(i, j) = (points.col(i) - points.col(j)).norm();
    return found;
}

const char *THERE = "{transforms: [{elevation: 50, azimuth: -30, heading: 20}]}";
const char *THERE_AT_RATES = "{transforms: [{elevation: 50, azimuth: -30, heading: 20, "
                             "elevation_vel: 3, azimuth_vel: -5, turn_rate: 10}]}";

void check_a_flying_kite(sc::Model &model, const sc::Numbers &x, const sc::Numbers &p) {
    sc::Numbers turned = model.reposition(x, THERE);
    MatrixXd before = evaluate(model, x, p, {"pos"})["pos"];
    Fields after = evaluate(model, turned, p, {"pos", "elevation", "azimuth", "heading"});
    Vector3d angles(after["elevation"](0), after["azimuth"](0), after["heading"](0));
    check_close(angles / DEGREE, Vector3d(50, -30, 20), 1e-6, 0,
                "a repositioned wing has its direction and heading");
    check_close(distances(after["pos"]), distances(before), 0, 1e-9, "and its shape");
    check((after["pos"] - before).cwiseAbs().maxCoeff() > 1, "and is elsewhere");

    sc::Numbers calm = p;
    set_part(model, calm, "p.wind_ground", {0});
    std::vector<std::string> felt = {"omega_b", "turn_rate", "distance_vel", "tension"};
    Fields here = evaluate(model, x, calm, felt), there = evaluate(model, turned, calm, felt);
    for (const std::string &name : felt)
        check_close(there[name], here[name], 0, 1e-8 * here[name].cwiseAbs().maxCoeff() + 1e-9,
                    "a repositioned kite feels the same " + name);

    Fields moving = evaluate(model, model.reposition(x, THERE_AT_RATES, true), p,
                             {"elevation_vel", "azimuth_vel", "distance_vel", "turn_rate"});
    Vector3d rates(moving["elevation_vel"](0), moving["azimuth_vel"](0), moving["distance_vel"](0));
    check_close(rates / DEGREE, Vector3d(3, -5, 0), 1e-6, 1e-9,
                "a repositioned wing moves at the rates it is given");
    // the azimuth's rate about the vertical has a part about the radial
    check_close(moving["turn_rate"](2) / DEGREE, 10 - 5 * std::sin(50 * DEGREE), 1e-6, 0,
                "and turns at its own");
}

void check_flying_kites() {
    V3 v3;
    sc::Model kite(v3.system);
    check_a_flying_kite(kite, v3.state(kite, 250), v3.parameters(kite, 250, true));
    sc::Model body(wing_on_a_body());
    check_a_flying_kite(body, state(body, {{"body_vel", {3, -8, 5}}, {"body_omega", {0.5, -1, 2}}}),
                        body.parameters());
}

/// Two weights above each other on a line of points, and a body beside them.
sc::System chain() {
    Json points;
    for (auto [name, height] : {std::pair("ground", 0), {"low", 5}, {"high", 8}})
        points.push_back({{"name", name}, {"pos_ENU", {0, 0, height}}, {"fixed", height == 0},
                          {"extra_mass", 1.0}});
    Json body = {{"name", "body"}, {"pos_ENU", {0, 3, 0}}, {"Q_KA2ENU", {1, 0, 0, 0}},
                 {"extra_mass", 1.0}, {"extra_inertia_KA", {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}},
                 {"com_offset_b", {1.0, 0, 0}}};
    return system_of({{"points", points}, {"bodies", {body}}});
}

void check_the_base_of_a_transform() {
    sc::System system = chain();
    system.place("{transforms: [{name: lower, elevation: 0, azimuth: 90, base_point: ground, "
                 "base_pos: [1, 0, 0], rot_point: low, points: [ground, low]}, "
                 "{elevation: 0, azimuth: 0, base_transform: lower, rot_point: high, "
                 "points: [high]}]}");
    check_close(evaluate(system, {"pos"})["pos"],
                MatrixXd{{1, 1, 4}, {0, 5, 5}, {0, 0, 0}}, 0, 1e-12,
                "a transform can turn about what another turns");
    for (auto [transform, message] :
         {std::pair("{azimuth: 0, base_point: ground, rot_point: low}", "elevation is missing"),
          {"{elevation: 0, azimuth: 0, rot_point: low}", "base_point"},
          {"{elevation: 0, azimuth: 0, base_point: ground}", "rot_point or the body"},
          {"{elevation: 0, azimuth: 0, base_point: ground, rot_point: ground}", "at its base"}}) {
        sc::Model model(chain());
        std::string document = std::string("{transforms: [") + transform + "]}";
        check_refused([&] { model.reposition({}, document); }, message, transform);
    }
}

void check_a_turned_body() {
    sc::System system = chain();
    system.place("{transforms: [{elevation: 0, azimuth: 0, heading: 180, base_point: ground, "
                 "body: body, bodies: [body]}]}");
    Fields out = evaluate(system, {"x.body_pos", "x.body_quat"});
    VectorXd q = out["x.body_quat"].col(0);
    Vector3d nose = Quaterniond(q[0], q[1], q[2], q[3]) * Vector3d::UnitX();
    check_close(nose, Vector3d(0, 0, 1), 0, 1e-12, "a body heads with its nose up the sphere");
    check_close(out["x.body_pos"] + nose, Vector3d(3, 0, 0), 0, 1e-12,
                "and is turned by its centre of mass");
}

void check_a_fixed_point() {
    sc::Model model(chain());
    auto ground = [&] {
        return vector(model.system().component("points", "ground").numbers("pos"));
    };
    sc::Numbers turned = model.reposition(
        model.initial_state(), "{transforms: [{elevation: 0, azimuth: 90, base_point: low, "
                               "rot_point: ground, points: [ground, high]}]}");
    check_close(evaluate(model, turned, {}, {"pos"})["pos"],
                MatrixXd{{0, 0, 0}, {5, 0, -3}, {5, 5, 5}}, 0, 1e-12,
                "a fixed point that a transform names is moved");
    check_close(ground(), Vector3d(0, 5, 5), 0, 1e-12, "where the model holds it");
    model.start(turned);
    model.step(0.1);
    check_close(ground(), Vector3d(0, 5, 5), 0, 1e-12, "for the flight from there");
    sc::Model left(chain());
    left.reposition({}, "{transforms: [{elevation: 0, azimuth: 90, base_point: ground, "
                        "rot_point: low}]}");
    check(left.system().component("points", "ground").numbers("pos") == sc::Numbers{0, 0, 0},
          "others stay");
}

void check_the_frame_along_a_line() {
    Vector3d x_dir(1, 2, -0.5), ref(0.3, -0.2, 4), along = x_dir.normalized();
    Vector3d square = (ref - ref.dot(along) * along).normalized(), stretched = 3 * x_dir;
    double quat[4];
    sc::check(symawe_frame_quaternion(Vector3d(1, 0, 0).data(), Vector3d(0, 0, 2).data(), 0, quat));
    check_close(Eigen::Map<Eigen::Vector4d>(quat), Eigen::Vector4d(1, 0, 0, 0), 0, 1e-15,
                "the frame along x is not turned");
    for (int ref_is_y : {0, 1}) {
        sc::check(symawe_frame_quaternion(stretched.data(), ref.data(), ref_is_y, quat));
        Matrix3d axes = Quaterniond(quat[0], quat[1], quat[2], quat[3]).toRotationMatrix();
        check_close(axes.determinant(), 1, 1e-6, 0, "a frame is right-handed");
        check_close(axes.col(0), along, 0, 1e-14, "a frame lies along its line");
        check_close(axes.col(ref_is_y ? 1 : 2), square, 0, 1e-14,
                    "with its other axis toward the reference");
        Vector3d back = -2 * x_dir;
        check_refused([&] {
            sc::check(symawe_frame_quaternion(x_dir.data(), back.data(), ref_is_y, quat));
        }, "not along it", "a reference along the line");
    }
}

} // namespace

int main() {
    return run({check_flying_kites, check_the_base_of_a_transform, check_a_turned_body,
                check_a_fixed_point, check_the_frame_along_a_line});
}
