/// Fabric: the triangles of a canopy, which bear tension only.
#include <set>

#include "kites.hpp"

namespace {

constexpr double STIFFNESS = 1.5e5, POISSON = 0.3, AREAL_DENSITY = 0.17, DAMPING = 40;
constexpr double SLACK_FRAC = 1e-4; // of its taut stiffness that wrinkled fabric keeps
const Json FABRIC = {{"name", "fabric"}, {"law", "membrane"},
                     {"parameters", {{"areal_density", AREAL_DENSITY},
                                     {"membrane_stiffness", STIFFNESS}}}};
using Triangles = std::vector<std::array<int, 3>>;

std::string point_name(int k) { return "p" + std::to_string(k); }

/// The blocks of a canopy of `triangles` between points at `places`, those `held` fixed, each
/// face with the columns of `face`.
Json canopy(const std::vector<Vector3d> &places, const Triangles &triangles,
            const std::set<int> &held = {}, const Json &face = Json::object(),
            const Json &material = FABRIC) {
    Json points, faces;
    for (size_t k = 0; k < places.size(); k++)
        points.push_back({{"name", point_name(k)}, {"pos_ENU", json(places[k])},
                          {"fixed", held.contains(k)}, {"extra_mass", 0.0}});
    for (size_t k = 0; k < triangles.size(); k++) {
        Json corners;
        for (int corner : triangles[k]) corners.push_back(point_name(corner));
        faces.push_back(with({{"name", "face" + std::to_string(k)}, {"wing", "canopy"},
                              {"points", corners}}, face));
    }
    Json wing = {{"name", "canopy"}, {"canopy_material", material["name"]},
                 {"aero_mode", "none"}, {"dynamics_type", "PARTICLE_DYNAMICS"},
                 {"origin_idx", "p0"}, {"z_ref_points", {"p0", "p1"}},
                 {"y_ref_points", {"p0", "p2"}}};
    return {{"materials", {material}}, {"points", points}, {"wings", {wing}},
            {"canopy_faces", faces}};
}

const std::vector<Vector3d> CORNERS = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};

/// One triangle with sides of 1 m along x and y.
sc::System triangle(const Json &face = Json::object()) {
    return system_of(canopy(CORNERS, {{0, 1, 2}}, {}, face));
}

sc::Numbers columns_of(const MatrixXd &values) {
    return sc::Numbers(values.data(), values.data() + values.size());
}

/// The forces on the corners and the principal membrane forces of a triangle whose corners are
/// at the columns of `pos` and move at those of `vel`.
Fields loaded(const MatrixXd &pos, const MatrixXd &vel = MatrixXd::Zero(3, 3),
              const Json &face = Json::object()) {
    return evaluate(triangle(face), {"force", "face_tension"},
                    {{"pos", columns_of(pos)}, {"vel", columns_of(vel)}}, {{"g", {0}}});
}

MatrixXd stretched(double along_x, double along_y) {
    return Vector3d(along_x, along_y, 1).asDiagonal() * MatrixXd(Eigen::Map<const MatrixXd>(
        CORNERS[0].data(), 3, 3));
}

/// The membrane forces along x and y [N/m] of taut fabric stretched by `stretch` along them.
Eigen::Vector2d taut_tension(const Eigen::Vector2d &stretch) {
    Eigen::Vector2d strain = 0.5 * (stretch.cwiseAbs2().array() - 1);
    Eigen::Matrix2d law;
    law << 1, POISSON, POISSON, 1;
    return STIFFNESS / (1 - POISSON * POISSON) * law * strain;
}

/// Check that a triangle stretched by `stretch` along x and y bears the membrane forces `borne`
/// [N/m] along them.
void check_borne(const Eigen::Vector2d &stretch, const Eigen::Vector2d &borne,
                 const std::string &what) {
    Fields found = loaded(stretched(stretch.x(), stretch.y()));
    MatrixXd expected = MatrixXd::Zero(3, 3);
    expected(0, 1) = -0.5 * borne.x() * stretch.x();
    expected(1, 2) = -0.5 * borne.y() * stretch.y();
    expected.col(0) = -expected.col(1) - expected.col(2);
    check_close(found["force"], expected, 1e-9, 1e-9, what);
    check_close(found["face_tension"], Eigen::Vector2d(borne.minCoeff(), borne.maxCoeff()), 1e-9,
                1e-6, what + ", as its principal forces say");
}

void check_the_three_states_of_fabric() {
    Eigen::Vector2d taut(1.05, 1.02), wrinkled(1.05, 0.9), slack(0.8, 0.8);
    check_borne(taut, taut_tension(taut), "fabric pulled both ways is in plane stress");
    Eigen::Vector2d along(STIFFNESS * 0.5 * (wrinkled.x() * wrinkled.x() - 1), 0);
    check_borne(wrinkled, (1 - SLACK_FRAC) * along + SLACK_FRAC * taut_tension(wrinkled),
                "fabric pulled one way and pushed the other bears the pull alone");
    check_borne(slack, SLACK_FRAC * taut_tension(slack), "fabric pushed both ways bears nothing");
}

void check_fabric_moving_as_one_piece() {
    Quaterniond turned = euler(0.4, -1.1, 2.3);
    Vector3d spin(0.7, -0.4, 1.2);
    MatrixXd pos(3, 3), vel(3, 3);
    for (int k = 0; k < 3; k++) {
        Vector3d place = turned * CORNERS[k] + Vector3d(3, -2, 5);
        pos.col(k) = place, vel.col(k) = spin.cross(place) + Vector3d(1, 2, -3);
    }
    check_close(loaded(pos, vel, {{"damping", DAMPING}})["force"], MatrixXd::Zero(3, 3), 0,
                1e-9 * STIFFNESS, "fabric that moves and turns as one piece bears nothing");
}

void check_the_damping_of_fabric() {
    double rate = 0.3;
    MatrixXd vel = MatrixXd::Zero(3, 3), expected = MatrixXd::Zero(3, 3);
    vel(0, 1) = rate;
    expected(0, 1) = -0.5 * DAMPING * rate, expected(0, 0) = -expected(0, 1);
    check_close(loaded(stretched(1, 1), vel, {{"damping", DAMPING}})["force"], expected, 1e-9,
                1e-6, "fabric resists the rate of its strain by its damping");
}

void check_the_derivatives_of_fabric() {
    sc::Model model(triangle({{"damping", DAMPING}}));
    sc::Numbers p = parameters(model);
    for (auto [along_x, along_y] : {std::pair(1.05, 1.02), {1.05, 0.9}}) {
        MatrixXd pos = stretched(along_x, along_y) + 0.01 * noise(3, 3, 1);
        sc::Numbers x = state(model, {{"pos", columns_of(pos)},
                                      {"vel", columns_of(0.1 * noise(3, 3, 2))}});
        check_linearized(model, x, p, columns_of(noise(x.size(), 1, 3)),
                         columns_of(1e-3 * noise(p.size(), 1, 4).cwiseAbs()),
                         "the derivatives of fabric are those of its forces");
    }
}

void check_the_weight_of_fabric() {
    MatrixXd mass = evaluate(triangle(), {"mass"})["mass"];
    check_close(mass, MatrixXd::Constant(1, 3, AREAL_DENSITY * 0.5 / 3), 1e-12, 0,
                "each corner of a face carries a third of its fabric");
}

// ---- a round membrane under pressure ----

/// A disk of `n_rings` rings of triangles about its centre, the first point, with a radius of
/// 1 m; the points of the last ring are its rim.
struct Disk {
    std::vector<Vector3d> places = {Vector3d::Zero()};
    Triangles triangles;
    std::set<int> rim;

    explicit Disk(int n_rings) {
        auto first_of = [](int ring) { return ring ? 1 + 3 * ring * (ring - 1) : 0; };
        auto node = [&](int ring, int k) {
            return ring ? first_of(ring) + k % (6 * ring) : 0;
        };
        for (int ring = 1; ring <= n_rings; ring++)
            for (int k = 0; k < 6 * ring; k++) {
                double angle = 2 * PI * k / (6 * ring), radius = double(ring) / n_rings;
                places.emplace_back(radius * std::cos(angle), radius * std::sin(angle), 0);
                if (ring == n_rings) rim.insert(places.size() - 1);
            }
        for (int ring = 1; ring <= n_rings; ring++)
            for (int sector = 0; sector < 6; sector++)
                for (int k = 0; k < ring; k++) {
                    int outer = sector * ring + k, inner = sector * (ring - 1) + k;
                    triangles.push_back({node(ring, outer), node(ring, outer + 1),
                                         node(ring - 1, inner)});
                    if (k + 1 < ring)
                        triangles.push_back({node(ring - 1, inner), node(ring, outer + 1),
                                             node(ring - 1, inner + 1)});
                }
    }
    /// The share of the flat disk's area [m^2] that each point carries.
    VectorXd areas() const {
        VectorXd area = VectorXd::Zero(places.size());
        for (const std::array<int, 3> &corners : triangles) {
            Vector3d side = places[corners[1]] - places[corners[0]];
            double third = side.cross(places[corners[2]] - places[corners[0]]).norm() / 6;
            for (int corner : corners) area[corner] += third;
        }
        return area;
    }
};

void check_a_round_membrane_under_pressure() {
    // Hencky's membrane, clamped at its rim, for a Poisson's ratio of 0.3: the centre rises by
    // 0.65344 (p a / E t)^(1/3) radii and bears 0.4311 E t (p a / E t)^(2/3)
    double load = 1e-4, rise = 0.65344 * std::cbrt(load);
    Disk disk(8);
    sc::Model model(system_of(canopy(disk.places, disk.triangles, disk.rim)));
    sc::Numbers p = parameters(model, {{"g", {0}}});
    MatrixXd guess(3, disk.places.size() - disk.rim.size());
    VectorXd areas = disk.areas();
    for (int k = 0; k < guess.cols(); k++) {
        guess.col(k) = disk.places[k] + Vector3d(0, 0, 0.5 * rise * (1 - disk.places[k].norm()));
        set_column(model, p, "p.external_force", point_name(k),
                   numbers(Vector3d(0, 0, load * STIFFNESS * areas[k])));
    }
    symawe_equilibrium_settings settings = symawe_default_equilibrium_settings();
    settings.hold_pose = 0, settings.rtol = 1e-9;
    sc::Balance found =
        model.find_equilibrium(state(model, {{"pos", columns_of(guess)}}), p, settings);
    check(found.converged(), "a membrane under pressure comes to rest");
    check_close(part_of(model, found.x, "x.pos")(2, 0), rise, 5e-3, 0,
                "a round membrane bulges as Hencky found");
    double tension = evaluate(model, found.x, p, {"face_tension"})["face_tension"]
                         .leftCols(6).mean();
    check_close(tension, 0.4311 * STIFFNESS * std::pow(load, 2.0 / 3), 2e-2, 0,
                "the middle of a round membrane is pulled alike all around, as Hencky found");
}

// ---- documents ----

void check_fabric_read_back() {
    sc::System system = triangle({{"damping", DAMPING}, {"poisson_ratio", 0.2},
                                  {"rest_lengths", {0.9, 1.3, 1.1}}});
    sc::System read_back(system.document("canopy"), SETTINGS.dump());
    Parts motion = {{"pos", columns_of(stretched(1.05, 0.98))},
                    {"vel", columns_of(noise(3, 3, 5))}};
    check_close(evaluate(read_back, {"force"}, motion)["force"],
                evaluate(system, {"force"}, motion)["force"], 1e-12, 0,
                "fabric reads back as it was written, with the shape it is cut to");
}

void check_fabric_that_cannot_be() {
    std::vector<Vector3d> square = CORNERS;
    square.emplace_back(1, 1, 0);
    Json rope = {{"name", "rope"}, {"law", "linear"},
                 {"parameters", {{"density", 724.0}, {"youngs_modulus", 1e9}}}};
    Json blocks = canopy(square, {{0, 1, 2}});
    blocks["canopy_faces"][0]["points"].push_back("p3");
    check_refused([&] { system_of(blocks); }, "must be three", "a face of fabric with four corners");
    check_refused([&] { system_of(canopy(CORNERS, {{0, 1, 2}}, {}, Json::object(), rope)); },
                  "law membrane", "a canopy of a material that is no fabric");
    check_refused([&] { triangle({{"rest_lengths", {1, 1, 2.5}}}); }, "sides of a triangle",
                  "fabric cut to sides that close no triangle");
}

} // namespace

int main() {
    return run({check_the_three_states_of_fabric, check_fabric_moving_as_one_piece,
                check_the_damping_of_fabric, check_the_derivatives_of_fabric,
                check_the_weight_of_fabric, check_a_round_membrane_under_pressure,
                check_fabric_read_back, check_fabric_that_cannot_be});
}
