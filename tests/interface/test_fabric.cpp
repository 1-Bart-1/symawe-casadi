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
                 {"canopy_model", "membrane"},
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

void check_fabric_as_it_is_cut_is_taut() {
    sc::Model model(triangle());
    sc::Numbers x = state(model), p = parameters(model);
    MatrixXd by_state = matrix(model.linearize(x, p, {"force"}).first);
    for (const Eigen::Vector2d &along : {Eigen::Vector2d(1, 0), {0, 1}}) {
        sc::Numbers change(x.size());
        set_part(model, change, "x.pos",
                 columns_of(stretched(along.x(), along.y()) - stretched(0, 0)));
        Eigen::Matrix2d law;
        law << 1, POISSON, POISSON, 1;
        Eigen::Vector2d borne = STIFFNESS / (1 - POISSON * POISSON) * law * along;
        VectorXd force = by_state * vector(change);
        check_close(Eigen::Vector2d(force[3], force[7]), -0.5 * borne, 1e-9, 1e-6,
                    "fabric in the shape it is cut to answers as taut fabric along each axis");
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

/// A round membrane of `n_rings` rings clamped at its rim, under a pressure of `load` times its
/// stiffness over its radius that stays upright, with a guess of how it bulges.
struct Bulge {
    sc::Model model;
    sc::Numbers guess, p;

    Bulge(int n_rings, double load, double rise, const Json &point = Json::object())
        : model(membrane(n_rings, point)), p(parameters(model, {{"g", {0}}})) {
        Disk disk(n_rings);
        MatrixXd places(3, disk.places.size() - disk.rim.size());
        VectorXd areas = disk.areas();
        for (int k = 0; k < places.cols(); k++) {
            double radius = disk.places[k].norm();
            places.col(k) = disk.places[k] + Vector3d(0, 0, rise * (1 - radius * radius));
            set_column(model, p, "p.external_force", point_name(k),
                       numbers(Vector3d(0, 0, load * STIFFNESS * areas[k])));
        }
        guess = state(model, {{"pos", columns_of(places)}});
    }
    static sc::System membrane(int n_rings, const Json &point) {
        Disk disk(n_rings);
        Json blocks = canopy(disk.places, disk.triangles, disk.rim);
        for (Json &row : blocks["points"]) row.update(point);
        return system_of(blocks);
    }
    sc::Numbers at_rest() {
        symawe_equilibrium_settings settings = symawe_default_equilibrium_settings();
        settings.hold_pose = 0, settings.rtol = 1e-9;
        sc::Balance found = model.find_equilibrium(guess, p, settings);
        check(found.converged(), "a membrane under pressure comes to rest");
        return found.x;
    }
};

void check_a_round_membrane_under_pressure() {
    // Hencky's membrane for a Poisson's ratio of 0.3: the centre rises by
    // 0.65344 (p a / E t)^(1/3) radii and bears 0.4311 E t (p a / E t)^(2/3)
    double load = 1e-4, rise = 0.65344 * std::cbrt(load);
    Bulge bulge(8, load, 0.5 * rise);
    sc::Numbers x = bulge.at_rest();
    check_close(part_of(bulge.model, x, "x.pos")(2, 0), rise, 5e-3, 0,
                "a round membrane bulges as Hencky found");
    MatrixXd tension = evaluate(bulge.model, x, bulge.p, {"face_tension"})["face_tension"];
    check_close(tension.leftCols(6).mean(), 0.4311 * STIFFNESS * std::pow(load, 2.0 / 3), 2e-2,
                0, "the middle of a round membrane is pulled alike all around, as Hencky found");
}

void check_a_flight_of_fabric_settles_at_rest() {
    Bulge bulge(3, 1e-4, 0.01, {{"world_frame_damping", 20.0}});
    MatrixXd balance = part_of(bulge.model, bulge.at_rest(), "x.pos");
    for (symawe_solver solver : {SYMAWE_SOLVER_BDF, SYMAWE_SOLVER_EULER}) {
        bulge.model.run().solver = solver;
        sc::Table flown = flight(bulge.model, bulge.guess, bulge.p, 100, 0.02);
        sc::Numbers last(flown.numbers.end() - bulge.guess.size(), flown.numbers.end());
        check_close(part_of(bulge.model, last, "x.pos"), balance, 0, 1e-7,
                    "damped fabric flies to where it is in balance, by solver " +
                        std::to_string(solver));
    }
}

// ---- fabric between tubes ----

/// The blocks of two tubes of 2 m along x, 1 m apart and clamped at x = 0, with three points
/// riding each and four faces between them, cut `cut` of the width between the tubes.
Json bay(double cut) {
    std::vector<Vector3d> places;
    for (double y : {0.0, 1.0})
        for (double x : {0.0, 1.0, 2.0}) places.emplace_back(x, y, 0);
    Json blocks = canopy(places, {{0, 1, 3}, {1, 4, 3}, {1, 2, 4}, {2, 5, 4}});
    for (Json &face : blocks["canopy_faces"])
        face["rest_lengths"] = {1.0, std::hypot(1.0, cut), cut};
    for (Json &face : {std::ref(blocks["canopy_faces"][1]), std::ref(blocks["canopy_faces"][3])})
        face["rest_lengths"] = {cut, 1.0, std::hypot(1.0, cut)};
    for (int side = 0; side < 2; side++) {
        std::string name = side ? "right" : "left";
        for (double x : {0.0, 2.0})
            blocks["bodies"].push_back(
                {{"name", name + (x ? "_tip" : "_root")}, {"pos_ENU", {x, double(side), 0.0}},
                 {"Q_KA2ENU", {1, 0, 0, 0}}, {"extra_mass", 1.0}, {"fixed", x == 0},
                 {"extra_inertia_KA", {{0.1, 0, 0}, {0, 0.1, 0}, {0, 0, 0.1}}}});
        blocks["tubes"].push_back({{"name", name}, {"bodies", {name + "_root", name + "_tip"}},
                                   {"EA", 1e5}, {"GA", 2e4}, {"GJ", 300}, {"EIy", 800},
                                   {"EIz", 500}});
        for (int k = 0; k < 3; k++) blocks["points"][3 * side + k]["tube"] = name;
    }
    return blocks;
}

void check_fabric_between_tubes() {
    Json blocks = bay(0.98);
    sc::Model model(system_of(blocks));
    sc::Numbers p = parameters(model), x = at_rest(model, p);
    MatrixXd tips = part_of(model, x, "x.body_pos");
    int left = column_of(model, "x.body_pos", "left_tip");
    int right = column_of(model, "x.body_pos", "right_tip");
    check(tips(1, left) > 1e-3 && tips(1, right) < 1 - 1e-3,
          "fabric cut short pulls the tubes it spans together");
    blocks["wings"][0]["canopy_model"] = "none";
    sc::Model bare(system_of(blocks));
    sc::Numbers loads = parameters(bare);
    set_part(bare, loads, "p.external_force",
             columns_of(evaluate(model, x, p, {"force"})["force"]));
    check_close(part_of(bare, at_rest(bare, loads), "x.body_pos"), tips, 1e-7, 1e-9,
                "the tubes bend as under the forces of the fabric on the points that ride them");
}

// ---- points that hang from a kite by fabric alone ----

/// The blocks of two faces at a height of 10 m on a tether, the last point of which, `loose`, is
/// no point of the wing and has the columns of `point`.
Json canopy_on_a_tether(const Json &tether, const Json &point = Json::object()) {
    std::vector<Vector3d> places = {{0, 0, 10}, {1, 0, 10}, {0, 1, 10}, {1, 1, 10}};
    Json blocks = canopy(places, {{0, 1, 2}, {3, 2, 1}});
    blocks["points"][3].update(point);
    blocks["points"].push_back({{"name", "ground"}, {"fixed", true}, {"pos_ENU", {0, 0, 0}},
                                {"extra_mass", 0.0}});
    Json line = hanging_line(1);
    blocks["materials"].push_back(line["materials"][0]);
    blocks["segments"] = line["segments"];
    blocks["segments"][0].update({{"points", {"ground", "p0"}}, {"rest_length", 10.0}});
    blocks["tethers"] = Json::array({with({{"name", "tether"}, {"segments", {"0"}}}, tether)});
    return blocks;
}

void check_fabric_moves_with_its_tether() {
    sc::Model model(system_of(canopy_on_a_tether({{"init_stretched_length", 12.0}})));
    MatrixXd expected(3, 4);
    expected << 0, 1, 0, 1, 0, 0, 1, 1, 12, 12, 12, 12;
    check_close(part_of(model, state(model), "x.pos").leftCols(4), expected, 0, 1e-9,
                "what hangs by fabric moves with the end of the tether that carries it");
}

void check_the_damping_of_a_point_held_by_fabric() {
    double damping = 3, vel = 0.2;
    Json blocks = canopy_on_a_tether(Json::object(), {{"body_frame_damping", damping}});
    sc::Model model(system_of(blocks));
    sc::Numbers x = state(model);
    set_column(model, x, "x.vel", "p3", {0, 0, vel});
    MatrixXd acc = evaluate(model, x, parameters(model, {{"g", {0}}}), {"acc"})["acc"];
    check_close(acc.col(column_of(model, "x.pos", "p3")), Vector3d(0, 0, -damping * vel), 1e-9,
                1e-6, "a point that hangs by fabric is damped against the wing it hangs from");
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
    check_refused([&] { system_of(blocks); }, "must be three",
                  "a face of fabric with four corners");
    check_refused([&] { system_of(canopy(CORNERS, {{0, 1, 2}}, {}, Json::object(), rope)); },
                  "law membrane", "a canopy of a material that is no fabric");
    Json unnamed = canopy(CORNERS, {{0, 1, 2}});
    unnamed["wings"][0].erase("canopy_material");
    check_refused([&] { system_of(unnamed); }, "canopy_material must name the fabric",
                  "a membrane of no material");
    check_refused([&] { triangle({{"rest_lengths", {1, 1, 2.5}}}); }, "sides of a triangle",
                  "fabric cut to sides that close no triangle");
}

void check_a_run_of_fabric_that_cannot_be() {
    sc::Model model(triangle());
    check(model.check_run().empty(), "nothing is suspicious of fabric as it is read");
    check(model.check_run({}, parameters(model, {{"face_damping", {-1}}}))
              == "p.face_damping of face0 is negative", "a negative damping of fabric is told of");
    check_refused([&] { model.check_run({}, parameters(model, {{"face_rest_lengths",
                                                                {1, 1, 2.5}}})); },
                  "p.face_rest_lengths of face0 must be the sides of a triangle",
                  "a run of fabric whose sides were set to close no triangle");
}

} // namespace

int main() {
    return run({check_the_three_states_of_fabric, check_fabric_moving_as_one_piece,
                check_the_damping_of_fabric, check_the_derivatives_of_fabric,
                check_fabric_as_it_is_cut_is_taut, check_the_weight_of_fabric,
                check_a_round_membrane_under_pressure, check_a_flight_of_fabric_settles_at_rest,
                check_fabric_between_tubes,
                check_fabric_moves_with_its_tether, check_the_damping_of_a_point_held_by_fabric,
                check_fabric_read_back, check_fabric_that_cannot_be,
                check_a_run_of_fabric_that_cannot_be});
}
