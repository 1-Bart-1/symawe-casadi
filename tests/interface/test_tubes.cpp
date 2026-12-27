/// Tubes between bodies: beams and springs, how inflated ones soften, and their laws as functions.
#include "kites.hpp"

namespace {

constexpr double LENGTH = 2, EA = 1e5, GA = 2e4, GJ = 300, EIY = 800, EIZ = 500, SHEAR = 8.0 / 9;
constexpr double AXIAL = 3e4, SHEARING = 2e4, TORSION = 300, BENDING = 800;
constexpr double RADIUS = 0.1, PRESSURE = 4e4, MEMBRANE = 5e4;
const Json TIMOSHENKO = {{"EA", EA}, {"GA", GA}, {"GJ", GJ}, {"EIy", EIY}, {"EIz", EIZ},
                         {"shear_coeff", SHEAR}};
const Json SPRINGS = {{"stiffness_axial", AXIAL}, {"stiffness_shear", SHEARING},
                      {"stiffness_torsion", TORSION}, {"stiffness_bending", BENDING}};
const std::vector<std::pair<std::string, Json>> MODELS = {
    {"timoshenko", TIMOSHENKO}, {"timoshenko_energy", TIMOSHENKO}, {"elastic", SPRINGS},
    {"elastic_energy", SPRINGS}};
const Vector3d ANCHOR_A(0.1, 0.2, 0), ANCHOR_B(-0.3, 0.1, 0.2);
const Json ANCHORS = {{"anchor_a", json(ANCHOR_A)}, {"anchor_b", json(ANCHOR_B)}};

Json of_model(const std::string &model, const Json &more = Json::object()) {
    for (const auto &[name, numbers] : MODELS)
        if (name == model) return with(with(numbers, {{"model", model}}), more);
    throw sc::Error("no model " + model);
}

/// Two bodies joined by a `tube`, along x but for the turn of the whole, the first of them held
/// where they are `clamped`.
sc::System two_bodies(const Json &tube, bool clamped = true,
                      const Quaterniond &turned = Quaterniond::Identity(),
                      const Json &materials = Json::array()) {
    Json bodies;
    for (auto [name, x] : {std::pair("root", 0.0), {"tip", LENGTH}})
        bodies.push_back({{"name", name}, {"pos_ENU", json(Vector3d(turned * Vector3d(x, 0, 0)))},
                          {"Q_KA2ENU", json(turned)}, {"extra_mass", 1.0},
                          {"extra_inertia_KA", {{0.1, 0, 0}, {0, 0.2, 0}, {0, 0, 0.3}}},
                          {"fixed", clamped && x == 0}});
    Json blocks = {{"points", {{{"name", "ground"}, {"pos_ENU", {0, 0, -5}}, {"fixed", true},
                                {"extra_mass", 0.0}}}},
                   {"bodies", bodies},
                   {"tubes", {with({{"name", "tube"}, {"bodies", {"root", "tip"}}}, tube)}}};
    if (!materials.empty()) blocks["materials"] = materials;
    return system_of(blocks);
}

/// Position and turn, as a rotation vector, of the loaded tip where it rests.
struct Tip {
    Vector3d pos, turn;
};
Tip tip_at_rest(const sc::System &system, const Vector3d &force, const Vector3d &moment) {
    sc::Model model(system);
    sc::Numbers p = parameters(model, {{"g", {0}}});
    set_column(model, p, "p.body_external_force", "tip", numbers(force));
    set_column(model, p, "p.body_external_moment_b", "tip", numbers(moment));
    sc::Numbers x = at_rest(model, p);
    int tip = column_of(model, "x.body_quat", "tip");
    Eigen::AngleAxisd turn(rotation(part_of(model, x, "x.body_quat").col(tip)));
    return {part_of(model, x, "x.body_pos").col(tip), turn.angle() * turn.axis()};
}
Tip pulled(const sc::System &system, const Vector3d &force) {
    return tip_at_rest(system, force, {0, 0, 0});
}
Tip twisted(const sc::System &system, const Vector3d &moment) {
    return tip_at_rest(system, {0, 0, 0}, moment);
}

// ---- beams and springs ----

/// The deflection [m] of the tip of a beam under a force of 2 N across it.
double cantilever(double length, double rigidity) {
    return 2 * (std::pow(length, 3) / (3 * rigidity) + length / (SHEAR * GA));
}

void check_the_bending_of_a_beam() {
    for (const char *model : {"timoshenko", "timoshenko_energy"})
        for (auto [axis, rigidity] : {std::pair(1, EIZ), {2, EIY}})
            check_close(pulled(two_bodies(of_model(model)), 2 * Vector3d::Unit(axis)).pos[axis],
                        cantilever(LENGTH, rigidity), 1e-3, 0,
                        "a tube bends about each axis with its own rigidity");
}

void check_each_spring() {
    for (const char *model : {"elastic", "elastic_energy"}) {
        sc::System system = two_bodies(of_model(model));
        check_close(pulled(system, {3, 0, 0}).pos.x() - LENGTH, 3 / AXIAL, 1e-6, 1e-12,
                    "an elastic tube stretches by its stiffness");
        for (auto [axis, stiffness] : {std::pair(0, TORSION), {1, BENDING}, {2, BENDING}})
            check_close(twisted(system, Vector3d::Unit(axis)).turn[axis], 1 / stiffness, 1e-5, 0,
                        "each spring of an elastic tube gives by its stiffness");
    }
}

void check_a_tube_moving_as_one_piece() {
    Vector3d spin(0.5, 1, -2), drift(1, 2, 3);
    Quaterniond turned = euler(0.3, 0.8, -1.2);
    MatrixXd vel(3, 2);
    vel << drift, drift + spin.cross(turned * Vector3d(LENGTH, 0, 0));
    Vector3d omega = turned.conjugate() * spin;
    for (const auto &[model, _] : MODELS) {
        sc::System system =
            two_bodies(of_model(model, with(ANCHORS, {{"damping", 0.5}})), false, turned);
        Fields out = evaluate(system, {"body_force", "body_moment"},
                              {{"body_vel", numbers(vel.reshaped())},
                               {"body_omega", numbers(omega.replicate(2, 1))}});
        check(out["body_force"].cwiseAbs().maxCoeff() < 1e-8
                  && out["body_moment"].cwiseAbs().maxCoeff() < 1e-8,
              "a tube moving as one piece puts no load on its bodies: " + model);
    }
}

void check_a_deformed_tube() {
    MatrixXd pos = 0.05 * noise(3, 2, 3), vel = noise(3, 2, 4), omega = noise(3, 2, 5);
    pos(0, 1) += LENGTH;
    MatrixXd vectors = 0.2 * noise(3, 2, 6), quat(4, 2), ends(3, 2);
    std::vector<Quaterniond> turns;
    for (int k = 0; k < 2; k++) {
        turns.push_back(turn_by(vectors.col(k)));
        quat.col(k) << turns[k].w(), turns[k].vec();
        ends.col(k) = pos.col(k) + turns[k] * (k ? ANCHOR_B : ANCHOR_A);
    }
    Parts motion = {{"body_pos", numbers(pos.reshaped())}, {"body_quat", numbers(quat.reshaped())},
                    {"body_vel", numbers(vel.reshaped())},
                    {"body_omega", numbers(omega.reshaped())}};
    Vector3d chord = ends.col(1) - ends.col(0);
    double rest = (Vector3d(LENGTH, 0, 0) + ANCHOR_B - ANCHOR_A).norm();
    for (const auto &[model, _] : MODELS) {
        auto loads = [&](double damping) {
            Json tube = of_model(model, with(ANCHORS, {{"damping", damping}}));
            return evaluate(two_bodies(tube, false), {"body_force", "body_moment"}, motion);
        };
        Fields still = loads(0), damped = loads(0.01);
        MatrixXd force = still["body_force"], about_origin = still["body_moment"];
        check_close(force.rowwise().sum(), Vector3d(0, 0, 0), 0, 1e-9 * force.cwiseAbs().maxCoeff(),
                    "a deformed tube pushes its bodies apart in balance: " + model);
        double gained = 0;
        for (int k = 0; k < 2; k++) {
            about_origin.col(k) += Vector3d(pos.col(k)).cross(Vector3d(force.col(k)));
            Vector3d moment = damped["body_moment"].col(k) - still["body_moment"].col(k);
            gained += (damped["body_force"].col(k) - force.col(k)).dot(vel.col(k))
                      + moment.dot(turns[k] * Vector3d(omega.col(k)));
        }
        // the Timoshenko element takes its shear force's couple over the rest length
        Vector3d couple =
            chord.normalized().cross(Vector3d(force.col(1))) * (chord.norm() - rest);
        if (model != "timoshenko") couple.setZero();
        check_close(about_origin.rowwise().sum(), couple, 1e-7,
                    1e-9 * about_origin.cwiseAbs().maxCoeff(), "and turns them so: " + model);
        check(gained < -1, "and its damping takes their energy: " + model);
    }
}

/// Strain energy [J] of the Timoshenko tube of `two_bodies` at finite rotations.
double strain_energy(const MatrixXd &pos, const std::array<Matrix3d, 2> &turns) {
    Vector3d chord = pos.col(1) - pos.col(0), y = turns[0].col(1);
    Matrix3d frame;
    frame.col(0) = chord.normalized();
    frame.col(1) = (y - y.dot(frame.col(0)) * frame.col(0)).normalized();
    frame.col(2) = frame.col(0).cross(frame.col(1));
    Vector3d ends[2];
    for (int k = 0; k < 2; k++) {
        Matrix3d gap = frame.transpose() * turns[k];
        ends[k] = 0.5 * Vector3d(gap(2, 1) - gap(1, 2), gap(0, 2) - gap(2, 0),
                                 gap(1, 0) - gap(0, 1));
    }
    auto shear = [](double bending) {
        return 1 / (LENGTH * LENGTH / (12 * bending) + 1 / (SHEAR * GA));
    };
    Vector3d bent = (ends[1] - ends[0]) / LENGTH, sheared = (ends[0] + ends[1]) / 2;
    VectorXd strains(6), rigidities(6);
    strains << (chord.norm() - LENGTH) / LENGTH, bent, sheared.tail(2);
    rigidities << EA, GJ, EIY, EIZ, shear(EIY), shear(EIZ);
    return LENGTH / 2 * rigidities.dot(strains.cwiseAbs2());
}

void check_the_energy_of_an_undamped_tube() {
    sc::Model model(two_bodies(of_model("timoshenko_energy"), false));
    model.run().abs_tol = model.run().rel_tol = 1e-10;
    sc::Table states = flight(model, state(model, {{"body_omega", {0, 3, 0, 0, -3, 4}}}),
                              parameters(model, {{"g", {0}}}), 40, 0.01);
    double most = 0;
    for (int k = 0; k < states.count; k++) {
        sc::Numbers x = states.column(k);
        MatrixXd quat = part_of(model, x, "x.body_quat"), omega = part_of(model, x, "x.body_omega");
        double strain = strain_energy(part_of(model, x, "x.body_pos"),
                                      {rotation(quat.col(0)).toRotationMatrix(),
                                       rotation(quat.col(1)).toRotationMatrix()});
        double moving = 0.5 * part_of(model, x, "x.body_vel").squaredNorm()
                        + 0.5 * Vector3d(0.1, 0.2, 0.3).dot(omega.cwiseAbs2().rowwise().sum());
        check_close(strain + moving, 0.5 * (0.2 * 18 + 0.3 * 16), 1e-6, 0,
                    "an undamped tube keeps its energy at large rotations");
        most = std::max(most, strain);
    }
    check(most > 1, "the tube is strained");
}

void check_the_reach_of_a_tube() {
    Json short_tube = with(TIMOSHENKO, {{"anchor_a", {0.5, 0, 0}}});
    double whole = pulled(two_bodies(TIMOSHENKO), {0, 0, 2}).pos.z();
    double reached = pulled(two_bodies(short_tube), {0, 0, 2}).pos.z();
    check_close(reached, cantilever(LENGTH - 0.5, EIY), 1e-3, 0,
                "a tube reaches from anchor to anchor");
    check(whole > 1.5 * reached, "which bends less than the whole");
}

void check_springs_that_soften() {
    Json laws = {{"torsion_law", {{"softening", "arctangent"}, {"limit", 1.0}}},
                 {"bending_law", {{"softening", "exponential"}, {"limit", 2.0}}}};
    for (const char *model : {"elastic", "elastic_energy"}) {
        sc::System system = two_bodies(of_model(model, laws));
        check_close(std::atan(TORSION * twisted(system, {0.5, 0, 0}).turn[0]), 0.5, 1e-5, 0,
                    "the torsion of springs softens by its law");
        for (int axis : {1, 2}) {
            double turn = twisted(system, 0.75 * Vector3d::Unit(axis)).turn[axis];
            check_close(2 * (1 - std::exp(-BENDING * turn / 2)), 0.75, 1e-5, 0,
                        "the bending of springs softens by its law");
            check(turn > 1.2 * 0.75 / BENDING, "so that they turn further");
        }
        check_refused([&] { two_bodies(of_model(model, {{"bending_law", "breukels"}})); },
                      "breukels, none of", "a law of inflated tubes for springs");
    }
}

void check_a_split_tube(int n_parts) {
    sc::System whole = two_bodies(of_model("elastic")), split = two_bodies(of_model("elastic"));
    split.split_tubes(n_parts);
    check(split.count("tubes") == n_parts, "a tube is split into the parts asked for");
    check_close(pulled(split, {3, 0, 0}).pos, pulled(whole, {3, 0, 0}).pos, 1e-9, 0,
                "a split tube stretches as the whole");
    // each joint, at the far end of its part, turns by the moment about it
    VectorXd arms = LENGTH / n_parts * VectorXd::LinSpaced(n_parts, 0, n_parts - 1);
    for (int axis = 0; axis < 3; axis++) {
        Vector3d moment = Vector3d::Unit(axis);
        Tip found = twisted(split, moment);
        check_close(found.turn, twisted(whole, moment).turn, 1e-5, 1e-9,
                    "a split tube turns as the whole");
        Vector3d sag = moment.cross(Vector3d::UnitX()) * arms.sum() / (n_parts * BENDING);
        check_close(found.pos - Vector3d(LENGTH, 0, 0), sag, 1e-7, 1e-6,
                    "and sags as a row of stiffer ones");
    }
    // under a force on the tip the shear springs add up as well
    Vector3d pos = pulled(split, {0, 0, 1}).pos;
    check_close(pos.z(), arms.squaredNorm() / (n_parts * BENDING) + 1 / SHEARING, 1e-4, 0,
                "a split tube shears as the whole");
    sc::System read_back(split.document("row"), SETTINGS.dump());
    check_close(pulled(read_back, {0, 0, 1}).pos, pos, 1e-9, 0,
                "a split tube reads back as written");
}

void check_split_tubes() {
    for (int n_parts : {2, 5}) check_a_split_tube(n_parts);
    sc::System row = two_bodies(of_model("elastic"));
    row.split_tubes(40);
    check_close(pulled(row, {0, 0, 1}).pos.z(),
                std::pow(LENGTH, 3) / (3 * BENDING * LENGTH) + 1 / SHEARING, 0.05, 0,
                "many springs in a row bend as a beam of their rigidity");
}

// ---- inflated tubes ----

/// The constants of Breukels' fits by name, those of the material of the V3's beams.
const Json &breukels() {
    static const Json found = [] {
        Json document = of_yaml(sc::read_text(std::string(V3_FOLDER) + "/v3_beam_structure.yml"));
        for (const Json &row : document["materials"]["data"])
            if (row[0] == "breukels2011") return row[2];
        throw sc::Error("no fits in the V3's structure");
    }();
    return found;
}
double constant(int k) { return breukels()["C" + std::to_string(k)].get<double>(); }
sc::Numbers constants() {
    sc::Numbers all;
    for (int k = 1; k <= 19; k++) all.push_back(constant(k));
    return all;
}

/// Breukels' fits, written out: limit and slope of the tip force and the deflection of collapse of
/// his cantilever, c1 and c2 of the torsion; and what follows of them for a beam, the stiffnesses
/// in bending and shear.
struct Fits {
    static constexpr double r = RADIUS, p = PRESSURE / 1e5;
    double limit = (constant(1) * r + constant(2)) * p * p + constant(3) * std::pow(r, 3)
                   + constant(4);
    double slope = (constant(5) * std::pow(r, 5) + constant(6)) * p + constant(7) * r + constant(8);
    double collapse = (constant(9) * std::pow(r, 4) + constant(10)) * p + constant(11) * r * r
                      + constant(12);
    double c1 = (constant(13) * r + constant(14)) * p + constant(15) * r + constant(16);
    double c2 = constant(17) * std::pow(r, 4) * std::log(p) + constant(18) * std::pow(r, 3)
                + constant(19);
    double shear = c1 * c2 / (PI * std::pow(r, 4) / 2) * PI * r * r;
    double stiffness = slope / (3 * (1 - slope / (8.0 / 9 * shear)));

    double tip_force(double deflection) const {
        return limit * (1 - std::exp(-slope / limit * deflection));
    }
};
const Fits &fits() {
    static const Fits found;
    return found;
}

/// Half the collapse moment of Breukels' cantilever is where its bending begins to soften, by a
/// power of the curvature whose exponent is the least-squares one of its curve from there on.
struct PowerLaw {
    double most = fits().tip_force(fits().collapse), knee = most / 2 / fits().stiffness, exponent;

    PowerLaw() {
        double along = 0, square = 0;
        for (int k = 0; k < 120; k++) {
            double deflection = fits().collapse * k / 119, moment = fits().tip_force(deflection);
            if (moment <= most / 2 || moment >= 0.999 * most) continue;
            double x = std::log(knee / (3 * (deflection - moment / (8.0 / 9 * fits().shear))));
            double y = std::log((most - moment) / (most / 2));
            along += x * y, square += x * x;
        }
        exponent = along / square;
    }
};
const PowerLaw &power() {
    static const PowerLaw found;
    return found;
}

/// The curvatures [1/m] and moments [N m] of the wrinkled section of Comer and Levy.
struct Wrinkled {
    double full = PI * PRESSURE * std::pow(RADIUS, 3);
    sc::Numbers curvatures, moments;

    Wrinkled() {
        for (int k = 0; k < 500; k++) {
            double slack = 1e-3 + (2.5 - 1e-3) * k / 499;
            double taut = std::sin(slack) + (PI - slack) * std::cos(slack);
            moments.push_back(full / 4 * (2 * PI - 2 * slack + std::sin(2 * slack)) / taut);
            curvatures.push_back(PI * PRESSURE / (2 * MEMBRANE * taut));
        }
    }
};
const Wrinkled WRINKLED;

/// A clamped tube with the rigidities and `laws` of its size, pressure and material.
sc::System inflated(const Json &laws, double diameter = 2 * RADIUS) {
    Json fabric = {{"name", "fabric"}, {"law", "breukels2011"}, {"parameters", breukels()}};
    return two_bodies(with({{"material", "fabric"}, {"diameter", diameter},
                            {"pressure", PRESSURE}}, laws),
                      true, Quaterniond::Identity(), Json::array({fabric}));
}

/// Curvature or twist rate [1/m] of a tube under a `moment` [N m] about an `axis`, as the element
/// takes it: by the sine of the turn of each end against the chord.
double curvature_under(const sc::System &system, int axis, double moment) {
    double turn = twisted(system, moment * Vector3d::Unit(axis)).turn[axis];
    return (axis ? 2 * std::sin(turn / 2) : std::sin(turn)) / LENGTH;
}

void check_the_laws_of_inflated_tubes() {
    double twist = curvature_under(inflated({{"torsion_law", "breukels"}}), 0, 0.1 * fits().c1);
    check_close(fits().c1 * std::atan(fits().c2 * twist), 0.1 * fits().c1, 5e-3, 0,
                "an inflated tube twists by the arctangent of Breukels");
    check(twist > 0, "along the moment");

    double bent = curvature_under(inflated({{"bending_law", "saturating"}}), 1, 0.3 * fits().limit);
    check_close(1 - std::exp(-fits().stiffness * bent / fits().limit), 0.3, 1e-6, 0,
                "a saturating tube bends by the exponential of Billow");

    sc::System softening = inflated({{"bending_law", "breukels"}});
    check_close(curvature_under(softening, 1, 0.45 * power().most), 0.9 * power().knee, 1e-4, 0,
                "a Breukels tube is linear to half its collapse");
    for (double share : {0.6, 0.75, 0.9})
        check_close(curvature_under(softening, 1, share * power().most),
                    power().knee * std::pow(2 * (1 - share), -1 / power().exponent), 1e-4, 0,
                    "and then nears it by a power");

    sc::System wrinkling =
        inflated({{"bending_law", "comer_levy"}, {"membrane_stiffness", MEMBRANE}});
    check_close(curvature_under(wrinkling, 1, 0.3 * WRINKLED.full), 0.3 * PRESSURE / MEMBRANE, 1e-5,
                0, "a tube bends by its fabric until it wrinkles");
    for (double share : {0.55, 0.65, 0.75}) {
        double curvature = curvature_under(wrinkling, 1, share * WRINKLED.full);
        check(curvature > share * PRESSURE / MEMBRANE, "a wrinkled tube is softer");
        check_close(interpolate(curvature, WRINKLED.curvatures, WRINKLED.moments),
                    share * WRINKLED.full, 0.03, 0,
                    "a wrinkled tube bends by the section of Comer and Levy");
    }
}

void check_tubes_read_back() {
    std::vector<sc::System> systems = {
        inflated({{"bending_law", "comer_levy"}, {"torsion_law", "breukels"}})};
    for (const auto &[model, _] : MODELS)
        systems.push_back(two_bodies(of_model(model, with(ANCHORS, {{"damping", 0.1}}))));
    Parts motion = {{"body_vel", {0, 0, 0, 1, 2, 3}}, {"body_omega", {0, 0, 0, 4, 5, 6}},
                    {"body_pos", {0, 0, 0, 1.9, 0.2, 0.3}}};
    for (const sc::System &system : systems) {
        sc::System read_back(system.document("tube"), SETTINGS.dump());
        check_close(evaluate(read_back, {"body_moment"}, motion)["body_moment"],
                    evaluate(system, {"body_moment"}, motion)["body_moment"], 1e-9, 0,
                    "tubes of every model and law read back as written");
    }
}

void check_tubes_that_cannot_be() {
    Json single = {{"model", "elastic"}, {"stiffness_axial", 1.0}};
    for (const auto &[tube, message] : std::vector<std::pair<Json, const char *>>{
             {with(TIMOSHENKO, {{"model", "magic"}}), "is magic, none of"},
             {with(TIMOSHENKO, {{"bending_law", "breukels"}}), "needs the material"},
             {single, "stiffness_shear is missing"}, {{{"EA", 1.0}}, "rigidities unset"}})
        check_refused([&] { two_bodies(tube); }, message,
                      std::string("a tube that cannot be: ") + message);
    check_refused([] { inflated(Json::object(), 0.02); }, "outside the range of Breukels",
                  "a tube outside the range of the fits");
}

// ---- laws as functions ----

using Law = struct symawe_tube_law;

Law law_of(const char *name, bool torsion, const sc::Numbers &given = constants(),
                       double membrane = NAN, double radius = RADIUS) {
    Law law;
    sc::check(symawe_tube_law(name, torsion, radius, PRESSURE,
                              given.empty() ? nullptr : given.data(), membrane, &law));
    return law;
}
VectorXd moments_of(const Law &law, const VectorXd &strains) {
    VectorXd moments(strains.size());
    sc::check(symawe_tube_law_moment(&law, int(strains.size()), strains.data(), moments.data()));
    return moments;
}

void check_the_mass_of_fabric() {
    check_close(symawe_tube_mass(0.1, 2, 0.05), 0.05 * 2 * PI * 0.1 * 2, 1e-6, 1e-12,
                "the fabric of a tube weighs its surface times its areal density");
    check(symawe_tube_mass(-0.1, 2, 0.05) == -1
              && std::string(symawe_last_error()).find("not negative") != std::string::npos,
          "a tube of a negative radius is refused");
}

void check_the_stiffnesses_of_inflated_tubes() {
    auto stiffness = [](double membrane) {
        Eigen::Vector4d found;
        sc::check(symawe_tube_stiffness(RADIUS, PRESSURE, constants().data(), membrane,
                                        found.data()));
        return found;
    };
    double torsion = fits().c1 * fits().c2, around = 2 * PI * RADIUS;
    check_close(stiffness(NAN),
                Eigen::Vector4d(4 * fits().stiffness / (RADIUS * RADIUS), fits().shear, torsion,
                                fits().stiffness),
                1e-6, 0, "the stiffnesses of an inflated tube are those of Breukels' fits");
    check_close(stiffness(MEMBRANE),
                Eigen::Vector4d(MEMBRANE * around, MEMBRANE / 2.6 * around, torsion,
                                MEMBRANE * PI * std::pow(RADIUS, 3)),
                1e-6, 0, "or of its fabric");
}

void check_the_torsion_law() {
    Law law = law_of("breukels", true);
    check(law.softening == 1, "the torsion of a tube follows an arctangent");
    check_close(Eigen::Vector2d(law.rigidity, law.limit),
                Eigen::Vector2d(fits().c1 * fits().c2, fits().c1), 1e-6, 0,
                "of Breukels' numbers");
    VectorXd twists{{0.01, 0.5, 3.0, -0.5}};
    check_close(moments_of(law, twists),
                fits().c1 * (fits().c2 * twists).array().atan().matrix(), 1e-9, 0,
                "the torsion law of a tube is the arctangent of Breukels");
    Law linear = law_of("linear", true);
    check(linear.softening == 0, "a linear law does not soften");
    check_close(moments_of(linear, VectorXd{{2.0}})(0), 2 * fits().c1 * fits().c2, 1e-6, 0,
                "a linear tube twists by its rigidity");
}

void check_the_bending_laws() {
    Law saturating = law_of("saturating", false);
    check(saturating.softening == 2, "a saturating tube follows an exponential");
    check_close(saturating.rigidity, fits().stiffness, 1e-6, 0, "of the stiffness of the fits");
    VectorXd curvatures{{0.01, 0.2, 2.0}};
    VectorXd expected =
        fits().limit * (1 - (-fits().stiffness / fits().limit * curvatures).array().exp());
    check_close(moments_of(saturating, curvatures), expected, 1e-9, 0,
                "the saturating law is the curve of Breukels' cantilever");
    Law law = law_of("breukels", false);
    check(law.softening == 3, "a Breukels tube follows a power law");
    check_close(Eigen::Vector4d(law.limit, law.knee, law.exponent, law.knee_slope),
                Eigen::Vector4d(power().most, power().most / 2, power().exponent,
                                power().exponent),
                1e-6, 1e-12, "from half the collapse of his cantilever, fitted to its curve");
    check_close(moments_of(law, VectorXd{{0.5 * power().knee, 3 * power().knee}}),
                Eigen::Vector2d(power().most / 4,
                                power().most * (1 - 0.5 * std::pow(3, -power().exponent))),
                1e-9, 0, "and its moments are of that law");
}

void check_the_cantilever_of_breukels() {
    VectorXd deflections{{0, 0.01, 0.05, 0.2}}, forces(4), expected(4);
    sc::check(symawe_breukels_tip_force(RADIUS, PRESSURE, constants().data(), 4, deflections.data(),
                                        forces.data()));
    for (int k = 0; k < 4; k++) expected[k] = fits().tip_force(deflections[k]);
    check_close(forces, expected, 1e-12, 0, "the tip force of Breukels' cantilever is his fit");
    check_close(symawe_breukels_collapse(RADIUS, PRESSURE, constants().data()), fits().collapse,
                1e-6, 1e-12, "up to its collapse");
}

void check_the_wrinkling_law() {
    Law law = law_of("comer_levy", false, {}, MEMBRANE);
    check_close(Vector3d(law.rigidity, law.knee, law.limit),
                Vector3d(MEMBRANE * PI * std::pow(RADIUS, 3), WRINKLED.full / 2, WRINKLED.full),
                1e-6, 0, "a tube wrinkles from half the moment of its pressure on");
    for (size_t k = 0; k < WRINKLED.moments.size(); k++)
        if (WRINKLED.moments[k] > 0.52 * WRINKLED.full)
            check_close(moments_of(law, VectorXd{{WRINKLED.curvatures[k]}})(0), WRINKLED.moments[k],
                        0.03, 0, "the wrinkling law of a tube is the section of Comer and Levy");
    check_close(moments_of(law, VectorXd{{0.5 * law.knee / law.rigidity}})(0), law.knee / 2, 1e-6,
                0, "a tube that is not wrinkled is linear");
    Law of_fits = law_of("comer_levy", false);
    check_close(of_fits.rigidity, fits().stiffness, 1e-6, 0,
                "without a fabric it bends at first by the fits");
    check(of_fits.knee == law.knee && of_fits.limit == law.limit, "and wrinkles at the same");
}

void check_laws_by_name() {
    const char *softenings[] = {"none", "arctangent", "exponential", "power"};
    for (const char *name : {"breukels", "saturating", "comer_levy"}) {
        Law law = law_of(name, false);
        Json map = {{"softening", softenings[law.softening]}, {"limit", law.limit},
                    {"knee", law.knee}, {"exponent", law.exponent},
                    {"knee_slope", law.knee_slope}};
        for (double share : {0.3, 0.7}) {
            double moment = share * law.limit;
            double named = curvature_under(inflated({{"bending_law", name}}), 1, moment);
            check_close(moments_of(law, VectorXd{{named}})(0), moment, 1e-6, 0,
                        std::string("a tube bends by the law of its name: ") + name);
            check_close(curvature_under(inflated({{"bending_law", map}}), 1, moment), named, 1e-9,
                        0, std::string("and by the numbers of that law: ") + name);
        }
    }
}

void check_laws_that_cannot_be() {
    check_refused([] { law_of("cubic", false); }, "no law cubic", "a law of no such name");
    check_refused([] { law_of("saturating", true); }, "no law", "a bending law for torsion");
    check_refused([] { law_of("breukels", false, {}); }, "C1 to C19", "a law without its fits");
    check_refused([] { law_of("breukels", false, constants(), NAN, 0.01); }, "outside the range",
                  "a law of a tube too thin for the fits");
    check_refused([] {
        double deflection = 0.1, force;
        sc::check(symawe_breukels_tip_force(RADIUS, -1, constants().data(), 1, &deflection,
                                            &force));
    }, "positive", "a tube of no pressure");
}

} // namespace

int main() {
    return run({check_the_bending_of_a_beam, check_each_spring, check_a_tube_moving_as_one_piece,
                check_a_deformed_tube, check_the_energy_of_an_undamped_tube,
                check_the_reach_of_a_tube, check_springs_that_soften, check_split_tubes,
                check_the_laws_of_inflated_tubes, check_tubes_read_back,
                check_tubes_that_cannot_be, check_the_mass_of_fabric,
                check_the_stiffnesses_of_inflated_tubes, check_the_torsion_law,
                check_the_bending_laws, check_the_cantilever_of_breukels, check_the_wrinkling_law,
                check_laws_by_name, check_laws_that_cannot_be});
}
