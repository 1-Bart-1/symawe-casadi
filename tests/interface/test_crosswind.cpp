/// Kites found flying crosswind and at rest, against the balance of their own motion, flights, a
/// pendulum and their predecessor.
#include "kites.hpp"

namespace {

constexpr double G = 9.81, DEGREE = PI / 180;

const V3 &v3() {
    static const V3 logged;
    return logged;
}
/// The V3 kite on a circulation that is solved, as no search has left it.
const sc::Model &kite() {
    static const sc::Model model = v3_with(v3(), "continuous", {symawe_default_vortex_settings()});
    return model;
}
sc::Numbers in_wind(const sc::Model &model, double speed) {
    return parameters(model, {{"wind_ground", {speed, 0, 0}}});
}

/// The V3 flying nose first across the wind, stretched away from the ground.
sc::Numbers placed(sc::Model &model, double stretch = 1, const Json &changed = Json::object()) {
    Json circle = with({{"elevation", 33}, {"azimuth", 0}, {"heading", 90}, {"azimuth_vel", -4}},
                       changed);
    Json transforms = {{"transforms", Json::array({circle})}};
    sc::Numbers x = model.reposition(state(model), transforms.dump(), true);
    set_part(model, x, "x.pos", numbers(stretch * part_of(model, x, "x.pos").reshaped()));
    return x;
}
sc::Numbers standing(sc::Model &model, double elevation) {
    Json at = {{"elevation", elevation}, {"azimuth", 0}, {"heading", 0}};
    return model.reposition(state(model), Json{{"transforms", Json::array({at})}}.dump());
}

symawe_equilibrium_settings flying(double turn_rate = 0) {
    symawe_equilibrium_settings settings = symawe_default_equilibrium_settings();
    settings.flying = 1, settings.turn_rate = turn_rate;
    settings.rtol = 1e-6; // to a hundredth of the load that steering a great circle takes
    return settings;
}
symawe_equilibrium_settings resting(const char *branch) {
    symawe_equilibrium_settings settings = symawe_default_equilibrium_settings();
    settings.branch = branch;
    return settings;
}

/// A kite found flying, the model with the circulation of that state.
struct Flying {
    sc::Model model;
    sc::Numbers p, x;
    symawe_equilibrium found;
    double turn_rate;
};
const std::vector<Flying> &found_flying() {
    static const std::vector<Flying> all = [] {
        std::vector<Flying> kites;
        for (double turn_rate : {0.0, 0.144}) {
            sc::Model model = kite();
            sc::Numbers p = in_wind(model, 8);
            sc::Balance balance = model.find_equilibrium(placed(model), p, flying(turn_rate));
            check(balance.converged(), "a kite is found flying");
            kites.push_back({model, p, balance.x, balance.kites[0], turn_rate});
        }
        return kites;
    }();
    return all;
}

Vector3d velocity(const symawe_equilibrium &found) { return Vector3d(found.velocity); }
MatrixXd shape(const sc::Model &model, const sc::Numbers &x) {
    return distances(part_of(model, x, "x.pos"));
}
double speed(const sc::Model &model, const sc::Numbers &x) {
    return part_of(model, x, "x.vel").col(0).norm();
}

/// The angular velocity about the ground that all points of `x` have.
Vector3d spin_of(const sc::Model &model, const sc::Numbers &x) {
    MatrixXd pos = part_of(model, x, "x.pos"), vel = part_of(model, x, "x.vel");
    MatrixXd by_spin(pos.size(), 3), turning(3, pos.cols());
    for (int k = 0; k < pos.cols(); k++)
        for (int axis = 0; axis < 3; axis++)
            by_spin.block<3, 1>(3 * k, axis) =
                Vector3d::Unit(axis).cross(Vector3d(pos.col(k)));
    Vector3d spin = by_spin.colPivHouseholderQr().solve(VectorXd(vel.reshaped()));
    for (int k = 0; k < pos.cols(); k++) turning.col(k) = spin.cross(Vector3d(pos.col(k)));
    check_close(turning, vel, 1e-7, 1e-9 * vel.cwiseAbs().maxCoeff(),
                "a kite found flying turns as one piece about the ground");
    return spin;
}

void check_the_steered_state() {
    for (const Flying &kite : found_flying()) {
        sc::Model model = kite.model;
        Vector3d spin = spin_of(model, kite.x);
        MatrixXd pos = part_of(model, kite.x, "x.pos"), turning(3, pos.cols());
        for (int k = 0; k < pos.cols(); k++)
            turning.col(k) = spin.cross(spin.cross(Vector3d(pos.col(k))));
        sc::Numbers steered = model.steer(kite.x, kite.p, kite.found.steering_moment);
        Fields out = evaluate(model, kite.x, steered,
                              {"d.vel", "mass", "p.apparent_mass", "aero_force_b"});
        std::vector<int> free = model.free_points();
        VectorXd weight = (out["mass"] + out["p.apparent_mass"]).reshaped()(free);
        double left = ((out["d.vel"] - turning) * weight.asDiagonal()).colwise().norm().maxCoeff();
        check(left < 2e-4 * (out["aero_force_b"].norm() + G * 12.5),
              "the steered state accelerates as its steady turn does");
        MatrixXd unsteered = evaluate(model, kite.x, kite.p, {"d.vel"})["d.vel"] - turning;
        check((unsteered * weight.asDiagonal()).colwise().norm().maxCoeff() > 10 * left,
              "and one that is not steered does not");

        Vector3d centre = Vector3d::Zero();
        double mass = 0;
        std::vector<std::string> names = names_of(model, "x.pos");
        for (int k = 0; k < pos.cols(); k++) {
            if (names[k] == "1" || names[k].starts_with("1_point")) continue; // on the tether
            centre += weight[k] * pos.col(k);
            mass += weight[k];
        }
        centre /= mass;
        // the pulleys move a little of the bridle's mass
        check_close(spin.dot(centre.normalized()), kite.turn_rate, 0,
                    1e-7, "the kite turns about its tether at the rate asked for");
        check_close(velocity(kite.found), spin.cross(centre), 1e-5, 0,
                    "its velocity is that of its centre of mass");
        check(velocity(kite.found).norm() > 30 && std::abs(kite.found.sideslip) < PI / 2,
              "it flies fast and nose first");
    }
}

void check_where_a_search_starts() {
    sc::Model model = kite();
    sc::Numbers p = in_wind(model, 8);
    MatrixXd first;
    double first_speed = 0;
    for (const sc::Numbers &x : {placed(model), placed(model, 1, {{"azimuth_vel", -7.0}}),
                                 placed(model, 1.01), placed(model, 1, {{"elevation_vel", 1.0}})}) {
        sc::Balance found = model.find_equilibrium(x, p, flying());
        check(found.converged(), "a search finds a flying state");
        MatrixXd here = shape(model, found.x);
        double fast = velocity(found.kites[0]).norm();
        if (!first.size()) first = here, first_speed = fast;
        check_close(fast, first_speed, 2e-3, 0,
                    "a flying state does not depend on where the search starts");
        check_close(here, first, 1e-7, 2e-2, "nor does its shape");
    }
}

/// The change of shape [m], the speeds [m/s] and the end of a steered flight from `x`.
struct Flight {
    double change;
    std::vector<double> speeds;
    sc::Numbers x;

    Flight(sc::Model &model, const Flying &kite, sc::Numbers from, double duration) : x(from) {
        double dt = 0.01;
        model.evaluate(x, kite.p);
        model.start(x, true);
        for (long k = 0; k < std::lround(duration / dt); k++) {
            x = model.step(dt, model.steer(x, kite.p, kite.found.steering_moment));
            speeds.push_back(speed(model, x));
        }
        change = (shape(model, x) - shape(model, from)).cwiseAbs().maxCoeff();
    }
};

void check_the_flight_from_the_state_found() {
    for (const Flying &kite : found_flying()) {
        sc::Model model = kite.model;
        Flight flight(model, kite, kite.x, 0.5);
        check(flight.change < 0.02, "a simulation keeps the shape of the state found");
        for (double fast : flight.speeds)
            check_close(fast, speed(model, kite.x), 0.02, 0, "and flies on at its speed");
        double early = Flight(model, kite, kite.x, 0.05).change;
        for (double factor : {0.8, 1.2}) {
            sc::Numbers other = kite.x;
            set_part(model, other, "x.vel",
                     numbers(factor * part_of(model, other, "x.vel").reshaped()));
            check(Flight(model, kite, other, 0.05).change > 5 * early,
                  "as it does not at another speed");
        }
    }
}

void check_the_state_found_later() {
    for (const Flying &kite : found_flying()) {
        sc::Model model = kite.model;
        Flight flight(model, kite, kite.x, 2);
        symawe_equilibrium_settings settings = flying(kite.turn_rate);
        settings.rtol = symawe_default_equilibrium_settings().rtol;
        sc::Balance there = model.find_equilibrium(flight.x, kite.p, settings);
        check(there.converged(), "a kite is found flying where its flight gets to");
        double fast = velocity(there.kites[0]).norm();
        check(fast < 0.95 * velocity(kite.found).norm(), "where it is slower");
        check_close(flight.speeds.back(), fast, 0.06, 0,
                    "a flight stays near the state found where it gets to");
    }
}

void check_damping_against_the_ground() {
    sc::Numbers states[2];
    for (int damped : {0, 1}) {
        sc::Model model = kite(); // a search follows on from the circulation the model has
        sc::Numbers p = in_wind(model, 8);
        if (damped) set_part(model, p, "p.damping_w", {5});
        const sc::Numbers given = p;
        symawe_equilibrium_settings settings = flying();
        settings.rtol = symawe_default_equilibrium_settings().rtol;
        states[damped] = model.find_equilibrium(placed(model), p, settings).x;
        check(p == given, "a search leaves the parameters it is given alone");
    }
    check_close(vector(states[0]), vector(states[1]), 1e-9, 0,
                "damping against the ground does not slow the kite found");
}

void check_a_conical_pendulum() {
    sc::Model model(system_of(hanging_line(1, 10, 1)));
    double angle = 0.6, turn_rate = -2.5;
    symawe_equilibrium_settings settings = flying(turn_rate);
    settings.base_point = "0", settings.rtol = 1e-10;
    sc::Balance found = model.find_equilibrium(
        state(model, {{"pos", {std::sin(angle), 0, -std::cos(angle)}}, {"vel", {0, 1, 0}}}), {},
        settings);
    check(found.converged(), "a pendulum is found circling");
    MatrixXd pos = part_of(model, found.x, "x.pos"), vel = part_of(model, found.x, "x.vel");
    check_close(std::atan2(pos(0), -pos(2)), angle, 1e-6, 0, "at the angle it is held");
    // the pull across the line that its weight has turns the velocity at the rate about the line
    check_close(vel(1), -G * std::sin(angle) / turn_rate, 1e-7, 0, "as a conical one");
    check(std::max(std::abs(vel(0)), std::abs(vel(2))) < 1e-4, "but for the drag of the line");
}

/// The tether force that the finder of pull request 510 of SymbolicAWEModels.jl converges to on
/// this kite, flown on this repository's vsm.
struct Predecessor {
    double elevation, wind; // [deg], [m/s]
    const char *branch;
    double tether_force; // [N]
};
const Predecessor PREDECESSOR[] = {
    {30, 10, "stalled", 1261.5},     {40, 15.51, "stalled", 3087.8},
    {50, 15.51, "stalled", 2631.4},  {50, 15.51, "attached", 2631.1},
    {55, 15.51, "attached", 2548.1}, {60, 15.4, "attached", 2462.3},
    {65, 15.51, "attached", 2492.2}, {70, 12, "attached", 1520.7},
    {70, 20, "attached", 4814.1},    {75, 15.51, "stalled", 1877.3}};

void check_the_pull_at_rest() {
    for (const Predecessor &given : PREDECESSOR) {
        sc::Model model = kite();
        sc::Numbers p = in_wind(model, given.wind);
        std::string at = " at " + std::to_string(given.elevation) + " deg, " + given.branch;
        sc::Balance found = model.find_equilibrium(standing(model, given.elevation), p,
                                                   resting(given.branch));
        check(found.converged(), "a kite is found at rest" + at);
        check_close(evaluate(model, found.x, p, {"tension"})["tension"].maxCoeff(),
                    given.tether_force, 0.03, 0,
                    "a kite at rest pulls as its predecessor found" + at);
    }
}

/// At 70 deg in 15.51 m/s the predecessor's stalled search ends where the air's load on one shape
/// depends on the circulation it is solved from, so no state of it is a reference.
void check_the_load_past_stall() {
    Json found = Json::parse(sc::read_text(std::string(UNPACKED) + "/v3_past_stall.json"));
    const sc::Model &model = kite();
    std::vector<std::string> points = found["points"];
    sc::Numbers x = state(model, {{"pulley_len", found["pulley_len"].get<sc::Numbers>()}});
    for (const std::string &name : names_of(model, "x.pos")) {
        auto at = std::find(points.begin(), points.end(), name) - points.begin();
        set_column(model, x, "x.pos", name, found["pos"].at(at).get<sc::Numbers>());
    }
    /// The load [N] with the wind turned from `pitch` [deg] to none, each solved from the last.
    auto load_from = [&](double pitch) {
        sc::Model flown = model;
        double load = 0;
        for (double angle : VectorXd::LinSpaced(41, pitch * DEGREE, 0)) {
            Vector3d wind = found["wind"].get<double>()
                            * Vector3d(std::cos(angle), 0, -std::sin(angle));
            load = evaluate(flown, x, parameters(flown, {{"wind_ground", numbers(wind)}}),
                            {"aero_force_b"})["aero_force_b"].norm();
        }
        return load;
    };
    double from_below = load_from(-20), from_above = load_from(20), given = found["aero_force"];
    check(from_below < 0.9 * given && given < from_above && from_above < 1.05 * given,
          "past stall the load the predecessor found is one of those the wing has");
}

void check_the_branches_of_one_pose() {
    sc::Model model = kite();
    sc::Numbers p = in_wind(model, 20), x = standing(model, 70);
    double lift[2];
    int k = 0;
    for (const char *branch : {"stalled", "attached"}) {
        sc::Balance found = model.find_equilibrium(x, p, resting(branch));
        check(found.converged(), std::string("a pose has a state that is ") + branch);
        lift[k++] = evaluate(model, found.x, p, {"aero_force_b"})["aero_force_b"].norm();
    }
    check(lift[1] > 1.04 * lift[0],
          "the branch chooses between the circulations of one pose");
}

/// In 15.51 m/s at 40 deg the circulation that follows on from the start's ends 8 mm apart.
void check_where_a_search_of_a_branch_starts() {
    sc::Model model = kite();
    sc::Numbers p = in_wind(model, 15.51), x = standing(model, 40), stretched = x;
    set_part(model, stretched, "x.pos",
             numbers(1.01 * part_of(model, x, "x.pos").reshaped()));
    MatrixXd first = shape(model, model.find_equilibrium(x, p, resting("stalled")).x);
    MatrixXd second = shape(model, model.find_equilibrium(stretched, p, resting("stalled")).x);
    check_close(first, second, 1e-7, 2e-4,
                "a branch makes the state at rest independent of where the search starts");
}

void check_what_is_refused() {
    sc::Model model = kite();
    sc::Numbers p = in_wind(model, 8), loose = p, tied = p, x = placed(model);
    set_part(model, loose, "p.winch_brake", {0});
    model.part(tied, "p.fix_sphere")[5] = 1;
    symawe_equilibrium_settings rest = symawe_default_equilibrium_settings(), turning = rest,
                                free = flying();
    turning.turn_rate = 0.1, free.hold_pose = 0;
    for (const auto &[parameters, settings, message] :
         {std::tuple(loose, flying(), "free to reel"), {loose, rest, "free to reel"},
          {tied, flying(), "sphere"}, {p, turning, "turn rate"}, {p, free, "pose held"},
          {p, resting("stall"), "attached or stalled"}}) {
        const sc::Numbers &given = parameters;
        const symawe_equilibrium_settings &asked = settings;
        check_refused([&] { model.find_equilibrium(x, given, asked); }, message,
                      std::string("a search with a wrong ") + message);
    }
    sc::Model line(system_of(hanging_line(1)));
    symawe_equilibrium_settings stalled = resting("stalled");
    stalled.base_point = "0";
    check_refused([&] { line.find_equilibrium({}, {}, stalled); }, "has no branches",
                  "a branch of a system without a wing");
}

} // namespace

int main() {
    return run({check_the_steered_state, check_where_a_search_starts,
                check_the_flight_from_the_state_found, check_the_state_found_later,
                check_damping_against_the_ground, check_a_conical_pendulum,
                check_the_pull_at_rest, check_the_load_past_stall, check_the_branches_of_one_pose,
                check_where_a_search_of_a_branch_starts, check_what_is_refused});
}
