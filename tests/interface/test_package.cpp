/// The C++ package: a V3 kite read, evaluated, linearized, flown, logged and put back, with what
/// it hands on checked against what the library says elsewhere.
///
/// Usage: test_package <tests/data/v3> <v3_conditions.json> <folder to write in>
#include <cmath>
#include <functional>
#include <iostream>

#include "symawe_casadi.hpp"

namespace sc = symawe_casadi;

namespace {

int n_failed = 0;

void check(bool holds, const char *what) {
    if (holds) return;
    n_failed++;
    std::cout << "FAILED: " << what << "\n";
}

double gap(const sc::Numbers &one, const sc::Numbers &other) {
    double largest = one.size() == other.size() ? 0 : INFINITY;
    for (size_t k = 0; k < one.size() && k < other.size(); k++)
        largest = std::max(largest, std::abs(one[k] - other[k]));
    return largest;
}

bool refused(const std::function<void()> &action) {
    try {
        action();
    } catch (const sc::Error &error) {
        return *error.what() != 0;
    }
    return false;
}

constexpr double STEP = 0.02;

void check_the_system(const sc::System &system, const std::string &settings) {
    std::vector<std::string> names = system.names("segments");
    check(int(names.size()) == system.count("segments") && !names.empty(), "segments have names");
    sc::Component segment = system.component("segments", names[1]);
    check(segment.name() == names[1] && segment.numbers("diameter").size() == 1,
          "a component is found by name");
    auto [one, other] = system.ends("segments", 1);
    check(one != other && other < system.count("points"), "a segment joins two points");
    std::vector<std::string> own = segment.properties();
    check(std::find(own.begin(), own.end(), "diameter") != own.end(), "properties have names");
    check(refused([&] { system.component("segments", "no such line"); }), "no such name");
    check(refused([&] { system.component("segments", -1); }), "no such number");
    check(refused([&] { segment.set("diameter", sc::Numbers{1, 2}); }), "too many numbers");
    check(refused([&] { sc::System("points: 3", "{}"); }), "a document that is none");
    sc::System again(system.document("v3"), settings, "", false);
    check(again.names("points") == system.names("points"), "a system is written and read");
}

void check_the_numbers(sc::Model &model) {
    sc::Numbers x = model.initial_state(), p = model.parameters();
    check(gap(x, model.state()) == 0, "a model starts at the state given");
    model.evaluate(x, p);
    sc::Table pos = model.field("x.pos");
    check(gap(pos.numbers, sc::Numbers(model.part(x, "x.pos"),
                                       model.part(x, "x.pos") + pos.numbers.size())) == 0,
          "a field is its part of the state");
    check(int(model.free_points().size()) == pos.count, "of the free points");
    auto [by_state, by_parameters] = model.linearize(x, p);
    check(by_state.n_columns == model.n_states() && by_parameters.n_columns == model.n_parameters(),
          "a model is linearized by its state and parameters");
    sc::SparseMatrix jacobian = model.jacobian(x);
    sc::Numbers rate = model.rate(x), slope(x.size()), nudged = x;
    int column = model.shape("x.vel").first;
    nudged[column] += 1e-6;
    sc::Numbers after = model.rate(nudged);
    for (int k = jacobian.column_start[column]; k < jacobian.column_start[column + 1]; k++)
        slope[jacobian.row[k]] = jacobian.value[k];
    double largest = 0, error = 0;
    for (size_t k = 0; k < x.size(); k++) {
        largest = std::max(largest, std::abs(slope[k]));
        error = std::max(error, std::abs((after[k] - rate[k]) / 1e-6 - slope[k]));
    }
    check(largest > 0 && error < 1e-3 * largest, "the Jacobian is that of the rate");
    check(refused([&] { model.rate({1.0}); }), "a state of another length");
}

void check_a_flight(sc::Model &model, const std::string &folder) {
    sc::Numbers start = model.state();
    std::vector<std::string> chosen =
        model.keep_log({{"tension", "wing_pos", "aero_force_b"}}).fields();
    for (const char *name : {"tension", "wing_pos", "aero_force_b"})
        check(std::find(chosen.begin(), chosen.end(), name) != chosen.end(),
              "a log has the fields asked for");
    sc::Log log = model.keep_log();
    model.start();
    sc::Table states = model.fly(3, STEP);
    check(log.n_steps() == 3 && std::abs(log.time()[2] - 3 * STEP) < 1e-12
              && gap(states.column(2), model.state()) == 0,
          "a flight is logged");
    log.save(folder + "/log.json");
    sc::Log read = sc::Log::load(folder + "/log.json");
    check(read.fields() == log.fields() && gap(read["x.pos"].numbers, log["x.pos"].numbers) == 0,
          "a log is written and read");

    model.save_flight(folder + "/flight.json");
    sc::Model copy(model);
    copy.load_flight(folder + "/flight.json");
    check(gap(copy.step(STEP), model.step(STEP)) == 0, "a flight goes on in a copy");
    model.save_state(folder + "/state.json", start);
    check(gap(model.load_state(folder + "/state.json").first, start) == 0, "a state is kept");

    sc::Numbers p = model.parameters();
    sc::Table torque(model.shape("p.torque").count, 2);
    sc::Table flown = model.simulate(start, p, torque, STEP);
    check(flown.count == 2 && gap(flown.column(1), model.state()) == 0, "a run is simulated");
    check(model.statistics().steps > 0, "and counted");
    sc::System own = model.system();
    own.component("segments", 0).set("diameter", 0.02);
    check(model.system().component("segments", 0).number("diameter") == 0.02
              && copy.system().component("segments", 0).number("diameter") != 0.02,
          "a copy has numbers of its own");
}

void check_a_failed_flight(sc::Model model) {
    sc::Table parameters(model.n_parameters(), 2);
    sc::Numbers p = model.parameters();
    std::copy(p.begin(), p.end(), parameters.numbers.begin());
    std::fill(p.begin(), p.end(), NAN);
    std::copy(p.begin(), p.end(), parameters.numbers.begin() + p.size());
    model.start();
    try {
        model.fly(parameters, STEP);
        check(false, "a flight on no numbers fails");
    } catch (const sc::FlightFailed &failure) {
        check(failure.states.count == 1 && gap(failure.states.column(0), model.state()) == 0,
              "a flight that fails tells the states before");
    }
}

void check_a_balance(sc::Model model) {
    symawe_equilibrium_settings settings = symawe_default_equilibrium_settings();
    settings.max_iterations = 0;
    sc::Balance found = model.find_equilibrium({}, {}, settings);
    check(found.kites.size() == 1 && !found.converged() && found.kites[0].residual > 0,
          "without a step there is no balance");
    sc::Numbers p = model.parameters();
    check(gap(model.steer({}, p, 0), p) == 0 && gap(model.steer({}, p, 10), p) > 0,
          "a moment steers");
}

} // namespace

int main(int, char **arguments) {
    try {
        std::string directory = arguments[1];
        sc::System system = sc::System::read_files(
            directory + "/v3_structure.yml", directory + "/v3_settings.yml", arguments[2]);
        check_the_system(system, sc::read_text(directory + "/v3_settings.yml"));
        sc::Model model(system);
        check_the_numbers(model);
        check_a_failed_flight(model);
        check_a_balance(model);
        check_a_flight(model, arguments[3]);
    } catch (const std::exception &error) {
        check(false, error.what());
    }
    return n_failed;
}
