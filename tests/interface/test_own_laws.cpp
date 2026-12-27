/// A kite flown from C++ on a winch law of one's own, through the C interface alone: the V3 on
/// the example's torque winch has the rates of the library's own and flies as it does.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "symawe_casadi.h"

extern "C" const symawe_law symawe_laws[];

namespace {

constexpr int N_STEPS = 4;
constexpr double STEP = 0.05, TOLERANCE = 1e-8, TORQUE = -200;

std::string read_text(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

template <typename Result>
Result checked(Result result) {
    if (!result) throw std::runtime_error(symawe_last_error());
    return result;
}
void checked(int result) {
    if (result) throw std::runtime_error(symawe_last_error());
}

/// The V3 kite of the run in `directory` on a winch of the `law`, free to reel under a torque.
symawe_model *v3_on(const std::string &law, const std::string &directory,
                    const std::string &conditions) {
    std::string structure = read_text(directory + "/v3_structure.yml");
    const std::string own = "model: TorqueWinch";
    structure.replace(structure.find(own), own.size(), "model: " + law);
    symawe_system *system = checked(symawe_read_system(
        structure.c_str(), read_text(directory + "/v3_settings.yml").c_str(),
        read_text(conditions).c_str(), 1));
    symawe_model *model = checked(symawe_build_model(system, nullptr, 0));
    symawe_free_system(system);
    for (auto [name, value] : {std::pair("brake", 0.0), std::pair("torque", TORQUE)}) {
        symawe_property property;
        checked(symawe_find_property(symawe_model_system(model), "winches", 0, name, &property));
        property.numbers[0] = value;
    }
    return model;
}

struct Flight {
    std::vector<double> rate, states;
};

Flight flown(symawe_model *model) {
    int n = symawe_n_states(model);
    std::vector<double> x(n);
    Flight flight{std::vector<double>(n), std::vector<double>(n * N_STEPS)};
    checked(symawe_initial_state(model, x.data()));
    checked(symawe_rate(model, x.data(), 0, flight.rate.data()));
    checked(symawe_start(model, x.data(), TOLERANCE, TOLERANCE, 0));
    checked(symawe_fly(model, N_STEPS, STEP, nullptr, flight.states.data()));
    symawe_free_model(model);
    return flight;
}

/// The largest difference of `one` from `other`, over the largest number of `other`.
double gap(const std::vector<double> &one, const std::vector<double> &other) {
    double largest = 0, scale = 0;
    for (size_t k = 0; k < one.size(); k++) {
        largest = std::max(largest, std::abs(one[k] - other[k]));
        scale = std::max(scale, std::abs(other[k]));
    }
    return largest / scale;
}

} // namespace

int main(int, char **arguments) {
    int n_failed = 0;
    auto check = [&](bool holds, const char *what) {
        if (holds) return;
        n_failed++;
        std::cout << "FAILED: " << what << "\n";
    };
    try {
        checked(symawe_add_laws(symawe_laws));
        Flight own = flown(v3_on("PlainTorqueWinch", arguments[1], arguments[2]));
        Flight built_in = flown(v3_on("TorqueWinch", arguments[1], arguments[2]));
        check(gap(own.rate, built_in.rate) < 1e-12, "the rates are those of the torque winch");
        // the circulation is iterated to 1e-6, which lets rounding grow to that
        check(gap(own.states, built_in.states) < 1e-5, "the flight is that of the torque winch");
    } catch (const std::exception &error) {
        check(false, error.what());
    }
    return n_failed;
}
