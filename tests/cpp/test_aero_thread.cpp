/// The handover between a model's stepping and its solving thread, for ThreadSanitizer: a V3
/// flight with the solve on the thread against the same on one thread, a model copied and one
/// freed while their solves run, and a worker of the caller.
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

#include "model.hpp"
#include "structure.hpp"

using namespace symawe;

std::string read_text(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

int n_failed = 0;

void check(bool holds, const char *what) {
    if (holds) return;
    n_failed++;
    std::cout << "FAILED: " << what << "\n";
}

std::vector<VectorXd> flown(Model model, AeroSolve when, int n_steps) {
    model.set_aero_solve(when);
    std::vector<VectorXd> states;
    for (int k = 0; k < n_steps; k++) states.push_back(model.step(0.05));
    return states;
}

int main(int, char **arguments) {
    std::string directory = arguments[1];
    KiteSystem v3 = read_system(read_text(directory + "/v3_structure.yml"),
                                read_text(directory + "/v3_settings.yml"),
                                read_text(arguments[2]));
    Model model(v3, {VortexSettings{.relaxation = 0.01, .rtol = 1e-6}});
    const int n_steps = 12;
    std::vector<VectorXd> lagged = flown(model, AeroSolve::LAGGED, n_steps);
    check(flown(model, AeroSolve::THREADED, n_steps) == lagged,
          "the thread leaves the flight as it is");
    check(flown(model, AeroSolve::NOW, n_steps) != lagged, "the lag changes the flight");

    Model threaded = model;
    threaded.set_aero_solve(AeroSolve::THREADED);
    std::vector<VectorXd> states;
    for (int k = 0; k < n_steps; k++) {
        Model copy = threaded; // while the solve for the next step runs
        states.push_back(copy.step(0.05));
        check(threaded.step(0.05) == states.back(), "a copy flies on as its model");
    } // and each copy is freed while its own runs
    check(states == lagged, "a model that is copied flies as one that is not");

    Model own = model;
    own.snapshot_aero();
    VectorXd solved(own.n_solved()), next(own.n_solved());
    own.solve_aero(solved.data());
    for (int k = 0; k < n_steps; k++) {
        own.use_aero(solved.data());
        std::thread worker;
        if (k > 0) {
            own.snapshot_aero();
            worker = std::thread([&] { own.solve_aero(next.data()); });
        }
        check(own.step(0.05) == lagged[k], "a worker of the caller flies as the model's thread");
        if (k > 0) {
            worker.join();
            solved = next;
        }
    }
    std::cout << (n_failed ? "FAILED\n" : "passed\n");
    return n_failed != 0;
}
