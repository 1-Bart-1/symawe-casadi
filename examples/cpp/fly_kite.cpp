/// The kite of two plates of examples/coupled_2plate_kite.py from C++: its circulation solved at
/// every step, steered into a turn by shortening one steering line and lengthening the other.
///
/// Usage: fly_kite <project file> <folder of NeuralFoil's networks>
#include <algorithm>
#include <iostream>

#include "symawe_casadi.hpp"

namespace sc = symawe_casadi;

constexpr double SIM_TIME = 10, RAMP_TIME = 2, STEP = 0.05; // [s]
constexpr double STEERING = 0.1;                           // [m]

int main(int count, char **arguments) {
    if (count != 3) {
        std::cerr << "usage: fly_kite <project file> <folder of NeuralFoil's networks>\n";
        return 2;
    }
    try {
        sc::System system = sc::System::read_project(arguments[1], arguments[2]);
        system.environment().set("g", 0);
        system.component("winches", "main_winch").set("brake", 1);
        sc::Model model(system, {symawe_vortex_settings_of(system.get(), -1)});

        sc::System own = model.system(); // whose numbers the next step goes by
        sc::Component left = own.component("segments", "kcu_steering_left");
        sc::Component right = own.component("segments", "kcu_steering_right");
        double rest_left = left.number("rest_length"), rest_right = right.number("rest_length");

        sc::Log log = model.keep_log({{"heading"}});
        model.start(model.find_steady_state({}, {}, 2, STEP));
        for (int step = 1; step * STEP <= SIM_TIME + STEP / 2; step++) {
            double steering = STEERING * std::min(step * STEP / RAMP_TIME, 1.0);
            left.set("rest_length", rest_left - steering);
            right.set("rest_length", rest_right + steering);
            model.step(STEP);
        }
        std::cout << "after " << log.time().back() << " s the heading is "
                  << log["heading"].numbers.back() << " rad\n";
    } catch (const sc::Error &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
