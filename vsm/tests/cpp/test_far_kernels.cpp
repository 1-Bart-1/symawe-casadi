/// The induction kernels without the cores of their filaments: equal to the whole kernels wherever
/// they say they hold, holding for every panel of a wing seen from every control point, and not
/// holding inside a core.
#include <array>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "vortices.h"

namespace {

using Vector = std::array<double, 3>;
using Instance = std::map<std::string, std::vector<double>>;

/// The outputs of `kernel` for one instance, in every lane.
std::vector<double> outputs_of(const compiled_kernel &kernel, const Instance &instance) {
    std::vector<double> in, out;
    for (int k = 0; k < kernel.n_inputs; k++)
        for (double number : instance.at(kernel.inputs[k].name))
            in.insert(in.end(), KERNEL_LANES, number);
    int n_out = 0;
    for (int k = 0; k < kernel.n_outputs; k++) n_out += kernel.outputs[k].size;
    std::vector<double> lanes(size_t(n_out) * KERNEL_LANES);
    kernel.values(in.data(), nullptr, lanes.data());
    for (int number = 0; number < n_out; number++) out.push_back(lanes[number * KERNEL_LANES]);
    return out;
}

int failures = 0;

void expect(bool holds, const std::string &what) {
    if (holds) return;
    failures++;
    std::cerr << "FAILED: " << what << "\n";
}

/// Whether `far` holds for the `instance`, having checked that it then gives what `whole` gives.
bool holds_far(const compiled_kernel &whole, const compiled_kernel &far, const Instance &instance,
               const std::string &what) {
    std::vector<double> exact = outputs_of(whole, instance), fast = outputs_of(far, instance);
    if (fast[3] == 0) return false;
    double size = std::hypot(exact[0], exact[1], exact[2]);
    for (int axis = 0; axis < 3; axis++)
        expect(std::abs(fast[axis] - exact[axis]) <= 1e-13 * size,
               what + ": the far velocity is the whole one");
    return true;
}

/// Panel `k` of `n` of a swept wing with dihedral, and the point at `along` its chord and
/// `across` its width, `above` it.
Instance ring_of(int k, int n, int seen, double along, double across, double above) {
    auto section = [&](double j, double chordwise) -> std::vector<double> {
        double y = 5 - 10 * j / n;
        return {0.3 * std::abs(y) + chordwise * (1.5 - 0.1 * std::abs(y)), y,
                -0.02 * y * y + 0.02 * chordwise * std::abs(y)};
    };
    std::vector<double> point = section(seen + across, along);
    point[2] += above;
    return {{"point", point},        {"bound_1", section(k, 0.25)}, {"bound_2", section(k + 1, 0.25)},
            {"te_1", section(k, 1)}, {"te_2", section(k + 1, 1)},   {"start", section(k + 1, 0.25)},
            {"end", section(k, 0.25)}, {"wake_dir", {0.98, 0.05, 0.19}}, {"speed", {15.0}},
            {"shape", {1e-20}}};
}

} // namespace

int main() {
    const int n = 40;
    int n_far = 0;
    for (int seen = 0; seen < n; seen++)
        for (int k = 0; k < n; k++)
            for (double along : {0.25, 0.75}) {
                Instance pair = ring_of(k, n, seen, along, 0.5, 0);
                std::string what = "panel " + std::to_string(k) + " from " + std::to_string(seen);
                n_far += holds_far(kernel_trailed_velocity, kernel_trailed_velocity_far, pair, what);
                if (along == 0.75 || k != seen)
                    n_far += holds_far(kernel_bound_velocity, kernel_bound_velocity_far, pair, what);
            }
    expect(n_far == 4 * n * n - n, "every panel of a wing is far from every control point and from "
                                   "the aerodynamic centres off its bound vortex");

    Instance on_leg = ring_of(3, n, 3, 0.6, 0, 1e-7), in_wake = ring_of(3, n, 3, 2.5, 1, 1e-7);
    Instance in_bound = ring_of(3, n, 3, 0.25, 0.5, 1e-3);
    in_bound["shape"] = {0.05};
    expect(!holds_far(kernel_trailed_velocity, kernel_trailed_velocity_far, on_leg, "in a leg"),
           "a point in the core of a leg is not far");
    expect(!holds_far(kernel_trailed_velocity, kernel_trailed_velocity_far, in_wake, "in a wake"),
           "a point in the core of a wake is not far");
    expect(!holds_far(kernel_bound_velocity, kernel_bound_velocity_far, in_bound, "in the bound"),
           "a point in the core of a bound vortex is not far");
    in_bound["point"][2] += 1;
    expect(holds_far(kernel_bound_velocity, kernel_bound_velocity_far, in_bound, "off the bound"),
           "a point off the core of a bound vortex is far");
    std::cout << (failures ? "FAILED\n" : "the far kernels hold\n");
    return failures != 0;
}
