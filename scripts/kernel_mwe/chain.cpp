/// Kernel-backend MWE: a chain of point masses hanging from an anchor, released level.
///
/// One kernel, `link.cpp`, is written once in CasADi and compiled with its Jacobian. The wiring,
/// `chain.hpp`, is two index arrays. The library flies it for 5 s with Rodas5P on the Jacobian
/// it assembles and the block LU it plans. Same system and solver as chain.jl:
///
///     cmake -S . -B build -DSYMAWE_TESTS=ON && cmake --build build
///     build/scripts/kernel_mwe/chain [masses]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "chain.hpp"
#include "integrator.hpp"

int main(int n_arguments, char **arguments) {
    using Clock = std::chrono::steady_clock;
    constexpr double DURATION = 5, TOLERANCE = 1e-6;
    constexpr int REPEATS = 20;
    int n = n_arguments > 1 ? std::atoi(arguments[1]) : 20;
    symawe::Integrator flight(std::make_shared<symawe::SteppingPlan>(chain(n)));
    flight.step_by(symawe::Method::RODAS5P);
    std::vector<double> x;
    double seconds = INFINITY;
    for (int repeat = 0; repeat < REPEATS; repeat++) {
        x.assign(6 * n, 0.0);
        for (int k = 0; k < n; k++) x[3 * k] = k + 1;
        auto start = Clock::now();
        flight.start({TOLERANCE, TOLERANCE});
        flight.advance(x.data(), DURATION);
        seconds = std::min(seconds, std::chrono::duration<double>(Clock::now() - start).count());
    }
    long steps = flight.evaluations.steps;
    const double *tip = &x[3 * n - 3];
    std::printf("%d masses: %ld steps, %ld rejected\n", n, steps, flight.evaluations.rejected);
    std::printf("tip at t = 5 s: [%.9f %.9f %.9f]\n", tip[0], tip[1], tip[2]);
    std::printf("%.1f us per step\n", 1e6 * seconds / steps);
}
