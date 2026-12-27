/// A swept, tapered wing over a range of angles of attack, how it trims and how stable it is.
#include <iostream>
#include <numbers>

#include "vortex_step_method.hpp"

namespace vsm = vortex_step_method;

int main() {
    // a leading edge tube of a tenth of the chord and 8 % camber
    vsm::Polar polar = vsm::Polar::breukels(0.1, 0.08);
    vsm::Wing wing({{{0.8, 5, 0.5}, {1.8, 5, 0.5}, polar},
                    {{0, 0, 0}, {2, 0, 0}, polar},
                    {{0.8, -5, 0.5}, {1.8, -5, 0.5}, polar}},
                   {.n_panels = 40, .spacing = VSM_SPLIT});
    vsm::Body body({wing});
    vsm::Settings settings = {.moment_point = {0.3, 0, 0}};

    std::cout << "alpha [deg]  lift [N]  drag [N]\n";
    vsm::Numbers circulation;
    for (double alpha : vsm::range(-0.05, 0.2, 5)) {
        vsm::Solution found = vsm::solve(body, {.speed = 15, .alpha = alpha}, settings,
                                         circulation);
        if (!found.converged()) return 1;
        circulation = found.circulation;
        std::cout << alpha * 180 / std::numbers::pi << "  " << found.lift << "  " << found.drag << "\n";
    }

    for (const vsm::Trim &trim : vsm::trims(body, {.speed = 15}, vsm::range(-0.1, 0.3, 10),
                                            settings))
        std::cout << (trim.slope < 0 ? "stable" : "unstable") << " trim at "
                  << trim.alpha * 180 / std::numbers::pi << " deg\n";
    vsm::Stability found = vsm::stability(body, {.speed = 15, .alpha = 0.1}, settings);
    std::cout << "roll damping " << found.by_roll[3] << ", pitch damping " << found.by_pitch[4]
              << "\n";
    return !found.converged;
}
