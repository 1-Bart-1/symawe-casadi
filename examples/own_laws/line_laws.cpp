/// Line laws: the elastic `force` [N] of a line, positive when it pulls its ends together.
///
/// A model gives a line law the `strain` of the line, its `rest_length` [m] and, by name, what a
/// segment holds (`diameter`, `unit_damping`, ...); the damping, drag and mass of the line stay
/// the segment's. Any other input is the law's own number: the `parameters` of the line's
/// material give it, and the model holds it as `p.<name>`, or, where the kernel has an output
/// `<name>_rate`, a state that the model holds as `x.<name>` and that starts as the
/// `parameters` give it, else at zero.
#include "kernel.hpp"

using namespace vsm;

namespace {

/// A line as stiff in compression as in tension, of `stiffness` [N] per strain.
const Define straight_line{{
    "straight_line", {{"strain"}, {"stiffness"}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"force", q["stiffness"] * q["strain"]}};
    }}};

/// A line that stiffens as it stretches: `stiffness` [N] per strain and `cubic_stiffness` [N]
/// per strain cubed.
const Define stiffening_line{{
    "stiffening_line", {{"strain"}, {"stiffness"}, {"cubic_stiffness"}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        SX strain = q["strain"];
        return {{"force", q["stiffness"] * strain + q["cubic_stiffness"] * pow(strain, 3)}};
    }}};

/// A line whose spring of `stiffness` [N] per strain has beside it a spring of
/// `branch_stiffness` [N] per strain in a row with a dashpot, whose strain `creep` follows the
/// line's within the `relaxation_time` [s].
const Define relaxing_line{{
    "relaxing_line",
    {{"strain"}, {"stiffness"}, {"branch_stiffness"}, {"relaxation_time"}, {"creep"}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        SX held = q["strain"] - q["creep"];
        return {{"force", q["stiffness"] * q["strain"] + q["branch_stiffness"] * held},
                {"creep_rate", held / q["relaxation_time"]}};
    }}};

} // namespace
