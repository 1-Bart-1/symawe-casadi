/* The laws of this library, by their kind and the name that a structure document gives them. */
#include "aero_laws.h"
#include "line_laws.h"
#include "symawe_casadi.h"
#include "tube_laws.h"
#include "winch_laws.h"

SYMAWE_API const symawe_law symawe_laws[] = {
    {"winch", "PlainTorqueWinch", &kernel_plain_torque_winch},
    {"winch", "GeneratorWinch", &kernel_generator_winch},
    {"winch", "LaggedWinch", &kernel_lagged_winch},
    {"line", "straight", &kernel_straight_line},
    {"line", "stiffening", &kernel_stiffening_line},
    {"line", "relaxing", &kernel_relaxing_line},
    {"tube", "tie", &kernel_tie},
    {"tube", "relaxing_tie", &kernel_relaxing_tie},
    {"aero", "slender", &kernel_slender_wing},
    {"aero", "lagging", &kernel_lagging_wing},
    {"panel", "polars", &kernel_polar_panel},
    {0}};
