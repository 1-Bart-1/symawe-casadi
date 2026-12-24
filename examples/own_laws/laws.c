/* The laws of this library, by their kind and the name that a structure document gives them. */
#include "lines.h"
#include "symawe_casadi.h"
#include "tubes.h"
#include "winches.h"

const symawe_law symawe_laws[] = {{"winch", "PlainTorqueWinch", &kernel_plain_torque_winch},
                                  {"winch", "GeneratorWinch", &kernel_generator_winch},
                                  {"line", "straight", &kernel_straight_line},
                                  {"line", "stiffening", &kernel_stiffening_line},
                                  {"tube", "tie", &kernel_tie},
                                  {0}};
