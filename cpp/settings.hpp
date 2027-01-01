/// The settings of a simulation: what is simulated, and from where.
#pragma once

#include <optional>
#include <string_view>
#include <vector>

#include "integrator.hpp"
#include "system.hpp"

namespace symawe {

class Value;

/// What the settings give of the start; what they do not stays as the structure has it.
struct Start {
    std::optional<double> elevation; ///< [rad] of the kite, seen from its winch
    std::optional<double> depower;   ///< as a fraction
    std::vector<double> tether_lengths, reel_out_speeds; ///< per winch [m], [m/s]; or none
};

struct Settings {
    Environment environment;
    RunSettings run;
    LineSettings lines;
    Start start;
};

/// The settings of the YAML document `text`, refused unless it is of schema/settings_schema.yml,
/// which has the defaults of what the document leaves out.
Settings read_settings(std::string_view text);

/// The wind field that `name` names.
WindField wind_field_of(const Value &name);
/// The method of stepping a flight that `name` names.
Method method_named(const Value &name);

} // namespace symawe
