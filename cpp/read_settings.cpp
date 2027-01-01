#include "settings.hpp"

#include <algorithm>
#include <cmath>

#include "schema.hpp"

namespace symawe {
namespace {

std::optional<double> single(const Value &list) {
    if (!list.given()) return {};
    return list.numbers().at(0);
}

std::vector<double> per_winch(const Value &list) {
    return list.given() ? list.numbers() : std::vector<double>();
}

} // namespace

WindField wind_field_of(const Value &name) {
    if (name.text() == "profile") return WindField::PROFILE;
    if (name.text() == "per_point") return WindField::PER_POINT;
    name.refuse("is " + name.text() + ", none of profile, per_point");
}

Method method_named(const Value &name) {
    auto found = std::ranges::find(METHOD_NAMES, name.text());
    if (found == std::end(METHOD_NAMES)) name.refuse("is no solver of a flight");
    return Method(found - METHOD_NAMES);
}

Settings read_settings(std::string_view text) {
    Document document = read_settings_document(text);
    Value system = document["system"], solver = document["solver"], initial = document["initial"];
    Value environment = document["environment"], lines = document["lines"];
    std::vector<double> wind = environment["wind_vec"].numbers();
    Settings settings{
        .environment = {.g = system["g_earth"].number(),
                        .wind_ground = Eigen::Map<Vector3d>(wind.data()),
                        .wind_field = wind_field_of(environment["wind_field"]),
                        .profile_law = environment["profile_law"].integer(),
                        .h_ref = environment["h_ref"].number(),
                        .alpha = environment["alpha"].number(),
                        .z0 = environment["z0"].number(),
                        .rho_0 = environment["rho_0"].number(),
                        .temp_ref = environment["temp_ref"].number(),
                        .height_ground = environment["height_gnd"].number()},
        .run = {.abs_tol = solver["abs_tol"].number(),
                .rel_tol = solver["rel_tol"].number(),
                .sample_freq = system["sample_freq"].number(),
                .sim_time = system["sim_time"].number(),
                .aero_interval = double(solver["aero_interval"].integer()),
                .aero_keep_last = double(solver["aero_keep_last"].truth()),
                .min_wind = solver["min_wind"].number(),
                .solver = double(method_named(solver["solver"])),
                .fixed_step = solver["fixed_step"].number()},
        .lines = {.sag = lines["sag"].truth(),
                  .tether_segments = {},
                  .bridle_segments = lines["bridle_segments"].integer()},
        .start = {.elevation = single(initial["elevations"]),
                  .depower = single(initial["depowers"]),
                  .tether_lengths = per_winch(initial["l_tethers"]),
                  .reel_out_speeds = per_winch(initial["v_reel_outs"])}};
    if (Value asked = lines["tether_segments"]; asked.given())
        settings.lines.tether_segments = asked.integer();
    if (settings.start.elevation) *settings.start.elevation *= M_PI / 180;
    if (settings.start.depower) *settings.start.depower /= 100;
    return settings;
}

} // namespace symawe
