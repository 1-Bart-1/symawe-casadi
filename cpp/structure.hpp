/// Reading and writing a kite system as an awesIO structure document.
///
/// The structure document is the one KiteGeometry.jl writes and SymbolicAWEModels.jl reads,
/// SymbolicAWEModels' own columns included; values it leaves unset take the same defaults as
/// there, from a KiteUtils settings document.
#pragma once

#include <string>
#include <string_view>

#include "system.hpp"

namespace symawe {

/// The kite system of the YAML document `structure`, with defaults from the YAML document
/// `settings`.
///
/// `conditions`, a JSON or YAML document of a SymbolicAWEModels.jl run or empty, may give the
/// wind (`wind_ground`, `wind_field`, `profile_law`, `h_ref`, `alpha`, `z0`, `rho_0`, `g`), the
/// brakes of the winches (`winch_brake`) and the wing's aerodynamic mesh (`mesh`), its strut
/// points named as in the structure document.
KiteSystem read_system(std::string_view structure, std::string_view settings,
                       std::string_view conditions);

/// The structure document of a system without a wing, under `name`.
///
/// Such a document gives every segment line drag, so a segment without it is an error.
std::string write_system(const KiteSystem &system, const std::string &name);

} // namespace symawe
