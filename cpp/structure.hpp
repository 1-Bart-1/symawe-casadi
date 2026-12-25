/// Reading and writing a kite system as an awesIO structure document.
///
/// The structure document is the one KiteGeometry.jl writes and SymbolicAWEModels.jl reads.
/// schema/structure_schema.yml, awesIO's own, defines it, and schema/structure_columns.yml the
/// columns that this library reads besides, with the defaults of what a document leaves out.
#pragma once

#include <string>
#include <string_view>

#include "system.hpp"

namespace symawe {

/// The kite system of the YAML document `structure`, as the YAML document `settings` starts it.
///
/// A document that is not as its schema defines it is refused with all that is wrong. So is a
/// column that no schema defines, unless `strict` is false: it changes nothing then, and is
/// written back.
///
/// `conditions`, a JSON or YAML document of a SymbolicAWEModels.jl run or empty, may give the
/// wind (`wind_ground`, `wind_field`, `profile_law`, `h_ref`, `alpha`, `z0`, `rho_0`, `g`), the
/// brakes of the winches (`winch_brake`) and the wing's aerodynamic mesh (`mesh`), its strut
/// points named as in the structure document.
KiteSystem read_system(std::string_view structure, std::string_view settings,
                       std::string_view conditions, bool strict = true);

/// The text of the definition `name` of the documents: "structure_schema",
/// "structure_columns" or "settings_schema".
const char *definition_text(const std::string &name);

/// The coefficients of the flat plates of a wing whose `plate_polar` is the YAML or JSON map
/// `text`, as that wing has them.
PlatePolar plate_polar(std::string_view text);

/// The structure document of a system as it is placed, under `name`.
///
/// It is the document that the system was read from, columns and blocks of others included, with
/// what placing, splitting and `remove_wing`, the settings and the conditions made of it. A
/// system that was not read is an error.
std::string write_system(const KiteSystem &system, const std::string &name);

} // namespace symawe
