# SPDX-License-Identifier: MPL-2.0
# Writes the V3 beam kite as V3Kite.jl places it, before settling, as a structure document:
# the rigid bodies, Timoshenko tubes and riding points the beam scaling study refines.
# scripts/convert_settings.py adds what V3Kite.jl has in its settings; the depower tape is
# power_tape, 0.2 m to 5.2 m long.
#
#   julia --project=reference/julia reference/julia/beam_structure.jl [out.yml]

using V3Kite, KiteGeometry, KiteUtils

const PROJECT = "system_beam.yaml"

function placed_beam()
    set_data_path(V3Kite.v3_data_path())
    kite_set = load_kite(PROJECT)
    set = Settings(V3Kite.project_path(PROJECT))
    authoring = V3Kite.struc_geometry_path(PROJECT)
    sys, transforms = V3Kite.load_v3_authoring(authoring, kite_set; set)
    isempty(transforms) || (transforms[1].elevation = deg2rad(set.elevation))
    V3Kite.place_at_tether_length!(sys, transforms, set.l_tether)
    V3Kite.apply_kite_material!(sys, kite_set)
    return sys
end

if abspath(PROGRAM_FILE) == @__FILE__
    write(get(ARGS, 1, joinpath(@__DIR__, "..", "data", "v3_beam_structure.yml")),
          to_yaml(placed_beam()))
end
