# SPDX-License-Identifier: MPL-2.0
# The aerodynamic mesh of a wing of SymbolicAWEModels.jl, as the conditions here hold it.

using SymbolicAWEModels, VortexStepMethod

"The names of the points at the leading and trailing edge of every strut of the first wing."
function strut_points(sam, mode)
    names = [string(point.name) for point in sam.definition.points]
    n_struts = Int(mode.vsm_wing.n_unrefined_sections)
    edges = Dict(place => names[i] for (i, place) in something(mode.point_to_vsm_point, ()))
    isempty(edges) || return [[edges[(s, edge)] for s in 1:n_struts] for edge in (:LE, :TE)]
    ribs = [station.points for station in sam.definition.spanwise_stations]
    return [[string(pick(rib)) for rib in ribs] for pick in (first, last)]
end

"""The mesh of the first wing: strut points, refined sections, and every panel's polars at
the angles of attack `alpha` [rad], or at the knots of its own table."""
function aero_mesh(sam, alpha=nothing)
    mode = sam.aero[1]
    panels = mode.vsm_aero.panels
    maps = hasproperty(mode, :section_left_strut) ?
        (mode.section_left_strut, mode.section_left_weight, mode.section_le_offset,
         mode.section_te_offset) : SymbolicAWEModels.build_section_interp(mode.vsm_wing)
    knots() =
        VortexStepMethod.polar_arrays!(VortexStepMethod.PolarArrays(), panels[1]).alpha
    alpha = isnothing(alpha) ? knots() : alpha
    polar(coefficient) = [[coefficient(panel, a) for a in alpha] for panel in panels]
    strut_le, strut_te = strut_points(sam, mode)
    wing = mode.vsm_wing
    return merge(section_maps(maps...), section_law(wing), Dict{String, Any}(
        "strut_le" => strut_le, "strut_te" => strut_te,
        "inflow_le_frac" => 1 - SymbolicAWEModels.COLLOCATION_CHORD_FRAC,
        "chord_weight" => SymbolicAWEModels.corner_chord_weights(mode),
        "spanwise_b" => collect(wing.spanwise_direction),
        "force_scale" => 1 + mode.aero_scale_chord, "alpha" => alpha,
        "cl" => polar(VortexStepMethod.calculate_cl),
        "cd" => polar(VortexStepMethod.calculate_cd),
        "cm" => polar(VortexStepMethod.calculate_cm)))
end

"The law by which the sections of the VortexStepMethod `wing` are laid over its struts."
section_law(wing) = Dict{String, Any}(
    "spanwise_panel_distribution" => string(wing.spanwise_distribution),
    "billowing_percentage" => wing.billowing_percentage)

"""Where the refined sections of a wing are between its struts, as the mesh holds it: the
strut to the `left` of each, the `weight` of that strut, and the offsets of its edges from
the line between the struts."""
section_maps(left, weight, le_offset, te_offset) = Dict{String, Any}(
    "strut_left" => left .- 1, "strut_weight" => weight,
    "le_offset_b" => collect(eachcol(le_offset)),
    "te_offset_b" => collect(eachcol(te_offset)))

"The pressure and friction on the surface of every strut's section, at no deflection."
function strut_surfaces(sam)
    sections = [section.section_aero for section in sam.aero[1].vsm_wing.unrefined_sections]
    undeflected(table) = [collect(row) for row in eachrow(table[:, :, 1])]
    return Dict("alpha" => sections[1].alpha_range,
        "x" => [section.x[:, 1] for section in sections],
        "y" => [section.y[:, 1] for section in sections],
        "cp" => [undeflected(section.cp) for section in sections],
        "cf" => [undeflected(section.cf) for section in sections])
end
