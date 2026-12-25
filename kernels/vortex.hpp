/// The equations of the Vortex-Step-Method: vortex filaments, panel geometry, section flow
/// and section forces, as functions of CasADi expressions.
///
/// Axes follow VortexStepMethod.jl: `x` chordwise, `y` spanwise, `z` normal to both. Vectors
/// are 3x1 columns in any one frame.
#pragma once

#include <array>
#include <casadi/casadi.hpp>

namespace symawe::vortex {

using casadi::SX;

constexpr double OSEEN = 1.25643;
constexpr double AIR_VISCOSITY = 1.48e-5; // [m^2/s] kinematic, sets the wake's viscous core
constexpr double AERO_CENTRE = 0.25;      // chord fraction of the bound vortex
constexpr double CONTROL_POINT = 0.75;    // chord fraction where the circulation is solved
constexpr double TINY = 1e-300;           // keeps a division by a zero distance finite

inline SX norm(const SX &v) { return sqrt(sumsqr(v)); }

/// The part of `v` square to the unit vector `axis`.
inline SX across(const SX &v, const SX &axis) { return v - dot(v, axis) * axis; }

/// Biot-Savart velocity of a unit-circulation segment `r0`, seen from `r1` and `r2`.
inline SX biot_savart(const SX &r0, const SX &r1, const SX &r2) {
    SX r1xr2 = cross(r1, r2);
    return r1xr2 / (4 * casadi::pi * sumsqr(r1xr2)) * dot(r0, r1 / norm(r1) - r2 / norm(r2));
}

/// Velocity [m/s] at `point` of a unit-circulation vortex from `start` to `end`.
///
/// Inside the core radius `core` [m] the velocity falls linearly to zero on the line.
inline SX straight_filament(const SX &point, const SX &start, const SX &end, const SX &core) {
    SX r0 = end - start, r1 = point - start, r2 = point - end;
    SX dist = norm(cross(r1, r0)) / norm(r0);
    SX radial = across(r1, r0 / norm(r0));
    SX to_core = core * radial / fmax(norm(radial), TINY);
    SX on_core = dist / core * biot_savart(r0, r1 - radial + to_core, r2 - radial + to_core);
    return if_else(dist > core, biot_savart(r0, r1, r2),
                   if_else(dist < 1e-12 * core, 0, on_core));
}

/// `straight_filament` with a core radius of `core_fraction` times its length.
inline SX bound_filament(const SX &point, const SX &start, const SX &end,
                         const SX &core_fraction) {
    return straight_filament(point, start, end, core_fraction * norm(end - start));
}

/// Viscous core radius [m] of a wake filament `dist` [m] downstream at `speed` [m/s].
inline SX oseen_core(const SX &dist, const SX &speed) {
    return sqrt(4 * OSEEN * AIR_VISCOSITY * dist / speed);
}

/// `straight_filament` with the Lamb-Oseen core a wake at `speed` [m/s] has grown; zero on
/// the filament's line.
inline SX trailing_filament(const SX &point, const SX &start, const SX &end, const SX &speed) {
    SX dist = norm(cross(point - start, (end - start) / norm(end - start)));
    SX on_line = dist <= 1e-10 * fmax(norm(point - start), norm(end - start));
    return if_else(on_line, 0, straight_filament(point, start, end, oseen_core(dist, speed)));
}

/// Velocity at `point` of a unit-circulation vortex from `start` to infinity along the unit
/// `direction`, circulating with `sign`.
inline SX wake_filament(const SX &point, const SX &start, const SX &direction, const SX &speed,
                        double sign) {
    SX r1 = point - start, radial = across(r1, direction), dist = norm(radial);
    SX core = oseen_core(dist, speed);
    SX on_core = r1 - radial + core * radial / fmax(dist, TINY);
    SX seen_from = if_else(dist > core, r1, on_core), r1xd = cross(seen_from, direction);
    SX velocity = -sign * r1xd / (4 * casadi::pi * sumsqr(r1xd))
                  * (1 + dot(seen_from, direction) / norm(seen_from));
    return if_else(dist < 1e-16, 0, if_else(dist < 1e-12 * core, 0, velocity));
}

/// The four corners a panel's horseshoe vortex runs through: the ends of its bound filament
/// and the trailing edge behind each.
struct Corners {
    SX bound_1, bound_2, te_1, te_2;
};

/// Velocity at `point` of a panel's unit-circulation horseshoe without its bound filament,
/// its wake leaving along `wake_dir` at `speed` [m/s].
inline SX trailed_system(const SX &point, const Corners &ring, const SX &wake_dir,
                         const SX &speed) {
    return trailing_filament(point, ring.bound_1, ring.te_1, speed)
           + trailing_filament(point, ring.te_2, ring.bound_2, speed)
           + wake_filament(point, ring.te_1, wake_dir, speed, 1)
           + wake_filament(point, ring.te_2, wake_dir, speed, -1);
}

/// Velocity at `point` of a panel's whole unit-circulation horseshoe.
inline SX horseshoe(const SX &point, const Corners &ring, const SX &wake_dir, const SX &speed,
                    const SX &core_fraction) {
    return bound_filament(point, ring.bound_2, ring.bound_1, core_fraction)
           + trailed_system(point, ring, wake_dir, speed);
}

/// Velocity at `point` of an infinite 2-D vortex along the bound filament, unit circulation:
/// what the control point sees of its own panel in a 2-D section.
inline SX section_self_induction(const SX &point, const SX &bound_1, const SX &bound_2) {
    SX axis = (bound_1 - bound_2) / norm(bound_1 - bound_2);
    SX axis_x_r = cross(axis, point - 0.5 * (bound_1 + bound_2));
    return axis_x_r / (2 * casadi::pi * sumsqr(axis_x_r));
}

/// The point at `fraction` of the chord from the leading to the trailing edge.
inline SX on_chord(const SX &le, const SX &te, double fraction) {
    return (1 - fraction) * le + fraction * te;
}

/// Width [m] of the panel between sections 1 and 2, along its bound vortex.
inline SX panel_width(const SX &le_1, const SX &te_1, const SX &le_2, const SX &te_2) {
    return norm(on_chord(le_1, te_1, AERO_CENTRE) - on_chord(le_2, te_2, AERO_CENTRE));
}

/// Axes, chord [m], aerodynamic centre, control point and bound vortex ends of the panel
/// between sections 1 and 2; `chord_weight` is section 1's share of the panel's chord line.
struct PanelGeometry {
    SX x, y, z, chord, aero_centre, control_point, bound_1, bound_2;

    PanelGeometry(const SX &le_1, const SX &te_1, const SX &le_2, const SX &te_2,
                  const SX &chord_weight) {
        bound_1 = on_chord(le_1, te_1, AERO_CENTRE);
        bound_2 = on_chord(le_2, te_2, AERO_CENTRE);
        y = (bound_1 - bound_2) / panel_width(le_1, te_1, le_2, te_2);
        auto shared = [&](const SX &one, const SX &two) {
            return chord_weight * one + (1 - chord_weight) * two;
        };
        SX le = shared(le_1, le_2), te = shared(te_1, te_2), chord_line = across(te - le, y);
        x = chord_line / norm(chord_line);
        z = cross(x, y);
        chord = 0.5 * (norm(across(te_1 - le_1, y)) + norm(across(te_2 - le_2, y)));
        aero_centre = on_chord(le, te, AERO_CENTRE);
        control_point = on_chord(le, te, CONTROL_POINT);
    }
};

/// Share of a panel's first section in its chord line, from its own and its neighbours'
/// widths [m]; a panel at an end has no neighbour there.
inline SX chord_weight(const SX &width_before, const SX &width, const SX &width_after,
                       const SX &is_first, const SX &is_last) {
    SX before = width_before / (width_before + width), after = width / (width + width_after);
    return 1 - if_else(is_first, if_else(is_last, 0.5, after),
                       if_else(is_last, before, 0.25 * (before + after + 1)));
}

/// Angle of attack [rad] and speed across the span [m/s] of a flow's components along a
/// panel's chord and its normal.
inline std::array<SX, 2> section_flow(const SX &chordwise, const SX &normal) {
    return {atan2(normal, chordwise), sqrt(sq(chordwise) + sq(normal))};
}

/// Circulation [m^2/s] a section of `chord` [m] carries at `speed` [m/s] and lift `cl`.
inline SX section_circulation(const SX &speed, const SX &chord, const SX &cl) {
    return 0.5 * speed * chord * cl;
}

/// Force [N] and pitching moment [N m] of a panel: magnitudes at the polar's `cl`, `cd`, `cm`
/// and the section `speed`, drag along the section-plane part of `flow`, lift across it.
inline std::array<SX, 2> section_forces(const SX &flow, const SX &speed, const SX &cl,
                                        const SX &cd, const SX &cm, const SX &chord,
                                        const SX &width, const SX &x, const SX &y, const SX &z,
                                        const SX &rho) {
    SX in_plane = dot(flow, x) * x + dot(flow, z) * z, drag = in_plane / norm(in_plane);
    SX lift = cross(drag, y);
    lift = lift / norm(lift);
    SX load = 0.5 * rho * sq(speed) * chord * width;
    return {load * (cl * lift + cd * drag), load * chord * cm * y};
}

/// Kutta-Joukowski force [N] on a section's leg from bound vortex to trailing edge.
inline SX trailed_force(const SX &rho, const SX &net_circulation, const SX &velocity,
                        const SX &leg) {
    return rho * net_circulation * cross(velocity, leg);
}

} // namespace symawe::vortex
