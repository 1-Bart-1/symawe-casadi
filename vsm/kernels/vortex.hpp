/// The equations of the Vortex-Step-Method: vortex filaments, panel geometry, section flow
/// and section forces, as functions of CasADi expressions.
///
/// Axes follow VortexStepMethod.jl: `x` chordwise, `y` spanwise, `z` normal to both. Vectors
/// are 3x1 columns in any one frame.
#pragma once

#include <array>
#include <casadi/casadi.hpp>

namespace vsm::vortex {

using casadi::SX;

constexpr double OSEEN = 1.25643;
constexpr double AIR_VISCOSITY = 1.48e-5; // [m^2/s] kinematic, sets the wake's viscous core
constexpr double CORE_GROWTH = 4 * OSEEN * AIR_VISCOSITY; // [m^2/s] a wake core's radius squared
                                                          // per distance over speed
constexpr double CLEAR = 1.01; // times a core's radius squared a point is clear of it beyond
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
    return sqrt(CORE_GROWTH * dist / speed);
}

/// `straight_filament` with the Lamb-Oseen core a wake at `speed` [m/s] has grown; zero on
/// the filament's line.
inline SX trailing_filament(const SX &point, const SX &start, const SX &end, const SX &speed) {
    SX dist = norm(cross(point - start, (end - start) / norm(end - start)));
    SX on_line = dist <= 1e-10 * fmax(norm(point - start), norm(end - start));
    return if_else(on_line, 0, straight_filament(point, start, end, oseen_core(dist, speed)));
}

/// Velocity at `seen_from` of a unit-circulation vortex from the origin to infinity along the
/// unit `direction`, circulating with `sign`.
inline SX semi_infinite(const SX &seen_from, const SX &direction, double sign) {
    SX r1xd = cross(seen_from, direction);
    return -sign * r1xd / (4 * casadi::pi * sumsqr(r1xd))
           * (1 + dot(seen_from, direction) / norm(seen_from));
}

/// Velocity at `point` of a unit-circulation vortex from `start` to infinity along the unit
/// `direction`, circulating with `sign`, with the Lamb-Oseen core of `trailing_filament`.
inline SX wake_filament(const SX &point, const SX &start, const SX &direction, const SX &speed,
                        double sign) {
    SX r1 = point - start, radial = across(r1, direction), dist = norm(radial);
    SX core = oseen_core(dist, speed);
    SX on_core = r1 - radial + core * radial / fmax(dist, TINY);
    SX velocity = semi_infinite(if_else(dist > core, r1, on_core), direction, sign);
    return if_else(dist < 1e-16, 0, if_else(dist < 1e-12 * core, 0, velocity));
}

/// A velocity that holds where `is_far`: the point is clear of the cores of all its filaments,
/// on whose surface and inside which the filaments above take other formulas.
struct Far {
    SX velocity, is_far;
};

inline Far operator+(const Far &one, const Far &other) {
    return {one.velocity + other.velocity, one.is_far * other.is_far};
}

/// `straight_filament` at a distance from its line whose square is above `core_sq` and
/// `least_sq` [m^2]: outside its core and off its line.
inline Far far_filament(const SX &point, const SX &start, const SX &end, const SX &core_sq,
                        const SX &least_sq) {
    SX r0 = end - start, r1 = point - start;
    SX offset_sq = sumsqr(cross(r1, r0)), length_sq = sumsqr(r0);
    return {biot_savart(r0, r1, point - end),
            (offset_sq > CLEAR * core_sq * length_sq) * (offset_sq > CLEAR * least_sq * length_sq)};
}

/// `bound_filament` outside its core.
inline Far far_bound_filament(const SX &point, const SX &start, const SX &end,
                              const SX &core_fraction) {
    return far_filament(point, start, end, sq(core_fraction) * sumsqr(end - start), 0);
}

/// `trailing_filament` outside its core, which is as wide as the distance where that is
/// `CORE_GROWTH / speed`.
inline Far far_trailing_filament(const SX &point, const SX &start, const SX &end,
                                 const SX &speed) {
    SX longest_sq = fmax(sumsqr(point - start), sumsqr(end - start));
    return far_filament(point, start, end, sq(CORE_GROWTH / speed), 1e-20 * longest_sq);
}

/// `wake_filament` outside its core.
inline Far far_wake_filament(const SX &point, const SX &start, const SX &direction,
                             const SX &speed, double sign) {
    SX r1 = point - start, dist_sq = sumsqr(across(r1, direction));
    return {semi_infinite(r1, direction, sign),
            (dist_sq > CLEAR * sq(CORE_GROWTH / speed)) * (dist_sq > CLEAR * 1e-32)};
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

/// `trailed_system` outside the cores of its filaments.
inline Far far_trailed_system(const SX &point, const Corners &ring, const SX &wake_dir,
                              const SX &speed) {
    return far_trailing_filament(point, ring.bound_1, ring.te_1, speed)
           + far_trailing_filament(point, ring.te_2, ring.bound_2, speed)
           + far_wake_filament(point, ring.te_1, wake_dir, speed, 1)
           + far_wake_filament(point, ring.te_2, wake_dir, speed, -1);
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

/// The point at `fraction` of the way from `start` to `end`.
inline SX between(const SX &start, const SX &end, const SX &fraction) {
    return (1 - fraction) * start + fraction * end;
}

/// Width [m] of the panel between sections 1 and 2, along its bound vortex at the share
/// `aero_centre` of the chord.
inline SX panel_width(const SX &le_1, const SX &te_1, const SX &le_2, const SX &te_2,
                      const SX &aero_centre) {
    return norm(between(le_1, te_1, aero_centre) - between(le_2, te_2, aero_centre));
}

/// Axes, chord [m], aerodynamic centre, control point and bound vortex ends of the panel
/// between sections 1 and 2; `chord_weight` is section 1's share of the panel's chord line and
/// `centre_at` and `control_at` are the shares of the chord the two points lie at.
struct PanelGeometry {
    SX x, y, z, chord, aero_centre, control_point, bound_1, bound_2;

    PanelGeometry(const SX &le_1, const SX &te_1, const SX &le_2, const SX &te_2,
                  const SX &chord_weight, const SX &centre_at, const SX &control_at) {
        bound_1 = between(le_1, te_1, centre_at);
        bound_2 = between(le_2, te_2, centre_at);
        y = (bound_1 - bound_2) / panel_width(le_1, te_1, le_2, te_2, centre_at);
        SX le = between(le_2, le_1, chord_weight), te = between(te_2, te_1, chord_weight);
        SX chord_line = across(te - le, y);
        x = chord_line / norm(chord_line);
        z = cross(x, y);
        chord = 0.5 * (norm(across(te_1 - le_1, y)) + norm(across(te_2 - le_2, y)));
        aero_centre = between(le, te, centre_at);
        control_point = between(le, te, control_at);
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

/// What a flow along the span adds to a section's friction, as coefficients of drag along the
/// section's flow and of force along `y` (Gaunaa et al. 2024, doi 10.1088/1742-6596/2767/2/022068):
/// `speed` is that across the span and `along_span` the velocity along it [m/s], `viscosity`
/// the dynamic one of air [Pa s].
inline std::array<SX, 2> spanwise_friction(const SX &speed, const SX &along_span,
                                           const SX &chord, const SX &rho, const SX &viscosity) {
    SX plate = 0.062 * pow(rho * speed * chord / viscosity, -1.0 / 7);
    SX skew = pow(sqrt(sq(speed) + sq(along_span)) / speed, 5.0 / 7);
    return {plate * (skew - 1), plate * along_span / speed * skew};
}

/// Change of a thin section's quarter-chord moment coefficient where it pitches nose up at
/// `pitch_rate` [rad/s] in a flow of `speed` [m/s].
inline SX pitching_moment(const SX &pitch_rate, const SX &chord, const SX &speed) {
    return -casadi::pi / 4 * pitch_rate * chord / (2 * speed);
}

/// Force [N] and pitching moment [N m] of a panel from its coefficients at `speed` [m/s], the
/// drag at the angle `direction` [rad] to the chord and the lift square to it and the span.
inline std::array<SX, 2> section_loads(const SX &direction, const SX &speed, const SX &lift,
                                       const SX &drag, const SX &side, const SX &moment,
                                       const SX &chord, const SX &width, const SX &x,
                                       const SX &y, const SX &z, const SX &rho) {
    SX along = cos(direction) * x + sin(direction) * z;
    SX across_flow = cross(along, y), load = 0.5 * rho * sq(speed) * chord * width;
    return {load * (lift * across_flow / norm(across_flow) + drag * along + side * y),
            load * chord * moment * y};
}

/// The trailing edge `te` of a section turned nose up by `angle` [rad] about the span through
/// its leading edge `le`: the line along the leading edges `before` and `after` it, of which a
/// section that `is_first` or `is_last` has but one.
inline SX twisted_edge(const SX &le, const SX &te, const SX &before, const SX &after,
                       const SX &angle, const SX &is_first, const SX &is_last) {
    auto unit = [](const SX &v) { return v / norm(v); };
    SX from_before = if_else(is_first, SX::zeros(3), unit(before - le));
    SX to_after = if_else(is_last, SX::zeros(3), unit(le - after));
    SX axis = unit(from_before + to_after), chord = te - le;
    return le + cos(angle) * chord - sin(angle) * cross(chord, axis)
           + (1 - cos(angle)) * dot(axis, chord) * axis;
}

/// Kutta-Joukowski force [N] on a section's leg from bound vortex to trailing edge.
inline SX trailed_force(const SX &rho, const SX &net_circulation, const SX &velocity,
                        const SX &leg) {
    return rho * net_circulation * cross(velocity, leg);
}

} // namespace vsm::vortex
