/* The Vortex-Step-Method as C functions.
 *
 * A wing is a row of `n` panels between `n + 1` sections; panel k lies between the sections k
 * and k + 1. Vectors are three numbers in a row in the caller's frame, arrays run over them
 * first and then over the panels, SI units. A panel's axes are `x` along its chord, `y` along
 * its span from section k + 1 to section k and `z` normal to both.
 *
 * Every array of doubles that a function with an argument `directions` takes or fills in holds
 * derivatives behind the values, see `vsm_directions`.
 *
 * Functions return 0, or -1 with the reason in `vsm_last_error`. */
#ifndef VORTEX_STEP_METHOD_H
#define VORTEX_STEP_METHOD_H

#if defined(_WIN32)
#define VSM_API __declspec(dllexport)
#else
#define VSM_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

VSM_API const char *vsm_version(void);
/* Why the last call of this thread failed. */
VSM_API const char *vsm_last_error(void);

/* The directions derivatives are taken in. An array holds the values and then, one after the
 * other, their derivatives in each of `first` directions. Where `second` is not 0 all of that is
 * followed by its own derivative in each of `second` more directions, so that the array ends in
 * second derivatives. */
typedef struct {
    int first, second;
} vsm_directions;

/* ---- Geometry ---- */

enum vsm_spacing {
    VSM_UNIFORM, /* along the quarter-chord line */
    VSM_COSINE,
    VSM_SPLIT /* each given panel into equal ones */
};

/* The sections with the leading edges `le` in their order along a wing: the one farthest along
 * `spanwise`, then always the nearest that is left. `order`[k] is the one at place k. */
VSM_API int vsm_order_sections(int n, const double *le, const double *spanwise, int *order);

/* Lay `n_panels` + 1 sections over the `n_given` ones. The section `left`[k] and the next, at
 * the shares `weight`[k] and 1 - `weight`[k], are what section k lies between. `billowing` is
 * how much shorter than its arc the straight trailing edge of a given panel is, below 1; it
 * needs VSM_SPLIT and turns the chords in between about the leading edge. */
VSM_API int vsm_refine(int n_given, const double *le, const double *te, int n_panels, int spacing,
                       double billowing, double *le_out, double *te_out, int *left, double *weight);

/* Between which two of `n_given` sections each of `n` others lies, by the nearest point of the
 * line through the given quarter chords: `left`[k] and the next, at the shares `weight`[k] and
 * 1 - `weight`[k]. The first and the last are those of the given ones. */
VSM_API int vsm_follow_sections(int n_given, const double *le_given, const double *te_given,
                                int n, const double *le, const double *te, int *left,
                                double *weight);

/* ---- Slices of a wing's surface ---- */

/* Triangles between vertices [m], x from the leading to the trailing edge, y along the span and z
 * up. */
struct vsm_surface_mesh {
    int n_vertices, n_faces;
    const double *vertices; /* (3, n_vertices) */
    const int *faces;       /* (3, n_faces) vertices of each, from 0 */
};

/* March the leading edge from the middle of the span to both tips in steps of the arc length
 * `step`. Receives the `count` of stations along y and, of each, both edges, a `point` in the
 * plane of its cut and the `tangent` of the leading edge, all (3, `capacity`). */
VSM_API int vsm_march_edges(const struct vsm_surface_mesh *mesh, double step, int capacity,
                            int *count, double *le, double *te, double *point, double *tangent);

/* Which of `n_stations` marched ones are nearest to `n` spread evenly along the quarter-chord line,
 * seen along the chord. Those with a chord below `least_chord` of the longest are left out, and
 * the outermost lie `wingtip_distance` further inboard. */
VSM_API int vsm_spread_stations(int n_stations, const double *le, const double *te, int n,
                                double wingtip_distance, double least_chord, int *stations);

/* The `axes` (3, 3) of the slice through a chord across a leading edge along `tangent`: along the
 * chord, along the span and up. All 0 where the leading edge runs along x. */
VSM_API int vsm_slice_axes(const double *le, const double *te, const double *tangent,
                           double *axes);

/* The slice at one station: its outline (3, n_outline) [m] and, over the chord and in Selig order,
 * its contour of `n_contour` nodes. Both numbers are 0 where it closes to no airfoil. The arrays,
 * of `capacity` points, are filled only if they hold them all. */
VSM_API int vsm_slice(const struct vsm_surface_mesh *mesh, const double *le, const double *te,
                      const double *point, const double *tangent, int capacity, int *n_outline,
                      double *outline, int *n_contour, double *x, double *y);

/* Turn the chords of `n_sections` about the local span through their leading edge by `angle`
 * [rad], nose up. */
VSM_API int vsm_twist(int n_sections, vsm_directions directions, const double *le, const double *te,
                      const double *angle, double *te_out);

struct vsm_panels {
    double *x, *y, *z;                    /* (3, n) axes */
    double *chord, *width;                /* (n) [m], both square to the other */
    double *aero_centre, *control_point;  /* (3, n) */
    double *bound_1, *bound_2;            /* (3, n) ends of the bound vortex */
    double *te_1, *te_2;                  /* (3, n) where the wake leaves */
};

/* Panels between sections, their bound vortex at the share `aero_centre` of the chord and the
 * circulation solved at the share `control_point`. */
VSM_API int vsm_make_panels(int n, vsm_directions directions, const double *le, const double *te,
                            double aero_centre, double control_point, struct vsm_panels *out);

/* Move the wake's start, and the control points with it, to where legs from the bound vortex
 * square to it reach the trailing edge, or legs along `direction` where one is given. */
VSM_API int vsm_turn_legs(int n, vsm_directions directions, const double *te, double aero_centre,
                          double control_point, const double *direction, struct vsm_panels *panels);

/* ---- Induced velocity ---- */

enum vsm_filament {
    VSM_BOUND,   /* `shape` is the core radius over the length */
    VSM_TRAILED, /* `shape` is the speed [m/s] its core has grown at */
    VSM_WAKE     /* from `start` to infinity along the unit vector `end`; `shape` as above */
};

/* Velocity (3, n) at `n` points of as many vortices of unit circulation. */
VSM_API int vsm_filament_velocity(int filament, int n, vsm_directions directions,
                                  const double *point, const double *start, const double *end,
                                  const double *shape, double *velocity);

enum vsm_rings {
    VSM_WHOLE,
    VSM_WITHOUT_BOUND,    /* what a point on the bound vortex sees */
    VSM_WITHOUT_OWN_2D    /* less, at point k, the 2-D vortex along the bound one of ring k */
};

/* Velocity at `n_points` points of the unit circulation of each of `n` panels, whose wake
 * leaves along `inflow` (3, n) and whose bound vortex has a core of `core_fraction` (1) times its
 * length: (n, n_points, 3), the panel running first. */
VSM_API int vsm_induction(int rings, int n_points, int n, vsm_directions directions,
                          const double *point, const struct vsm_panels *panels,
                          const double *inflow, const double *core_fraction, double *induction);

/* Velocity (3, n_points) that the `circulation` (n) of the panels causes at the points of an
 * `induction`, added to what `velocity` holds. */
VSM_API int vsm_add_induced(int n_points, int n, vsm_directions directions, const double *induction,
                            const double *circulation, double *velocity);

/* Where along the chord, as shares of it, the `n_strips` strips lie that the bound vorticity
 * of a thin airfoil is spread over, and the share of it that each has. */
VSM_API int vsm_chord_strips(int n_strips, double *chordwise, double *share);

/* What to add to the induction without bound vortices at the aerodynamic centres for the bound
 * vortex being curved, swept or cut by oblique ribs: (n, n, 3). The bound vorticity is spread
 * over the `n_strips` strips at `chordwise` with their `share` of it, which add up to 1, or
 * with `n_strips` 0 over the 24 of `vsm_chord_strips`. */
VSM_API int vsm_curved_bound_induction(int n, vsm_directions directions,
                                       const struct vsm_panels *panels, const double *inflow,
                                       double aero_centre, const double *core_fraction,
                                       int n_strips, const double *chordwise,
                                       const double *share, double *induction);

/* The `induction` (n, n, 3) at the aerodynamic centres of `n_wings` wings, `wing_panels` (n_wings)
 * the number of panels of each in turn. A panel does not see the bound vortices of its own wing,
 * on whose line it lies, but `with_shape` what `vsm_curved_bound_induction` adds for them. That
 * takes long and is kept for each wing of the last call on a thread, until its panels change; the
 * inflow counts for it only within the vortices' cores. */
VSM_API int vsm_aero_centre_induction(int n, int n_wings, const int *wing_panels,
                                      vsm_directions directions, const struct vsm_panels *panels,
                                      double aero_centre, const double *inflow,
                                      const double *core_fraction, int with_shape,
                                      double *induction);

/* ---- Circulation ---- */

/* Coefficients over the angle of attack: `n` values at the angles `alpha` [rad], linear in
 * between and level beyond, or without `alpha` the `n` coefficients of polynomials in it,
 * lowest power first. With `has_derivatives` the coefficients hold directions too. Past
 * `stall_angle` [rad] either side of zero, unless that is 0, polynomials give way to a lift
 * coefficient of 2 cos(alpha) sin(alpha)^2 and a drag coefficient of 2 sin(alpha)^3. */
struct vsm_polar {
    int n, has_derivatives;
    const double *alpha, *cl, *cd, *cm;
    double stall_angle;
};

VSM_API int vsm_coefficients(int n, vsm_directions directions, const struct vsm_polar *polars,
                             const double *alpha, double *cl, double *cd, double *cm);

enum vsm_loop { VSM_RELAXED, VSM_ANDERSON, VSM_NEWTON };

/* How a circulation is solved. The first `loop` runs and, where it is not the relaxed one,
 * fails and `falls_back`, the relaxed one after it. A relaxed loop that fails with a relaxation
 * above `retried_above` runs once more, with half of it or, where that is less, the stable one:
 * 0.8 of `vsm_relaxation_limit`. Every loop starts from the same circulation. */
struct vsm_circulation_settings {
    int loop;
    int max_iterations, anderson_iterations, newton_iterations; /* of each loop */
    double tolerance;            /* on the largest change over the largest circulation */
    double smallest_circulation; /* [m^2/s] the least the change is compared with */
    double atol;                 /* [m^2/s] change that Newton's method may stop at as well */
    int unrelaxed;               /* whether the change is that before relaxation */
    double relaxation;           /* of the relaxed loop, 0 for the stable one */
    double anderson_relaxation;  /* of the accelerated loop, 0 for that of the relaxed one */
    int at_aero_centre;          /* where the induction is taken, for the stable relaxation */
    int damped;                  /* whether the relaxed loop damps an oscillating change */
    int patience;                /* iterations without improvement to stop at, 0 for never */
    double improvement;          /* the share by which the change must fall in them */
    int anderson_depth;
    double anderson_mixing;
    double pseudo_time_step;     /* of Newton's method where it stalls */
    int falls_back;
    double retried_above;        /* infinity for a relaxed loop that is never run again */
    int physical_only; /* whether a root counts only where each panel induces less than it meets */
};

/* What the settings are before a caller's own: one loop alone, or a solve as one of the two
 * packages before this one runs it.
 *
 *                       VSM_ONE_LOOP   VSM_AS_PYTHON   VSM_AS_JULIA
 *   unrelaxed           0              0               1
 *   relaxation          0.03           0               0
 *   anderson_relaxation 0              0               0.03
 *   retried_above       infinity       0               0.001
 *   physical_only       0              0               1
 */
enum vsm_sequence {
    VSM_ONE_LOOP,
    VSM_AS_PYTHON, /* the Vortex-Step-Method package of Python, 2.3.0 */
    VSM_AS_JULIA   /* VortexStepMethod.jl 6.3.1 */
};
VSM_API void vsm_default_circulation_settings(int sequence,
                                              struct vsm_circulation_settings *settings);

struct vsm_circulation_report {
    int converged, iterations, evaluations, stagnated; /* of the last loop run */
    double change;     /* the last, as the tolerance is compared with */
    int loop;          /* the last one run */
    double relaxation; /* its own */
    int retried;       /* whether it is a relaxed loop run again */
    int physical;      /* 0 where it found a root that does not count for `physical_only` */
};

struct vsm_wing_flow {
    const double *induction;        /* (n, n, 3) at the control points */
    const double *inflow;           /* (3, n) [m/s] */
    const double *x, *z;            /* (3, n) */
    const double *chord, *width;    /* (n) [m] */
    const struct vsm_polar *polars; /* (n) */
    const double *viscosity; /* (1) factor of the artificial one past stall, NULL for none */
};

/* Solve the `circulation` (n) [m^2/s] by the loops of the settings, starting from what it
 * holds, and the angle of attack [rad] and speed across the span [m/s] it was last evaluated
 * at. Not converging is no failure: see the report. Derivatives are those of the converged
 * solution. */
VSM_API int vsm_solve_circulation(int n, vsm_directions directions,
                                  const struct vsm_wing_flow *flow,
                                  const struct vsm_circulation_settings *settings,
                                  double *circulation, double *alpha, double *speed,
                                  struct vsm_circulation_report *report);

/* The circulation (n) that the lift at `alpha` and `speed` asks for, smoothed along the span by
 * the artificial viscosity where a panel is past stall. */
VSM_API int vsm_target_circulation(int n, const struct vsm_wing_flow *flow, const double *alpha,
                                   const double *speed, double *target);

/* The largest relaxation the relaxed loop converges with in attached flow. */
VSM_API int vsm_relaxation_limit(int n, const struct vsm_wing_flow *flow, int at_aero_centre,
                                 double *limit);

/* ---- Loads ---- */

/* Angle of attack [rad] and speed across the span [m/s] of the velocities (3, n). */
VSM_API int vsm_section_flow(int n, vsm_directions directions, const double *velocity,
                             const double *x, const double *z, double *alpha, double *speed);

struct vsm_section_loads {
    double *cl, *cd, *cm;  /* (n) of the polars, `cm` with the flow's curvature */
    double *friction_drag, *friction_span; /* (n) coefficients of the spanwise flow's friction */
    double *force;         /* (3, n) [N] at the aerodynamic centres */
    double *moment;        /* (3, n) [N m] about them */
};

/* Loads at the angle `alpha` and `speed`, turned by the angle `direction` [rad], in air of the
 * density `rho` (1) and the dynamic `viscosity` (1). `velocity` (3, n) adds the friction of the
 * flow along the span, `pitch_rate` (n) [rad/s] the moment of pitching; either may be left out. */
VSM_API int vsm_make_section_loads(int n, vsm_directions directions,
                                   const struct vsm_panels *panels, const struct vsm_polar *polars,
                                   const double *alpha, const double *speed,
                                   const double *direction, const double *velocity,
                                   const double *pitch_rate, const double *rho,
                                   const double *viscosity, struct vsm_section_loads *out);

/* The legs of the `n` panels of one wing from bound vortex to trailing edge and the points at
 * the share `along` of them, (3, n + 1). */
VSM_API int vsm_legs(int n, vsm_directions directions, const struct vsm_panels *panels,
                     double along, double *leg, double *point);

/* Force (3, n + 1) [N] on those legs in the inflow (3, n) of the panels and the velocity
 * `induced` (3, n + 1) at the points, where it acts. */
VSM_API int vsm_leg_forces(int n, vsm_directions directions, const double *leg,
                           const double *inflow, const double *induced, const double *circulation,
                           const double *rho, double *force);

/* Induced `drag` (1) [N] of all the panels, with the trailing edge points `te_1` and `te_2` (3, n),
 * in the uniform inflow `inflow` (3) from their wakes far behind. */
VSM_API int vsm_trefftz_drag(int n, vsm_directions directions, const double *te_1,
                             const double *te_2, const double *inflow,
                             const double *circulation, const double *rho, double *drag);

/* Force (3, n) [N] on `n` cables in the inflow (3, n); friction runs from `end_1` to `end_2`. */
VSM_API int vsm_cable_drag(int n, vsm_directions directions, const double *end_1,
                           const double *end_2, const double *diameter, const double *inflow,
                           double cd, double cf, const double *rho, double *force);

/* ---- Whole wings ---- */

/* The `wind` (3) [m/s] of a `speed` (1) at the angles of attack `alpha` (1) and sideslip `beta`
 * (1) [rad]: speed [cos(alpha) cos(beta), sin(beta), sin(alpha) cos(beta)]. */
VSM_API int vsm_wind(vsm_directions directions, const double *speed, const double *alpha,
                     const double *beta, double *wind);

/* The inflow (3, n) at the points (3, n) of a body that turns at `rates` (3) [rad/s] about the
 * point `about` (3), in the wind (3, n_winds), one for all points or one for each. */
VSM_API int vsm_inflow(int n, vsm_directions directions, const double *point, int n_winds,
                       const double *wind, const double *rates, const double *about,
                       double *inflow);

/* The one `wind` (3) that stands for the inflow (3, n) of panels: along its mean over their area,
 * as fast as its root mean square over it. */
VSM_API int vsm_mean_wind(int n, vsm_directions directions, const double *inflow,
                          const double *chord, const double *width, double *wind);

/* How far (1) [m] the points (3, n) reach along `direction` (3). */
VSM_API int vsm_extent(int n, vsm_directions directions, const double *points,
                       const double *direction, double *extent);

/* The `area` (1) [m^2] between the edges (3, n_sections) of a wing, seen along `normal` (3), or
 * without one that of its surface. */
VSM_API int vsm_wing_area(int n_sections, vsm_directions directions, const double *le,
                          const double *te, const double *normal, double *area);

/* The sum (3) of the forces (3, n) at `point` (3, n) and that of their moments about the point
 * `about` (3), with the moments (3, n) of their own unless `moment` is NULL. */
VSM_API int vsm_sum_loads(int n, vsm_directions directions, const double *point,
                          const double *force, const double *moment, const double *about,
                          double *total_force, double *total_moment);

/* What each force (3, n) has along its inflow (3, n), the `drag` (n), square to that and to
 * `spanwise` (3), the `lift` (n), and square to both, the `side` force (n). */
VSM_API int vsm_load_components(int n, vsm_directions directions, const double *force,
                                const double *inflow, const double *spanwise, double *lift,
                                double *drag, double *side);

/* Where the line that `force` (3) acts along, given its `moment` (3) about the point `about` (3),
 * first meets one of `n` panels, whose `corners` (3, 4, n) go round each: `centre` (3), not a
 * number where it meets none. */
VSM_API int vsm_centre_of_pressure(int n, vsm_directions directions, const double *corners,
                                   const double *force, const double *moment,
                                   const double *about, double *centre);

/* Where on each chord the `force` (3, n) of its panel alone has the pitching part of its `moment`
 * (3, n) about the point `about` (3): `centre` (3, n), kept between the edges, and at the
 * aerodynamic centre, at the share `aero_centre` of the chord, where no force is square to it. */
VSM_API int vsm_panel_centres_of_pressure(int n, vsm_directions directions,
                                          const struct vsm_panels *panels, double aero_centre,
                                          const double *force, const double *moment,
                                          const double *about, double *centre);

/* An elliptic `circulation` (n) of `peak` [m^2/s] for the panels of one wing with their control
 * points at `point` (3, n), over how far its `n_edges` points `edge` (3, n_edges) reach along
 * `spanwise` (3); 0 beyond them. */
VSM_API int vsm_elliptic_circulation(int n, const double *point, int n_edges, const double *edge,
                                     const double *spanwise, double peak, double *circulation);

/* ---- Wings solved ---- */

struct vsm_wings {
    int n, n_wings;
    const int *wing_panels;          /* (n_wings) how many of the `n` panels each has, in turn */
    const struct vsm_panels *panels; /* (n) those of one wing beside each other along its span */
    const struct vsm_polar *polars;  /* (n) */
    const double *corners;           /* (3, 4, n) that go round each, NULL for no centres of
                                      * pressure */
    const double *trailing_edge;     /* (3, n + n_wings) of the sections, for legs that follow the
                                      * mean inflow where it lets them, NULL for those given */
    double aero_centre, control_point; /* shares of the chord as for `vsm_make_panels` */
    const double *spanwise;          /* (3, n_wings) what the lift on each is square to, and
                                      * that on all to the first */
    const double *area, *chord;      /* (1) that coefficients are over */
    int n_cables;                    /* that hang under the wings, the arrays NULL for none */
    const double *cable_1, *cable_2; /* (3, n_cables) lower and upper end [m] */
    const double *cable_diameter;    /* (n_cables) [m] */
    double cable_cd, cable_cf;
};

/* The wind that wings which turn at `rates` (3) [rad/s] about the point `about` (3) meet. */
struct vsm_onset {
    int n_winds;              /* 1, or n for one of each panel */
    const double *wind;       /* (3, n_winds) [m/s] */
    const double *rates, *about;
    const double *pitch_rate; /* (n) [rad/s] of each panel, NULL for that of `rates` */
    const double *inflow;     /* (3, n) [m/s] the panels meet, NULL for that at their control
                               * points */
};

struct vsm_wing_settings {
    struct vsm_circulation_settings loops;
    const double *core_fraction;   /* (1) of the bound vortices */
    const double *stall_viscosity; /* (1) factor of the artificial one, NULL for none */
    const double *rho, *viscosity; /* (1) of the air */
    const double *moment_point;    /* (3) that moments are about */
    int turns_at_aero_centre; /* whether forces follow the flow there, not at the control point */
    int with_leg_forces, with_span_friction, with_pitching;
};

/* How the `n` panels fly: read by `vsm_load_wings`, and filled by `vsm_solve_wings` from the
 * `circulation` it finds there on. */
struct vsm_wing_state {
    double *circulation;   /* (n) [m^2/s] */
    double *alpha, *speed; /* (n) [rad] and across the span [m/s] */
    double *velocity;      /* (3, n) [m/s] at the points the circulation is solved at */
};

/* What is found of the loads. Any pointer may be NULL. */
struct vsm_wing_loads {
    double *inflow;                /* (3, n) */
    double *direction;             /* (n) [rad] that turns the forces */
    double *cl, *cd, *cm;          /* (n) with friction along the span and pitching */
    double *section_force, *section_moment; /* (3, n) about the aerodynamic centres, no legs */
    double *force, *moment;        /* (3, n) with half of the legs beside, about `moment_point` */
    double *leg_force, *leg_point; /* (3, n + n_wings) */
    double *cable_force, *cable_point; /* (3, n_cables) */
    double *total_force, *total_moment; /* (3) */
    double *wind;                  /* (3) that stands for the inflow, as `vsm_mean_wind` */
    double *force_coefficient, *moment_coefficient; /* (3) */
    double *lift, *drag, *side;    /* (1) [N] of the total force in that wind */
    double *own_lift, *own_drag, *own_side; /* (n) coefficients of `section_force` in its inflow */
    double *induced_drag;          /* (1) [N] of `vsm_trefftz_drag`, NaN but in one wind */
    double *centre_of_pressure;    /* (3) */
    double *centres_of_pressure;   /* (3, n) of the panels */
};

/* The loads of wings whose panels fly as `state` says. */
VSM_API int vsm_load_wings(vsm_directions directions, const struct vsm_wings *wings,
                           const struct vsm_onset *onset, const struct vsm_wing_settings *settings,
                           const struct vsm_wing_state *state, const struct vsm_wing_loads *loads);

/* Solve the circulation of wings and find their loads. Not converging is no failure. */
VSM_API int vsm_solve_wings(vsm_directions directions, const struct vsm_wings *wings,
                            const struct vsm_onset *onset,
                            const struct vsm_wing_settings *settings,
                            const struct vsm_wing_state *state, const struct vsm_wing_loads *loads,
                            struct vsm_circulation_report *report);

/* Wings in a wind of `speed` [m/s] at the angles `alpha` and `beta` [rad] of `vsm_wind` that turn
 * at `rates` [rad/s] about the point `about`. */
struct vsm_condition {
    double speed, alpha, beta;
    double rates[3], about[3];
};

/* The `coefficients` (6) of force and moment of wings and their `derivatives` (6, 5): to alpha and
 * beta [1/rad] and to the rates about x, y and z over 2 speed / `span`, 2 speed / `chord` and
 * 2 speed / `span`. Solved from `circulation` (n) on, which receives that found. Wings and settings
 * are without directions. */
VSM_API int vsm_wing_derivatives(const struct vsm_wings *wings,
                                 const struct vsm_wing_settings *settings,
                                 const struct vsm_condition *condition, double span, double chord,
                                 double *circulation, double *coefficients, double *derivatives,
                                 struct vsm_circulation_report *report);

/* The angles of attack at which the pitching moment changes sign, each between two neighbours of
 * the ascending `alpha` (n_alpha) [rad] and halved to a width of `tolerance`. Receives the
 * coefficient of the moment at `alpha`, `pitching` (n_alpha), the `count` of trims, at most
 * n_alpha - 1, their angles `trim` and the `slope` [1/rad] of the coefficient there, negative where
 * the trim is stable. Fails where a solve does not converge. */
VSM_API int vsm_trim_angles(const struct vsm_wings *wings,
                            const struct vsm_wing_settings *settings,
                            const struct vsm_condition *condition, int n_alpha,
                            const double *alpha, double tolerance, double *circulation,
                            double *pitching, int *count, double *trim, double *slope);

#ifdef __cplusplus
}
#endif
#endif
