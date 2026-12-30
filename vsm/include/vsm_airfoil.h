/* Airfoils of the Vortex-Step-Method as C functions: contours, their class-shape weights,
 * NeuralFoil, and the polars and surface pressures it gives as a wing deforms.
 *
 * Lengths are over chord, angles in radians, indices from 0, matrices column by column. A
 * contour is `n` nodes in Selig order, from the trailing edge along the upper surface to the
 * leading edge and back along the lower one. An airfoil is the `2 n_weights + 2` numbers of its
 * class-shape transformation: the weights of the upper surface, those of the lower one, the
 * weight of the leading edge and the thickness of the trailing edge. NeuralFoil takes 8 weights
 * per surface, so VSM_AIRFOIL_SIZE numbers.
 *
 * Every array of doubles, counts and `coefficients` apart, that a function with an argument
 * `directions` takes or fills in holds derivatives behind the values, see `vsm_directions`; the
 * stations `x` of deflections do not.
 *
 * Functions return 0, or -1 with the reason in `vsm_last_error`. A handle of a network may be
 * used by several threads at once, one of live polars by one at a time. */
#ifndef VSM_AIRFOIL_H
#define VSM_AIRFOIL_H

#include "vortex_step_method.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    VSM_AIRFOIL_WEIGHTS = 8, /* per surface, of the airfoils NeuralFoil takes */
    VSM_AIRFOIL_SIZE = 18
};

/* ---- Contours ---- */

enum vsm_chord {
    VSM_FOREMOST_TO_REAREST, /* node, as VortexStepMethod.jl takes the chord */
    VSM_TO_MIDDLE_OF_ENDS    /* from the node furthest from it, as AeroSandbox does */
};

/* Move, turn and scale a contour to a `chord` from (0, 0) to (1, 0). `frame`
 * (4) receives the x and y of the leading edge, the chord and the angle of the chord line [rad]
 * it had, or is NULL. */
VSM_API int vsm_normalize_contour(int n, const double *x, const double *y, int chord, double *x_out,
                                  double *y_out, double *frame);

/* How a cloud of points is wrapped by a rolling ball; lengths are over its chord. */
struct vsm_shrink_wrap_settings {
    double clearance;          /* kept outside every point; the radius of convex corners */
    double min_concave_radius; /* of the ball; what it cannot enter is bridged */
    double min_clearance;      /* least clearance of a cloud that is no closed loop */
    double curvature_weight;   /* extra sampling length per radian the contour turns */
    int n_points;              /* stations per surface */
};
VSM_API void vsm_default_shrink_wrap_settings(struct vsm_shrink_wrap_settings *settings);

/* Wrap `n` points into a closed contour of `2 n_points - 1` nodes. */
VSM_API int vsm_shrink_wrap(int n, const double *x, const double *y,
                            const struct vsm_shrink_wrap_settings *settings, double *x_out,
                            double *y_out);

/* The first two `panels` (2) of a contour that cross, both -1 where none do. */
VSM_API int vsm_crossing_panels(int n, const double *x, const double *y, int *panels);

/* Heights (1) of a contour's surfaces at the chord station `station` (1). */
VSM_API int vsm_surface_heights(int n, vsm_directions directions, const double *x, const double *y,
                                const double *station, double *lower, double *upper);

/* Turn, in place, every node behind the hinge (1, 1) about it by `angle` (1), down where
 * positive. */
VSM_API int vsm_turn_trailing_edge(int n, vsm_directions directions, double *x, double *y,
                                   const double *angle, const double *hinge_x,
                                   const double *hinge_y);

/* Where a trailing edge is deflected. */
struct vsm_deflection_settings {
    double crease_frac;     /* chord station of the crease */
    double thickness_frac;  /* height of the hinge: 0 lower surface, 1 upper */
    int flip_thickness_neg; /* whether upward deflections hinge at 1 - thickness_frac */
};
VSM_API void vsm_default_deflection_settings(struct vsm_deflection_settings *settings);

/* Deflect the trailing edge of a contour by `delta`, down where positive, and wrap it again at
 * no clearance with the ball of `wrap`, which the contour was made with. The contour out has
 * `2 wrap->n_points - 1` nodes; `airfoil` (VSM_AIRFOIL_SIZE) is fitted to it. */
VSM_API int vsm_deform_section(int n, const double *x, const double *y, double delta,
                               const struct vsm_deflection_settings *deflection,
                               const struct vsm_shrink_wrap_settings *wrap, double *x_out,
                               double *y_out, double *airfoil);

/* ---- Class-shape transformation ---- */

/* The airfoil closest to a contour in least squares, once its `chord` is normalised.
 * `n_dropped`, or NULL, receives how many directions of the fit the contour's stations left
 * open. */
VSM_API int vsm_fit_airfoil(int n, const double *x, const double *y, int n_weights, int chord,
                            double *airfoil, int *n_dropped);

/* The contour of an airfoil, `2 n_points - 1` nodes at cosine-spaced stations. */
VSM_API int vsm_airfoil_contour(int n_weights, const double *airfoil, int n_points, double *x,
                                double *y);

/* The matrix (n, n_weights) from a change of a surface's weights to its change in height at the
 * chord fractions `x`. */
VSM_API int vsm_shape_matrix(int n, vsm_directions directions, const double *x, int n_weights,
                             double *matrix);

/* The cosine-spaced chord fractions `x` (n_stations) deflections are given at, and the matrix
 * (n_weights, n_stations) from a deflection to weights, regularised by `ridge` over the square of
 * the largest singular value. Either output may be NULL. */
VSM_API int vsm_deflection_basis(int n_stations, int n_weights, double ridge, double *x,
                                 double *projection);

/* Move the surfaces of an airfoil by the deflections `upper` and `lower` (n_stations) on that
 * basis, less the straight line through their ends. */
VSM_API int vsm_deform_airfoil(int n_stations, int n_weights, double ridge, const double *airfoil,
                               const double *upper, const double *lower, double *airfoil_out);

/* The straight line through the ends of a deflection at the chord fractions `x`, and the
 * `residual` (n) without it, or NULL. */
VSM_API int vsm_chord_line(int n, vsm_directions directions, const double *x,
                           const double *deflection, double *offset, double *slope,
                           double *residual);

/* Interpolate `n` deflections at the chord `fractions`, in any order, to the chord fractions `x`
 * (n_stations), level beyond the outermost. */
VSM_API int vsm_resample_deflection(int n, vsm_directions directions, const double *fractions,
                                    const double *deflections, int n_stations, const double *x,
                                    double *resampled);

/* ---- NeuralFoil ---- */

typedef struct vsm_neuralfoil vsm_neuralfoil;

/* Read the network `model_size`, "xxsmall" to "xxxlarge", from `directory`. */
VSM_API int vsm_load_neuralfoil(const char *directory, const char *model_size,
                                vsm_neuralfoil **network);
VSM_API void vsm_free_neuralfoil(vsm_neuralfoil *network);

/* How many stations per surface the boundary layers have, and their chord fractions. */
VSM_API int vsm_neuralfoil_station_count(const vsm_neuralfoil *network, int *n_stations);
VSM_API int vsm_neuralfoil_stations(const vsm_neuralfoil *network, double *x);

/* The flow about each of `n` airfoils. */
struct vsm_airfoil_flow {
    const double *alpha, *reynolds;
    const double *n_crit;                /* critical amplification factor; NULL for 9 */
    const double *xtr_upper, *xtr_lower; /* where the flow is tripped; NULL for 1 */
};

/* What NeuralFoil says of `n` cases. Any array may be NULL. */
struct vsm_airfoil_response {
    double *cl, *cd, *cm;
    double *confidence;                  /* from 0 to 1 */
    double *xtr_upper, *xtr_lower;       /* where the flow turns turbulent */
    double *theta_upper, *theta_lower;   /* (stations, n) momentum thickness */
    double *shape_factor_upper, *shape_factor_lower; /* (stations, n) */
    /* (stations, n) over the free stream */
    double *edge_velocity_upper, *edge_velocity_lower;
};

/* Evaluate `n` cases, each with its column of `airfoils` (VSM_AIRFOIL_SIZE, n). */
VSM_API int vsm_evaluate_neuralfoil(const vsm_neuralfoil *network, int n, const double *airfoils,
                                    const struct vsm_airfoil_flow *flow,
                                    const struct vsm_airfoil_response *out);

/* ---- Surface pressure and friction ---- */

/* Pressure coefficient at every node of a contour from the edge velocities of its surfaces at
 * the chord fractions `stations`. */
VSM_API int vsm_contour_pressure(int n, const double *x, const double *y, int n_stations,
                                 const double *stations, const double *edge_velocity_upper,
                                 const double *edge_velocity_lower, double *cp);

/* Skin friction coefficient of a flat plate at `n` chord fractions, the Reynolds number (1) that
 * of the chord. */
VSM_API int vsm_flat_plate_friction(int n, vsm_directions directions, const double *x,
                                    const double *reynolds, double *cf);

/* ---- Tables over angle of attack and trailing edge deflection ---- */

struct vsm_sweep_settings {
    double n_crit, xtr_upper, xtr_lower;
    struct vsm_deflection_settings deflection;
    struct vsm_shrink_wrap_settings wrap; /* what the contour was made with */
};
VSM_API void vsm_default_sweep_settings(struct vsm_sweep_settings *settings);

/* Any array may be NULL. `n_nodes` is `2 wrap.n_points - 1`. */
struct vsm_sweep {
    double *cl, *cd, *cm, *confidence; /* (n_alpha, n_delta) */
    double *x, *y;                     /* (n_nodes, n_delta) deflected contours */
    double *cp, *cf;                   /* (n_nodes, n_alpha, n_delta) */
};

/* Evaluate a contour at every angle of attack `alpha` and deflection `delta`, both ascending. */
VSM_API int vsm_sweep_section(const vsm_neuralfoil *network, int n, const double *x,
                              const double *y, int n_alpha, const double *alpha, int n_delta,
                              const double *delta, double reynolds,
                              const struct vsm_sweep_settings *settings,
                              const struct vsm_sweep *out);

/* Replace what is not a number in each of `n_tables` tables (n_tables, n_alpha, n_delta) by the
 * mean of its nearest neighbours in the same table. `n_filled` may be NULL. */
VSM_API int vsm_fill_nans(int n_tables, int n_alpha, int n_delta, double *values, int *n_filled);

/* ---- Polars and contours ---- */

/* Coefficients over ascending angles of attack and trailing edge deflections [rad]. Those of every
 * angle of attack at the first deflection come first, then those at the second and so on. */
struct vsm_polar_grid {
    int n_alpha, n_delta;
    const double *alpha, *delta;
    const double *cl, *cd, *cm;
};

typedef struct vsm_polar_table vsm_polar_table;

/* `share` of `one` and the rest of `other`, on the angles of both. Beyond its own angles of attack
 * a polar keeps its lift and moment, and its drag goes on linearly, not below zero; beyond its
 * deflections all go on linearly. Only polars on the same angles may have them in any order. */
VSM_API int vsm_blend_polars(const struct vsm_polar_grid *one, const struct vsm_polar_grid *other,
                             double share, vsm_polar_table **blended);
/* A file of columns with a line of names, .arrow or else CSV: `alpha`, `cl`, `cd` and `cm` in any
 * order and case, or names that hold these as `CmPitch` does, and `delta` for a table over
 * deflections. Angles are in degrees there. What is not a number is filled in from its neighbours,
 * or its row left out where there is one deflection. */
VSM_API int vsm_read_polar(const char *path, vsm_polar_table **table);
/* Three CSV files, each a matrix with the deflections in its first line, as δ=5.0°, and the angle
 * of attack before each row, as α=2.0°. */
VSM_API int vsm_read_polar_matrices(const char *cl, const char *cd, const char *cm,
                                    vsm_polar_table **table);
/* The numbers of a table, which last as long as it does. */
VSM_API int vsm_grid_of(const vsm_polar_table *table, struct vsm_polar_grid *polar);
VSM_API void vsm_free_polar_table(vsm_polar_table *table);

/* The nodes of a .dat file, its lines that begin with two numbers. Receives their `count`, 0
 * where there are none, and the first `capacity` of them. */
VSM_API int vsm_read_contour(const char *path, int capacity, int *count, double *x, double *y);

/* ---- Surfaces ---- */

typedef struct vsm_section_aero vsm_section_aero;

/* The surface of an airfoil over a grid, the arrays shaped as those of a sweep. */
VSM_API int vsm_make_section_aero(int n_nodes, int n_alpha, const double *alpha, int n_delta,
                                  const double *delta, const double *x, const double *y,
                                  const double *cp, const double *cf, vsm_section_aero **aero);
/* `share` of `aero` and the rest of `other`, on the same grid. */
VSM_API int vsm_blend_section_aero(const vsm_section_aero *aero, const vsm_section_aero *other,
                                   double share, vsm_section_aero **blended);
VSM_API void vsm_free_section_aero(vsm_section_aero *aero);

/* The contour with the pressure and friction coefficients at its nodes at `alpha` and `delta`,
 * linear between the nodes of the grid and beyond it. */
VSM_API int vsm_section_surface(const vsm_section_aero *aero, double alpha, double delta, double *x,
                                double *y, double *cp, double *cf);

/* ---- Live polars ---- */

typedef struct vsm_live_polars vsm_live_polars;

/* Polars of `n_panels` airfoils (VSM_AIRFOIL_SIZE, n_panels), sampled at `offsets` from each
 * panel's angle of attack, ascending from below to above zero; NULL samples every 3 degrees from
 * -12 to 12, where `n_offsets` is 9. `n_stations` is that of the basis deflections are given on. */
VSM_API int vsm_make_live_polars(const vsm_neuralfoil *network, int n_panels,
                                 const double *airfoils, int n_offsets, const double *offsets,
                                 double n_crit, int n_stations, vsm_live_polars **live);
/* Another handle of the same airfoils as they are now, deformed and sampled apart from `live`. */
VSM_API int vsm_copy_live_polars(const vsm_live_polars *live, vsm_live_polars **copy);
VSM_API void vsm_free_live_polars(vsm_live_polars *live);

/* Move both surfaces of each airfoil as given by its column of `deflection`
 * (n_stations, n_panels); NULL takes the airfoils as given. */
VSM_API int vsm_deform_live_polars(vsm_live_polars *live, const double *deflection);
/* The airfoils (VSM_AIRFOIL_SIZE, n_panels) as last deformed. */
VSM_API int vsm_live_airfoils(const vsm_live_polars *live, double *airfoils);

/* Sample the deformed airfoils about `alpha_ref` (n_panels): `alpha`, `cl`, `cd` and `cm` are
 * (n_offsets, n_panels), `confidence` (n_panels) the lowest of each panel. */
VSM_API int vsm_sample_live_polars(vsm_live_polars *live, const double *alpha_ref,
                                   const double *reynolds, double *alpha, double *cl, double *cd,
                                   double *cm, double *confidence);

/* The largest distance of `alpha` (n_panels) from the angles last sampled about, over the reach
 * of the samples: beyond 1 a panel flies outside its polar. */
VSM_API int vsm_live_polar_drift(const vsm_live_polars *live, const double *alpha, double *drift);

/* Pressure coefficients of the deformed airfoils at `alpha` (n_panels) at the nodes of their
 * contours, which follow each other: those of panel k are `start`[k] to `start`[k + 1] - 1. */
VSM_API int vsm_live_pressure(const vsm_live_polars *live, const int *start, const double *x,
                              const double *y, const double *alpha, const double *reynolds,
                              double *cp);
/* How far the deformation moves the contours up at the chord fractions `x`, laid out alike. */
VSM_API int vsm_live_shape_offset(const vsm_live_polars *live, const int *start, const double *x,
                                  double *offset);

/* ---- LeadingFoil ---- */

/* An airfoil with an inflated leading edge by the parameters of Masure's thesis, over chord but
 * for `delta`. */
struct vsm_inflatable_profile {
    double t;          /* diameter of the tube */
    double eta, kappa; /* chordwise position and height of the largest camber */
    double delta;      /* reflex of the trailing edge [deg] */
    double lambda;     /* tension of the camber */
    double phi;        /* tension of the leading edge: 0.65, else only the confidence falls */
};

enum { VSM_INFLATABLE_NODES = 160 }; /* of the contour of such an airfoil */

/* The coefficients of a profile and its surface at ascending angles of attack, over the whole
 * circle, from the network of LeadingFoil.jl trained on Masure's computed flows. In `out` `n_delta`
 * is 1 and `n_nodes` VSM_INFLATABLE_NODES. It learned from `t` of 0.03 to 0.12, `eta`
 * of 0.08 to 0.4, `kappa` of 0.04 to 0.16 and of `t` / 2 to 2.5 `t`, `delta` of -8 to 0, `lambda`
 * of 0.1 to 0.4, Reynolds numbers of 1e6 to 2e7 and angles of -10 to 22 degrees, away from which
 * the `confidence` falls from 1 to 0; at larger angles the airfoil is stalled, and the pressure is
 * that at the nearest of these. The friction is that of a flat plate: LeadingFoil gives none. */
VSM_API int vsm_sweep_leadingfoil(const struct vsm_inflatable_profile *profile, double reynolds,
                                  int n_alpha, const double *alpha, const struct vsm_sweep *out);

/* Whether that network was trained on such airfoils at such a Reynolds number, 1 or 0: whether its
 * confidence reaches 0.5 at any angle of attack of the training. */
VSM_API int vsm_leadingfoil_knows(const struct vsm_inflatable_profile *profile, double reynolds,
                                  int *known);

/* ---- Polynomial polars ---- */

/* Breukels' regression for an inflatable leading edge of tube diameter `t` and an airfoil of
 * camber `kappa`: `coefficients` (4, 3) of the powers of the angle of attack [rad], the constant
 * first, for cl, cd and cm. It holds up to 20 degrees either side. */
VSM_API int vsm_breukels_polynomial(double t, double kappa, double *coefficients);

/* Evaluate polynomials (n_powers, 3) at `n` angles of attack up to `stall_angle` either side, and
 * beyond it cl as 2 cos(alpha) sin(alpha)^2 and cd as 2 sin(alpha)^3. Thin airfoil theory is the
 * coefficients 0 and 2 pi for cl with an infinite stall angle. */
VSM_API int vsm_stalling_polynomial(int n, vsm_directions directions, int n_powers,
                                    const double *coefficients, double stall_angle,
                                    const double *alpha, double *cl, double *cd, double *cm);

#ifdef __cplusplus
}
#endif
#endif
