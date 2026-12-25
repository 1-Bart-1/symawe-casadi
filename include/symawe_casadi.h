/* Kite systems from awesIO structure documents, flown, linearized and trimmed.
 *
 * The handles are opaque; every other quantity is an int, a double or text. Arrays hold
 * vectors one after the other, matrices column by column. Indices count from 0.
 *
 * A function that returns an int returns 0, or -1 where it fails; one that returns a handle or
 * text returns NULL where it fails. `symawe_last_error` then says why. A handle is used by one
 * thread at a time; different handles, copies of a model included, by any number.
 */
#ifndef SYMAWE_CASADI_H
#define SYMAWE_CASADI_H

#ifdef __cplusplus
extern "C" {
#endif

#ifndef SYMAWE_API
#define SYMAWE_API __attribute__((visibility("default")))
#endif

/* Why the last call that failed on this thread did. */
SYMAWE_API const char *symawe_last_error(void);

/* ---- kite systems ---- */

typedef struct symawe_system symawe_system;

/* The system of the YAML document `structure`, with defaults from the YAML document `settings`.
 * `conditions`, a JSON or YAML document or NULL, may give the wind (`wind_ground`,
 * `profile_law`, `h_ref`, `alpha`, `z0`, `rho_0`, `g`), the brakes of the winches
 * (`winch_brake`) and the wing's aerodynamic mesh (`mesh`). These are texts, not paths. */
SYMAWE_API symawe_system *symawe_read_system(const char *structure, const char *settings,
                                             const char *conditions);
SYMAWE_API void symawe_free_system(symawe_system *system);

/* The structure document of a system without a wing, to be freed by `symawe_free_text`. */
SYMAWE_API char *symawe_write_system(const symawe_system *system, const char *name);
SYMAWE_API void symawe_free_text(char *text);

/* Split every line that carries drag and runs over no pulley into `n_parts` segments. */
SYMAWE_API int symawe_split_lines(symawe_system *system, int n_parts);
/* Split every tube into `n_parts` elements of equal length. */
SYMAWE_API int symawe_split_tubes(symawe_system *system, int n_parts);
/* Take the wing's frame and aerodynamics off, leaving its points and lines. */
SYMAWE_API int symawe_remove_wing(symawe_system *system);

/* How many components of a `kind` the system has: "points", "segments", "pulleys", "tethers",
 * "winches", "bodies" or "tubes". */
SYMAWE_API int symawe_count(const symawe_system *system, const char *kind);
/* The name of component `index` of a `kind`, valid until the system is changed. */
SYMAWE_API const char *symawe_name(const symawe_system *system, const char *kind, int index);

/* ---- models: x' = f(x, p) ---- */

typedef struct symawe_model symawe_model;

/* How the wing's circulation is solved, by relaxed fixed-point iteration. */
typedef struct {
    double relaxation;    /* factor of each update */
    double rtol;          /* unrelaxed change to stop at, over the largest circulation */
    int max_iterations;
    double core_fraction; /* core radius of a bound vortex over its length */
} symawe_vortex_settings;

SYMAWE_API symawe_vortex_settings symawe_default_vortex_settings(void);

/* The model of a system, which it does not refer to afterwards. With `vortex`, the wing's
 * circulation is solved wherever the model is evaluated and at the start of every step;
 * without it, NULL, the parameters `p.induced_vel` and `p.chord_weight` give its effect. */
SYMAWE_API symawe_model *symawe_build_model(const symawe_system *system,
                                            const symawe_vortex_settings *vortex);
/* Another model of the same system, sharing what does not change. */
SYMAWE_API symawe_model *symawe_copy_model(const symawe_model *model);
SYMAWE_API void symawe_free_model(symawe_model *model);

SYMAWE_API int symawe_n_states(const symawe_model *model);
SYMAWE_API int symawe_n_parameters(const symawe_model *model);
/* The state of the system as given, at rest, and its parameters. */
SYMAWE_API int symawe_initial_state(const symawe_model *model, double *x);
SYMAWE_API int symawe_initial_parameters(const symawe_model *model, double *p);

/* The model's quantities are fields by name, of `count` columns of `size` numbers. Those named
 * `x.*` make up the state and those named `p.*` the parameters, column by column from number
 * `first`; for others `first` is -1. */
SYMAWE_API int symawe_n_fields(const symawe_model *model);
SYMAWE_API const char *symawe_field_name(const symawe_model *model, int index);
SYMAWE_API int symawe_field_shape(const symawe_model *model, const char *name, int *size,
                                  int *count, int *first);
/* The points that the columns of `x.pos` and `x.vel` belong to. */
SYMAWE_API int symawe_free_points(const symawe_model *model, int *points);
/* The two points that each segment joins, (2, segments), and the winch whose tether each belongs
 * to, -1 where it has none. */
SYMAWE_API int symawe_segment_points(const symawe_model *model, int *points);
SYMAWE_API int symawe_segment_winches(const symawe_model *model, int *winches);
/* How many tubes there are, and the two bodies that each joins, (2, tubes). */
SYMAWE_API int symawe_n_tubes(const symawe_model *model);
SYMAWE_API int symawe_tube_bodies(const symawe_model *model, int *bodies);

/* Find every field at the state `x` and parameters `p`. */
SYMAWE_API int symawe_evaluate(symawe_model *model, const double *x, const double *p);
/* The field `name` where the model was last evaluated. */
SYMAWE_API int symawe_read_field(symawe_model *model, const char *name, double *columns);

/* A sparse matrix by columns: the entries of column j are numbers `column_start[j]` to
 * `column_start[j + 1]` of `row` and `value`. */
typedef struct {
    int n_rows, n_columns;
    const int *column_start, *row;
    const double *value;
} symawe_sparse_matrix;

/* The derivatives of the state's rate to the state and to the parameters at `x` and `p`, valid
 * until the model is linearized again or freed. */
SYMAWE_API int symawe_linearize(symawe_model *model, const double *x, const double *p,
                                symawe_sparse_matrix *by_state,
                                symawe_sparse_matrix *by_parameters);

/* The state `x` at rest near `x_guess` where every free point, pulley rope and body is in
 * equilibrium to within an acceleration of `tolerance` [m/s^2], the tethers' lengths kept. */
SYMAWE_API int symawe_find_trim(symawe_model *model, const double *x_guess, const double *p,
                                double tolerance, double *x);

/* Begin a flight at the state `x`; the tolerances bound the local error of every state. */
SYMAWE_API int symawe_start(symawe_model *model, const double *x, double abstol, double reltol);
/* Fly on for `n_steps` steps of `duration` [s], step k with column k of `parameters` held over
 * it, and store the state after each in the columns of `states`. */
SYMAWE_API int symawe_fly(symawe_model *model, int n_steps, double duration,
                          const double *parameters, double *states);

/* What the flight took since it began. The CPU seconds are counted once the model is timed. */
typedef struct {
    long rates, jacobians, factorizations, steps, rejected;
    double right_hand_side_seconds, jacobian_seconds, factorization_seconds, solve_seconds,
        circulation_seconds, total_seconds;
} symawe_statistics;

SYMAWE_API void symawe_set_timed(symawe_model *model, int timed);
SYMAWE_API symawe_statistics symawe_flight_statistics(const symawe_model *model);

/* ---- a wing alone, by the Vortex-Step-Method ---- */

typedef struct symawe_wing symawe_wing;

/* A wing of panels in a row whose polars `cl`, `cd`, `cm`, (n_panels, n_angles), are tabulated
 * at the angles of attack `alpha` [rad]. */
SYMAWE_API symawe_wing *symawe_build_wing(int n_panels, int n_angles, const double *alpha,
                                          const double *cl, const double *cd, const double *cm,
                                          const symawe_vortex_settings *settings);
SYMAWE_API void symawe_free_wing(symawe_wing *wing);

/* Solve the wing's `circulation` [m^2/s], (n_panels), from the one it is given with, in the flow
 * of the section edges `le` and `te` [m], (3, n_panels + 1), and the panels' `inflow` [m/s],
 * (3, n_panels). A stalled wing may have several: which one is found depends on the first.
 * `induced_vel` is the velocity [m/s] at each panel's control point and `chord_weight` the share
 * of its first section in its chord line. */
SYMAWE_API int symawe_solve_wing(symawe_wing *wing, const double *le, const double *te,
                                 const double *inflow, double *circulation, double *induced_vel,
                                 double *chord_weight);
/* The derivative of `induced_vel` and, below it, `chord_weight` to `le`, `te` and `inflow` in
 * the flow last solved, (4 n_panels, 9 n_panels + 6). */
SYMAWE_API int symawe_wing_sensitivity(symawe_wing *wing, double *sensitivity);
/* The coefficients of lift, drag, side force and moment (3) in the flow last solved, uniform
 * and of density `rho` [kg/m^3], on the reference `area` [m^2] and the largest chord. */
SYMAWE_API int symawe_wing_coefficients(const symawe_wing *wing, double rho,
                                        const double *reference_point, double area,
                                        const double *spanwise, double *coefficients);

#ifdef __cplusplus
}
#endif

#endif
