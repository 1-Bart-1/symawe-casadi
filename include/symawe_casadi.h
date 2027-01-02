/* Kite systems from awesIO structure documents, flown, linearized and put in balance.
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
#if defined(_WIN32)
#define SYMAWE_API __declspec(dllexport)
#else
#define SYMAWE_API __attribute__((visibility("default")))
#endif
#endif

/* Why the last call that failed on this thread did. */
SYMAWE_API const char *symawe_last_error(void);

/* ---- laws of one's own ---- */

struct compiled_kernel; /* what `add_compiled_kernels` of the CMake package makes of a kernel */

/* A law that structure documents may name: of a `kind`, "winch", "line", "tube", "aero" or
 * "panel", under a `name`, with the kernel of its equations. */
typedef struct symawe_law {
    const char *kind, *name;
    const struct compiled_kernel *kernel;
} symawe_law;

/* Let the documents read from now on name the `laws`, the last of which has no kind: a winch's
 * under `model` of its `dynamics`, a line's as the `law` of its material, a tube's as its `model`,
 * a rigid wing's as its `aero_mode`, that of a wing's panels as the `panel_law` of that. A
 * library of laws holds this list as `symawe_laws`, and must stay loaded. A kernel that is not
 * what its kind takes is refused, and so is a name that another kernel has. */
SYMAWE_API int symawe_add_laws(const symawe_law *laws);

/* ---- kite systems ---- */

typedef struct symawe_system symawe_system;

/* The system of the YAML document `structure`, as the YAML document `settings` starts it; a
 * document that is not as the files in schema/ define it is refused with all that is wrong.
 * Unless `strict`, a column that none of them defines is let be, and written back.
 * `conditions`, a JSON or YAML document or NULL, may give the wind (`wind_ground`,
 * `wind_field`, `profile_law`, `h_ref`, `alpha`, `z0`, `rho_0`, `g`), the brakes of the winches
 * (`winch_brake`), the wing's aerodynamic mesh (`mesh`), how its loads are found (`aero_mode`)
 * and what its motion adds (`unsteady`). These are texts, not paths. */
SYMAWE_API symawe_system *symawe_read_system(const char *structure, const char *settings,
                                             const char *conditions, int strict);
SYMAWE_API void symawe_free_system(symawe_system *system);

/* Give the wing its aerodynamic mesh from files, unless it has one or flies without panels.
 * `aero_geometry` is the path of an awesIO aerodynamic geometry or of an .obj file, or NULL for
 * the one the settings name; `vsm_settings` that of a VortexStepMethod settings file, whose first
 * wing says how panels are laid, or NULL for its defaults. `directory` holds the files of
 * NeuralFoil's networks. An .obj file also gives a rigid wing the centre and inertia of its mass
 * where the structure does not. */
SYMAWE_API int symawe_add_mesh(symawe_system *system, const char *aero_geometry,
                               const char *vsm_settings, const char *directory);
/* The same with the `aero_geometry` and `vsm_settings` that the project file at the path `project`
 * names, if any. */
SYMAWE_API int symawe_add_project_mesh(symawe_system *system, const char *project,
                                       const char *directory);

/* The structure document of a system as it is placed, with all that others put in the one it was
 * read from; to be freed by `symawe_free_text`. */
SYMAWE_API char *symawe_write_system(const symawe_system *system, const char *name);
SYMAWE_API void symawe_free_text(char *text);

/* Split every line outside the wing into `n_parts` segments, but no rod, a segment with a
 * `compression_frac` of 1. */
SYMAWE_API int symawe_split_lines(symawe_system *system, int n_parts);
/* Split every tube into `n_parts` elements of equal length. */
SYMAWE_API int symawe_split_tubes(symawe_system *system, int n_parts);
/* Take the wing's frame and aerodynamics off, leaving its points and lines. */
SYMAWE_API int symawe_remove_wing(symawe_system *system);
/* Fly the wings of `aero_mode` pressure by polars and pressures that NeuralFoil's network of
 * `model_size`, "xxsmall" to "xxxlarge", gives as their ribs bend, in place of their meshes'
 * tables. `directory` holds the networks' files. */
SYMAWE_API int symawe_use_live_polars(symawe_system *system, const char *directory,
                                      const char *model_size);
/* Turn the system about its base to where the `transforms` put it, a YAML or JSON map of a list
 * `transforms` of maps, angles in degrees. Each gives `elevation` and `azimuth` of what it turns,
 * seen from its base, and the `heading` of its nose. It may give a `name`; its `base_point`, else
 * the one the wing flies about, with the `base_pos` [m] it is moved to, or `base_transform`, whose
 * object is the base; what it turns, a `rot_point` or a `body`, else the wing; and the `points`
 * and `bodies` that turn along, else all but the fixed points. */
SYMAWE_API int symawe_place(symawe_system *system, const char *transforms);

/* How many components of a `kind` the system has: "points", "segments", "faces", those
 * of the canopies that are of a material, "pulleys", "tethers", "winches", "bodies", "tubes",
 * "stations", those of a wing that turn or carry a plate, "flaps" or "wing". */
SYMAWE_API int symawe_count(const symawe_system *system, const char *kind);
/* The name of component `index` of a `kind`, valid until the system is changed. */
SYMAWE_API const char *symawe_name(const symawe_system *system, const char *kind, int index);
/* What component `index` of a `kind` joins, by index: the two points of one of the "segments",
 * the two bodies of one of the "tubes" or the three points of one of the "faces". */
SYMAWE_API int symawe_ends(const symawe_system *system, const char *kind, int index, int *ends);

/* What the numbers of a property stand for. */
typedef enum { SYMAWE_NUMBER, SYMAWE_FLAG, SYMAWE_CHOICE } symawe_property_kind;

/* A property of a component, `count` columns of `size` numbers, where they are held: what is
 * written to `numbers` is what a model is built from or, of a model's system, what its next step
 * goes by. Where `refusal` is not NULL they are not to be changed, for the reason it gives.
 *
 * Numbers without a refusal stay where they are until the system is changed as a whole or freed;
 * others, and the refusal, hold until the system is asked for another property. */
typedef struct {
    double *numbers;
    int size, count;
    symawe_property_kind kind;
    const char *refusal;
} symawe_property;

/* The names of the properties of a `kind` of component: those of `symawe_count` or
 * "environment", whose index is 0. A name is to be freed by `symawe_free_text`. */
SYMAWE_API int symawe_n_properties(const char *kind);
SYMAWE_API char *symawe_property_name(const char *kind, int index);
/* The names of the properties that component `index` of a `kind` has besides: the numbers and
 * states of the own of the law that it follows. */
SYMAWE_API int symawe_n_own_properties(const symawe_system *system, const char *kind, int index);
SYMAWE_API char *symawe_own_property_name(const symawe_system *system, const char *kind,
                                          int index, int number);
SYMAWE_API int symawe_find_property(symawe_system *system, const char *kind, int index,
                                    const char *name, symawe_property *property);

/* ---- models: x' = f(x, p) ---- */

typedef struct symawe_model symawe_model;

/* How the circulation is iterated: relaxed, the same accelerated (Anderson), or by Newton's
 * method. */
typedef enum { SYMAWE_LOOP_RELAXED, SYMAWE_LOOP_ANDERSON, SYMAWE_LOOP_NEWTON } symawe_loop;

/* How the wing's circulation is solved, the loops following one another as in VortexStepMethod.jl
 * 6.3.1. The accelerated loop and Newton's method run with a relaxation of 0.03 whatever
 * `relaxation` is. A relaxed loop that does not converge runs once more from where it began,
 * with half the relaxation or, where that is less, 0.8 of the largest that is stable in attached
 * flow. What a loop finds counts only where every panel induces less than the inflow it meets. */
typedef struct {
    double relaxation;    /* factor of each update of the relaxed loop, or 0 for 0.8 of the
                             largest that is stable in attached flow */
    double rtol;          /* unrelaxed change to stop at, over the largest circulation */
    int max_iterations;   /* of the relaxed and the accelerated loop */
    double core_fraction; /* core radius of a bound vortex over its length */
    int loop;             /* a `symawe_loop` */
    double viscosity;     /* factor of the artificial viscosity along the span where a panel is
                             past stall, 0 for none */
    int elliptic_start;   /* whether a solve from no circulation starts from an elliptic one */
    int lifting_line;     /* whether the panels see the flow at their aerodynamic centres, of the
                             trailed vortices alone (LLT), in place of at their control points */
    int correct_aoa;      /* whether the forces turn by the angle of attack at the aerodynamic
                             centres, in the flow of the curved bound vortex as well */
    double smallest_circulation; /* [m^2/s] the least that the change is compared with */
    int patience;         /* iterations without improvement to stop at, 0 for never */
    double improvement;   /* the share by which the change must fall in them */
    int anderson_depth;   /* updates that the accelerated loop mixes */
    double anderson_mixing; /* share of the mixed update that is taken */
    int anderson_falls_back; /* whether the relaxed loop follows where the accelerated fails */
    int newton_iterations;
    double pseudo_time_step; /* of Newton's method where it stalls */
    int newton_falls_back; /* whether the relaxed loop follows where Newton's method fails */
    double atol;          /* change of the circulation [m^2/s] that Newton's method may stop at
                             as well, on top of `rtol` of the largest */
    int from_last;        /* whether a solve starts from the circulation of the last one */
    int leg_force;        /* whether the vortices' legs from the bound vortex to the trailing edge
                             carry their force, the parameter `p.leg_force` */
    double span_friction; /* dynamic viscosity of the air [Pa s] with which the flow along the
                             span adds to the friction of the panels, 0 for none */
} symawe_vortex_settings;

SYMAWE_API symawe_vortex_settings symawe_default_vortex_settings(void);
/* Those that the `solver_settings` of the VortexStepMethod settings say, with which the wing
 * `wing` of the system, from 0, got its mesh, or with -1 the first wing that has one, as the
 * solver package reads that block: every key of it acts or is refused where the settings are
 * read. The defaults where it got none. */
SYMAWE_API symawe_vortex_settings symawe_vortex_settings_of(const symawe_system *system,
                                                            int wing);

/* The model of a system, which it does not refer to afterwards. With the `n_vortex` settings
 * `vortex`, one for all wings or one for each wing of the system in turn, the wings' circulation
 * is solved wherever the model is evaluated and at the start of every step; with none, the
 * parameters `p.induced_vel`, `p.chord_weight`, `p.induced_gap` and `p.leg_force` give its
 * effect. */
SYMAWE_API symawe_model *symawe_build_model(const symawe_system *system,
                                            const symawe_vortex_settings *vortex, int n_vortex);
/* Another model of the same system, sharing what does not change. */
SYMAWE_API symawe_model *symawe_copy_model(const symawe_model *model);
SYMAWE_API void symawe_free_model(symawe_model *model);
/* The system of a model, whose properties are the model's own numbers: the state its flight is at,
 * its parameters, and what it works out from them there. It is not to be freed, and is the
 * model's: a copy has its own. */
SYMAWE_API symawe_system *symawe_model_system(symawe_model *model);

SYMAWE_API int symawe_n_states(const symawe_model *model);
SYMAWE_API int symawe_n_parameters(const symawe_model *model);
/* The state of the system as given, and the state and parameters the model now has.
 *
 * Wherever a state or parameters are taken below, NULL stands for those the model now has. Others
 * that are given leave the model's own alone. */
SYMAWE_API int symawe_initial_state(const symawe_model *model, double *x);
SYMAWE_API int symawe_present_state(const symawe_model *model, double *x);
SYMAWE_API int symawe_parameters(const symawe_model *model, double *p);

/* The model's quantities are fields by name, of `count` columns of `size` numbers. Those named
 * `x.*` make up the state and those named `p.*` the parameters, column by column from number
 * `first`; for others `first` is -1. */
SYMAWE_API int symawe_n_fields(const symawe_model *model);
SYMAWE_API const char *symawe_field_name(const symawe_model *model, int index);
SYMAWE_API int symawe_field_shape(const symawe_model *model, const char *name, int *size,
                                  int *count, int *first);
/* The name of the component that `column` of the field `name` belongs to; NULL also where the
 * field is of the wing, its panels or its struts. */
SYMAWE_API const char *symawe_column_name(const symawe_model *model, const char *name,
                                          int column);
/* How many columns the wing number `wing` has, from `first` on, in the fields of a `part` of all
 * wings, which hold those of one wing after the other: "panels", "sections", the edges between and
 * beside the panels, "struts" or "pairs", of a panel and a point that its surface loads. */
SYMAWE_API int symawe_wing_columns(const symawe_model *model, int wing, const char *part,
                                   int *first);
/* The points that the columns of `x.pos` and `x.vel` belong to. */
SYMAWE_API int symawe_free_points(const symawe_model *model, int *points);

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

/* The derivatives to the state and to the parameters at `x` and `p` of the `n_fields` `fields`,
 * their numbers one after the other, or of the state's rate where there are none. Valid until the
 * model is linearized again or freed. */
SYMAWE_API int symawe_linearize(symawe_model *model, const double *x, const double *p,
                                const char *const *fields, int n_fields,
                                symawe_sparse_matrix *by_state,
                                symawe_sparse_matrix *by_parameters);

/* x' = f(x) with the model's own parameters, for a solver of others to integrate. Where it is not
 * `solved`, what the model holds over a step, the wing's circulation above all, stays as
 * `symawe_refresh` last found it, and the calls allocate nothing and look nothing up; where it is,
 * it is found anew at every `x`. `symawe_holds_anything` says whether there is any difference. */
SYMAWE_API int symawe_rate(symawe_model *model, const double *x, int solved, double *rate);
SYMAWE_API int symawe_refresh(symawe_model *model, const double *x);
SYMAWE_API int symawe_holds_anything(const symawe_model *model);
/* The Jacobian of that rate to the state: where its entries lie, always the same, the `value` of
 * the pattern being NULL; and their `values` at `x`, in that order. */
SYMAWE_API int symawe_jacobian_pattern(symawe_model *model, int solved,
                                       symawe_sparse_matrix *pattern);
SYMAWE_API int symawe_jacobian(symawe_model *model, const double *x, int solved, double *values);

/* What state `symawe_find_equilibrium` finds and how. */
typedef struct {
    /* Hold the pose of every wing's kite, its elevation, azimuth and heading, about the point
     * named `base_point`, or the one its wing flies about where that is NULL. Without, everything
     * is in balance. What moves belongs to the kite of the wing nearest to it along segments,
     * bodies and tubes. */
    int hold_pose;
    const char *base_point;
    /* Fly at the velocity that keeps the kite from speeding up, instead of resting, while it turns
     * about its tether at `turn_rate` [rad/s], 0 on a great circle. */
    int flying;
    double turn_rate;
    /* Where the wing's circulation has several solutions: "attached" or "stalled" to start the
     * search from that of the wing as given at 5 or 20 degrees angle of attack, and again where it
     * has found balance, NULL to start it from what the model holds. Each other solve follows on
     * from the last. */
    const char *branch;
    double rtol;        /* load to be left over the kite's weight, the air's and external loads */
    int max_iterations; /* Newton steps */
} symawe_equilibrium_settings;

/* Those of a kite at rest, its pose held. */
SYMAWE_API symawe_equilibrium_settings symawe_default_equilibrium_settings(void);

/* How `symawe_find_equilibrium` went, and what holds one kite there. */
typedef struct {
    int converged, iterations;
    double residual;        /* the largest load left unbalanced [N], [N m], of all kites */
    double moment[3];       /* about the base [N m], world frame, that the pose is held against */
    double velocity[3];     /* of the kite's centre of mass [m/s] */
    double steering_moment; /* about the tether [N m] that steering has to supply */
    double sideslip;        /* from where a flying wing's nose points to its course [rad], or NaN */
} symawe_equilibrium;

/* The quasi-steady state `x` near `x_guess`: at rest, or each kite moving as one piece about its
 * base with the centripetal load of that on every part. The tethers keep their lengths, so winches
 * need their brakes on for a pose to be held; damping against the ground and the wing's lag take
 * no part. A flying kite starts from its velocity in `x_guess`. Where the steps do not suffice `x`
 * is the last of them. `found` holds an equilibrium for each wing, or one without a wing. */
SYMAWE_API int symawe_find_equilibrium(symawe_model *model, const double *x_guess,
                                       const double *p,
                                       const symawe_equilibrium_settings *settings, double *x,
                                       symawe_equilibrium *found);

/* Add external loads to the parameters `p` that turn the kite of the wing number `wing` about the
 * line from `base_point`, or from the point the wing flies about where that is NULL, to its centre
 * of mass in the state `x` with the `moment` [N m], shared by inertia. The `steering_moment` of an
 * equilibrium, applied anew at every step, flies the kite along its path. */
SYMAWE_API int symawe_steer(symawe_model *model, const double *x, const char *base_point,
                            int wing, double moment, double *p);

/* The state `x` after flying `duration` [s] in steps of `dt` from `x_start`, every winch braked
 * and a rigid wing held on its sphere about the world's origin, the aerodynamics solved at every
 * step. */
SYMAWE_API int symawe_find_steady_state(symawe_model *model, const double *x_start,
                                        const double *p, double duration, double dt, double *x);

/* Turn the state `x` as `symawe_place` does the system, each transform about its base where it
 * stands. The velocities turn along or, with `update_vel`, are those of turning at the rates
 * `elevation_vel`, `azimuth_vel` and `turn_rate` [deg/s] of the transforms. A fixed point among
 * the `points` of a transform moves where the model holds it, in the model's own numbers. */
SYMAWE_API int symawe_reposition(symawe_model *model, const char *transforms, int update_vel,
                                 double *x);

/* What steps a flight: backward differentiation formulas of order one to five, the Rosenbrock
 * method Rodas5P of order five, or implicit Euler steps of a fixed size, corrected so that they
 * hardly damp motions slower than 4 Hz, for flights that are watched live. The tolerances bound
 * the error of a step of Rodas5P, and a tenth of them that of BDF, which takes more steps; Euler
 * steps go by none. */
typedef enum { SYMAWE_SOLVER_BDF, SYMAWE_SOLVER_RODAS5P, SYMAWE_SOLVER_EULER } symawe_solver;

/* How a model is flown, from the settings until it is changed: the tolerances of every state, the
 * steps per second [Hz] and the time of a simulation [s]. `symawe_simulate` takes the first two;
 * the others are for the caller, who gives each call its steps. The steps from the next on are
 * those of the `solver`, a `symawe_solver`; Euler steps last `fixed_step` [s], or as much less as
 * makes a call a whole number of equal ones, and are halved where one has no solution.
 *
 * A step solves what it holds of the wing's aerodynamics, the circulation above all, where it is
 * the first of its flight or `aero_interval` steps after the last that did, 0 for never again;
 * others go by the numbers of that last solve. So does, with `aero_keep_last` not 0, a step whose
 * solve fails, of which `symawe_warnings` tells once a flight. From a mean apparent wind
 * of `min_wind` [m/s] on a wing has all of its wake, below half of it none, and no forces where
 * it holds them, and in between a share that rises smoothly. */
typedef struct {
    double abs_tol, rel_tol;
    double sample_freq, sim_time;
    double aero_interval, aero_keep_last, min_wind;
    double solver, fixed_step;
} symawe_run_settings;
/* The model's own, which last as long as it. */
SYMAWE_API symawe_run_settings *symawe_run(symawe_model *model);

/* Begin a flight at the state `x`; the tolerances bound the error of a step, as `symawe_solver`
 * says. A `warm` one takes the wing's circulation from where the model was last evaluated, as at
 * the state that `symawe_find_equilibrium` found; others solve it from none. */
SYMAWE_API int symawe_start(symawe_model *model, const double *x, double abstol, double reltol,
                            int warm);
/* Fly on for `n_steps` steps of `duration` [s], step k with column k of `parameters` held over
 * it, or with the model's own where that is NULL, and store the state after each in the columns
 * of `states`. Where a step fails, the states of those before it are stored, the flight is where
 * that step began, and `symawe_n_stored` says how many there were. */
SYMAWE_API int symawe_fly(symawe_model *model, int n_steps, double duration,
                          const double *parameters, double *states);

/* Fly for `n_steps` steps of `dt` [s] from the state `x`, as a flight begun there, and store the
 * state after each in the columns of `states`, as `symawe_fly` does. Every winch gets the torque
 * that holds it, of which the share `torque_damp` is that of the step before, and its row of
 * `torque` [N m], (winches, steps). After every `reposition_every` steps of the flight, unless
 * that is 0, the kite is put back where the document `transforms` says, as by
 * `symawe_reposition`. With `go_on` not 0 it is the model's flight that is gone on with, one that
 * an earlier call flew or that `symawe_read_flight` put there, as that call would have with more
 * steps: `x` is not read and the run not checked. */
SYMAWE_API int symawe_simulate(symawe_model *model, const double *x, const double *p,
                               int n_steps, double dt, const double *torque, double torque_damp,
                               int reposition_every, const char *transforms, int go_on,
                               double *states);

/* How many states the last call of `symawe_fly` or `symawe_simulate` stored. */
SYMAWE_API int symawe_n_stored(const symawe_model *model);

/* The steps and the time [s] of the model's flight since `symawe_start`. */
SYMAWE_API long symawe_steps_flown(const symawe_model *model);
SYMAWE_API double symawe_flight_time(const symawe_model *model);

/* Where the model's flight is, as a JSON document: its state, parameters and constants as
 * `symawe_write_state` gives them, which reads it too, and under `flight` the time, the
 * solver and its history, the tolerances, the wing's circulation and whatever else it depends on.
 * A model of the same system that reads it flies on as the one that wrote it would have, to the
 * last bit. Its log stays as it is. */
SYMAWE_API char *symawe_write_flight(const symawe_model *model);
SYMAWE_API int symawe_read_flight(symawe_model *model, const char *text);

/* The time [s] of a flight and some of its fields after each of its steps. */
typedef struct symawe_log symawe_log;

/* Keep a log of the model's flight from here on, empty at first and whenever a flight starts: the
 * time, the state `x.*` and the `n_fields` `fields` after every step, each as it is at the new
 * state with what the step held; where `fields` is NULL, every property that a model works out.
 * It stays when a step fails. */
SYMAWE_API int symawe_keep_log(symawe_model *model, const char *const *fields, int n_fields);
/* The model's log, as it grows; not to be freed. */
SYMAWE_API symawe_log *symawe_log_of(symawe_model *model);
SYMAWE_API int symawe_log_n_steps(const symawe_log *log);
SYMAWE_API int symawe_log_n_fields(const symawe_log *log);
SYMAWE_API const char *symawe_log_field_name(const symawe_log *log, int index);
/* The `count` columns of `size` numbers that a step has of the field `name`, and the name of the
 * component of a column, NULL where it has none. */
SYMAWE_API int symawe_log_field_shape(const symawe_log *log, const char *name, int *size,
                                      int *count);
SYMAWE_API const char *symawe_log_column_name(const symawe_log *log, const char *name,
                                              int column);
/* The time after each step, and the field `name` after each, step by step. */
SYMAWE_API int symawe_log_time(const symawe_log *log, double *time);
SYMAWE_API int symawe_log_read(const symawe_log *log, const char *name, double *numbers);
/* A log as a JSON document that holds every number as it is, to be freed by `symawe_free_text`;
 * and the log of such a document, to be freed by `symawe_free_log`. */
SYMAWE_API char *symawe_write_log(const symawe_log *log);
SYMAWE_API symawe_log *symawe_read_log(const char *text);
SYMAWE_API void symawe_free_log(symawe_log *log);

/* What the model warned of since this was last asked, a line each, to be freed by
 * `symawe_free_text`. A flight warns of a thing once. */
SYMAWE_API char *symawe_warnings(symawe_model *model);

/* A panel of a wing on live polars as it flies in the model's own state: the angle of attack
 * [rad] that its circulation gives it, its Reynolds number, how far the network trusts its polar,
 * from 0 to 1, the transition the polar is sampled with, and the counts of the nodes of its bent
 * contour and of the angles its polar is sampled at. */
typedef struct {
    int panel;
    double alpha, reynolds, confidence, n_crit, xtr_upper, xtr_lower;
    int n_nodes, n_samples;
} symawe_live_panel;

/* Solve the wing in the model's own state, which stays as it is, and look at `panel`, or with -1
 * at the one whose polar the network trusts least: what `symawe_live_contour` and
 * `symawe_live_coefficients` then tell of. */
SYMAWE_API int symawe_check_live_polar(symawe_model *model, int panel, symawe_live_panel *found);
/* The nodes of that panel's contour, `n_nodes` each of x and y in chords, from the trailing edge
 * over the upper side and back. */
SYMAWE_API int symawe_live_contour(const symawe_model *model, double *x, double *y);
/* Lift, drag and moment coefficient, a row each of `coefficients`, that the panel flies by at
 * each of `n` angles of attack `alpha` [rad]. */
SYMAWE_API int symawe_live_coefficients(const symawe_model *model, const double *alpha, int n,
                                        double *coefficients);

/* Refuse a state and parameters that would break a run, all that is wrong with them in one
 * message: numbers that are not finite, and masses, inertias, lengths and radii that are not
 * positive. Returns a line for each number that is only suspicious, and for a rigid wing with
 * panels and no stations. `symawe_simulate` does the same first, and warns of those lines. */
SYMAWE_API char *symawe_check_run(symawe_model *model, const double *x, const double *p);

/* How far the segments in tension are stretched at a state, as shares of their rest lengths:
 * the largest and the mean in `stretch`, and in `segment` the index of the most stretched one,
 * -1 where none is in tension. The segments of a pulley's rope count as one, the first. */
SYMAWE_API int symawe_segment_stretch_stats(symawe_model *model, const double *x,
                                            const double *p, double *stretch, int *segment);

/* A state and parameters as a JSON document that gives, per field, the names of its components
 * and their numbers; and the numbers of one read back, refused unless it is of the same fields
 * and components. */
SYMAWE_API char *symawe_write_state(const symawe_model *model, const double *x, const double *p);
SYMAWE_API int symawe_read_state(const symawe_model *model, const char *text, double *x,
                                 double *p);

/* The centre line of every tube of a system whose bodies are at `body_pos` [m] and `body_quat`,
 * three and four numbers per body: into `places`, three numbers each, where a point riding the
 * tube is at each of `n_parts` equal parts of its chord, their ends included, tube after tube. */
SYMAWE_API int symawe_tube_lines(const symawe_system *system, const double *body_pos,
                                 const double *body_quat, int n_parts, double *places);

/* Mass [kg] of the fabric of an inflated tube of a `radius` and `length` [m], of `areal_density`
 * [kg/m^2], to give to the bodies at its ends; -1 where a number is negative. */
SYMAWE_API double symawe_tube_mass(double radius, double length, double areal_density);

/* How one mode of an inflated tube, its torsion or its bending, resists its strain [1/m]: with
 * the `rigidity` [N m^2] as it begins to deform, and softening as the map of a tube's
 * `torsion_law` or `bending_law` says with these numbers: `softening` 0 for none, 1 for a moment
 * that follows an arctangent of the strain, 2 an exponential, 3 a power law beyond the moment
 * `knee`; the `limit` [N m] that the moment nears, and of a power law the `exponent` and the
 * `knee_slope`. */
struct symawe_tube_law {
    double rigidity;
    int softening;
    double limit, knee, exponent, knee_slope;
};

/* The stiffnesses EA, GA [N], GJ and EI [N m^2] of an inflated tube of a `radius` [m] at a
 * `pressure` [Pa] as it begins to deform, into `stiffness` (4): by Breukels' fits with their
 * `constants` C1 to C19 (19), or, with a `membrane_stiffness` [N/m] that is not NaN, by that of
 * its fabric, and in torsion by the fits. */
SYMAWE_API int symawe_tube_stiffness(double radius, double pressure, const double *constants,
                                     double membrane_stiffness, double *stiffness);

/* The law of such a tube that a structure document names `name` as its `torsion_law`
 * (`linear`, `breukels`) or, with `torsion` 0, as its `bending_law` (`linear`, `breukels`,
 * `saturating`, `comer_levy`). The bending laws of a fabric of a `membrane_stiffness` that is
 * not NaN need no `constants`, which may then be NULL. */
SYMAWE_API int symawe_tube_law(const char *name, int torsion, double radius, double pressure,
                               const double *constants, double membrane_stiffness,
                               struct symawe_tube_law *law);

/* The moment [N m] of a mode that follows `law` at each of `n` values of its `strain` [1/m]. */
SYMAWE_API int symawe_tube_law_moment(const struct symawe_tube_law *law, int n,
                                      const double *strain, double *moment);

/* The tip `force` [N] of Breukels' cantilever of 1 m of such a tube at each of `n` values of
 * its tip's `deflection` [m], and the deflection at which it collapses, -1 where it fails. */
SYMAWE_API int symawe_breukels_tip_force(double radius, double pressure, const double *constants,
                                         int n, const double *deflection, double *force);
SYMAWE_API double symawe_breukels_collapse(double radius, double pressure,
                                           const double *constants);

/* The lift and drag coefficients at `n` angles of attack `alpha` [deg] of the flat plates of a
 * wing whose `plate_polar` is the YAML or JSON map `polar`, as that wing has them: the splines
 * through its lists, level beyond the angles that both have. */
SYMAWE_API int symawe_plate_polar(const char *polar, int n, const double *alpha, double *cl,
                                  double *cd);

/* The rotation `quat` (4), scalar first, of the frame whose x axis is along `x_dir` (3) and
 * whose z axis, or with `ref_is_y` not 0 its y axis, is along the part of `ref` (3) square to
 * it: the `Q_b_to_w` of a body that lies along a line. */
SYMAWE_API int symawe_frame_quaternion(const double *x_dir, const double *ref, int ref_is_y,
                                       double *quat);

/* The text of a definition of the documents, as the library is built with it:
 * "structure_schema", "structure_columns" or "settings_schema" of schema/. */
SYMAWE_API const char *symawe_definition(const char *name);

/* The settings and the structure document that this library reads, from the YAML or JSON texts
 * of a settings file of KiteUtils.jl and of a structure document. What the settings say of the
 * structure goes into the cells it leaves empty: the kite's mass, spread over the points of a
 * wing that has no mass of its own, the drag coefficient and damping of its lines, the drum and
 * drive of its winches, the polar of a wing of flat plates; and into the segment `tape`, unless
 * that is null, the `tape_lengths` (2) [m] that it has at a depower of 0 % and of 100 %.
 * `told` has a line `section key: what` for each key that was moved or dropped. The three texts
 * are to be freed with `symawe_free_text`. */
SYMAWE_API int symawe_convert_settings(const char *settings, const char *structure,
                                       const char *tape, const double *tape_lengths,
                                       char **new_settings, char **new_structure, char **told);

/* The file that the text of a project document names under `system` `entry`, such as
 * `structural_geometry`. */
SYMAWE_API char *symawe_project_file(const char *text, const char *entry);

/* What the flight took since it began. The CPU seconds are counted once the model is timed. */
typedef struct {
    long rates, jacobians, factorizations, steps, rejected;
    double right_hand_side_seconds, jacobian_seconds, factorization_seconds, solve_seconds,
        circulation_seconds, total_seconds;
} symawe_statistics;

/* When a step solves what it holds of the wing's aerodynamics, the circulation above all: at its
 * start; at the start of the step before it, so that a step goes by the solve from the state
 * and the numbers that the step before began with; or the latter on a thread of the model's own,
 * which solves while that step is flown. The last two fly alike to the last bit. A step that has
 * none before it, the first after `symawe_start`, `symawe_refresh` or a change of this, goes by
 * a solve of its own, and so does the step after it. An error of a solve is that of the step
 * that would go by it. */
typedef enum { SYMAWE_AERO_NOW, SYMAWE_AERO_LAGGED, SYMAWE_AERO_THREADED } symawe_aero_solve;
SYMAWE_API int symawe_set_aero_solve(symawe_model *model, int when);
SYMAWE_API int symawe_aero_solve_of(const symawe_model *model);
/* The same by a worker of the caller: `symawe_snapshot_aero` takes the state the flight is at and
 * the model's own numbers; `symawe_solve_aero` solves there into the `symawe_n_solved` numbers
 * of `solved`, in memory of its own, so that another thread may call it while the model flies
 * on; `symawe_use_aero` lets the next step go by such numbers in place of a solve of its own. */
SYMAWE_API int symawe_n_solved(const symawe_model *model);
SYMAWE_API int symawe_snapshot_aero(symawe_model *model);
SYMAWE_API int symawe_solve_aero(symawe_model *model, double *solved);
SYMAWE_API int symawe_use_aero(symawe_model *model, const double *solved);

SYMAWE_API void symawe_set_timed(symawe_model *model, int timed);
SYMAWE_API symawe_statistics symawe_flight_statistics(const symawe_model *model);

#ifdef __cplusplus
}
#endif

#endif
