/* The compiled driver of a model: evaluates a network of kernels, assembles its sparse
 * Jacobian, factors and solves the integrator's linear systems, steps the state in time and
 * re-solves the wing's circulation between steps.
 *
 * Nothing here knows a kite. The arrays a `struct model` points to are laid out by
 * compiled.py from network.py, elimination.py and factorization.py, and the equations are the
 * kernels codegen.py compiles.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* four doubles the compiler keeps in one register, at any address */
typedef double quad __attribute__((vector_size(4 * sizeof(double)), aligned(sizeof(double))));
typedef void kernel(const double *restrict, const double *restrict, double *restrict);
extern kernel *const KERNELS[];

enum { VALUES, JACOBIAN };
enum { KERNEL_STAGE, COMBINE_STAGE, LOOKUP_STAGE };
enum { STAGES = 8, MAX_SLOTS = 512 };
enum { RIGHT_HAND_SIDE, JACOBIAN_TIME, FACTORIZATION, SOLVE, CIRCULATION, FLIGHT, N_TIMERS };

struct table {
    int count, size, n_cells, n_buckets;
    const double *grid;
    const double *lines;    /* [count][cell][size], intercept and slope of each table */
    const int *buckets;     /* cell of `grid` each evenly spaced bucket starts in */
    double buckets_per_unit;
};

/* An index array of a kernel stage names each block's eight places in the values; a negative
 * first one, ~i, says that they are i, i + 1, ... */
struct stage {
    int kind, on_rate_path, kernel, count, n_inputs, n_constants, n_nonzeros, n_targets;
    const int *inputs;       /* kernel: [block][input][lane]; else [count] */
    const double *constants; /* [block][constant][lane] */
    const int *target_slots; /* output each target reads */
    const int *targets;      /* [block][target][lane]; else [count] */
    const double *weights;   /* as `targets` */
    struct table table;
    long derivatives;        /* start in the pool */
};

struct plan {
    int n_nodes;
    const int *start, *width;
    const int *below_pointer, *below_node, *right_pointer, *right_node;
    const long *diagonal, *below_block, *right_block, *update_pointer, *update_block;
    long size;
};

struct model {
    int n_values, n_states, n_parameters, rate_offset, n_stages;
    struct stage *stages;
    const double *base;
    double *values;
    long n_phases, n_entries, sums_offset, pool_size;
    const long *phases;      /* [elimination][in a row, sharing b, single] */
    const int *product_target, *product_a, *product_b;
    const int *entry_place;
    const long *entry_slot, *diagonal_slot;
    double *pool, *jacobian, *factors;
    struct plan plan;
    double abstol, reltol, step_size;
    long n_rates, n_jacobians, n_factorizations, n_steps, n_rejected;
    int timed;
    double seconds[N_TIMERS];
};

/* CPU seconds of this thread where the model is timed, else 0. */
static double now(const struct model *m) {
    struct timespec t;
    if (!m->timed) return 0;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* ---- the network ---------------------------------------------------------------------- */

/* The lines column `i` of the table follows at `at`. */
static const double *lines_at(const struct table *t, int i, double at) {
    double bucket = (at - t->grid[0]) * t->buckets_per_unit;
    int cell = t->buckets[bucket <= 0 ? 0 : bucket >= t->n_buckets ? t->n_buckets - 1
                                                                   : (int)bucket];
    while (cell < t->n_cells - 1 && at >= t->grid[cell + 1]) cell++;
    return t->lines + ((long)i * t->n_cells + cell) * t->size;
}

static void gather(const struct stage *s, int block, const double *v, double *inputs) {
    const int *from = s->inputs + (long)block * s->n_inputs * LANES;
    for (int k = 0; k < s->n_inputs; k++, from += LANES, inputs += LANES) {
        if (from[0] < 0) memcpy(inputs, v + ~from[0], LANES * sizeof(double));
        else for (int i = 0; i < LANES; i++) inputs[i] = v[from[i]];
    }
}

static void scatter(const struct stage *s, int block, const double *outputs, double *v) {
    long first = (long)block * s->n_targets * LANES;
    const int *to = s->targets + first;
    const double *weight = s->weights + first;
    for (int k = 0; k < s->n_targets; k++, to += LANES, weight += LANES) {
        const double *from = outputs + s->target_slots[k] * LANES;
        if (to[0] < 0) {
            double *run = v + ~to[0];
            #pragma omp simd
            for (int i = 0; i < LANES; i++) run[i] += weight[i] * from[i];
        } else {
            for (int i = 0; i < LANES; i++) v[to[i]] += weight[i] * from[i];
        }
    }
}

/* Run the network at the state and parameters at the head of `values`: the stages the state's
 * rate depends on, or with `all` every one. */
static void evaluate(struct model *m, int all) {
    double *v = m->values;
    int given = m->n_states + m->n_parameters;
    memcpy(v + given, m->base + given, (m->n_values - given) * sizeof(double));
    for (const struct stage *s = m->stages; s < m->stages + m->n_stages; s++) {
        if (!all && !s->on_rate_path) continue;
        if (s->kind == COMBINE_STAGE) {
            for (int i = 0; i < s->count; i++)
                v[s->targets[i]] += s->weights[i] * v[s->inputs[i]];
        } else if (s->kind == LOOKUP_STAGE) {
            const struct table *t = &s->table;
            for (int i = 0; i < t->count; i++) {
                const double *lines = lines_at(t, i, v[s->inputs[i]]);
                for (int k = 0; k < t->size; k++) v[s->targets[i * t->size + k]] += lines[k];
            }
        } else {
            _Alignas(64) double in[MAX_SLOTS * LANES], out[MAX_SLOTS * LANES];
            for (int block = 0; block * LANES < s->count; block++) {
                gather(s, block, v, in);
                KERNELS[2 * s->kernel + VALUES](
                    in, s->constants + (long)block * s->n_constants * LANES, out);
                scatter(s, block, out, v);
            }
        }
    }
}

static double *rate(struct model *m, const double *x) {
    double start = now(m);
    memcpy(m->values, x, m->n_states * sizeof(double));
    evaluate(m, 0);
    m->n_rates++;
    m->seconds[RIGHT_HAND_SIDE] += now(m) - start;
    return m->values + m->rate_offset;
}

/* pool[target] += pool[a] pool[b] for every product, four at a time where they lie in a row. */
static void run_products(const struct model *m) {
    double *pool = m->pool;
    const int *target = m->product_target, *a = m->product_a, *b = m->product_b;
    for (const long *count = m->phases; count < m->phases + 3 * m->n_phases; count += 3) {
        for (long i = 0; i < count[0]; i++)
            *(quad *)(pool + target[i]) += *(quad *)(pool + a[i]) * *(quad *)(pool + b[i]);
        target += count[0], a += count[0], b += count[0];
        for (long i = 0; i < count[1]; i++)
            *(quad *)(pool + target[i]) += *(quad *)(pool + a[i]) * pool[b[i]];
        target += count[1], a += count[1], b += count[1];
        for (long i = 0; i < count[2]; i++) pool[target[i]] += pool[a[i]] * pool[b[i]];
        target += count[2], a += count[2], b += count[2];
    }
}

/* The Jacobian at the state `evaluate` last ran at, in the layout of the factors. */
static void differentiate(struct model *m) {
    double start = now(m), *pool = m->pool;
    for (const struct stage *s = m->stages; s < m->stages + m->n_stages; s++) {
        if (s->kind != KERNEL_STAGE) continue;
        _Alignas(64) double in[MAX_SLOTS * LANES];
        for (int block = 0; block * LANES < s->count; block++) {
            gather(s, block, m->values, in);
            KERNELS[2 * s->kernel + JACOBIAN](
                in, s->constants + (long)block * s->n_constants * LANES,
                pool + s->derivatives + (long)block * s->n_nonzeros * LANES);
        }
    }
    memset(pool + m->sums_offset, 0, (m->pool_size - m->sums_offset) * sizeof(double));
    run_products(m);
    for (long i = 0; i < m->n_entries; i++)
        m->jacobian[m->entry_slot[i]] = pool[m->entry_place[i]];
    m->n_jacobians++;
    m->seconds[JACOBIAN_TIME] += now(m) - start;
}

/* ---- the sparse LU ----------------------------------------------------------------------
 *
 * Blocks are stored row by row, rows of three padded to four so that a row is one register. */

static inline int stride_of(int width) { return width == 3 ? 4 : width; }

/* c -= a b for blocks a (rows x inner) and b (inner x columns). */
static inline void subtract_product(int rows, int inner, int columns, const double *restrict a,
                                    const double *restrict b, double *restrict c) {
    int across = stride_of(inner), along = stride_of(columns);
    if (along == 4) {
        for (int i = 0; i < rows; i++, a += across) {
            quad sum = *(quad *)(c + 4 * i);
            if (inner == 3)
                sum -= a[0] * *(const quad *)b + a[1] * *(const quad *)(b + 4)
                       + a[2] * *(const quad *)(b + 8);
            else
                for (int k = 0; k < inner; k++) sum -= a[k] * *(const quad *)(b + 4 * k);
            *(quad *)(c + 4 * i) = sum;
        }
        return;
    }
    for (int i = 0; i < rows; i++)
        for (int k = 0; k < inner; k++)
            for (int j = 0; j < columns; j++)
                c[i * along + j] -= a[i * across + k] * b[k * along + j];
}

/* y -= a x for a block a (rows x columns). */
static inline void subtract_applied(int rows, int columns, const double *restrict a,
                                    const double *restrict x, double *restrict y) {
    if (columns == 3) {
        for (int i = 0; i < rows; i++, a += 4) y[i] -= a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
        return;
    }
    for (int i = 0; i < rows; i++, a += stride_of(columns))
        for (int k = 0; k < columns; k++) y[i] -= a[k] * x[k];
}

/* Invert the `n` x `n` block `a` in place by Gauss-Jordan with row pivoting. */
static void invert_by_elimination(int n, double *a) {
    int swapped[n], along = stride_of(n);
    for (int k = 0; k < n; k++) {
        int pivot = k;
        for (int i = k + 1; i < n; i++)
            if (fabs(a[i * along + k]) > fabs(a[pivot * along + k])) pivot = i;
        swapped[k] = pivot;
        for (int j = 0; j < n; j++) {
            double held = a[k * along + j];
            a[k * along + j] = a[pivot * along + j];
            a[pivot * along + j] = held;
        }
        double scale = 1 / a[k * along + k];
        a[k * along + k] = 1;
        for (int j = 0; j < n; j++) a[k * along + j] *= scale;
        for (int i = 0; i < n; i++) {
            if (i == k) continue;
            double factor = a[i * along + k];
            a[i * along + k] = 0;
            for (int j = 0; j < n; j++) a[i * along + j] -= factor * a[k * along + j];
        }
    }
    for (int k = n - 1; k >= 0; k--)
        for (int i = 0; i < n; i++) {
            double held = a[i * along + k];
            a[i * along + k] = a[i * along + swapped[k]];
            a[i * along + swapped[k]] = held;
        }
}

/* Invert the `n` x `n` block `a` in place, a 3 x 3 one by its cofactors. */
static inline void invert(int n, double *a) {
    if (n == 1) {
        a[0] = 1 / a[0];
        return;
    }
    if (n != 3) {
        invert_by_elimination(n, a);
        return;
    }
    double x0 = a[5] * a[10] - a[6] * a[9], x1 = a[6] * a[8] - a[4] * a[10],
           x2 = a[4] * a[9] - a[5] * a[8];
    double scale = 1 / (a[0] * x0 + a[1] * x1 + a[2] * x2);
    double inverse[12] = {
        x0, a[2] * a[9] - a[1] * a[10], a[1] * a[6] - a[2] * a[5], 0,
        x1, a[0] * a[10] - a[2] * a[8], a[2] * a[4] - a[0] * a[6], 0,
        x2, a[1] * a[8] - a[0] * a[9], a[0] * a[5] - a[1] * a[4], 0};
    for (int i = 0; i < 12; i++) a[i] = scale * inverse[i];
}

/* Factor `shift` I - J. */
static void factor(struct model *m, double shift) {
    double start = now(m), *f = m->factors;
    const struct plan *p = &m->plan;
    for (long i = 0; i < p->size; i++) f[i] = -m->jacobian[i];
    for (int i = 0; i < m->n_states; i++) f[m->diagonal_slot[i]] += shift;
    for (int k = 0; k < p->n_nodes; k++) {
        int width = p->width[k];
        const long *update = p->update_block + p->update_pointer[k];
        double *diagonal = f + p->diagonal[k];
        invert(width, diagonal);
        for (int i = p->below_pointer[k]; i < p->below_pointer[k + 1]; i++) {
            int rows = p->width[p->below_node[i]];
            int numbers = rows * stride_of(width);
            double *block = f + p->below_block[i], scaled[numbers];
            memset(scaled, 0, sizeof scaled);
            subtract_product(rows, width, width, block, diagonal, scaled);
            for (int j = 0; j < numbers; j++) block[j] = -scaled[j];
            for (int j = p->right_pointer[k]; j < p->right_pointer[k + 1]; j++)
                subtract_product(rows, width, p->width[p->right_node[j]], block,
                                 f + p->right_block[j], f + *update++);
        }
    }
    m->n_factorizations++;
    m->seconds[FACTORIZATION] += now(m) - start;
}

/* Overwrite `b` with the solution of the factored system. */
static void solve(struct model *m, double *b) {
    double start = now(m);
    const double *f = m->factors;
    const struct plan *p = &m->plan;
    for (int k = 0; k < p->n_nodes; k++)
        for (int i = p->below_pointer[k]; i < p->below_pointer[k + 1]; i++) {
            int node = p->below_node[i];
            subtract_applied(p->width[node], p->width[k], f + p->below_block[i],
                             b + p->start[k], b + p->start[node]);
        }
    for (int k = p->n_nodes - 1; k >= 0; k--) {
        int width = p->width[k];
        double *own = b + p->start[k], found[width];
        for (int j = p->right_pointer[k]; j < p->right_pointer[k + 1]; j++) {
            int node = p->right_node[j];
            subtract_applied(width, p->width[node], f + p->right_block[j],
                             b + p->start[node], own);
        }
        memset(found, 0, sizeof found);
        subtract_applied(width, width, f + p->diagonal[k], own, found);
        for (int i = 0; i < width; i++) own[i] = -found[i];
    }
    m->seconds[SOLVE] += now(m) - start;
}

/* ---- time stepping -------------------------------------------------------------------- */

/* Rodas5P, Steinebach's stiffly accurate, L-stable Rosenbrock method of order 5(4) (BIT
 * Numerical Mathematics 63, 2023), in the form whose stages need no product with J. */
static const double GAMMA = 0.21193756319429014;
static const double A[STAGES][STAGES] = {
    {0},
    {3.0},
    {2.849394379747939, 0.45842242204463923},
    {-6.954028509809101, 2.489845061869568, -10.358996098473584},
    {2.8029986275628964, 0.5072464736228206, -0.3988312541770524, -0.04721187230404641},
    {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256,
     0.030198172008377946},
    {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256,
     0.030198172008377946, 1},
    {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256,
     0.030198172008377946, 1, 1}};
static const double C[STAGES][STAGES] = {
    {0},
    {-14.155112264123755},
    {-17.97296035885952, -2.859693295451294},
    {147.12150275711716, -1.41221402718213, 71.68940251302358},
    {165.43517024871676, -0.4592823456491126, 42.90938336958603, -5.961986721573306},
    {24.854864614690072, -3.0009227002832186, 47.4931110020768, 5.5814197821558125,
     -0.6610691825249471},
    {30.91273214028599, -3.1208243349937974, 77.79954646070892, 34.28646028294783,
     -19.097331116725623, -28.087943162872662},
    {37.80277123390563, -3.2571969029072276, 112.26918849496327, 66.9347231244047,
     -40.06618937091002, -54.66780262877968, -9.48861652309627}};

/* out = base + scale * sum of weights[j] stages[j] over the first `count` stages. */
static void add_stages(int n, double *restrict out, const double *restrict base, double scale,
                       int count, const double *weights, const double *restrict stages) {
    memcpy(out, base, n * sizeof(double));
    for (int j = 0; j < count; j++) {
        double weight = scale * weights[j];
        const double *restrict stage = stages + (long)j * n;
        for (int i = 0; i < n; i++) out[i] += weight * stage[i];
    }
}

/* One step of size `h` from `x`, `at_start` its rate there; the new state goes to `next`.
 * Returns the error estimate over the tolerance, root mean square over the states. */
static double try_step(struct model *m, double h, const double *x, const double *at_start,
                       double *next, double *stages) {
    int n = m->n_states;
    factor(m, 1 / (h * GAMMA));
    for (int k = 0; k < STAGES; k++) {
        const double *f = at_start;
        if (k) {
            add_stages(n, next, x, 1, k, A[k], stages);
            f = rate(m, next);
        }
        add_stages(n, stages + (long)k * n, f, 1 / h, k, C[k], stages);
        solve(m, stages + (long)k * n);
    }
    const double *last = stages + (long)(STAGES - 1) * n;
    double sum = 0;
    for (int i = 0; i < n; i++) {
        next[i] += last[i];
        double before = fabs(x[i]), after = fabs(next[i]);
        double error = last[i] / (m->abstol + m->reltol * (before > after ? before : after));
        sum += error * error;
    }
    return sqrt(sum / n);
}

/* Integrate `x` over `duration` with the parameters in `values`; 0, or 1 where no step size
 * meets the tolerance. */
static int integrate(struct model *m, double *x, double duration, double *work) {
    int n = m->n_states;
    double *at_start = work, *next = work + n, *stages = work + 2 * n, time = 0;
    int moved = 1;
    while (duration - time > 1e-12 * duration) {
        double left = duration - time;
        double h = m->step_size >= left ? left : fmin(m->step_size, left / 2);
        if (moved) {
            memcpy(at_start, rate(m, x), n * sizeof(double));
            differentiate(m);
        }
        double error = try_step(m, h, x, at_start, next, stages);
        moved = error <= 1;
        double growth = isfinite(error) ? 0.9 * pow(fmax(error, 1e-12), -0.2) : 0.2;
        double suggested = h * fmin(6, fmax(0.2, growth));
        if (moved) {
            memcpy(x, next, n * sizeof(double));
            time += h;
            m->n_steps++;
            m->step_size = h < m->step_size ? fmax(m->step_size, suggested) : suggested;
        } else {
            m->n_rejected++;
            m->step_size = suggested;
            if (suggested < 1e-14 * duration) return 1;
        }
    }
    return 0;
}

/* ---- the wing's circulation ------------------------------------------------------------ */

struct wing {
    int n_panels, max_iterations;
    double relaxation, rtol, core_fraction;
    struct table lift;
    int panel_kernel, weight_kernel, horseshoe_kernel, self_kernel, flow_kernel, update_kernel;
    int edges_le, edges_te, inflow, induced, chord_weight; /* places in a model's values */
    double *circulation;
    long n_solves, n_iterations;
};

enum { X, Y = 3, Z = 6, WIDTH = 9, CHORD, AERO_CENTRE, CONTROL_POINT = 14, BOUND_1 = 17,
       BOUND_2 = 20, PANEL_OUTPUTS = 23, PANEL_INPUTS = 13, SHOE_INPUTS = 21 };

/* `x` and `z` += the velocity along a block of panels' chords and normals from the
 * circulation `gamma` on all `n` rings; `per_unit` is [ring][x or z][lane]. */
static void add_induced(int n, const double *restrict per_unit, const double *restrict gamma,
                        double *restrict x, double *restrict z) {
    enum { RINGS = 4 }; /* summed apart, to keep the processor's multipliers busy */
    for (int i = 0; i < LANES; i += 4, per_unit += 4) {
        quad x_sum[RINGS] = {0}, z_sum[RINGS] = {0};
        int ring = 0;
        for (; ring + RINGS <= n; ring += RINGS)
            for (int k = 0; k < RINGS; k++) {
                const double *own = per_unit + 2 * (ring + k) * LANES;
                x_sum[k] += gamma[ring + k] * *(const quad *)own;
                z_sum[k] += gamma[ring + k] * *(const quad *)(own + LANES);
            }
        for (; ring < n; ring++) {
            const double *own = per_unit + 2 * ring * LANES;
            x_sum[0] += gamma[ring] * *(const quad *)own;
            z_sum[0] += gamma[ring] * *(const quad *)(own + LANES);
        }
        *(quad *)(x + i) += x_sum[0] + x_sum[1] + x_sum[2] + x_sum[3];
        *(quad *)(z + i) += z_sum[0] + z_sum[1] + z_sum[2] + z_sum[3];
    }
}

/* Panel axes, sizes and vortex points, (23 outputs) x LANES per block, and the chord weights
 * of the wing with section edges `le` and `te`. */
static void panel_geometry(const struct wing *w, const double *le, const double *te,
                           double *panels, double *weights) {
    int n = w->n_panels;
    _Alignas(64) double in[PANEL_INPUTS * LANES], none[LANES];
    for (int pass = 0; pass < 2; pass++) {
        for (int block = 0; block * LANES < n; block++) {
            for (int i = 0; i < LANES; i++) {
                int panel = block * LANES + i < n ? block * LANES + i : n - 1;
                for (int k = 0; k < 3; k++) {
                    in[k * LANES + i] = le[3 * panel + k];
                    in[(3 + k) * LANES + i] = te[3 * panel + k];
                    in[(6 + k) * LANES + i] = le[3 * panel + 3 + k];
                    in[(9 + k) * LANES + i] = te[3 * panel + 3 + k];
                }
                in[12 * LANES + i] = pass ? weights[panel] : 0.5;
            }
            KERNELS[2 * w->panel_kernel](in, none, panels + block * PANEL_OUTPUTS * LANES);
        }
        if (pass) return;
        for (int block = 0; block * LANES < n; block++) {
            _Alignas(64) double around[5 * LANES], found[LANES];
            for (int i = 0; i < LANES; i++) {
                int panel = block * LANES + i < n ? block * LANES + i : n - 1;
                for (int k = -1; k <= 1; k++) {
                    int other = panel + k < 0 ? 0 : panel + k < n ? panel + k : n - 1;
                    around[(k + 1) * LANES + i] = panels[
                        (other / LANES * PANEL_OUTPUTS + WIDTH) * LANES + other % LANES];
                }
                around[3 * LANES + i] = panel == 0;
                around[4 * LANES + i] = panel == n - 1;
            }
            KERNELS[2 * w->weight_kernel](around, none, found);
            for (int i = 0; i < LANES && block * LANES + i < n; i++)
                weights[block * LANES + i] = found[i];
        }
    }
}

/* Velocity at every control point from unit circulation on ring `ring`, [block][3][lane]. */
static void ring_velocity(const struct wing *w, int ring, const double *panels,
                          const double *te, const double *inflow, double *velocity) {
    _Alignas(64) double in[SHOE_INPUTS * LANES], none[LANES], constants[SHOE_INPUTS];
    const double *own = panels + ring / LANES * PANEL_OUTPUTS * LANES + ring % LANES;
    double speed = sqrt(inflow[0] * inflow[0] + inflow[1] * inflow[1] + inflow[2] * inflow[2]);
    for (int k = 0; k < 3; k++) {
        constants[3 + k] = own[(BOUND_1 + k) * LANES];
        constants[6 + k] = own[(BOUND_2 + k) * LANES];
        constants[9 + k] = te[k];
        constants[12 + k] = te[3 + k];
        constants[15 + k] = inflow[k] / speed;
    }
    constants[18] = speed;
    constants[19] = w->core_fraction;
    constants[20] = 1;
    for (int k = 3; k < SHOE_INPUTS; k++)
        for (int i = 0; i < LANES; i++) in[k * LANES + i] = constants[k];
    for (int block = 0; block * LANES < w->n_panels; block++) {
        memcpy(in, panels + (block * PANEL_OUTPUTS + CONTROL_POINT) * LANES,
               3 * LANES * sizeof(double));
        KERNELS[2 * w->horseshoe_kernel](in, none, velocity + 3 * block * LANES);
        if (ring / LANES != block) continue;
        /* the control point of the ring's own panel does not see its 2-D section's vortex */
        _Alignas(64) double section[3 * LANES];
        KERNELS[2 * w->self_kernel](in, none, section);
        for (int k = 0; k < 3; k++)
            velocity[(3 * block + k) * LANES + ring % LANES] -= section[k * LANES + ring % LANES];
    }
}

/* Solve the circulation of the wing with section edges `le`, `te` (3 per section) and panel
 * inflow `inflow` by relaxed fixed-point iteration from `circulation`, which it overwrites.
 * Gives the induced velocity (3 per panel), the chord weights and, where `influence` is not
 * null, the velocity per unit circulation, [ring][panel][3]. Returns the iterations taken, or
 * -1 where they run out. */
int solve_circulation(const struct wing *w, const double *le, const double *te,
                      const double *inflow, double *circulation, double *induced,
                      double *weights, double *influence) {
    int n = w->n_panels, blocks = (n + LANES - 1) / LANES, wide = blocks * LANES;
    long numbers = (long)wide * (PANEL_OUTPUTS + 5L * n + 8);
    double *memory = aligned_alloc(64, numbers * sizeof(double));
    double *panels = memory, *velocity = panels + PANEL_OUTPUTS * wide;
    double *projected = velocity + 3L * n * wide, *chord = projected + 2L * n * wide;
    double *far_x = chord + wide, *far_z = far_x + wide, *gamma = far_z + wide,
           *next = gamma + wide;
    panel_geometry(w, le, te, panels, weights);
    for (int ring = 0; ring < n; ring++) {
        double *from_ring = velocity + 3L * ring * wide;
        ring_velocity(w, ring, panels, te + 3 * ring, inflow + 3 * ring, from_ring);
        for (int block = 0; block < blocks; block++) {
            const double *axes = panels + block * PANEL_OUTPUTS * LANES;
            const double *v = from_ring + 3 * block * LANES;
            double *to = projected + (2L * block * n + 2 * ring) * LANES;
            for (int axis = 0; axis < 2; axis++)
                #pragma omp simd
                for (int i = 0; i < LANES; i++) {
                    const double *along = axes + (axis ? Z : X) * LANES + i;
                    to[axis * LANES + i] = along[0] * v[i] + along[LANES] * v[LANES + i]
                                           + along[2 * LANES] * v[2 * LANES + i];
                }
        }
    }
    for (int i = 0; i < wide; i++) {
        int panel = i < n ? i : n - 1;
        const double *own = panels + i / LANES * PANEL_OUTPUTS * LANES + i % LANES;
        chord[i] = own[CHORD * LANES];
        gamma[i] = i < n ? circulation[i] : 0;
        far_x[i] = far_z[i] = 0;
        for (int k = 0; k < 3; k++) {
            far_x[i] += own[(X + k) * LANES] * inflow[3 * panel + k];
            far_z[i] += own[(Z + k) * LANES] * inflow[3 * panel + k];
        }
    }
    int iteration = 0, converged = 0;
    while (!converged && iteration < w->max_iterations) {
        for (int block = 0; block < blocks; block++) {
            _Alignas(64) double in[5 * LANES], flow[2 * LANES], none[LANES];
            memcpy(in, far_x + block * LANES, LANES * sizeof(double));
            memcpy(in + LANES, far_z + block * LANES, LANES * sizeof(double));
            add_induced(n, projected + 2L * block * n * LANES, gamma, in, in + LANES);
            KERNELS[2 * w->flow_kernel](in, none, flow);
            const double *own_gamma = gamma + block * LANES, *own_chord = chord + block * LANES;
            for (int i = 0; i < LANES; i++) {
                int panel = block * LANES + i < n ? block * LANES + i : n - 1;
                const struct table *t = &w->lift;
                double alpha = flow[i] < t->grid[0] ? t->grid[0]
                    : flow[i] > t->grid[t->n_cells] ? t->grid[t->n_cells] : flow[i];
                const double *lift = lines_at(t, panel, alpha);
                in[i] = own_gamma[i];
                in[LANES + i] = flow[LANES + i];
                in[2 * LANES + i] = own_chord[i];
                in[3 * LANES + i] = lift[0] + lift[1] * alpha;
                in[4 * LANES + i] = w->relaxation;
            }
            KERNELS[2 * w->update_kernel](in, none, next + block * LANES);
        }
        double change = 0, largest = 1e-3;
        #pragma omp simd reduction(max : change, largest)
        for (int i = 0; i < n; i++) {
            double moved = fabs(next[i] - gamma[i]), size = fabs(next[i]);
            change = moved > change ? moved : change;
            largest = size > largest ? size : largest;
        }
        memcpy(gamma, next, n * sizeof(double));
        iteration++;
        converged = change / w->relaxation < w->rtol * largest;
    }
    memcpy(circulation, gamma, n * sizeof(double));
    memset(induced, 0, 3 * n * sizeof(double));
    for (int ring = 0; ring < n; ring++)
        for (int panel = 0; panel < n; panel++)
            for (int k = 0; k < 3; k++) {
                double per_unit = velocity[3L * ring * wide
                    + (3 * (panel / LANES) + k) * LANES + panel % LANES];
                induced[3 * panel + k] += per_unit * gamma[ring];
                if (influence) influence[(long)ring * 3 * n + 3 * panel + k] = per_unit;
            }
    free(memory);
    return converged ? iteration : -1;
}

/* ---- flying ----------------------------------------------------------------------------- */

/* The vectors a field keeps as three rows of whole lanes, one after the other. */
static void columns_of(int count, const double *rows, double *columns) {
    int wide = (count + LANES - 1) / LANES * LANES;
    for (int i = 0; i < count; i++)
        for (int k = 0; k < 3; k++) columns[3 * i + k] = rows[k * wide + i];
}

/* Re-solve the circulation of `w` at the state `x`, its induced velocity and chord weights
 * going into the model's parameters. */
int refresh(struct model *m, struct wing *w, const double *x) {
    double start = now(m), *v = m->values;
    memcpy(v, x, m->n_states * sizeof(double));
    evaluate(m, 1);
    int n = w->n_panels;
    double le[3 * (n + 1)], te[3 * (n + 1)], inflow[3 * n];
    columns_of(n + 1, v + w->edges_le, le);
    columns_of(n + 1, v + w->edges_te, te);
    columns_of(n, v + w->inflow, inflow);
    int iterations = solve_circulation(w, le, te, inflow, w->circulation, v + w->induced,
                                       v + w->chord_weight, NULL);
    m->seconds[CIRCULATION] += now(m) - start;
    w->n_solves++;
    w->n_iterations += iterations;
    return iterations < 0;
}

/* Fly `x` for `n_steps` of `dt` [s], step k on the parameters at `parameters` + k *
 * n_parameters, with the circulation of `w`, where not null, re-solved at the start of each.
 * The state after each step goes to `states`. Returns the steps flown. */
int fly(struct model *m, struct wing *w, double *x, double dt, int n_steps,
        const double *parameters, double *states) {
    double start = now(m), *work = malloc((STAGES + 2L) * m->n_states * sizeof(double));
    int step = 0;
    for (; step < n_steps; step++) {
        memcpy(m->values + m->n_states, parameters + (long)step * m->n_parameters,
               m->n_parameters * sizeof(double));
        if (w && refresh(m, w, x)) break;
        if (integrate(m, x, dt, work)) break;
        memcpy(states + (long)step * m->n_states, x, m->n_states * sizeof(double));
    }
    free(work);
    m->seconds[FLIGHT] += now(m) - start;
    return step;
}

/* The state's rate and the Jacobian, in the layout of the factors, at `x` and `p`. */
void linearize(struct model *m, const double *x, const double *p, double *xdot) {
    memcpy(m->values + m->n_states, p, m->n_parameters * sizeof(double));
    memcpy(xdot, rate(m, x), m->n_states * sizeof(double));
    differentiate(m);
}
