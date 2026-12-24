/* What the generator writes of a kernel: how its numbers are stacked, the sparsity of its
 * Jacobian, and both as compiled functions over KERNEL_LANES instances stored lane by lane. */
#ifndef SYMAWE_COMPILED_KERNEL_H
#define SYMAWE_COMPILED_KERNEL_H

enum { KERNEL_LANES = 8 };

typedef void kernel_function(const double *__restrict inputs, const double *__restrict constants,
                             double *__restrict out);

struct kernel_quantity {
    const char *name;
    int size;
};

struct compiled_kernel {
    const char *name;
    int n_inputs, n_constants, n_outputs, n_nonzeros;
    const struct kernel_quantity *inputs, *constants, *outputs;
    const int *jacobian_row, *jacobian_column; /* output and input of each nonzero */
    kernel_function *values, *jacobian; /* no `jacobian` where it is never taken */
};

#endif
