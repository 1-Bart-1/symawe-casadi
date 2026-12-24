/// A network laid out as the index arrays its kernels run over, and its derivatives.
#pragma once

#include <Eigen/SparseCore>

#include "elimination.hpp"
#include "network.hpp"
#include "simd.hpp"

namespace symawe {

using SparseMatrix = Eigen::SparseMatrix<double>;

/// The lines `Tables` follow, found without a search.
class LineTable {
public:
    explicit LineTable(const Tables &tables);
    /// Intercept and slope of each table of `column` at `at`.
    const double *lines_at(int column, double at) const;
    int count, size;

private:
    int n_cells;
    std::vector<double> grid, lines; ///< `lines` is [column][cell][size]
    std::vector<int> buckets;        ///< cell each evenly spaced bucket starts in
    double buckets_per_unit;
};

class CompiledNetwork {
public:
    /// The first `n_given` numbers of the value vector are given; the stages find the rest.
    CompiledNetwork(const Network &network, int n_given);

    /// A value vector for this network, every number at its base.
    Numbers values() const { return start; }
    /// Set every number not given back to its base.
    void reset(double *values) const;
    /// Run the `stages`, in order, on `values`.
    void run(const Indices &stages, double *values) const;
    /// Fill the `pool` with the derivatives of the kernels, where `program` places them.
    void run_jacobians(const Program &program, const double *values, double *pool) const;

private:
    /// An index array of a kernel stage names each block's places in the values; a negative
    /// first one, ~i, says that they are i, i + 1, ...
    struct KernelStage {
        const compiled_kernel *kernel;
        int count, n_inputs, n_constants, n_targets;
        std::vector<int> inputs; ///< [block][input][lane]
        Numbers constants;       ///< [block][constant][lane]
        std::vector<int> slots;  ///< output each target reads
        std::vector<int> targets;
        Numbers weights; ///< [block][target][lane], as `targets`
    };
    struct CombineStage {
        std::vector<int> sources, targets;
        std::vector<double> weights;
    };
    struct LookupStage {
        std::vector<int> sources, targets;
        LineTable table;
    };

    KernelStage lay_out(const Network &network, const Apply &stage) const;
    static CombineStage lay_out(const Network &network, const Combine &stage);
    static LookupStage lay_out(const Network &network, const Lookup &stage);
    static void run(const KernelStage &stage, double *values);
    static void run(const CombineStage &stage, double *values);
    static void run(const LookupStage &stage, double *values);
    static void gather(const KernelStage &stage, int block, const double *values,
                       double *inputs);

    int n_given;
    Numbers start;
    std::vector<std::variant<KernelStage, CombineStage, LookupStage>> stages;
};

/// The Jacobian of the fields `to` to the fields `from`, each group's numbers counted column
/// by column and field by field.
class Derivative {
public:
    Derivative(const Network &network, const std::vector<std::string> &from,
               const std::vector<std::string> &to);

    /// The numbers `evaluate` works in.
    Numbers pool() const;
    /// Find the derivatives at the `values` the network last ran on.
    void evaluate(const CompiledNetwork &network, const double *values, double *pool) const;
    double entry(const double *pool, int k) const { return pool[program.entries[k]]; }
    SparseMatrix matrix(const double *pool) const;

    int n_rows, n_columns;
    Indices rows, columns; ///< of each entry

private:
    Program program;
};

} // namespace symawe
