/// A network laid out as the index arrays its kernels run over, and its derivatives.
#pragma once

#include <Eigen/SparseCore>

#include "elimination.hpp"
#include "network.hpp"
#include "simd.hpp"

namespace vsm {

using SparseMatrix = Eigen::SparseMatrix<double>;

/// The cells between the values of a grid, found without a search.
class Cells {
public:
    explicit Cells(const std::vector<double> &grid);
    /// The cell that holds `at`, the first or the last where it lies beyond.
    int holding(double at) const;
    int count() const { return grid.size() - 1; }

private:
    std::vector<double> grid;
    std::vector<int> buckets; ///< cell each evenly spaced bucket starts in
    double buckets_per_unit;
};

/// What `Tables` follow in each of their cells, as a `Lookup` gives it.
class CellTable {
public:
    explicit CellTable(const Tables &tables);
    /// The numbers of every table of `column` in the cell of the variables `at`.
    const double *numbers_at(int column, const double *at) const;
    int count, size;

private:
    std::vector<Cells> cells;    ///< per variable
    std::vector<double> numbers; ///< [column][cell of the second][cell of the first][size]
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
    /// Set the numbers that the `pass` adds to back to their bases, and run it.
    void run(const Pass &pass, double *values) const;
    /// Fill the `pool` with the derivatives of the kernels, where `program` places them: zeros
    /// for the idle stages of the kinds `resting`.
    void run_jacobians(const Program &program, const double *values, double *pool,
                       Resting resting) const;

private:
    /// Where the lanes of a block lie in the values: at a place and those after it, all at
    /// one place, or each at the place that `KernelStage::each` lists from an index on.
    enum class Lanes { IN_A_ROW, AT_ONE, EACH };
    struct Places {
        Lanes lanes;
        int first;
    };
    struct KernelStage {
        const compiled_kernel *kernel;
        int count, n_inputs, n_constants, n_targets, n_weighted;
        std::vector<Places> inputs; ///< [block][input]
        Numbers constants;          ///< [block][constant][lane]
        std::vector<int> given_constants; ///< those that fields give,
        std::vector<Places> given_places; ///< and where, [block][given constant]
        std::vector<int> slots;     ///< output each target reads
        Indices all_targets;        ///< 0, 1, ... `n_targets` - 1
        std::vector<Places> targets; ///< [block][target]
        std::vector<int> weighted;  ///< which of the weighted targets each is, -1 with weights 1
        Numbers weights;            ///< [block][weighted target][lane]
        std::vector<int> each;      ///< places lane by lane
    };
    /// values[targets[i]] += weights[i] values[sources[i]] for every i.
    struct CombineStage {
        /// Sums `first` and the `count` - 1 after it, whose sources lie `step` apart: into
        /// targets in a row or, `into_one`, into one.
        struct Run {
            int first, count, step;
            bool into_one;
        };
        std::vector<int> sources, targets;
        std::vector<double> weights;
        std::vector<Run> runs; ///< in order; the sums between them are taken one by one
        int n_in_runs = 0;
    };
    struct LookupStage {
        int n_variables;
        std::vector<int> sources, targets; ///< sources [column][variable]
        CellTable table;
    };

    KernelStage lay_out(const Network &network, const Apply &stage) const;
    static CombineStage lay_out(const Network &network, const Combine &stage);
    static CombineStage lay_out(const Network &network, const Combine &stage,
                                const Combination &entries);
    static LookupStage lay_out(const Network &network, const Lookup &stage);
    /// Evaluate the kernel and add to the targets `wanted`, or to all.
    static void run(const KernelStage &stage, const Indices &wanted, double *values);
    static void run(const KernelStage &stage, double *values) {
        run(stage, stage.all_targets, values);
    }
    static void run(const CombineStage &stage, double *values);
    static void run(const LookupStage &stage, double *values);
    static void append_places(KernelStage &stage, std::vector<Places> &places,
                              const Field &field, int number, const Indices &columns, int block,
                              int spare);
    static void take(const KernelStage &stage, Places from, const double *values, double *lane);
    static void gather(const KernelStage &stage, int block, const double *values,
                       double *inputs);
    /// The constants of a `block`, in the `room` where fields give any.
    static const double *constants_of(const KernelStage &stage, int block, const double *values,
                                      double *room);

    int n_given;
    std::vector<int> idle_kind; ///< of each stage, -1 where it is never idle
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
    /// Find the derivatives at the `values` the network last ran on; while its idle stages of
    /// the kinds `resting` add nothing, without evaluating what they take part in.
    void evaluate(const CompiledNetwork &network, const double *values, double *pool,
                  Resting resting = 0) const;
    double entry(const double *pool, int k) const { return pool[program.entries[k]]; }
    SparseMatrix matrix(const double *pool) const;

    int n_rows, n_columns;
    Indices rows, columns; ///< of each entry

private:
    Program program;
};

} // namespace vsm
