/// The sparse LU of the integrator's linear systems, planned once on their pattern.
///
/// The unknowns come in small dense nodes, one per point, body or scalar. The plan picks the
/// order that fills in least (Markowitz), places every block of the factors in one array and
/// lists, per pivot, the blocks its elimination updates. Factoring then runs dense block
/// products alone, with no search and no pivoting between nodes: the systems are `I/h - J` of
/// damped mechanical systems, whose diagonal blocks dominate for a small enough step `h`.
#pragma once

#include "network.hpp"

namespace symawe {

using namespace vsm;

/// Pivot k eliminates the unknowns from `start[k]`, `width[k]` of them. Its blocks below the
/// diagonal are numbers `below_pointer[k]` to `below_pointer[k + 1]` of the `below_*` arrays,
/// and those to its right the same of the `right_*` arrays. Blocks are stored column by column,
/// columns of three padded to four so that a column is one register.
class BlockLU {
public:
    /// The plan for a matrix with entries at `rows`, `columns` and on its diagonal, its
    /// unknowns in consecutive nodes of `widths`.
    BlockLU(const Indices &widths, const Indices &rows, const Indices &columns);

    /// Overwrite `matrix`, laid out as `slots` says, with its factors.
    void factor(double *matrix) const;
    /// Overwrite `x` with the solution of the factored system.
    void solve(const double *factors, double *x) const;

    long size = 0;
    std::vector<long> slots;          ///< place of each given entry
    std::vector<long> diagonal_slots; ///< place of each unknown's diagonal entry

private:
    Indices start, width, below_pointer{0}, below_node, right_pointer{0}, right_node;
    std::vector<long> diagonal, below_block, right_block;
    std::vector<long> update_pointer{0};
    std::vector<long> update_block; ///< block each pair (below, right) of a pivot updates
};

} // namespace symawe
