/// Sparse derivatives of a network from its kernels' small Jacobians, as a list of products.
///
/// Every stage's derivative is an edge list between numbers of the value vector. Eliminating
/// the fields between two groups of fields by the chain rule leaves the Jacobian of the one
/// to the other. That is worked out once, on the pattern alone, and gives a program
/// `pool[target] += pool[a] * pool[b]` over one pool of numbers, which the driver runs at
/// every state. The products of one elimination do not read each other's sums, so they run in
/// any order, and those whose numbers follow each other in the pool run `BATCH` at once.
#pragma once

#include "network.hpp"

namespace vsm {

constexpr int BATCH = 4; ///< products one instruction takes

/// The products in order, and where the pool then holds the Jacobian.
struct Program {
    /// Of one elimination: how many products `BATCH` in a row, how many sharing their b, both
    /// counted in batches, and how many single ones.
    struct Phase {
        long in_a_row, sharing_b, single;
    };
    /// Products in the order they are taken, phase by phase.
    struct Products {
        std::vector<Phase> phases;
        std::vector<int> target, a, b; ///< first of each batch
    };

    std::vector<long> stage_offsets; ///< start of each stage's derivatives, -1 for none taken
    long constants_offset = 0;
    std::vector<double> constants;
    long sums_offset = 0; ///< from here to `size` the pool starts at zero
    long size = 0;
    Products products;
    Products busy_products; ///< those left while the network's idle stages add nothing
    Indices rows, columns, entries; ///< flat indices of each entry, and its place in the pool
};

/// The program for the Jacobian of the fields `to` to the fields `from`. No field of `to` may
/// lead to another.
Program differentiate(const Network &network, const std::vector<std::string> &from,
                      const std::vector<std::string> &to);

/// The stages of `network` that the values of the fields `to` depend on; while its idle stages
/// add nothing, `idle`, without them and what only they read.
Indices stages_leading_to(const Network &network, const std::vector<std::string> &to,
                          bool idle = false);

/// Whether a stage of `network` reads each number of its value vector.
std::vector<char> numbers_read(const Network &network);

} // namespace vsm
