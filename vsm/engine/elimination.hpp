/// Sparse derivatives of a network from its kernels' small Jacobians, as a list of products.
///
/// Every stage's derivative is an edge list between numbers of the value vector. Eliminating
/// the fields between two groups of fields by the chain rule leaves the Jacobian of the one
/// to the other. That is worked out once, on the pattern alone, and gives a program
/// `pool[target] += pool[a] * pool[b]` over one pool of numbers, which the driver runs at
/// every state. The products of one elimination do not read each other's sums, so they run in
/// any order: in the one of several that leaves the most of them with neighbours in the pool,
/// which run `BATCH` or three at once.
#pragma once

#include <array>

#include "network.hpp"

namespace vsm {

constexpr int BATCH = 4; ///< products one instruction takes

/// The products in order, and where the pool then holds the Jacobian.
struct Program {
    /// How the products of a batch lie: target, a and b each in a row; the targets and a in a
    /// row, all times one b; or a and b in a row, summed into one target.
    enum Kind { IN_A_ROW, SHARING_B, INTO_ONE, N_KINDS };
    /// Of one elimination: how many batches of `BATCH` products there are of each kind, how
    /// many of three, and how many single products.
    struct Phase {
        std::array<long, N_KINDS> fours, threes;
        long single;
    };
    /// Products in the order they are taken, phase by phase.
    struct Products {
        std::vector<Phase> phases;
        std::vector<int> target, a, b; ///< first of each batch
        long count() const;
    };

    std::vector<long> stage_offsets; ///< start of each stage's derivatives, -1 for none taken
    long constants_offset = 0;
    std::vector<double> constants;
    long sums_offset = 0; ///< from here to `size` the pool starts at zero
    long size = 0;
    /// the products left while the idle stages of the kinds `Resting` add nothing, for each
    std::vector<Products> products;
    Indices rows, columns, entries; ///< flat indices of each entry, and its place in the pool
};

/// Stages in the order they run, and what they then add to.
struct Pass {
    /// Numbers `first` and the `count` - 1 after it, which all start at `zero` or not.
    struct Run {
        int first, count;
        bool zero;
    };
    Indices stages;
    std::vector<Indices> targets; ///< of each stage that is a kernel's, those it adds to
    std::vector<Run> written;     ///< the numbers the stages add to, set back before they run
};

/// The program for the Jacobian of the fields `to` to the fields `from`. No field of `to` may
/// lead to another.
Program differentiate(const Network &network, const std::vector<std::string> &from,
                      const std::vector<std::string> &to);

/// The stages of `network` that the values of the fields `to` depend on; while its idle stages
/// of the kinds `resting` add nothing, without them and what only they read.
Indices stages_leading_to(const Network &network, const std::vector<std::string> &to,
                          Resting resting = 0);

/// The same as a pass, in which the kernels add only to fields that lead to those of `to`.
Pass pass_to(const Network &network, const std::vector<std::string> &to, Resting resting = 0);

/// Whether a stage of `network` reads each number of its value vector.
std::vector<char> numbers_read(const Network &network);

} // namespace vsm
