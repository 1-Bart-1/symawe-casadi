/// The equations that a structure document chooses by name: the laws of winches, lines and
/// tubes and of the air on a rigid wing, the library's own and those of kernels compiled
/// elsewhere alike.
#pragma once

#include <Eigen/Core>
#include <map>
#include <string>
#include <vector>

#include "compiled_kernel.h"
#include "system.hpp"

namespace symawe {

/// A kind of law: what a model gives the kernel of one for every component that follows it, and
/// what it takes from it. Any other input or constant of the kernel is a number that the kind's
/// components or the environment hold, or else the law's own: a state where the kernel has an
/// output of its name and `_rate`, its rate, and else a number.
struct LawKind {
    std::string name;
    std::vector<kernel_quantity> inputs, constants, outputs;
    std::vector<std::string> held; ///< inputs and constants that are not a law's own
};

/// The kind `name`: "winch", "line", "tube" or "aero".
const LawKind &law_kind(const std::string &name);

/// Let documents name the law `name` of a `kind`, whose equations are `kernel`. Refused where the
/// kernel is not what the kind takes, or where the name is another kernel's.
void add_law(const std::string &kind, const std::string &name, const compiled_kernel &kernel);

/// The kernel of the law `name` of a `kind`; throws with those there are where it is not one.
const compiled_kernel &law(const std::string &kind, const std::string &name);

/// The inputs of a law's `kernel` that are numbers of its own, or its constants where
/// `constant`.
std::vector<kernel_quantity> own_numbers(const LawKind &kind, const compiled_kernel &kernel,
                                         bool constant);

/// The inputs of a law's `kernel` that are states of its own.
std::vector<kernel_quantity> own_states(const LawKind &kind, const compiled_kernel &kernel);

/// The output of a law's kernel that is the rate of its state `name`.
inline std::string rate_of(const std::string &name) { return name + "_rate"; }

/// The names of the laws of a `kind`, in the order they were added.
std::vector<std::string> law_names(const std::string &kind);

/// The names of the numbers and states of their own that the laws of a `kind` have, in order.
std::vector<std::string> own_names(const std::string &kind);

/// The own numbers of the laws that the components of `list` follow, by name: a column per
/// component, of zeros where its law has no such number. Inputs, or constants where `constant`.
template <typename Component>
std::map<std::string, Eigen::MatrixXd> law_numbers(const std::string &kind,
                                                   const std::vector<Component> &list,
                                                   bool constant) {
    std::map<std::string, Eigen::MatrixXd> numbers;
    for (size_t k = 0; k < list.size(); k++) {
        const LawChoice &choice = list[k].law;
        if (choice.name.empty()) continue;
        for (const kernel_quantity &own :
             own_numbers(law_kind(kind), law(kind, choice.name), constant)) {
            Eigen::MatrixXd zeros = Eigen::MatrixXd::Zero(own.size, list.size());
            Eigen::MatrixXd &values = numbers.try_emplace(own.name, zeros).first->second;
            values.col(k) = Eigen::Map<const Eigen::VectorXd>(choice.numbers.at(own.name).data(),
                                                              own.size);
        }
    }
    return numbers;
}

/// A state of the laws that some components of a list follow: which of them have it, and its
/// values at the start, a column each.
struct LawState {
    std::vector<int> owners;
    Eigen::MatrixXd initial;
};

/// The states of the laws that the components of `list` follow, by name.
template <typename Component>
std::map<std::string, LawState> law_states(const std::vector<Component> &list) {
    std::map<std::string, LawState> states;
    for (size_t k = 0; k < list.size(); k++)
        for (const auto &[name, values] : list[k].law.states) {
            LawState &state = states[name];
            state.owners.push_back(k);
            state.initial.conservativeResize(values.size(), state.owners.size());
            state.initial.rightCols(1) = Eigen::Map<const Eigen::VectorXd>(values.data(),
                                                                         values.size());
        }
    return states;
}

} // namespace symawe
