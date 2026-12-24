/// How a kernel is written down: the equations of one instance of a component, the
/// quantities they read and the ones they return.
#pragma once

#include <casadi/casadi.hpp>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace symawe {

using casadi::SX;

/// A named column of `size` numbers.
struct Quantity {
    std::string name;
    int size = 1;
};

/// The symbols of a kernel's inputs and constants, by name.
class Symbols {
public:
    explicit Symbols(const std::vector<Quantity> &quantities);
    const SX &operator[](const std::string &name) const;
    /// Nine numbers, column by column, as a 3 x 3 matrix.
    SX square(const std::string &name) const { return reshape((*this)[name], 3, 3); }

private:
    std::map<std::string, SX> symbols;
};

struct Output {
    std::string name;
    SX value;
};

enum class Derivatives { NEEDED, NEVER_TAKEN };

/// `inputs` may depend on the state, `constants` do not; `equations` returns the outputs. A
/// kernel whose derivatives are never taken is compiled without its Jacobian.
struct Kernel {
    std::string name;
    std::vector<Quantity> inputs, constants;
    std::function<std::vector<Output>(const Symbols &)> equations;
    Derivatives derivatives = Derivatives::NEEDED;
};

/// Every kernel defined so far.
std::vector<Kernel> &registry();

/// Defines a kernel, which `symawe_add_kernels` then compiles.
struct Define {
    explicit Define(Kernel kernel);
};

/// A kernel's equations as CasADi functions from its stacked inputs and stacked constants: to
/// the stacked outputs, and to the sparse Jacobian of those to the inputs.
struct KernelFunctions {
    explicit KernelFunctions(const Kernel &kernel);
    std::vector<Quantity> outputs;
    casadi::Function values, jacobian;
};

} // namespace symawe
