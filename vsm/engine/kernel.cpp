#include "kernel.hpp"

#include <stdexcept>

namespace vsm {

Symbols::Symbols(const std::vector<Quantity> &quantities) {
    for (const Quantity &quantity : quantities)
        if (!symbols.emplace(quantity.name, SX::sym(quantity.name, quantity.size)).second)
            throw std::invalid_argument("a kernel has two quantities named " + quantity.name);
}

const SX &Symbols::operator[](const std::string &name) const {
    auto found = symbols.find(name);
    if (found == symbols.end())
        throw std::invalid_argument("a kernel reads " + name + ", which it does not declare");
    return found->second;
}

std::vector<Kernel> &registry() {
    static std::vector<Kernel> kernels;
    return kernels;
}

Define::Define(Kernel kernel) {
    for (const Kernel &other : registry())
        if (other.name == kernel.name)
            throw std::invalid_argument("a kernel named " + kernel.name + " exists already");
    registry().push_back(std::move(kernel));
}

SX lines_at(const SX &cells, const SX &v) {
    casadi::Slice all, first(0, 2), second(2, 4);
    SX tables = reshape(cells, 4, cells.numel() / 4);
    return vec(tables(first, all) + v * tables(second, all));
}

KernelFunctions::KernelFunctions(const Kernel &kernel) {
    std::vector<Quantity> quantities = kernel.inputs;
    quantities.insert(quantities.end(), kernel.constants.begin(), kernel.constants.end());
    Symbols symbols(quantities);
    auto stacked = [&](const std::vector<Quantity> &some) {
        std::vector<SX> parts;
        for (const Quantity &quantity : some) parts.push_back(symbols[quantity.name]);
        return SX::vertcat(parts);
    };
    std::vector<SX> parts;
    for (const Output &output : kernel.equations(symbols)) {
        parts.push_back(densify(vec(output.value)));
        outputs.push_back({output.name, static_cast<int>(parts.back().numel())});
    }
    SX inputs = stacked(kernel.inputs), constants = stacked(kernel.constants);
    SX result = SX::vertcat(parts);
    values = casadi::Function("values", {inputs, constants}, {cse(result)});
    jacobian = casadi::Function("jacobian", {inputs, constants},
                                {cse(SX::jacobian(result, inputs))});
}

} // namespace vsm
