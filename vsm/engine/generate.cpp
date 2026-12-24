/// Writes every kernel linked into this program, with its Jacobian, as C.
///
///     generate <name> <parts>
///
/// writes `<name>.h`, which declares each as `kernel_<its name>`, and `<name>_0.c`, ... that
/// share them out, to be compiled side by side.
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

#include "kernel.hpp"

using namespace casadi;
using namespace vsm;

namespace {

/// C expressions of CasADi's operations on the registers `{0}` and `{1}`.
const std::map<casadi_int, std::string> EXPRESSIONS = {
    {OP_ASSIGN, "{0}"}, {OP_ADD, "{0} + {1}"}, {OP_SUB, "{0} - {1}"}, {OP_MUL, "{0} * {1}"},
    {OP_DIV, "{0} / {1}"}, {OP_NEG, "-{0}"}, {OP_EXP, "exp({0})"}, {OP_LOG, "log({0})"},
    {OP_POW, "pow({0}, {1})"}, {OP_CONSTPOW, "pow({0}, {1})"}, {OP_SQRT, "sqrt({0})"},
    {OP_SQ, "{0} * {0}"}, {OP_TWICE, "2 * {0}"}, {OP_SIN, "sin({0})"}, {OP_COS, "cos({0})"},
    {OP_LT, "(double)({0} < {1})"}, {OP_LE, "(double)({0} <= {1})"},
    {OP_EQ, "(double)({0} == {1})"}, {OP_NE, "(double)({0} != {1})"},
    {OP_NOT, "(double)({0} == 0)"}, {OP_AND, "(double)({0} != 0 && {1} != 0)"},
    {OP_OR, "(double)({0} != 0 || {1} != 0)"}, {OP_FABS, "fabs({0})"},
    {OP_FMIN, "fmin({0}, {1})"}, {OP_FMAX, "fmax({0}, {1})"},
    {OP_IF_ELSE_ZERO, "({0} != 0 ? {1} : 0)"}, {OP_INV, "1 / {0}"},
    {OP_ATAN2, "atan2({0}, {1})"}};

std::string expression(casadi_int operation, const std::vector<casadi_int> &registers) {
    auto found = EXPRESSIONS.find(operation);
    if (found == EXPRESSIONS.end())
        throw std::invalid_argument("no C expression for CasADi's operation "
                                    + casadi_math<double>::name(operation));
    std::string text = found->second;
    for (size_t k = 0; k < registers.size(); k++) {
        std::string slot = "{" + std::to_string(k) + "}";
        for (size_t at; (at = text.find(slot)) != std::string::npos;)
            text.replace(at, slot.size(), "w" + std::to_string(registers[k]));
    }
    return text;
}

/// C source of `function`, two stacked inputs to one stacked output, over the instances of a
/// block.
void write_function(std::ostream &out, const std::string &name, const Function &function) {
    std::ostringstream body;
    std::set<casadi_int> registers;
    for (casadi_int k = 0; k < function.n_instructions(); k++) {
        casadi_int operation = function.instruction_id(k);
        std::vector<casadi_int> read = function.instruction_input(k),
                                written = function.instruction_output(k);
        if (operation == OP_OUTPUT) {
            body << "        out[" << written[1] << " * KERNEL_LANES + i] = w" << read[0]
                 << ";\n";
            continue;
        }
        registers.insert(written[0]);
        body << "        w" << written[0] << " = ";
        if (operation == OP_INPUT)
            body << (read[0] ? "constants" : "inputs") << "[" << read[1]
                 << " * KERNEL_LANES + i]";
        else if (operation == OP_CONST)
            body << std::hexfloat << function.instruction_constant(k);
        else
            body << expression(operation, read);
        body << ";\n";
    }
    out << "static void " << name << "(const double *restrict inputs, "
        << "const double *restrict constants,\n    double *restrict out) {\n"
        << "    #pragma omp simd\n    for (int i = 0; i < KERNEL_LANES; i++) {\n";
    const char *separator = "        double ";
    for (casadi_int number : registers) {
        out << separator << "w" << number;
        separator = ", ";
    }
    out << (registers.empty() ? "" : ";\n") << body.str() << "    }\n}\n\n";
}

void write_quantities(std::ostream &out, const std::string &name,
                      const std::vector<Quantity> &quantities) {
    out << "static const struct kernel_quantity " << name << "[] = {";
    for (const Quantity &quantity : quantities)
        out << "{\"" << quantity.name << "\", " << quantity.size << "}, ";
    out << "{0, 0}};\n";
}

void write_indices(std::ostream &out, const std::string &name,
                   const std::vector<casadi_int> &indices) {
    out << "static const int " << name << "[] = {";
    for (casadi_int index : indices) out << index << ", ";
    out << "0};\n";
}

void write_kernel(std::ostream &out, const Kernel &kernel) {
    KernelFunctions functions(kernel);
    const std::string &name = kernel.name;
    const Sparsity &pattern = functions.jacobian.sparsity_out(0);
    write_function(out, name + "_values", functions.values);
    bool differentiated = kernel.derivatives == Derivatives::NEEDED;
    if (differentiated) write_function(out, name + "_jacobian", functions.jacobian);
    write_quantities(out, name + "_inputs", kernel.inputs);
    write_quantities(out, name + "_constants", kernel.constants);
    write_quantities(out, name + "_outputs", functions.outputs);
    write_indices(out, name + "_row", pattern.get_row());
    write_indices(out, name + "_column", pattern.get_col());
    out << "const struct compiled_kernel kernel_" << name << " = {\"" << name << "\", "
        << kernel.inputs.size() << ", " << kernel.constants.size() << ", "
        << functions.outputs.size() << ", " << pattern.nnz();
    for (const char *part : {"inputs", "constants", "outputs", "row", "column", "values"})
        out << ", " << name << "_" << part;
    out << ", " << (differentiated ? name + "_jacobian" : "0") << "};\n\n";
}

} // namespace

int main(int n_arguments, char **arguments) {
    if (n_arguments != 3) {
        std::cerr << "usage: generate <name> <parts>\n";
        return 2;
    }
    try {
        std::string name = arguments[1];
        int n_parts = std::stoi(arguments[2]);
        std::vector<std::ofstream> parts;
        for (int part = 0; part < n_parts; part++) {
            parts.emplace_back(name + "_" + std::to_string(part) + ".c");
            parts.back() << "#include <math.h>\n\n#include \"compiled_kernel.h\"\n\n";
        }
        std::ofstream header(name + ".h");
        header << "#pragma once\n#include \"compiled_kernel.h\"\n\n"
               << "#ifdef __cplusplus\nextern \"C\" {\n#endif\n";
        for (int next = 0; const Kernel &kernel : registry()) {
            write_kernel(parts[next++ % n_parts], kernel);
            header << "extern const struct compiled_kernel kernel_" << kernel.name << ";\n";
        }
        header << "#ifdef __cplusplus\n}\n#endif\n";
        bool written = bool(header.flush());
        for (std::ofstream &part : parts) written &= bool(part.flush());
        if (!written) throw std::runtime_error("cannot write " + name);
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
