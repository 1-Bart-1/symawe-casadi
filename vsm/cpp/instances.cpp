#include "instances.hpp"

#include <algorithm>
#include <stdexcept>

#include "simd.hpp"

namespace vsm {
namespace {

/// A quantity of a kernel, the first of its numbers among all of them and the array it lies in.
template <typename Array>
struct Slot {
    const Array *array;
    int first, size;
};

int numbers_of(const kernel_quantity *quantities, int n_quantities) {
    int numbers = 0;
    for (int k = 0; k < n_quantities; k++) numbers += quantities[k].size;
    return numbers;
}

template <typename Array>
std::vector<Slot<Array>> slots_of(const compiled_kernel &kernel, const kernel_quantity *quantities,
                                  int n_quantities, const std::map<std::string, Array> &given,
                                  bool all_needed) {
    std::vector<Slot<Array>> slots;
    for (int k = 0, first = 0; k < n_quantities; first += quantities[k++].size) {
        auto found = given.find(quantities[k].name);
        bool is_given = found != given.end();
        if (is_given ? found->second.size != quantities[k].size : all_needed)
            throw std::logic_error(std::string(kernel.name) + " does not get its "
                                   + quantities[k].name);
        if (is_given) slots.push_back({&found->second, first, quantities[k].size});
    }
    if (slots.size() != given.size())
        throw std::logic_error(std::string(kernel.name) + " is given what it does not have");
    return slots;
}

/// The numbers of `instance` in `slab` of an array.
template <typename Array>
auto numbers_at(const Array &array, int instance, int slab) {
    size_t column = array.columns.empty() ? instance : array.columns[instance];
    return array.data + (size_t(slab) * array.count + column) * array.size;
}

/// Evaluate `kernel` over `n` instances and in `n_directions`, whose slabs follow the values.
void add_instances(const compiled_kernel &kernel, const compiled_kernel *far, int n,
                   int n_directions, const std::map<std::string, Given> &inputs,
                   const std::map<std::string, Constant> &constants,
                   const std::map<std::string, Added> &outputs) {
    auto reads = slots_of(kernel, kernel.inputs, kernel.n_inputs, inputs, true);
    auto writes = slots_of(kernel, kernel.outputs, kernel.n_outputs, outputs, false);
    std::vector<std::pair<const MatrixXd *, int>> fixed;
    for (int k = 0; k < kernel.n_constants; k++)
        for (int number = 0; number < kernel.constants[k].size; number++)
            fixed.push_back({&constants.at(kernel.constants[k].name).columns, number});
    int n_in = numbers_of(kernel.inputs, kernel.n_inputs);
    int n_out = numbers_of(kernel.outputs, kernel.n_outputs);
    if (far && (numbers_of(far->inputs, far->n_inputs) != n_in
                || numbers_of(far->outputs, far->n_outputs) != n_out + 1))
        throw std::logic_error(std::string(far->name) + " is not " + kernel.name + " from afar");

    Numbers in(size_t(n_in) * LANES), constant(fixed.size() * LANES);
    Numbers out(size_t(n_out + 1) * LANES), change(in.size()), response(out.size());
    Numbers jacobian(size_t(kernel.n_nonzeros) * LANES);
    auto gather = [&](Numbers &to, int first, int slab) {
        for (const Slot<Given> &slot : reads)
            for (int lane = 0; lane < LANES; lane++) {
                const double *from = numbers_at(*slot.array, std::min(first + lane, n - 1), slab);
                for (int number = 0; number < slot.size; number++)
                    to[size_t(slot.first + number) * LANES + lane] = from[number];
            }
    };
    auto scatter = [&](const Numbers &from, int first, int slab) {
        for (const Slot<Added> &slot : writes)
            for (int lane = 0; lane < std::min(LANES, n - first); lane++) {
                const Added &array = *slot.array;
                double *to = numbers_at(array, first + lane, slab);
                double weight = array.weights[array.weights.size() > 1 ? first + lane : 0];
                for (int number = 0; number < slot.size; number++)
                    to[number] += weight * from[size_t(slot.first + number) * LANES + lane];
            }
    };
    for (int first = 0; first < n; first += LANES) {
        gather(in, first, 0);
        for (size_t k = 0; k < fixed.size(); k++) {
            const MatrixXd &columns = *fixed[k].first;
            for (int lane = 0; lane < LANES; lane++)
                constant[k * LANES + lane] = columns(
                    fixed[k].second, std::min<int>(first + lane, columns.cols() - 1));
        }
        const double *is_far = &out[size_t(n_out) * LANES];
        if (far) far->values(in.data(), constant.data(), out.data());
        if (!far || std::find(is_far, is_far + LANES, 0.0) != is_far + LANES)
            kernel.values(in.data(), constant.data(), out.data());
        scatter(out, first, 0);
        if (!n_directions) continue;
        kernel.jacobian(in.data(), constant.data(), jacobian.data());
        for (int direction = 1; direction <= n_directions; direction++) {
            gather(change, first, direction);
            std::ranges::fill(response, 0.0);
            for (int k = 0; k < kernel.n_nonzeros; k++) {
                const double *by = &change[size_t(kernel.jacobian_column[k]) * LANES];
                double *to = &response[size_t(kernel.jacobian_row[k]) * LANES];
                for (int lane = 0; lane < LANES; lane++)
                    to[lane] += jacobian[size_t(k) * LANES + lane] * by[lane];
            }
            scatter(response, first, direction);
        }
    }
}

} // namespace

void add_kernel(const DifferentiableKernel &kernel, int n, Directions directions,
                const std::map<std::string, Given> &inputs,
                const std::map<std::string, Constant> &constants,
                const std::map<std::string, Added> &outputs) {
    add_instances(kernel.values, kernel.far, n, directions.first, inputs, constants, outputs);
    if (!directions.second) return;
    size_t inner = 1 + directions.first;
    std::map<std::string, Given> with_direction = inputs;
    std::map<std::string, Added> response = outputs;
    for (const auto &[name, array] : inputs) with_direction.insert({"d_" + name, array});
    for (int second = 1; second <= directions.second; second++) {
        for (const auto &[name, array] : inputs)
            with_direction.at("d_" + name).data += inner * array.size * array.count;
        for (auto &[name, array] : response) array.data += inner * array.size * array.count;
        add_instances(kernel.tangent, nullptr, n, directions.first, with_direction, constants,
                      response);
    }
}

} // namespace vsm
