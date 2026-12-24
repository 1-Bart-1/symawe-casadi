#include "instances.hpp"

#include <algorithm>
#include <stdexcept>

#include "simd.hpp"

namespace vsm {
namespace {

/// One number of a kernel's quantities and the array it lies in.
template <typename Array>
struct Slot {
    const Array *array;
    int number;
};

template <typename Array>
std::vector<Slot<Array>> slots_of(const compiled_kernel &kernel, const kernel_quantity *quantities,
                                  int n_quantities, const std::map<std::string, Array> &given,
                                  bool all_needed) {
    std::vector<Slot<Array>> slots;
    size_t used = 0;
    for (int k = 0; k < n_quantities; k++) {
        auto found = given.find(quantities[k].name);
        bool is_given = found != given.end();
        if (is_given ? found->second.size != quantities[k].size : all_needed)
            throw std::logic_error(std::string(kernel.name) + " does not get its "
                                   + quantities[k].name);
        used += is_given;
        for (int number = 0; number < quantities[k].size; number++)
            slots.push_back({is_given ? &found->second : nullptr, number});
    }
    if (used != given.size())
        throw std::logic_error(std::string(kernel.name) + " is given what it does not have");
    return slots;
}

template <typename Array>
size_t place(const Slot<Array> &slot, int instance) {
    const Indices &columns = slot.array->columns;
    return size_t(columns.empty() ? instance : columns[instance]) * slot.array->size
           + slot.number;
}

} // namespace

void add_kernel(const compiled_kernel &kernel, int n, int n_directions,
                const std::map<std::string, Given> &inputs,
                const std::map<std::string, Constant> &constants,
                const std::map<std::string, Added> &outputs) {
    if (n_directions && !kernel.jacobian)
        throw std::logic_error(std::string(kernel.name) + " has no derivatives");
    auto reads = slots_of(kernel, kernel.inputs, kernel.n_inputs, inputs, true);
    auto writes = slots_of(kernel, kernel.outputs, kernel.n_outputs, outputs, false);
    std::vector<std::pair<const MatrixXd *, int>> fixed;
    for (int k = 0; k < kernel.n_constants; k++)
        for (int number = 0; number < kernel.constants[k].size; number++)
            fixed.push_back({&constants.at(kernel.constants[k].name).columns, number});

    Numbers in(reads.size() * LANES), constant(fixed.size() * LANES), out(writes.size() * LANES);
    Numbers change(in.size()), response(out.size()), jacobian(size_t(kernel.n_nonzeros) * LANES);
    auto gather = [&](Numbers &to, int first, int direction) {
        for (size_t k = 0; k < reads.size(); k++) {
            const Given &array = *reads[k].array;
            bool is_level = direction && !array.varies;
            const double *from = array.data + size_t(direction) * array.size * array.count;
            for (int lane = 0; lane < LANES; lane++)
                to[k * LANES + lane] =
                    is_level ? 0 : from[place(reads[k], std::min(first + lane, n - 1))];
        }
    };
    auto scatter = [&](const Numbers &from, int first, int direction) {
        for (size_t k = 0; k < writes.size(); k++) {
            if (!writes[k].array) continue;
            const Added &array = *writes[k].array;
            double *to = array.data + size_t(direction) * array.size * array.count;
            for (int instance = first; instance < std::min(first + LANES, n); instance++)
                to[place(writes[k], instance)] +=
                    array.weights[array.weights.size() > 1 ? instance : 0]
                    * from[k * LANES + instance - first];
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

} // namespace vsm
