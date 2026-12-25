#include "network.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace vsm {
namespace {

void require(bool holds, const std::string &message) {
    if (!holds) throw std::invalid_argument(message);
}

/// The quantities of a kernel from `given`, in the kernel's order.
template <typename Given>
std::vector<const Given *> in_order(const compiled_kernel &kernel,
                                    const kernel_quantity *quantities, int n,
                                    const std::map<std::string, Given> &given) {
    std::vector<const Given *> ordered;
    for (int k = 0; k < n; k++) {
        auto found = given.find(quantities[k].name);
        require(found != given.end(), std::string("the kernel ") + kernel.name + " is not given "
                                          + quantities[k].name);
        ordered.push_back(&found->second);
    }
    require(given.size() == ordered.size(),
            std::string("the kernel ") + kernel.name + " is given a quantity it does not have");
    return ordered;
}

void check_columns(const Field &field, const Indices &columns, int count) {
    require(static_cast<int>(columns.size()) == count, "a kernel reads or writes one column of "
                                                           + field.name + " per instance");
    for (int column : columns)
        require(column >= 0 && column < field.count, field.name + " has no such column");
}

} // namespace

Indices range(int count, int first) {
    Indices indices(count);
    std::iota(indices.begin(), indices.end(), first);
    return indices;
}

MatrixXd Field::read(const double *values) const {
    MatrixXd columns(size, count);
    for (int j = 0; j < count; j++)
        for (int i = 0; i < size; i++) columns(i, j) = values[at(i, j)];
    return columns;
}

void Field::write(const MatrixXd &columns, double *values) const {
    for (int j = 0; j < count; j++)
        for (int i = 0; i < size; i++) values[at(i, j)] = columns(i, j);
}

void Network::add_field(const std::string &name, int size, int count, const MatrixXd &base,
                        Order order) {
    require(by_name.emplace(name, fields.size()).second, "two fields are named " + name);
    require(base.size() == 0 || (base.rows() == size && base.cols() == count),
            "the base of " + name + " has another shape");
    if (order == Order::LANE_ROWS) this->size = blocks_of(this->size) * LANES;
    fields.push_back({name, size, count, this->size,
                      base.size() ? base : MatrixXd::Zero(size, count), order});
    this->size += fields.back().extent();
}

int Network::index_of(const std::string &name) const {
    auto found = by_name.find(name);
    if (found == by_name.end()) throw std::invalid_argument("the model has no field " + name);
    return found->second;
}

std::vector<const Field *> Network::fields_of(const std::string &prefix) const {
    std::vector<const Field *> found;
    for (const Field &field : fields)
        if (field.name.starts_with(prefix)) found.push_back(&field);
    return found;
}

std::vector<std::string> Network::names_of(const std::string &prefix) const {
    std::vector<std::string> names;
    for (const Field *field : fields_of(prefix)) names.push_back(field->name);
    return names;
}

std::vector<double> Network::base() const {
    std::vector<double> values(size, 0.0);
    for (const Field &field : fields) field.write(field.base, values.data());
    return values;
}

void Network::apply(const compiled_kernel &kernel, int count,
                    const std::map<std::string, Source> &inputs,
                    const std::map<std::string, Constant> &constants,
                    const std::map<std::string, std::vector<Target>> &outputs) {
    if (!count) return;
    Apply stage{&kernel, count, {}, {}, {}};
    auto fitted = [&](Source source, const kernel_quantity &quantity) {
        const Field &from = field(source.field);
        if (source.columns.empty()) source.columns = range(count);
        require(from.size == quantity.size, from.name + " does not fit the input "
                                                + quantity.name + " of " + kernel.name);
        check_columns(from, source.columns, count);
        return source;
    };
    auto sources = in_order(kernel, kernel.inputs, kernel.n_inputs, inputs);
    for (int k = 0; k < kernel.n_inputs; k++)
        stage.inputs.push_back(fitted(*sources[k], kernel.inputs[k]));
    auto given = in_order(kernel, kernel.constants, kernel.n_constants, constants);
    for (int k = 0; k < kernel.n_constants; k++) {
        if (given[k]->source) {
            stage.constants.push_back(fitted(*given[k]->source, kernel.constants[k]));
            continue;
        }
        const MatrixXd &columns = given[k]->columns;
        int size = kernel.constants[k].size;
        require(columns.rows() == size && (columns.cols() == 1 || columns.cols() == count),
                std::string("the constant ") + kernel.constants[k].name + " of " + kernel.name
                    + " has another shape");
        stage.constants.push_back(columns.cols() == count ? columns
                                                          : columns.replicate(1, count).eval());
    }
    size_t used = 0;
    for (int k = 0; k < kernel.n_outputs; k++) {
        std::vector<Target> targets;
        if (auto found = outputs.find(kernel.outputs[k].name); found != outputs.end()) {
            targets = found->second;
            used++;
        }
        for (Target &target : targets) {
            const Field &to = field(target.field);
            if (target.columns.empty()) target.columns = range(count);
            if (target.weights.size() == 1) target.weights.resize(count, target.weights[0]);
            require(to.size == kernel.outputs[k].size, to.name + " does not fit the output "
                                                           + kernel.outputs[k].name + " of "
                                                           + kernel.name);
            check_columns(to, target.columns, count);
            require(static_cast<int>(target.weights.size()) == count,
                    "a target takes one weight, or one per instance");
        }
        stage.outputs.push_back(std::move(targets));
    }
    require(used == outputs.size(),
            std::string("the kernel ") + kernel.name + " has no output of a name given");
    stages.push_back(std::move(stage));
}

void Network::idle_since(size_t first, int kind) {
    require(kind >= 0 && kind < MAX_IDLE_KINDS, "no such kind of idle stages");
    idle_stages.resize(std::max<size_t>(idle_stages.size(), kind + 1));
    for (size_t k = first; k < stages.size(); k++) idle_stages[kind].push_back(k);
}

void Network::combine(const std::string &target, const std::string &source,
                      const Combination &entries) {
    const Field &to = field(target), &from = field(source);
    require(to.size == from.size, target + " and " + source + " differ in size");
    std::map<std::pair<int, int>, double> weights;
    for (const Entry &entry : entries) {
        require(entry.source >= 0 && entry.source < from.count && entry.target >= 0
                    && entry.target < to.count,
                "combining " + source + " into " + target + " names no such column");
        weights[{entry.source, entry.target}] += entry.weight;
    }
    Combination summed;
    for (auto [ends, weight] : weights)
        if (weight != 0) summed.push_back({ends.first, ends.second, weight});
    if (!summed.empty())
        stages.push_back(Combine{index_of(target), index_of(source), std::move(summed)});
}

void Network::copy(const std::string &target, const Indices &columns, const std::string &source,
                   double weight) {
    Combination entries;
    for (size_t k = 0; k < columns.size(); k++)
        entries.push_back({static_cast<int>(k), columns[k], weight});
    combine(target, source, entries);
}

void Network::look_up(const std::string &target, const std::vector<std::string> &sources,
                      Tables tables) {
    const Field &to = field(target);
    Indices from;
    for (const std::string &source : sources) {
        from.push_back(index_of(source));
        require(field(source).size == 1 && field(source).count == to.count,
                "the tables of " + target + " do not fit " + source);
    }
    require(sources.size() == (tables.second_grid.empty() ? 1 : 2)
                && to.size == static_cast<int>((2 * sources.size()) * tables.values.size()),
            "the tables of " + target + " do not fit it");
    long n_values = 1;
    for (const std::vector<double> *grid : {&tables.grid, &tables.second_grid}) {
        if (grid == &tables.second_grid && grid->empty()) continue;
        require(grid->size() > 1 && std::ranges::adjacent_find(*grid, std::greater_equal<>())
                                        == grid->end(),
                "the grid of " + target + " must increase");
        n_values *= grid->size();
    }
    for (const MatrixXd &values : tables.values)
        require(values.rows() == to.count && values.cols() == n_values,
                "a table of " + target + " has another shape");
    stages.push_back(Lookup{index_of(target), from, std::move(tables)});
}

std::vector<int> idle_kinds(const Network &network) {
    std::vector<int> kinds(network.stages.size(), -1);
    for (size_t kind = 0; kind < network.idle_stages.size(); kind++)
        for (int k : network.idle_stages[kind]) kinds[k] = kind;
    return kinds;
}

MatrixXd evaluate(const compiled_kernel &kernel, const std::vector<MatrixXd> &inputs) {
    int n_all = 0, n_in = 0, n_out = 0, count = inputs.at(0).cols();
    for (const MatrixXd &input : inputs) n_all += input.rows();
    for (int k = 0; k < kernel.n_inputs; k++) n_in += kernel.inputs[k].size;
    for (int k = 0; k < kernel.n_outputs; k++) n_out += kernel.outputs[k].size;
    MatrixXd stacked(n_all, count), result(n_out, count);
    for (int first = 0; const MatrixXd &input : inputs) {
        stacked.middleRows(first, input.rows()) = input;
        first += input.rows();
    }
    using Lanes = Eigen::Matrix<double, LANES, Eigen::Dynamic>;
    Lanes in(LANES, n_all), out(LANES, n_out);
    for (int first = 0; first < count; first += LANES) {
        int used = std::min(LANES, count - first);
        for (int lane = 0; lane < LANES; lane++)
            in.row(lane) = stacked.col(first + std::min(lane, used - 1)).transpose();
        kernel.values(in.data(), in.data() + LANES * n_in, out.data());
        result.middleCols(first, used) = out.topRows(used).transpose();
    }
    return result;
}

std::pair<int, int> output_rows(const compiled_kernel &kernel, const std::string &name) {
    for (int k = 0, first = 0; k < kernel.n_outputs; first += kernel.outputs[k++].size)
        if (name == kernel.outputs[k].name) return {first, kernel.outputs[k].size};
    throw std::invalid_argument(std::string("the kernel ") + kernel.name + " has no output "
                                + name);
}

} // namespace vsm
