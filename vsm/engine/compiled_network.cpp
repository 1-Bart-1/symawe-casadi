#include "compiled_network.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vsm {
namespace {

constexpr int MAX_SLOTS = 512; ///< numbers one kernel may read, or return

/// `columns` laid out as [block][number][lane], the last column repeated to fill.
Numbers in_lanes(const MatrixXd &columns) {
    int count = columns.cols(), numbers = columns.rows();
    Numbers laid_out;
    laid_out.reserve(size_t(blocks_of(count)) * numbers * LANES);
    for (int block = 0; block < blocks_of(count); block++)
        for (int number = 0; number < numbers; number++)
            for (int lane = 0; lane < LANES; lane++)
                laid_out.push_back(columns(number, std::min(block * LANES + lane, count - 1)));
    return laid_out;
}

/// Append the places of number `number` of `columns` of `field` for the instances of `block`.
/// `spare` fills the lanes left over, or, where negative, the last column repeated.
void append_places(std::vector<int> &places, const Field &field, int number,
                   const Indices &columns, int block, int spare) {
    int count = columns.size(), first = block * LANES, used = std::min(LANES, count - first);
    int start = field.at(number, columns[first]);
    bool in_a_row = true;
    for (int lane = 0; lane < used; lane++)
        in_a_row &= field.at(number, columns[first + lane]) == start + lane;
    bool into_padding = field.order == Order::LANE_ROWS && columns[first] % LANES == 0
                        && columns.back() == field.count - 1;
    if (in_a_row && (used == LANES || into_padding)) {
        places.push_back(~start);
        for (int lane = 1; lane < LANES; lane++) places.push_back(start + lane);
        return;
    }
    for (int lane = 0; lane < LANES; lane++)
        places.push_back(lane < used || spare < 0
                             ? field.at(number, columns[std::min(first + lane, count - 1)])
                             : spare);
}

/// pool[target] += pool[a] pool[b] for every one of the `products`.
void run_products(const Program::Products &products, double *pool) {
    const int *target = products.target.data(), *a = products.a.data(), *b = products.b.data();
    for (const Program::Phase &phase : products.phases) {
        for (long i = 0; i < phase.in_a_row; i++, target++, a++, b++)
            store(pool + *target, load(pool + *target) + load(pool + *a) * load(pool + *b));
        for (long i = 0; i < phase.sharing_b; i++, target++, a++, b++)
            store(pool + *target, load(pool + *target) + load(pool + *a) * pool[*b]);
        for (long i = 0; i < phase.single; i++, target++, a++, b++)
            pool[*target] += pool[*a] * pool[*b];
    }
}

/// The number each flat index has when those of `fields` are counted column by column.
std::vector<int> numbering(const Network &network, const std::vector<std::string> &fields,
                           int &count) {
    std::vector<int> number(network.size, -1);
    count = 0;
    for (const std::string &name : fields) {
        const Field &field = network.field(name);
        for (int j = 0; j < field.count; j++)
            for (int i = 0; i < field.size; i++) number[field.at(i, j)] = count++;
    }
    return number;
}

} // namespace

Cells::Cells(const std::vector<double> &grid) : grid(grid) {
    double finest = grid[1] - grid[0];
    for (int cell = 0; cell < count(); cell++)
        finest = std::min(finest, grid[cell + 1] - grid[cell]);
    buckets_per_unit = 1 / finest;
    int n_buckets = std::ceil((grid.back() - grid[0]) * buckets_per_unit);
    for (int bucket = 0; bucket < n_buckets; bucket++) {
        double at = grid[0] + bucket / buckets_per_unit;
        int cell = std::ranges::upper_bound(grid, at) - grid.begin() - 1;
        buckets.push_back(std::clamp(cell, 0, count() - 1));
    }
}

int Cells::holding(double at) const {
    double bucket = (at - grid[0]) * buckets_per_unit;
    int last = buckets.size() - 1;
    int cell = buckets[bucket > 0 ? bucket < last ? static_cast<int>(bucket) : last : 0];
    while (cell < count() - 1 && at >= grid[cell + 1]) cell++;
    return cell;
}

CellTable::CellTable(const Tables &tables)
    : count(tables.values.at(0).rows()),
      size((tables.second_grid.empty() ? 2 : 4) * tables.values.size()) {
    const std::vector<double> &grid = tables.grid, &second = tables.second_grid;
    cells.emplace_back(grid);
    if (!second.empty()) cells.emplace_back(second);
    // the line of a table in a cell of the grid, at one value of the second
    auto line = [&](const MatrixXd &values, int column, int cell, int row) {
        int at = row * grid.size() + cell;
        double rise = values(column, at + 1) - values(column, at);
        double slope = rise / (grid[cell + 1] - grid[cell]);
        return Eigen::Vector2d(values(column, at) - slope * grid[cell], slope);
    };
    auto append = [&](const Eigen::Vector2d &pair) {
        numbers.insert(numbers.end(), pair.begin(), pair.end());
    };
    for (int column = 0; column < count; column++)
        for (int row = 0; row < (second.empty() ? 1 : cells[1].count()); row++)
            for (int cell = 0; cell < cells[0].count(); cell++)
                for (const MatrixXd &values : tables.values) {
                    Eigen::Vector2d here = line(values, column, cell, row);
                    if (second.empty()) {
                        append(here);
                        continue;
                    }
                    Eigen::Vector2d slope = (line(values, column, cell, row + 1) - here)
                                            / (second[row + 1] - second[row]);
                    append(here - slope * second[row]);
                    append(slope);
                }
}

const double *CellTable::numbers_at(int column, const double *at) const {
    long cell = column;
    if (cells.size() > 1) cell = cell * cells[1].count() + cells[1].holding(at[1]);
    return numbers.data() + (cell * cells[0].count() + cells[0].holding(at[0])) * size;
}

CompiledNetwork::CompiledNetwork(const Network &network, int n_given)
    : n_given(n_given), is_idle(network.stages.size(), 0) {
    for (int k : network.idle_stages) is_idle[k] = 1;
    std::vector<double> base = network.base();
    start.assign(base.begin(), base.end());
    start.push_back(0); // where the lanes left over write to
    for (const Stage &stage : network.stages)
        std::visit([&](const auto &one) { stages.push_back(lay_out(network, one)); }, stage);
}

CompiledNetwork::KernelStage CompiledNetwork::lay_out(const Network &network,
                                                      const Apply &stage) const {
    const compiled_kernel &kernel = *stage.kernel;
    KernelStage laid_out{&kernel, stage.count, 0, 0, 0, {}, {}, {}, {}, {}, {}, {}};
    for (int k = 0; k < kernel.n_inputs; k++) laid_out.n_inputs += kernel.inputs[k].size;
    for (int k = 0; k < kernel.n_constants; k++)
        laid_out.n_constants += kernel.constants[k].size;
    MatrixXd constants = MatrixXd::Zero(laid_out.n_constants, stage.count);
    for (int k = 0, first = 0; k < kernel.n_constants; first += kernel.constants[k++].size) {
        if (!stage.constants[k].source)
            constants.middleRows(first, kernel.constants[k].size) = stage.constants[k].columns;
        else
            for (int i = 0; i < kernel.constants[k].size; i++)
                laid_out.given_constants.push_back(first + i);
    }
    laid_out.constants = in_lanes(constants);
    int n_outputs = 0;
    for (int k = 0; k < kernel.n_outputs; n_outputs += kernel.outputs[k++].size)
        for (size_t t = 0; t < stage.outputs[k].size(); t++)
            for (int i = 0; i < kernel.outputs[k].size; i++)
                laid_out.slots.push_back(n_outputs + i);
    laid_out.n_targets = laid_out.slots.size();
    if (std::max({laid_out.n_inputs, laid_out.n_constants, n_outputs}) > MAX_SLOTS)
        throw std::invalid_argument(std::string("the kernel ") + kernel.name + " is too large");
    for (int block = 0; block < blocks_of(stage.count); block++) {
        auto append_source = [&](std::vector<int> &places, const Source &source) {
            const Field &field = network.field(source.field);
            for (int i = 0; i < field.size; i++)
                append_places(places, field, i, source.columns, block, -1);
        };
        for (const Source &source : stage.inputs) append_source(laid_out.inputs, source);
        for (const Constant &constant : stage.constants)
            if (constant.source) append_source(laid_out.given_places, *constant.source);
        for (const std::vector<Target> &targets : stage.outputs)
            for (const Target &target : targets) {
                const Field &field = network.field(target.field);
                for (int i = 0; i < field.size; i++) {
                    append_places(laid_out.targets, field, i, target.columns, block,
                                  network.size);
                    for (int lane = 0; lane < LANES; lane++)
                        laid_out.weights.push_back(
                            target.weights[std::min(block * LANES + lane, stage.count - 1)]);
                }
            }
    }
    return laid_out;
}

CompiledNetwork::CombineStage CompiledNetwork::lay_out(const Network &network,
                                                       const Combine &stage) {
    CombineStage laid_out;
    const Field &from = network.fields[stage.source], &to = network.fields[stage.target];
    // number by number within an entry: a sum then need not wait for the one before it
    for (const Entry &entry : stage.entries)
        for (int i = 0; i < to.size; i++) {
            laid_out.sources.push_back(from.at(i, entry.source));
            laid_out.targets.push_back(to.at(i, entry.target));
            laid_out.weights.push_back(entry.weight);
        }
    return laid_out;
}

CompiledNetwork::LookupStage CompiledNetwork::lay_out(const Network &network,
                                                      const Lookup &stage) {
    LookupStage laid_out{int(stage.sources.size()), {}, {}, CellTable(stage.tables)};
    const Field &to = network.fields[stage.target];
    for (int j = 0; j < to.count; j++) {
        for (int source : stage.sources)
            laid_out.sources.push_back(network.fields[source].at(0, j));
        for (int i = 0; i < to.size; i++) laid_out.targets.push_back(to.at(i, j));
    }
    return laid_out;
}

void CompiledNetwork::reset(double *values) const {
    std::copy(start.begin() + n_given, start.end(), values + n_given);
}

void CompiledNetwork::run(const Indices &which, double *values) const {
    for (int k : which) std::visit([&](const auto &stage) { run(stage, values); }, stages[k]);
}

/// The numbers of a lane at the places `from`.
inline void take(const int *from, const double *values, double *lane) {
    if (from[0] < 0)
        std::memcpy(lane, values + ~from[0], LANES * sizeof(double));
    else
        for (int i = 0; i < LANES; i++) lane[i] = values[from[i]];
}

void CompiledNetwork::gather(const KernelStage &stage, int block, const double *values,
                             double *inputs) {
    const int *from = stage.inputs.data() + long(block) * stage.n_inputs * LANES;
    for (int k = 0; k < stage.n_inputs; k++) take(from + k * LANES, values, inputs + k * LANES);
}

const double *CompiledNetwork::constants_of(const KernelStage &stage, int block,
                                            const double *values, double *room) {
    const double *fixed = stage.constants.data() + long(block) * stage.n_constants * LANES;
    int n_given = stage.given_constants.size();
    if (!n_given) return fixed;
    std::copy_n(fixed, stage.n_constants * LANES, room);
    const int *from = stage.given_places.data() + long(block) * n_given * LANES;
    for (int k = 0; k < n_given; k++)
        take(from + k * LANES, values, room + stage.given_constants[k] * LANES);
    return room;
}

void CompiledNetwork::run(const KernelStage &stage, double *values) {
    alignas(64) double in[MAX_SLOTS * LANES], out[MAX_SLOTS * LANES], room[MAX_SLOTS * LANES];
    const int *to = stage.targets.data();
    const double *weight = stage.weights.data();
    for (int block = 0; block < blocks_of(stage.count); block++) {
        gather(stage, block, values, in);
        stage.kernel->values(in, constants_of(stage, block, values, room), out);
        for (int k = 0; k < stage.n_targets; k++, to += LANES, weight += LANES) {
            const double *from = out + stage.slots[k] * LANES;
            if (to[0] < 0) {
                double *run = values + ~to[0];
                #pragma omp simd
                for (int i = 0; i < LANES; i++) run[i] += weight[i] * from[i];
            } else {
                for (int i = 0; i < LANES; i++) values[to[i]] += weight[i] * from[i];
            }
        }
    }
}

void CompiledNetwork::run(const CombineStage &stage, double *values) {
    for (size_t i = 0; i < stage.targets.size(); i++)
        values[stage.targets[i]] += stage.weights[i] * values[stage.sources[i]];
}

void CompiledNetwork::run(const LookupStage &stage, double *values) {
    const int *to = stage.targets.data(), *from = stage.sources.data();
    for (int column = 0; column < stage.table.count; column++) {
        double at[2];
        for (int variable = 0; variable < stage.n_variables; variable++)
            at[variable] = values[*from++];
        const double *numbers = stage.table.numbers_at(column, at);
        for (int k = 0; k < stage.table.size; k++) values[*to++] += numbers[k];
    }
}

void CompiledNetwork::run_jacobians(const Program &program, const double *values, double *pool,
                                    bool idle) const {
    alignas(64) double in[MAX_SLOTS * LANES], room[MAX_SLOTS * LANES];
    for (size_t k = 0; k < stages.size(); k++) {
        if (program.stage_offsets[k] < 0) continue;
        const auto &stage = std::get<KernelStage>(stages[k]);
        double *out = pool + program.stage_offsets[k];
        if (idle && is_idle[k]) {
            std::fill_n(out, long(blocks_of(stage.count)) * stage.kernel->n_nonzeros * LANES, 0.0);
            continue;
        }
        for (int block = 0; block < blocks_of(stage.count); block++) {
            gather(stage, block, values, in);
            stage.kernel->jacobian(in, constants_of(stage, block, values, room),
                                   out + long(block) * stage.kernel->n_nonzeros * LANES);
        }
    }
}

Derivative::Derivative(const Network &network, const std::vector<std::string> &from,
                       const std::vector<std::string> &to)
    : program(differentiate(network, from, to)) {
    std::vector<int> row = numbering(network, to, n_rows);
    std::vector<int> column = numbering(network, from, n_columns);
    for (int index : program.rows) rows.push_back(row[index]);
    for (int index : program.columns) columns.push_back(column[index]);
}

Numbers Derivative::pool() const {
    Numbers pool(program.size, 0.0);
    std::ranges::copy(program.constants, pool.begin() + program.constants_offset);
    return pool;
}

void Derivative::evaluate(const CompiledNetwork &network, const double *values, double *pool,
                          bool idle) const {
    network.run_jacobians(program, values, pool, idle);
    std::fill(pool + program.sums_offset, pool + program.size, 0.0);
    run_products(idle ? program.busy_products : program.products, pool);
}

SparseMatrix Derivative::matrix(const double *pool) const {
    std::vector<Eigen::Triplet<double>> entries;
    for (size_t k = 0; k < rows.size(); k++)
        entries.emplace_back(rows[k], columns[k], entry(pool, k));
    SparseMatrix matrix(n_rows, n_columns);
    matrix.setFromTriplets(entries.begin(), entries.end());
    return matrix;
}

} // namespace vsm
