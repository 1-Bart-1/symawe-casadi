#include "compiled_network.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vsm {
namespace {

constexpr int MAX_SLOTS = 512; ///< numbers one kernel may read, or return
/// Numbers from the start of a kernel's inputs to that of its constants, and on to that of its
/// outputs: a third of a page more than they take, so that a number read does not lie where
/// one written does in another page, for which the processor would hold the reading back.
constexpr int APART = MAX_SLOTS * LANES + 168;
constexpr int MIN_RUN = 4;     ///< sums in a row that are taken together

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

/// pool[target] += pool[a] pool[b] for every one of the `products`. A batch of three is taken
/// as one of four whose last product is left out.
void run_products(const Program::Products &products, double *pool) {
    const int *target = products.target.data(), *a = products.a.data(), *b = products.b.data();
    auto each = [&](long count, auto take) {
        for (long i = 0; i < count; i++) take(pool + *target++, pool + *a++, pool + *b++);
    };
    auto kept = [](quad sums, const double *to) {
        sums[BATCH - 1] = to[BATCH - 1];
        return sums;
    };
    for (const Program::Phase &phase : products.phases) {
        each(phase.fours[Program::IN_A_ROW], [](double *to, const double *a, const double *b) {
            store(to, load(to) + load(a) * load(b));
        });
        each(phase.fours[Program::SHARING_B], [](double *to, const double *a, const double *b) {
            store(to, load(to) + load(a) * *b);
        });
        each(phase.fours[Program::INTO_ONE], [](double *to, const double *a, const double *b) {
            quad each = load(a) * load(b);
            *to += (each[0] + each[1]) + (each[2] + each[3]);
        });
        each(phase.threes[Program::IN_A_ROW], [&](double *to, const double *a, const double *b) {
            store(to, kept(load(to) + load(a) * load(b), to));
        });
        each(phase.threes[Program::SHARING_B], [&](double *to, const double *a, const double *b) {
            store(to, kept(load(to) + load(a) * *b, to));
        });
        each(phase.threes[Program::INTO_ONE], [](double *to, const double *a, const double *b) {
            quad each = load(a) * load(b);
            *to += each[0] + each[1] + each[2];
        });
        each(phase.single, [](double *to, const double *a, const double *b) { *to += *a * *b; });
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
    : n_given(n_given), idle_kind(idle_kinds(network)) {
    std::vector<double> base = network.base();
    start.assign(base.begin(), base.end());
    start.push_back(0); // where the lanes left over write to
    for (const Stage &stage : network.stages)
        std::visit([&](const auto &one) { stages.push_back(lay_out(network, one)); }, stage);
}

/// Append the places of number `number` of `columns` of `field` for the instances of `block`.
/// `spare` fills the lanes left over, or, where negative, the last column repeated.
void CompiledNetwork::append_places(KernelStage &stage, std::vector<Places> &places,
                                    const Field &field, int number, const Indices &columns,
                                    int block, int spare) {
    int count = columns.size(), first = block * LANES, used = std::min(LANES, count - first);
    int start = field.at(number, columns[first]);
    bool in_a_row = true, at_one = spare < 0;
    for (int lane = 0; lane < used; lane++) {
        int place = field.at(number, columns[first + lane]);
        in_a_row &= place == start + lane;
        at_one &= place == start;
    }
    bool into_padding = field.order == Order::LANE_ROWS && columns[first] % LANES == 0
                        && columns.back() == field.count - 1;
    if (at_one || (in_a_row && (used == LANES || into_padding))) {
        places.push_back({at_one ? Lanes::AT_ONE : Lanes::IN_A_ROW, start});
        return;
    }
    places.push_back({Lanes::EACH, int(stage.each.size())});
    for (int lane = 0; lane < LANES; lane++)
        stage.each.push_back(lane < used || spare < 0
                                 ? field.at(number, columns[std::min(first + lane, count - 1)])
                                 : spare);
}

CompiledNetwork::KernelStage CompiledNetwork::lay_out(const Network &network,
                                                      const Apply &stage) const {
    const compiled_kernel &kernel = *stage.kernel;
    KernelStage laid_out{&kernel, stage.count, 0, 0, 0, 0, {}, {}, {}, {}, {}, {}, {}, {}, {},
                         {}};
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
        for (const Target &target : stage.outputs[k]) {
            bool plain = std::ranges::all_of(target.weights, [](double w) { return w == 1; });
            for (int i = 0; i < kernel.outputs[k].size; i++) {
                laid_out.slots.push_back(n_outputs + i);
                laid_out.weighted.push_back(plain ? -1 : laid_out.n_weighted++);
            }
        }
    laid_out.n_targets = laid_out.slots.size();
    laid_out.all_targets = range(laid_out.n_targets);
    if (std::max({laid_out.n_inputs, laid_out.n_constants, n_outputs}) > MAX_SLOTS)
        throw std::invalid_argument(std::string("the kernel ") + kernel.name + " is too large");
    for (int block = 0; block < blocks_of(stage.count); block++) {
        auto append_source = [&](std::vector<Places> &places, const Source &source) {
            const Field &field = network.field(source.field);
            for (int i = 0; i < field.size; i++)
                append_places(laid_out, places, field, i, source.columns, block, -1);
        };
        for (const Source &source : stage.inputs) append_source(laid_out.inputs, source);
        for (const Constant &constant : stage.constants)
            if (constant.source) append_source(laid_out.given_places, *constant.source);
        for (const std::vector<Target> &targets : stage.outputs)
            for (const Target &target : targets) {
                const Field &field = network.field(target.field);
                for (int i = 0; i < field.size; i++) {
                    int k = laid_out.targets.size() - block * laid_out.n_targets;
                    append_places(laid_out, laid_out.targets, field, i, target.columns, block,
                                  network.size);
                    for (int lane = 0; lane < LANES && laid_out.weighted[k] >= 0; lane++)
                        laid_out.weights.push_back(
                            target.weights[std::min(block * LANES + lane, stage.count - 1)]);
                }
            }
    }
    return laid_out;
}

CompiledNetwork::CombineStage CompiledNetwork::lay_out(const Network &network,
                                                       const Combine &stage) {
    // a target's sums stay in the order of their sources either way
    Combination by_target = stage.entries;
    std::ranges::stable_sort(by_target, {}, &Entry::target);
    CombineStage by_sources = lay_out(network, stage, stage.entries);
    CombineStage by_targets = lay_out(network, stage, by_target);
    return by_targets.n_in_runs > by_sources.n_in_runs ? by_targets : by_sources;
}

CompiledNetwork::CombineStage CompiledNetwork::lay_out(const Network &network,
                                                       const Combine &stage,
                                                       const Combination &entries) {
    CombineStage laid_out;
    const Field &from = network.fields[stage.source], &to = network.fields[stage.target];
    // in the order the target's numbers lie in, so that those of entries in a row do too
    auto append = [&](int i, const Entry &entry) {
        laid_out.sources.push_back(from.at(i, entry.source));
        laid_out.targets.push_back(to.at(i, entry.target));
        laid_out.weights.push_back(entry.weight);
    };
    if (to.order == Order::LANE_ROWS)
        for (int i = 0; i < to.size; i++)
            for (const Entry &entry : entries) append(i, entry);
    else
        for (const Entry &entry : entries)
            for (int i = 0; i < to.size; i++) append(i, entry);
    if (stage.source == stage.target) return laid_out;
    const std::vector<int> &sources = laid_out.sources, &targets = laid_out.targets;
    int n = targets.size();
    for (int first = 0, end; first < n; first = end) {
        end = first + 1;
        if (end == n) break;
        int step = sources[end] - sources[first], stride = targets[end] - targets[first];
        while (end < n && sources[end] - sources[end - 1] == step
               && targets[end] - targets[end - 1] == stride)
            end++;
        bool into_one = stride == 0 && step == 1;
        if ((!into_one && (stride != 1 || step < 0)) || end - first < MIN_RUN) continue;
        laid_out.runs.push_back({first, end - first, step, into_one});
        laid_out.n_in_runs += end - first;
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

void CompiledNetwork::run(const Pass &pass, double *values) const {
    for (const Pass::Run &run : pass.written)
        if (run.zero)
            std::fill_n(values + run.first, run.count, 0.0);
        else
            std::copy_n(start.data() + run.first, run.count, values + run.first);
    for (size_t k = 0; k < pass.stages.size(); k++)
        if (const auto *kernel = std::get_if<KernelStage>(&stages[pass.stages[k]]))
            run(*kernel, pass.targets[k], values);
        else
            std::visit([&](const auto &stage) { run(stage, values); }, stages[pass.stages[k]]);
}

/// The numbers of a block's lanes at the places `from`.
inline void CompiledNetwork::take(const KernelStage &stage, Places from, const double *values,
                                  double *lane) {
    if (from.lanes == Lanes::IN_A_ROW) {
        std::memcpy(lane, values + from.first, LANES * sizeof(double));
    } else if (from.lanes == Lanes::AT_ONE) {
        std::fill_n(lane, LANES, values[from.first]);
    } else {
        const int *each = stage.each.data() + from.first;
        for (int i = 0; i < LANES; i++) lane[i] = values[each[i]];
    }
}

void CompiledNetwork::gather(const KernelStage &stage, int block, const double *values,
                             double *inputs) {
    const Places *from = stage.inputs.data() + long(block) * stage.n_inputs;
    for (int k = 0; k < stage.n_inputs; k++) take(stage, from[k], values, inputs + k * LANES);
}

const double *CompiledNetwork::constants_of(const KernelStage &stage, int block,
                                            const double *values, double *room) {
    const double *fixed = stage.constants.data() + long(block) * stage.n_constants * LANES;
    int n_given = stage.given_constants.size();
    if (!n_given) return fixed;
    if (n_given < stage.n_constants) std::copy_n(fixed, stage.n_constants * LANES, room);
    const Places *from = stage.given_places.data() + long(block) * n_given;
    for (int k = 0; k < n_given; k++)
        take(stage, from[k], values, room + stage.given_constants[k] * LANES);
    return room;
}

void CompiledNetwork::run(const KernelStage &stage, const Indices &wanted, double *values) {
    alignas(64) double numbers[3 * APART];
    double *in = numbers, *room = numbers + APART, *out = numbers + 2 * APART;
    for (int block = 0; block < blocks_of(stage.count); block++) {
        gather(stage, block, values, in);
        stage.kernel->values(in, constants_of(stage, block, values, room), out);
        const Places *to = stage.targets.data() + long(block) * stage.n_targets;
        const double *weights = stage.weights.data() + long(block) * stage.n_weighted * LANES;
        for (int k : wanted) {
            const double *from = out + stage.slots[k] * LANES;
            bool plain = stage.weighted[k] < 0;
            const double *weight = plain ? nullptr : weights + stage.weighted[k] * LANES;
            if (to[k].lanes == Lanes::IN_A_ROW) {
                double *run = values + to[k].first;
                if (plain) {
                    #pragma omp simd
                    for (int i = 0; i < LANES; i++) run[i] += from[i];
                } else {
                    #pragma omp simd
                    for (int i = 0; i < LANES; i++) run[i] += weight[i] * from[i];
                }
            } else {
                const int *each = stage.each.data() + to[k].first;
                if (plain)
                    for (int i = 0; i < LANES; i++) values[each[i]] += from[i];
                else
                    for (int i = 0; i < LANES; i++) values[each[i]] += weight[i] * from[i];
            }
        }
    }
}

void CompiledNetwork::run(const CombineStage &stage, double *values) {
    const int *sources = stage.sources.data(), *targets = stage.targets.data();
    const double *weights = stage.weights.data();
    auto one_by_one = [&](int first, int end) {
        for (int i = first; i < end; i++) values[targets[i]] += weights[i] * values[sources[i]];
    };
    int done = 0;
    for (const CombineStage::Run &run : stage.runs) {
        one_by_one(done, run.first);
        double *to = values + targets[run.first];
        const double *from = values + sources[run.first], *weight = weights + run.first;
        double one = from[0], sum = 0;
        if (run.into_one) {
            #pragma omp simd reduction(+ : sum)
            for (int k = 0; k < run.count; k++) sum += weight[k] * from[k];
            to[0] += sum;
        } else if (run.step == 0) {
            #pragma omp simd
            for (int k = 0; k < run.count; k++) to[k] += weight[k] * one;
        } else if (run.step == 1) {
            #pragma omp simd
            for (int k = 0; k < run.count; k++) to[k] += weight[k] * from[k];
        } else {
            #pragma omp simd
            for (int k = 0; k < run.count; k++) to[k] += weight[k] * from[long(k) * run.step];
        }
        done = run.first + run.count;
    }
    one_by_one(done, stage.targets.size());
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
                                    Resting resting) const {
    alignas(64) double numbers[2 * APART];
    double *in = numbers, *room = numbers + APART;
    for (size_t k = 0; k < stages.size(); k++) {
        if (program.stage_offsets[k] < 0) continue;
        const auto &stage = std::get<KernelStage>(stages[k]);
        double *out = pool + program.stage_offsets[k];
        if (idle_kind[k] >= 0 && (resting >> idle_kind[k] & 1)) {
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
    Numbers pool(program.size + BATCH, 0.0); // a batch of three reads the number after it
    std::ranges::copy(program.constants, pool.begin() + program.constants_offset);
    return pool;
}

void Derivative::evaluate(const CompiledNetwork &network, const double *values, double *pool,
                          Resting resting) const {
    network.run_jacobians(program, values, pool, resting);
    std::fill(pool + program.sums_offset, pool + program.size, 0.0);
    run_products(program.products[resting], pool);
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
