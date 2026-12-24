#include "elimination.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace vsm {
namespace {

using Place = std::int64_t;
constexpr Place SUMS = Place(1) << 40; ///< sums are numbered from here until the size of the
                                       ///< pool before them is known
constexpr Place ONE = -1;              ///< the constant one, likewise
constexpr Place NO_SUM_YET = INT64_MAX;

/// The derivative of number `row` to number `column` is `weight` times the number at `place`.
struct Derivative {
    int row, column;
    Place place;
    double weight;
};

/// An edge left in the graph; its sum is `owned` where products may be added to it.
struct Edge {
    int row, column;
    Place place;
    bool owned;
    auto key() const { return std::pair(row, column); }
};

struct Product {
    int row, column;
    Place a, b;
    Place target = -1;
    auto key() const { return std::pair(row, column); }
};

/// The products of a program, placed as they are until the pool's layout is known.
struct Planned {
    std::vector<Program::Phase> phases;
    std::vector<Place> target, a, b;
};

/// Whether each stage of `network` is one of its idle ones.
std::vector<char> idle_stages_of(const Network &network) {
    std::vector<char> idle(network.stages.size(), 0);
    for (int k : network.idle_stages) idle[k] = 1;
    return idle;
}

/// The derivatives of a kernel stage, places counted from its own first.
std::vector<Derivative> derivatives_of(const Network &network, const Apply &stage) {
    const compiled_kernel &kernel = *stage.kernel;
    std::vector<std::pair<int, int>> input_of; // (input, number within it) of a stacked one
    for (int k = 0; k < kernel.n_inputs; k++)
        for (int i = 0; i < kernel.inputs[k].size; i++) input_of.emplace_back(k, i);
    std::vector<std::pair<int, int>> output_of;
    for (int k = 0; k < kernel.n_outputs; k++)
        for (int i = 0; i < kernel.outputs[k].size; i++) output_of.emplace_back(k, i);
    std::vector<Derivative> found;
    for (int nonzero = 0; nonzero < kernel.n_nonzeros; nonzero++) {
        auto [output, row] = output_of[kernel.jacobian_row[nonzero]];
        auto [input, column] = input_of[kernel.jacobian_column[nonzero]];
        const Source &source = stage.inputs[input];
        const Field &from = network.field(source.field);
        for (const Target &target : stage.outputs[output]) {
            const Field &to = network.field(target.field);
            for (int i = 0; i < stage.count; i++) {
                Place place = (Place(i / LANES) * kernel.n_nonzeros + nonzero) * LANES + i % LANES;
                found.push_back({to.at(row, target.columns[i]), from.at(column, source.columns[i]),
                                 place, target.weights[i]});
            }
        }
    }
    return found;
}

std::vector<Derivative> derivatives_of(const Network &network, const Combine &stage) {
    const Field &to = network.fields[stage.target], &from = network.fields[stage.source];
    std::vector<Derivative> found;
    for (const Entry &entry : stage.entries)
        for (int i = 0; i < to.size; i++)
            found.push_back({to.at(i, entry.target), from.at(i, entry.source), ONE, entry.weight});
    return found;
}

std::vector<Derivative> derivatives_of(const Network &, const Lookup &) { return {}; }

/// Whether each number of the value vector lies in one of `fields`.
std::vector<char> within(const Network &network, const std::vector<std::string> &fields) {
    std::vector<char> inside(network.size, 0);
    for (const std::string &name : fields) {
        const Field &field = network.field(name);
        std::fill_n(inside.begin() + field.offset, field.extent(), 1);
    }
    return inside;
}

/// The products in the order that takes neighbours in the pool together: the k-th product of
/// each number in a lane, then the k + 1-th.
void sort_by_lanes(std::vector<Product> &products) {
    std::ranges::sort(products, {}, [](const Product &p) {
        return std::tuple(p.a, p.b, p.row, p.column);
    });
    std::vector<std::pair<int, Product>> by_turn;
    by_turn.reserve(products.size());
    int turn = 0;
    for (size_t k = 0; k < products.size(); k++) {
        turn = k && products[k].a == products[k - 1].a ? turn + 1 : 0;
        by_turn.emplace_back(turn, products[k]);
    }
    std::ranges::sort(by_turn, {}, [](const auto &entry) {
        const auto &[turn, p] = entry;
        return std::tuple(p.a / LANES, turn, p.a, p.b, p.row, p.column);
    });
    std::ranges::transform(by_turn, products.begin(), [](const auto &entry) {
        return entry.second;
    });
}

/// The edges left between the numbers of a network, and the program so far.
class Eliminator {
public:
    Eliminator(const Network &network, const std::vector<std::string> &from,
               const std::vector<std::string> &to)
        : network(network), starts(within(network, from)), ends(within(network, to)) {
        std::vector<Product> products;
        for (std::vector<Derivative> &derivatives : relevant_derivatives())
            for (const Derivative &d : derivatives)
                products.push_back(d.place == ONE
                                       ? Product{d.row, d.column, constant(d.weight), ONE}
                                       : Product{d.row, d.column, d.place, constant(d.weight)});
        accumulate(std::move(products));
    }

    /// Eliminate the fields `network.eliminate_first`, then every other between the start and
    /// the end, each time the one that costs the fewest products.
    void eliminate_all() {
        std::vector<int> remaining;
        for (size_t k = 0; k < network.fields.size(); k++)
            if (const Field &field = network.fields[k];
                field.extent() && !starts[field.offset] && !ends[field.offset])
                remaining.push_back(k);
        std::vector<int> first;
        for (const std::string &name : network.eliminate_first)
            first.push_back(network.index_of(name));
        while (!remaining.empty()) {
            auto next = remaining.end();
            for (int k : first)
                if (next == remaining.end()) next = std::ranges::find(remaining, k);
            if (next == remaining.end()) next = cheapest(remaining);
            eliminate(network.fields[*next]);
            remaining.erase(next);
        }
    }

    Program finish() {
        program.constants_offset = n_derivatives;
        program.sums_offset = n_derivatives + program.constants.size();
        program.size = program.sums_offset + n_sums;
        if (program.size > INT32_MAX) throw std::length_error("the model's Jacobian is too large");
        program.products = placed(all);
        program.busy_products = placed(busy);
        for (const Edge &edge : edges) {
            program.rows.push_back(edge.row);
            program.columns.push_back(edge.column);
            program.entries.push_back(final_place(edge.place));
        }
        return std::move(program);
    }

private:
    Program::Products placed(const Planned &planned) const {
        Program::Products products{planned.phases, {}, {}, {}};
        for (auto [from, to] : {std::pair(&planned.target, &products.target),
                                std::pair(&planned.a, &products.a),
                                std::pair(&planned.b, &products.b)})
            for (Place place : *from) to->push_back(final_place(place));
        return products;
    }

    /// The derivatives of each stage on a path from the start to the end, a place in the pool
    /// given to the stages that have any.
    std::vector<std::vector<Derivative>> relevant_derivatives() {
        std::vector<std::vector<Derivative>> stages;
        std::vector<char> reached = starts, leads = ends;
        for (const Stage &stage : network.stages) {
            stages.push_back(std::visit(
                [&](const auto &one) { return derivatives_of(network, one); }, stage));
            std::erase_if(stages.back(), [&](const Derivative &d) {
                return d.weight == 0 || !reached[d.column];
            });
            for (const Derivative &d : stages.back()) reached[d.row] = 1;
        }
        require_still_constants(reached);
        for (size_t k = stages.size(); k-- > 0;) {
            std::erase_if(stages[k], [&](const Derivative &d) { return !leads[d.row]; });
            for (const Derivative &d : stages[k]) {
                if (ends[d.column] || starts[d.row])
                    throw std::invalid_argument("a field to differentiate leads to another");
                leads[d.column] = 1;
            }
        }
        std::vector<char> idle = idle_stages_of(network);
        for (size_t k = 0; k < stages.size(); k++) {
            const auto *apply = std::get_if<Apply>(&network.stages[k]);
            program.stage_offsets.push_back(apply && !stages[k].empty() ? n_derivatives : -1);
            if (program.stage_offsets.back() < 0) continue;
            if (!apply->kernel->jacobian)
                throw std::invalid_argument(std::string("the kernel ") + apply->kernel->name
                                            + " has no derivatives");
            for (Derivative &d : stages[k]) d.place += n_derivatives;
            Place first = n_derivatives;
            n_derivatives += Place(blocks_of(apply->count)) * apply->kernel->n_nonzeros * LANES;
            if (idle[k]) idle_derivatives.emplace_back(first, n_derivatives);
        }
        return stages;
    }

    /// Refuse a constant of a kernel that would change with what is differentiated to.
    void require_still_constants(const std::vector<char> &reached) const {
        for (const Stage &stage : network.stages)
            if (const auto *apply = std::get_if<Apply>(&stage))
                for (const Constant &constant : apply->constants)
                    if (constant.source && reached[network.field(constant.source->field).offset])
                        throw std::invalid_argument("no derivative is taken to "
                                                    + constant.source->field);
    }

    /// Constants are numbered down from ONE until the pool's layout is known.
    Place constant(double value) {
        auto [found, is_new] = constant_numbers.emplace(value, program.constants.size());
        if (is_new) program.constants.push_back(value);
        return ONE - found->second;
    }
    double value_of(Place constant) const { return program.constants[ONE - constant]; }

    /// Whether the number at `place` is zero while the idle stages add nothing: a derivative of
    /// theirs, or a sum of products that each have such a number.
    bool rests(Place place) const {
        if (place >= SUMS) return !is_busy[place - SUMS];
        return std::ranges::any_of(idle_derivatives, [&](const auto &range) {
            return place >= range.first && place < range.second;
        });
    }

    Place final_place(Place place) const {
        if (place < 0) return program.constants_offset + (ONE - place);
        return place >= SUMS ? program.sums_offset + (place - SUMS) : place;
    }

    std::vector<int>::iterator cheapest(std::vector<int> &remaining) const {
        std::vector<int> entering(network.size), leaving(network.size);
        for (const Edge &edge : edges) entering[edge.row]++, leaving[edge.column]++;
        return std::ranges::min_element(remaining, {}, [&](int k) {
            const Field &field = network.fields[k];
            Place products = 0;
            for (int i = field.offset; i < field.offset + field.extent(); i++)
                products += Place(entering[i]) * leaving[i];
            return products;
        });
    }

    void eliminate(const Field &field) {
        std::vector<Edge> kept, leaving, entering; // `entering` stays sorted by row
        for (const Edge &edge : edges)
            (field.holds(edge.column) ? leaving : field.holds(edge.row) ? entering : kept)
                .push_back(edge);
        edges = std::move(kept);
        std::vector<int> first(field.extent() + 1, 0);
        for (const Edge &edge : entering) first[edge.row - field.offset + 1]++;
        for (int i = 0; i < field.extent(); i++) first[i + 1] += first[i];
        std::vector<Product> products;
        for (const Edge &out : leaving) {
            int through = out.column - field.offset;
            for (int k = first[through]; k < first[through + 1]; k++)
                products.push_back({out.row, entering[k].column, out.place, entering[k].place});
        }
        accumulate(std::move(products));
    }

    /// Add `products` to the edges they belong to, sorted by key as the edges stay.
    void accumulate(std::vector<Product> products) {
        std::ranges::sort(products, {}, &Product::key);
        std::vector<Edge> merged;
        std::vector<Product> summed;
        merged.reserve(edges.size() + products.size());
        auto edge = edges.begin();
        for (auto start = products.begin(); start != products.end();) {
            auto end = start;
            while (end != products.end() && end->key() == start->key()) ++end;
            while (edge != edges.end() && edge->key() < start->key()) merged.push_back(*edge++);
            bool exists = edge != edges.end() && edge->key() == start->key();
            Edge into = exists ? *edge++ : Edge{start->row, start->column, 0, false};
            if (!exists && end - start == 1 && is_single_number(*start, into.place)) {
                merged.push_back(into);
            } else {
                size_t first = summed.size();
                summed.insert(summed.end(), start, end);
                if (exists && !into.owned)
                    summed.push_back({into.row, into.column, into.place, ONE});
                if (!into.owned) into = {into.row, into.column, NO_SUM_YET, true};
                for (size_t k = first; k < summed.size(); k++) {
                    if (summed[k].a == ONE) std::swap(summed[k].a, summed[k].b);
                    summed[k].target = into.place == NO_SUM_YET ? Place(merged.size()) - SUMS
                                                                : into.place;
                }
                merged.push_back(into);
            }
            start = end;
        }
        merged.insert(merged.end(), edge, edges.end());
        edges = std::move(merged);
        sort_by_lanes(summed);
        for (Product &product : summed) {
            if (product.target >= 0) continue; // else edge `target + SUMS` awaits its sum
            Edge &into = edges[product.target + SUMS];
            if (into.place == NO_SUM_YET) into.place = SUMS + n_sums++;
            product.target = into.place;
        }
        is_busy.resize(n_sums, 0);
        std::vector<Product> left;
        for (const Product &product : summed)
            if (!rests(product.a) && !rests(product.b)) left.push_back(product);
        for (const Product &product : left) is_busy[product.target - SUMS] = 1;
        add_phase(summed, all);
        add_phase(left, busy);
    }

    /// Whether the product needs no sum of its own, being a number of the pool or a constant,
    /// whose `place` it then gives.
    bool is_single_number(const Product &product, Place &place) {
        if (product.a == ONE || product.b == ONE)
            place = product.a == ONE ? product.b : product.a;
        else if (product.a < 0 && product.b < 0)
            place = constant(value_of(product.a) * value_of(product.b));
        else
            return false;
        return true;
    }

    /// Group the products into batches and add them to those `planned`.
    static void add_phase(const std::vector<Product> &products, Planned &planned) {
        enum Kind { SINGLE, IN_A_ROW, SHARING_B, SHARING_A };
        auto step = [&](size_t k) {
            if (k + 1 >= products.size()) return SINGLE;
            const Product &one = products[k], &next = products[k + 1];
            // constants are numbered downwards here but upwards in the pool
            auto distance = [](Place from, Place to) { return from < 0 ? from - to : to - from; };
            std::array steps{next.target - one.target, distance(one.a, next.a),
                             distance(one.b, next.b)};
            if (steps == std::array<Place, 3>{1, 1, 1}) return IN_A_ROW;
            if (steps == std::array<Place, 3>{1, 1, 0}) return SHARING_B;
            if (steps == std::array<Place, 3>{1, 0, 1}) return SHARING_A;
            return SINGLE;
        };
        std::vector<Product> in_a_row, sharing, single;
        for (size_t start = 0; start < products.size();) {
            Kind kind = step(start);
            size_t end = start + 1;
            while (kind != SINGLE && step(end - 1) == kind) end++;
            for (; kind != SINGLE && start + BATCH <= end; start += BATCH) {
                Product lead = products[start];
                if (kind == SHARING_A) std::swap(lead.a, lead.b);
                (kind == IN_A_ROW ? in_a_row : sharing).push_back(lead);
            }
            single.insert(single.end(), products.begin() + start, products.begin() + end);
            start = end;
        }
        planned.phases.push_back(
            {long(in_a_row.size()), long(sharing.size()), long(single.size())});
        for (const auto *group : {&in_a_row, &sharing, &single})
            for (const Product &product : *group) {
                planned.target.push_back(product.target);
                planned.a.push_back(product.a);
                planned.b.push_back(product.b);
            }
    }

    const Network &network;
    std::vector<char> starts, ends;
    std::vector<Edge> edges; ///< sorted by key
    std::unordered_map<double, int> constant_numbers = {{1.0, 0}};
    Planned all, busy; ///< every product, and those left while the idle stages add nothing
    std::vector<std::pair<Place, Place>> idle_derivatives; ///< of each idle stage, first and end
    std::vector<char> is_busy; ///< each sum, by a product that is left then
    Place n_derivatives = 0, n_sums = 0;
    Program program = [] {
        Program empty;
        empty.constants = {1.0};
        return empty;
    }();
};

} // namespace

Program differentiate(const Network &network, const std::vector<std::string> &from,
                      const std::vector<std::string> &to) {
    Eliminator eliminator(network, from, to);
    eliminator.eliminate_all();
    return eliminator.finish();
}

Indices stages_leading_to(const Network &network, const std::vector<std::string> &to,
                          bool idle) {
    std::vector<char> needed(network.fields.size(), 0), left_out(network.stages.size(), 0);
    for (const std::string &name : to) needed[network.index_of(name)] = 1;
    if (idle) left_out = idle_stages_of(network);
    Indices leading;
    for (int k = network.stages.size(); k-- > 0;) {
        if (left_out[k]) continue;
        bool writes = false;
        Indices reads;
        if (const auto *apply = std::get_if<Apply>(&network.stages[k])) {
            for (const auto &targets : apply->outputs)
                for (const Target &target : targets)
                    writes |= needed[network.index_of(target.field)];
            for (const Source &source : apply->inputs)
                reads.push_back(network.index_of(source.field));
        } else if (const auto *combine = std::get_if<Combine>(&network.stages[k])) {
            writes = needed[combine->target];
            reads = {combine->source};
        } else {
            const auto &lookup = std::get<Lookup>(network.stages[k]);
            writes = needed[lookup.target];
            reads = lookup.sources;
        }
        if (!writes) continue;
        leading.push_back(k);
        for (int field : reads) needed[field] = 1;
    }
    std::ranges::reverse(leading);
    return leading;
}

std::vector<char> numbers_read(const Network &network) {
    std::vector<char> read(network.size, 0);
    auto mark = [&](const Field &field, int column) {
        for (int number = 0; number < field.size; number++) read[field.at(number, column)] = 1;
    };
    auto mark_source = [&](const Source &source) {
        for (int column : source.columns) mark(network.field(source.field), column);
    };
    for (const Stage &stage : network.stages)
        if (const auto *apply = std::get_if<Apply>(&stage)) {
            for (const Source &source : apply->inputs) mark_source(source);
            for (const Constant &constant : apply->constants)
                if (constant.source) mark_source(*constant.source);
        } else if (const auto *combine = std::get_if<Combine>(&stage)) {
            for (const Entry &entry : combine->entries)
                mark(network.fields[combine->source], entry.source);
        } else {
            for (int source : std::get<Lookup>(stage).sources)
                for (int column = 0; column < network.fields[source].count; column++)
                    mark(network.fields[source], column);
        }
    return read;
}

} // namespace vsm
