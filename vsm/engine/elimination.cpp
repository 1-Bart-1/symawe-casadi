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
/// Whether a number is zero under each set of kinds of idle stages that add nothing, a bit for
/// each set.
using Zeros = std::uint8_t;
static_assert(1 << MAX_IDLE_KINDS <= 8 * sizeof(Zeros));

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

/// A product of an edge that leaves the number `via` and one that enters it, or of a
/// derivative and its weight, with no number between.
struct Product {
    int row, column;
    Place a, b;
    Place target = -1;
    int via = -1;
    auto key() const { return std::pair(row, column); }
};

/// The products of a program, placed as they are until the pool's layout is known.
struct Planned {
    std::vector<Program::Phase> phases;
    std::vector<Place> target, a, b;
};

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

/// Where constants lie among the other numbers of the pool, in its order.
Place in_pool_order(Place place) { return place < 0 ? ONE - place - SUMS : place; }

/// The products in one of the orders that may leave neighbours in the pool together: that of
/// the lanes, or by two of the row, the column and the number between them, then by the factor
/// that runs.
constexpr int N_ORDERS = 6;
void sort_products(std::vector<Product> &products, int order) {
    if (order == 0) return sort_by_lanes(products);
    std::ranges::sort(products, {}, [order](const Product &p) -> std::array<Place, 5> {
        Place a = in_pool_order(p.a), b = in_pool_order(p.b);
        switch (order) {
        case 1: return {p.row, p.via, b, a, p.column};
        case 2: return {p.column, p.via, a, b, p.row};
        case 3: return {p.via, p.row, b, a, p.column};
        case 4: return {p.via, p.column, a, b, p.row};
        default: return {p.row, p.column, p.via, a, b};
        }
    });
}

/// Give the sums that `products` await, each named by its edge, the places after `next` in
/// the order they come, and note them in `places`.
void place_sums(std::vector<Product> &products, std::vector<Place> &places, Place &next) {
    for (Product &product : products) {
        if (product.target >= 0) continue;
        Place &place = places[product.target + SUMS];
        if (place == NO_SUM_YET) place = SUMS + next++;
        product.target = place;
    }
}

/// The batches of products in the order they are taken: of each kind those of `BATCH`, then
/// those of three, then the single ones.
struct Batches {
    std::array<std::vector<Product>, Program::N_KINDS> fours, threes;
    std::vector<Product> single;

    explicit Batches(const std::vector<Product> &products) {
        // constants are numbered downwards here but upwards in the pool
        auto distance = [](Place from, Place to) { return from < 0 ? from - to : to - from; };
        enum { NONE = Program::N_KINDS, SHARING_A };
        auto step = [&](size_t k) -> int {
            if (k + 1 >= products.size()) return NONE;
            const Product &one = products[k], &next = products[k + 1];
            std::array steps{next.target - one.target, distance(one.a, next.a),
                             distance(one.b, next.b)};
            if (steps == std::array<Place, 3>{1, 1, 1}) return Program::IN_A_ROW;
            if (steps == std::array<Place, 3>{1, 1, 0}) return Program::SHARING_B;
            if (steps == std::array<Place, 3>{1, 0, 1}) return SHARING_A;
            if (steps == std::array<Place, 3>{0, 1, 1}) return Program::INTO_ONE;
            return NONE;
        };
        for (size_t start = 0; start < products.size();) {
            int kind = step(start);
            size_t end = start + 1;
            while (kind != NONE && step(end - 1) == kind) end++;
            for (int size : {BATCH, 3})
                for (; kind != NONE && start + size <= end; start += size) {
                    Product lead = products[start];
                    if (kind == SHARING_A) std::swap(lead.a, lead.b);
                    int of = kind == SHARING_A ? Program::SHARING_B : kind;
                    (size == BATCH ? fours : threes)[of].push_back(lead);
                }
            single.insert(single.end(), products.begin() + start, products.begin() + end);
            start = end;
        }
    }

    long n_single() const { return single.size(); }
};

/// The edges left between the numbers of a network, and the program so far.
class Eliminator {
public:
    Eliminator(const Network &network, const std::vector<std::string> &from,
               const std::vector<std::string> &to)
        : network(network), starts(within(network, from)), ends(within(network, to)),
          planned(1 << network.idle_stages.size()) {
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
        for (const Planned &products : planned) program.products.push_back(placed(products));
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
        std::vector<int> idle = idle_kinds(network);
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
            if (idle[k] >= 0) idle_derivatives.push_back({first, n_derivatives, idle[k]});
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

    /// When the number at `place` is zero: a derivative of an idle stage, or a sum of products
    /// that each have such a number.
    Zeros zero_under(Place place) const {
        if (place >= SUMS) return zero_sums[place - SUMS];
        for (const IdleDerivatives &idle : idle_derivatives)
            if (place >= idle.first && place < idle.end) {
                Zeros zeros = 0;
                for (size_t resting = 0; resting < planned.size(); resting++)
                    zeros |= (resting >> idle.kind & 1) << resting;
                return zeros;
            }
        return 0;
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
                products.push_back(
                    {out.row, entering[k].column, out.place, entering[k].place, -1, out.column});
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
        int best = 0;
        for (long least = -1, order = 0; order < N_ORDERS; order++) {
            std::vector<Product> trial = summed;
            std::vector<Place> places(edges.size(), NO_SUM_YET);
            Place next = n_sums;
            sort_products(trial, order);
            place_sums(trial, places, next);
            if (long single = Batches(trial).n_single(); least < 0 || single < least)
                least = single, best = order;
        }
        std::vector<Place> places(edges.size(), NO_SUM_YET);
        sort_products(summed, best);
        place_sums(summed, places, n_sums);
        for (size_t k = 0; k < edges.size(); k++)
            if (places[k] != NO_SUM_YET) edges[k].place = places[k];
        zero_sums.resize(n_sums, ~Zeros(0));
        auto zero_under_of = [&](const Product &product) {
            return Zeros(zero_under(product.a) | zero_under(product.b));
        };
        for (const Product &product : summed)
            zero_sums[product.target - SUMS] &= zero_under_of(product);
        for (size_t resting = 0; resting < planned.size(); resting++) {
            std::vector<Product> left;
            for (const Product &product : summed)
                if (!(zero_under_of(product) >> resting & 1)) left.push_back(product);
            add_phase(left, planned[resting]);
        }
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
        Batches batches(products);
        Program::Phase phase{{}, {}, batches.n_single()};
        std::vector<const std::vector<Product> *> groups;
        for (int kind = 0; kind < Program::N_KINDS; kind++) {
            phase.fours[kind] = batches.fours[kind].size();
            groups.push_back(&batches.fours[kind]);
        }
        for (int kind = 0; kind < Program::N_KINDS; kind++) {
            phase.threes[kind] = batches.threes[kind].size();
            groups.push_back(&batches.threes[kind]);
        }
        groups.push_back(&batches.single);
        planned.phases.push_back(phase);
        for (const auto *group : groups)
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
    struct IdleDerivatives {
        Place first, end;
        int kind;
    };
    std::vector<Planned> planned; ///< the products left under each set of resting kinds
    std::vector<IdleDerivatives> idle_derivatives; ///< of each idle stage
    std::vector<Zeros> zero_sums; ///< when each sum is zero
    Place n_derivatives = 0, n_sums = 0;
    Program program = [] {
        Program empty;
        empty.constants = {1.0};
        return empty;
    }();
};

} // namespace

long Program::Products::count() const {
    long count = 0;
    for (const Phase &phase : phases) {
        count += phase.single;
        for (int kind = 0; kind < N_KINDS; kind++)
            count += BATCH * phase.fours[kind] + 3 * phase.threes[kind];
    }
    return count;
}

Program differentiate(const Network &network, const std::vector<std::string> &from,
                      const std::vector<std::string> &to) {
    Eliminator eliminator(network, from, to);
    eliminator.eliminate_all();
    return eliminator.finish();
}

namespace {

/// The stages that the fields `to` depend on, and whether each field is one of these or leads
/// to them, `needed`.
Indices stages_leading_to(const Network &network, const std::vector<std::string> &to,
                          Resting resting, std::vector<char> &needed) {
    needed.assign(network.fields.size(), 0);
    for (const std::string &name : to) needed[network.index_of(name)] = 1;
    std::vector<int> idle = idle_kinds(network);
    Indices leading;
    for (int k = network.stages.size(); k-- > 0;) {
        if (idle[k] >= 0 && (resting >> idle[k] & 1)) continue;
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

} // namespace

Indices stages_leading_to(const Network &network, const std::vector<std::string> &to,
                          Resting resting) {
    std::vector<char> needed;
    return stages_leading_to(network, to, resting, needed);
}

Pass pass_to(const Network &network, const std::vector<std::string> &to, Resting resting) {
    std::vector<char> needed, written(network.fields.size(), 0);
    Pass pass{stages_leading_to(network, to, resting, needed), {}, {}};
    for (int k : pass.stages) {
        pass.targets.emplace_back();
        if (const auto *apply = std::get_if<Apply>(&network.stages[k])) {
            int slot = 0;
            for (const auto &targets : apply->outputs)
                for (const Target &target : targets) {
                    int field = network.index_of(target.field);
                    for (int i = 0; i < network.fields[field].size; i++, slot++)
                        if (needed[field]) pass.targets.back().push_back(slot);
                    written[field] |= needed[field];
                }
        } else if (const auto *combine = std::get_if<Combine>(&network.stages[k])) {
            written[combine->target] = 1;
        } else {
            written[std::get<Lookup>(network.stages[k]).target] = 1;
        }
    }
    // what a resting stage added before it came to rest
    for (size_t kind = 0; kind < network.idle_stages.size(); kind++)
        for (int k : network.idle_stages[kind])
            if (const auto *apply = std::get_if<Apply>(&network.stages[k]); resting >> kind & 1)
                for (const auto &targets : apply->outputs)
                    for (const Target &target : targets)
                        if (int field = network.index_of(target.field); needed[field])
                            written[field] = 1;
    // fields that follow each other lie in a row, but for the space left to fill a lane
    for (size_t k = 0; k < network.fields.size(); k++) {
        const Field &field = network.fields[k];
        if (!written[k] || !field.extent()) continue;
        bool zero = field.base.isZero(0);
        int end = field.offset + field.extent();
        if (k && written[k - 1] && !pass.written.empty() && pass.written.back().zero == zero)
            pass.written.back().count = end - pass.written.back().first;
        else
            pass.written.push_back({field.offset, field.extent(), zero});
    }
    pass.written.push_back({network.size, 1, true}); // where the lanes left over write to
    return pass;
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
