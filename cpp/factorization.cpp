#include "factorization.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include "simd.hpp"

namespace symawe {
namespace {

constexpr int MAX_NODE_WIDTH = 16;

inline int stride_of(int width) { return width == 3 ? 4 : width; }

/// c -= a b for blocks a (rows x inner) and b (inner x columns).
inline void subtract_product(int rows, int inner, int columns, const double *__restrict a,
                             const double *__restrict b, double *__restrict c) {
    int across = stride_of(inner), along = stride_of(columns);
    if (along == 4) {
        for (int i = 0; i < rows; i++, a += across) {
            quad sum = load(c + 4 * i);
            if (inner == 3)
                sum -= a[0] * load(b) + a[1] * load(b + 4) + a[2] * load(b + 8);
            else
                for (int k = 0; k < inner; k++) sum -= a[k] * load(b + 4 * k);
            store(c + 4 * i, sum);
        }
        return;
    }
    for (int i = 0; i < rows; i++)
        for (int k = 0; k < inner; k++)
            for (int j = 0; j < columns; j++)
                c[i * along + j] -= a[i * across + k] * b[k * along + j];
}

/// y -= a x for a block a (rows x columns).
inline void subtract_applied(int rows, int columns, const double *__restrict a,
                             const double *__restrict x, double *__restrict y) {
    if (columns == 3) {
        for (int i = 0; i < rows; i++, a += 4) y[i] -= a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
        return;
    }
    for (int i = 0; i < rows; i++, a += stride_of(columns))
        for (int k = 0; k < columns; k++) y[i] -= a[k] * x[k];
}

/// Invert the `n` x `n` block `a` in place by Gauss-Jordan with row pivoting.
void invert_by_elimination(int n, double *a) {
    int along = stride_of(n);
    int swapped[MAX_NODE_WIDTH];
    for (int k = 0; k < n; k++) {
        int pivot = k;
        for (int i = k + 1; i < n; i++)
            if (std::fabs(a[i * along + k]) > std::fabs(a[pivot * along + k])) pivot = i;
        swapped[k] = pivot;
        if (pivot != k) std::swap_ranges(a + k * along, a + k * along + n, a + pivot * along);
        double scale = 1 / a[k * along + k];
        a[k * along + k] = 1;
        for (int j = 0; j < n; j++) a[k * along + j] *= scale;
        for (int i = 0; i < n; i++) {
            if (i == k) continue;
            double factor = a[i * along + k];
            a[i * along + k] = 0;
            for (int j = 0; j < n; j++) a[i * along + j] -= factor * a[k * along + j];
        }
    }
    for (int k = n - 1; k >= 0; k--)
        for (int i = 0; i < n; i++) std::swap(a[i * along + k], a[i * along + swapped[k]]);
}

/// Invert the `n` x `n` block `a` in place, a 3 x 3 one by its cofactors.
inline void invert(int n, double *a) {
    if (n == 1) {
        a[0] = 1 / a[0];
        return;
    }
    if (n != 3) {
        invert_by_elimination(n, a);
        return;
    }
    double x0 = a[5] * a[10] - a[6] * a[9], x1 = a[6] * a[8] - a[4] * a[10],
           x2 = a[4] * a[9] - a[5] * a[8];
    double scale = 1 / (a[0] * x0 + a[1] * x1 + a[2] * x2);
    double inverse[12] = {
        x0, a[2] * a[9] - a[1] * a[10], a[1] * a[6] - a[2] * a[5], 0,
        x1, a[0] * a[10] - a[2] * a[8], a[2] * a[4] - a[0] * a[6], 0,
        x2, a[1] * a[8] - a[0] * a[9],  a[0] * a[5] - a[1] * a[4], 0};
    for (int i = 0; i < 12; i++) a[i] = scale * inverse[i];
}

/// The nodes coupled to each node by its column (`below`) and by its row (`right`).
struct Graph {
    std::vector<std::set<int>> below, right;
};

/// The nodes in the order to eliminate them, which fills in `graph`.
Indices elimination_order(const Indices &widths, Graph &graph) {
    auto &[below, right] = graph;
    auto cost = [&](int k) {
        long rows = 0, columns = 0;
        for (int i : below[k]) rows += widths[i];
        for (int j : right[k]) columns += widths[j];
        return widths[k] * rows * columns;
    };
    using Candidate = std::pair<long, int>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    for (size_t k = 0; k < widths.size(); k++) queue.emplace(cost(k), k);
    std::vector<char> done(widths.size(), 0);
    Indices order;
    while (!queue.empty()) {
        auto [expected, k] = queue.top();
        queue.pop();
        if (done[k]) continue;
        if (long now = cost(k); now > expected) {
            queue.emplace(now, k);
            continue;
        }
        done[k] = 1;
        order.push_back(k);
        for (int i : below[k]) {
            right[i].erase(k);
            right[i].insert(right[k].begin(), right[k].end());
            right[i].erase(i);
        }
        for (int j : right[k]) {
            below[j].erase(k);
            below[j].insert(below[k].begin(), below[k].end());
            below[j].erase(j);
        }
        std::set<int> neighbours = below[k];
        neighbours.insert(right[k].begin(), right[k].end());
        for (int i : neighbours) queue.emplace(cost(i), i);
    }
    return order;
}

} // namespace

BlockLU::BlockLU(const Indices &widths, const Indices &rows, const Indices &columns) {
    int n = widths.size();
    Indices starts(n), node, within;
    for (int k = 0; k < n; k++) {
        if (widths[k] > MAX_NODE_WIDTH) throw std::invalid_argument("a node is too wide");
        starts[k] = node.size();
        for (int i = 0; i < widths[k]; i++) node.push_back(k), within.push_back(i);
    }
    Graph graph{std::vector<std::set<int>>(n), std::vector<std::set<int>>(n)};
    for (size_t e = 0; e < rows.size(); e++) {
        int i = node[rows[e]], j = node[columns[e]];
        if (i != j) graph.below[j].insert(i), graph.right[i].insert(j);
    }
    Indices order = elimination_order(widths, graph), position(n);
    for (int k = 0; k < n; k++) position[order[k]] = k;
    auto in_order = [&](const std::set<int> &nodes) {
        Indices sorted(nodes.begin(), nodes.end());
        std::ranges::sort(sorted, {}, [&](int k) { return position[k]; });
        return sorted;
    };

    std::unordered_map<long, long> blocks;
    auto key = [n](long i, long j) { return i * n + j; };
    auto place = [&](int i, int j) {
        long block = size;
        blocks[key(i, j)] = block;
        size += widths[i] * stride_of(widths[j]);
        return block;
    };
    std::vector<Indices> all_below, all_right;
    for (int k : order) {
        start.push_back(starts[k]);
        width.push_back(widths[k]);
        all_below.push_back(in_order(graph.below[k]));
        all_right.push_back(in_order(graph.right[k]));
        diagonal.push_back(place(k, k));
        for (int i : all_below.back()) {
            below_node.push_back(position[i]);
            below_block.push_back(place(i, k));
        }
        for (int j : all_right.back()) {
            right_node.push_back(position[j]);
            right_block.push_back(place(k, j));
        }
        below_pointer.push_back(below_node.size());
        right_pointer.push_back(right_node.size());
    }
    for (int k = 0; k < n; k++) {
        for (int i : all_below[k])
            for (int j : all_right[k]) update_block.push_back(blocks.at(key(i, j)));
        update_pointer.push_back(update_block.size());
    }
    auto slot = [&](int row, int column) {
        int i = node[row], j = node[column];
        return blocks.at(key(i, j)) + within[row] * stride_of(widths[j]) + within[column];
    };
    for (size_t e = 0; e < rows.size(); e++) slots.push_back(slot(rows[e], columns[e]));
    for (size_t i = 0; i < node.size(); i++) diagonal_slots.push_back(slot(i, i));
}

void BlockLU::factor(double *f) const {
    for (size_t k = 0; k < width.size(); k++) {
        const long *update = update_block.data() + update_pointer[k];
        double *pivot = f + diagonal[k];
        invert(width[k], pivot);
        for (int i = below_pointer[k]; i < below_pointer[k + 1]; i++) {
            int rows = width[below_node[i]], numbers = rows * stride_of(width[k]);
            double *block = f + below_block[i], scaled[MAX_NODE_WIDTH * MAX_NODE_WIDTH];
            std::fill_n(scaled, numbers, 0.0);
            subtract_product(rows, width[k], width[k], block, pivot, scaled);
            for (int j = 0; j < numbers; j++) block[j] = -scaled[j];
            for (int j = right_pointer[k]; j < right_pointer[k + 1]; j++)
                subtract_product(rows, width[k], width[right_node[j]], block, f + right_block[j],
                                 f + *update++);
        }
    }
}

void BlockLU::solve(const double *f, double *x) const {
    int n = width.size();
    for (int k = 0; k < n; k++)
        for (int i = below_pointer[k]; i < below_pointer[k + 1]; i++) {
            int node = below_node[i];
            subtract_applied(width[node], width[k], f + below_block[i], x + start[k],
                             x + start[node]);
        }
    for (int k = n - 1; k >= 0; k--) {
        double *own = x + start[k], found[MAX_NODE_WIDTH] = {};
        for (int j = right_pointer[k]; j < right_pointer[k + 1]; j++) {
            int node = right_node[j];
            subtract_applied(width[k], width[node], f + right_block[j], x + start[node], own);
        }
        subtract_applied(width[k], width[k], f + diagonal[k], own, found);
        for (int i = 0; i < width[k]; i++) own[i] = -found[i];
    }
}

} // namespace symawe
