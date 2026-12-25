/// A model as data: named fields of numbers and the stages that fill them in.
///
/// A field holds one column per point, segment, panel or whatever it belongs to. A stage adds
/// to fields from fields before it: a kernel evaluated over many instances, a constant matrix
/// combining columns, or a table looked up. The driver evaluates the description and
/// `differentiate` plans its derivatives, so the wiring of a model is written once.
#pragma once

#include <Eigen/Core>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "compiled_kernel.h"

namespace vsm {

using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using Indices = std::vector<int>;

constexpr int LANES = KERNEL_LANES;

inline int blocks_of(int count) { return (count + LANES - 1) / LANES; }

/// 0, 1, ... `count` - 1, each plus `first`.
Indices range(int count, int first = 0);

/// The values of `values` at `indices`.
template <typename Value>
std::vector<Value> pick(const std::vector<Value> &values, const Indices &indices) {
    std::vector<Value> picked;
    picked.reserve(indices.size());
    for (int index : indices) picked.push_back(values[index]);
    return picked;
}

/// Whether a field's numbers lie column after column, or number after number, each in a whole
/// number of lanes.
enum class Order { COLUMNS, LANE_ROWS };

/// `count` columns of `size` numbers, starting at `offset` in the flat value vector, at a cache
/// line where they lie in lanes.
struct Field {
    std::string name;
    int size, count, offset;
    MatrixXd base; ///< what the stages add to, (size, count)
    Order order;

    int at(int number, int column) const {
        return order == Order::LANE_ROWS ? offset + number * blocks_of(count) * LANES + column
                                         : offset + size * column + number;
    }
    /// Numbers the field takes in the value vector.
    int extent() const {
        return size * (order == Order::LANE_ROWS ? blocks_of(count) * LANES : count);
    }
    bool holds(int place) const { return place >= offset && place < offset + extent(); }
    MatrixXd read(const double *values) const;
    void write(const MatrixXd &columns, double *values) const;
};

/// The columns of a field each instance of a kernel reads: its own where none are given.
struct Source {
    Source(const char *field) : field(field) {}
    Source(const std::string &field, Indices columns) : field(field), columns(std::move(columns)) {}
    std::string field;
    Indices columns;
};

/// The columns of a field each instance of a kernel adds to, times a weight.
struct Target {
    Target(const char *field) : field(field) {}
    Target(const std::string &field, Indices columns, double weight = 1)
        : field(field), columns(std::move(columns)), weights{weight} {}
    Target(const std::string &field, Indices columns, std::vector<double> weights)
        : field(field), columns(std::move(columns)), weights(std::move(weights)) {}
    std::string field;
    Indices columns;
    std::vector<double> weights = {1}; ///< one for all or one per instance
};

/// A constant of a kernel: a column for all instances, or one each, or the columns of a given
/// field, that no derivative is taken to.
struct Constant {
    Constant(double value) : columns(MatrixXd::Constant(1, 1, value)) {}
    Constant(const std::vector<double> &per_instance)
        : columns(Eigen::Map<const Eigen::RowVectorXd>(per_instance.data(), per_instance.size())) {}
    template <typename Derived>
    Constant(const Eigen::MatrixBase<Derived> &columns) : columns(columns) {}
    Constant(const Source &source) : source(source) {}
    MatrixXd columns;
    std::optional<Source> source;
};

/// A sparse matrix that combines columns: column `target` gets `weight` times column `source`.
struct Entry {
    int source, target;
    double weight;
};
using Combination = std::vector<Entry>;

/// Tables over one variable, linear between the values of `grid` and beyond its ends:
/// `values[k]` holds table k of every column, (columns, grid values). With a `second_grid` they
/// are over two variables, and hold the values of the whole `grid` for each of its own in turn.
struct Tables {
    std::vector<double> grid;
    std::vector<MatrixXd> values;
    std::vector<double> second_grid = {};
};

/// A kernel over `count` instances.
struct Apply {
    const compiled_kernel *kernel;
    int count;
    std::vector<Source> inputs; ///< in the order of the kernel's
    std::vector<Constant> constants; ///< likewise, a column per instance
    std::vector<std::vector<Target>> outputs;
};

struct Combine {
    int target, source; ///< fields
    Combination entries;
};

/// Each column of `target` += the intercept and slope, table by table, of the lines its
/// tables follow at its number in the first of `sources`. What reads the lines evaluates them,
/// so between grid values they are constant. Tables over two variables, u and v, give four
/// numbers each, those of 1, u, v and u v.
struct Lookup {
    int target;      ///< field
    Indices sources; ///< fields, one per variable
    Tables tables;
};

using Stage = std::variant<Apply, Combine, Lookup>;

/// Fields by name and the stages that fill them, in the order they run.
///
/// A network the driver steps in time begins with its state's fields `x.*`, its parameters'
/// `p.*` and the state's rates `d.*` in the order of `x.*`, each added in columns.
class Network {
public:
    void add_field(const std::string &name, int size, int count, const MatrixXd &base = {},
                   Order order = Order::LANE_ROWS);

    /// Evaluate `kernel` over `count` instances. Every input and constant must be given;
    /// outputs that go nowhere may be left out.
    void apply(const compiled_kernel &kernel, int count,
               const std::map<std::string, Source> &inputs,
               const std::map<std::string, Constant> &constants,
               const std::map<std::string, std::vector<Target>> &outputs);

    /// Add the combined columns of `source` to `target`; entries with the same ends are summed.
    void combine(const std::string &target, const std::string &source,
                 const Combination &entries);

    /// Add column k of `source`, times `weight`, to column `columns[k]` of `target`.
    void copy(const std::string &target, const Indices &columns, const std::string &source,
              double weight = 1);

    void look_up(const std::string &target, const std::vector<std::string> &sources,
                 Tables tables);

    /// Say of the stages added since there were `first` that they are idle at times, together
    /// with the others of their `kind`: they then add nothing, and an evaluation that is told
    /// so leaves them out.
    void idle_since(size_t first, int kind);

    const Field &field(const std::string &name) const { return fields[index_of(name)]; }
    int index_of(const std::string &name) const;
    /// The fields whose names start with `prefix`, in order, and those names.
    std::vector<const Field *> fields_of(const std::string &prefix) const;
    std::vector<std::string> names_of(const std::string &prefix) const;
    /// The value vector before any stage has added to it.
    std::vector<double> base() const;

    std::vector<Field> fields;
    std::vector<Stage> stages;
    std::vector<Indices> idle_stages; ///< of each kind, those that add nothing at times
    int size = 0;
    /// fields in the order the derivatives' chain rule should go through them, before others
    std::vector<std::string> eliminate_first;

private:
    std::map<std::string, int> by_name;
};

/// The kinds of idle stages that add nothing, a bit each.
using Resting = unsigned;
constexpr int MAX_IDLE_KINDS = 3;

/// The kind of idle stages each stage of `network` belongs to, -1 for none.
std::vector<int> idle_kinds(const Network &network);

/// The outputs of `kernel` stacked, (numbers, instances), at the columns of its stacked
/// `inputs`, after whose rows come those of its constants.
MatrixXd evaluate(const compiled_kernel &kernel, const std::vector<MatrixXd> &inputs);

/// Rows of the output `name` in the stacked outputs of `kernel`: the first and how many.
std::pair<int, int> output_rows(const compiled_kernel &kernel, const std::string &name);

} // namespace vsm
