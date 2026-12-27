#include "arrow.hpp"

#include <cstdint>
#include <cstring>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace vsm {
namespace {

using Eigen::MatrixXd;

enum MessageKind { SCHEMA = 1, RECORD_BATCH = 3 };
enum ColumnType { FLOATING_POINT = 3, LIST = 12 };
enum Precision { SINGLE = 1, DOUBLE = 2 };

std::string_view part(std::string_view bytes, std::size_t from, std::size_t size) {
    if (from > bytes.size() || size > bytes.size() - from)
        throw std::invalid_argument("the file is cut short");
    return bytes.substr(from, size);
}

template <typename Number>
Number number_at(std::string_view bytes, std::size_t from) {
    Number number;
    std::memcpy(&number, part(bytes, from, sizeof number).data(), sizeof number);
    return number;
}

/// A table of a flatbuffer, whose fields are found through its vtable.
class FlatTable {
public:
    /// The table that the offset at `at` leads to.
    FlatTable(std::string_view buffer, std::size_t at)
        : buffer(buffer), start(at + number_at<std::uint32_t>(buffer, at)) {}

    template <typename Number>
    Number number(int field, Number otherwise) const {
        std::optional<std::size_t> at = find(field);
        return at ? number_at<Number>(buffer, *at) : otherwise;
    }
    FlatTable table(int field) const { return {buffer, need(field)}; }
    std::string text(int field) const {
        std::size_t at = follow(need(field));
        return std::string(part(buffer, at + 4, number_at<std::uint32_t>(buffer, at)));
    }
    /// The tables of a vector, none where it is not there.
    std::vector<FlatTable> tables(int field) const {
        std::vector<FlatTable> found;
        if (!find(field)) return found;
        std::size_t at = follow(*find(field));
        for (std::uint32_t k = 0; k < number_at<std::uint32_t>(buffer, at); k++)
            found.emplace_back(buffer, at + 4 + 4 * std::size_t(k));
        return found;
    }
    /// Pairs of 64-bit numbers.
    std::vector<std::pair<std::int64_t, std::int64_t>> pairs(int field) const {
        std::vector<std::pair<std::int64_t, std::int64_t>> found;
        std::size_t at = follow(need(field));
        for (std::uint32_t k = 0; k < number_at<std::uint32_t>(buffer, at); k++) {
            std::size_t pair = at + 4 + 16 * std::size_t(k);
            found.emplace_back(number_at<std::int64_t>(buffer, pair),
                               number_at<std::int64_t>(buffer, pair + 8));
        }
        return found;
    }
    bool has(int field) const { return find(field).has_value(); }

private:
    std::size_t follow(std::size_t at) const {
        return at + number_at<std::uint32_t>(buffer, at);
    }
    std::optional<std::size_t> find(int field) const {
        std::size_t vtable = start - number_at<std::int32_t>(buffer, start), entry = 4 + 2 * field;
        if (entry >= number_at<std::uint16_t>(buffer, vtable)) return {};
        std::uint16_t offset = number_at<std::uint16_t>(buffer, vtable + entry);
        return offset ? std::optional(start + offset) : std::nullopt;
    }
    std::size_t need(int field) const {
        std::optional<std::size_t> at = find(field);
        if (!at) throw std::invalid_argument("the file lacks a field of its layout");
        return *at;
    }

    std::string_view buffer;
    std::size_t start;
};

struct Column {
    std::string name;
    bool is_list;
    Precision precision;
};

Precision precision_of(const FlatTable &field) {
    int precision = field.number<std::uint8_t>(2, 0) == FLOATING_POINT
                        ? field.table(3).number<std::int16_t>(0, 0)
                        : 0;
    if (precision != SINGLE && precision != DOUBLE)
        throw std::invalid_argument("a column of anything but floats of 4 or 8 bytes");
    return Precision(precision);
}

std::vector<Column> columns_of(const FlatTable &schema) {
    std::vector<Column> columns;
    for (const FlatTable &field : schema.tables(1)) {
        bool is_list = field.number<std::uint8_t>(2, 0) == LIST;
        if (is_list && field.tables(5).size() != 1)
            throw std::invalid_argument("a list without the type of its values");
        columns.push_back(
            {field.text(0), is_list, precision_of(is_list ? field.tables(5)[0] : field)});
    }
    return columns;
}

std::vector<std::string> list_names(const FlatTable &schema) {
    std::vector<std::string> names;
    for (const FlatTable &entry : schema.tables(2)) {
        if (entry.text(0) != "columns") continue;
        std::istringstream text(entry.text(1));
        for (std::string name; std::getline(text, name, ',');) names.push_back(name);
    }
    return names;
}

/// Goes over the columns of a record batch, whose values are in the `body` after it.
class Batch {
public:
    Batch(const FlatTable &layout, std::string_view body)
        : n_rows(layout.number<std::int64_t>(0, 0)), body(body), nodes(layout.pairs(1)),
          buffers(layout.pairs(2)) {
        if (layout.has(3)) throw std::invalid_argument("the values are compressed");
    }

    /// The values of the next column, a row of the table each.
    MatrixXd take(const Column &column) {
        if (!column.is_list) return values(next_node(), column.precision);
        std::int64_t n_lists = next_node();
        std::string_view ends = next_buffer();
        std::int64_t n_values = next_node();
        std::int64_t size = n_lists ? n_values / n_lists : 0;
        for (std::int64_t k = 0; k <= n_lists && n_lists; k++)
            if (number_at<std::int32_t>(ends, 4 * k) != k * size)
                throw std::invalid_argument("the lists of a column differ in length");
        return values(n_values, column.precision).reshaped(size, n_lists).transpose();
    }

    const std::int64_t n_rows;

private:
    /// How many values the next array holds; steps over the bits that say which are missing.
    std::int64_t next_node() {
        if (node == nodes.size()) throw std::invalid_argument("a column without values");
        auto [count, n_missing] = nodes[node++];
        if (n_missing) throw std::invalid_argument("a column with missing values");
        next_buffer();
        return count;
    }
    std::string_view next_buffer() {
        if (buffer == buffers.size()) throw std::invalid_argument("a column without a buffer");
        auto [from, size] = buffers[buffer++];
        return part(body, from, size);
    }
    MatrixXd values(std::int64_t count, Precision precision) {
        std::string_view numbers = next_buffer();
        std::size_t size = precision == SINGLE ? sizeof(float) : sizeof(double);
        part(numbers, 0, count * size);
        MatrixXd found(count, 1);
        for (std::int64_t k = 0; k < count; k++)
            found(k) = precision == SINGLE ? number_at<float>(numbers, k * size)
                                           : number_at<double>(numbers, k * size);
        return found;
    }

    std::string_view body;
    std::vector<std::pair<std::int64_t, std::int64_t>> nodes, buffers;
    std::size_t node = 0, buffer = 0;
};

MatrixXd beside(const MatrixXd &left, const MatrixXd &right) {
    MatrixXd joined(left.rows(), left.cols() + right.cols());
    joined << left, right;
    return joined;
}

MatrixXd below(const MatrixXd &upper, const MatrixXd &lower) {
    if (!upper.size()) return lower;
    if (upper.cols() != lower.cols())
        throw std::invalid_argument("two parts with lists of different length");
    MatrixXd joined(upper.rows() + lower.rows(), upper.cols());
    joined << upper, lower;
    return joined;
}

} // namespace

NumberTable read_arrow(std::string_view bytes) {
    constexpr std::string_view FILE_MARK = "ARROW1";
    constexpr std::uint32_t CONTINUED = 0xffffffff;
    std::size_t at = 0, end = bytes.size();
    if (bytes.starts_with(FILE_MARK)) { // a file: its messages, a footer, its size and the mark
        std::size_t tail = FILE_MARK.size() + sizeof(std::uint32_t);
        at = 8;
        end -= tail + number_at<std::uint32_t>(part(bytes, tail, end - tail), end - 2 * tail);
        part(bytes, at, end - at);
    }
    std::vector<Column> columns;
    std::vector<std::string> of_lists;
    NumberTable table;
    while (at + 4 <= end) {
        if (number_at<std::uint32_t>(bytes, at) == CONTINUED) at += 4;
        std::size_t size = number_at<std::uint32_t>(bytes, at);
        if (size == 0) break;
        std::string_view metadata = part(bytes, at + 4, size);
        FlatTable message(metadata, 0);
        std::string_view body =
            part(bytes, at + 4 + size, message.number<std::int64_t>(3, 0));
        at += 4 + size + body.size();
        int kind = message.number<std::uint8_t>(1, 0);
        if (kind == SCHEMA) {
            columns = columns_of(message.table(2));
            of_lists = list_names(message.table(2));
        } else if (kind == RECORD_BATCH) {
            Batch batch(message.table(2), body);
            MatrixXd rows(batch.n_rows, 0);
            table.names.clear();
            for (const Column &column : columns) {
                MatrixXd values = batch.take(column);
                if (values.rows() != batch.n_rows)
                    throw std::invalid_argument("columns of different length");
                for (int k = 0; k < values.cols(); k++)
                    table.names.push_back(!column.is_list ? column.name
                                          : k < int(of_lists.size())
                                              ? of_lists[k]
                                              : "n" + std::to_string(k));
                rows = beside(rows, values);
            }
            table.values = below(table.values, rows);
        } else {
            throw std::invalid_argument("the file holds more than columns of numbers");
        }
    }
    if (table.names.empty()) throw std::invalid_argument("the file holds no table");
    return table;
}

} // namespace vsm
