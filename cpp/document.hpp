/// YAML and JSON documents, read with an error that says where a value is wrong.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <ryml.hpp>
#include <ryml_std.hpp>

namespace symawe {

/// A value of a document, which may not be there; reading one that is not throws.
class Value {
public:
    Value(ryml::ConstNodeRef node, std::string where) : node(node), where(std::move(where)) {}

    /// Whether the document has this value, and not as null.
    bool given() const;
    /// The value of a map under `key`.
    Value operator[](const std::string &key) const;
    std::vector<Value> items() const;
    /// The items of a list, as the parser holds them.
    std::vector<ryml::ConstNodeRef> children() const;
    bool is_list() const;
    bool is_map() const;

    double number() const;
    double number(double otherwise) const { return given() ? number() : otherwise; }
    int integer() const;
    bool truth() const;
    bool truth(bool otherwise) const { return given() ? truth() : otherwise; }
    std::string text() const;
    std::vector<double> numbers() const;
    std::vector<std::string> texts() const;

    [[noreturn]] void refuse(const std::string &problem) const;

private:
    double number_of(ryml::ConstNodeRef scalar) const;

    ryml::ConstNodeRef node;
    std::string where;
};

/// A YAML or JSON document.
class Document {
public:
    /// Parse `text`; `name` stands for it in errors.
    Document(std::string_view text, const std::string &name);
    Value operator[](const std::string &key) const { return root[key]; }

private:
    std::unique_ptr<ryml::Tree> tree;
    Value root;
};

/// One block of a structure document: rows of values under named headers. A block the
/// document does not have is empty.
class Table {
public:
    Table(const Document &document, const std::string &block);
    int size() const { return rows.size(); }
    /// The value of `row` under `header`, not given where the block has no such header.
    Value at(int row, const std::string &header) const;
    /// The row each name under the header `name` stands in.
    std::map<std::string, int> index() const;

private:
    std::string block;
    std::map<std::string, int> headers;
    std::vector<std::vector<ryml::ConstNodeRef>> rows;
};

/// The entry of `index` that `name` names; throws where there is none.
int find(const std::map<std::string, int> &index, const Value &name);

} // namespace symawe
