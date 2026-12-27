/// YAML and JSON documents, read with an error that says where a value is wrong.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <ryml.hpp>
#include <ryml_std.hpp>

namespace symawe {

using Node = ryml::ConstNodeRef;

/// What a value without quotes is, by its text; a value in quotes is a string.
enum class Kind { NONE, BOOLEAN, NUMBER, STRING, LIST, MAP };
Kind kind_of(Node node);
/// The number that a value without quotes is, if it is one.
std::optional<double> number_in(Node node);
/// A value as YAML on one line, which is JSON too where its strings are in quotes.
std::string flow_text(Node node);
/// A text in quotes, as YAML and JSON read it.
std::string quoted(const std::string &text);
/// A number that reads back as it is, and as a float in YAML 1.1 and 1.2 alike.
std::string yaml(double number);

/// The key of a node of a map, and a text, as strings.
std::string key_of(Node node);
std::string string_of(ryml::csubstr text);
/// The value of a map under `key`, invalid where there is none.
Node entry(Node map, std::string_view key);
/// The rule that a rule of a schema refers to by `$ref`, invalid where it does not.
Node referred(Node rule);

/// A value of a document, which may not be there; reading one that is not throws.
///
/// With the `rule` of a schema for it, a value that is not there is the rule's `default`, if it
/// has one, and so are those of a map below it.
class Value {
public:
    Value(Node node, std::string where, Node rule = {});

    /// Whether the document or the schema has this value, and not as null.
    bool given() const;
    Node raw() const { return node; }
    const std::string &place() const { return where; }
    /// The value of a map under `key`.
    Value operator[](const std::string &key) const;
    std::vector<Value> items() const;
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
    double number_of(Node scalar) const;

    Node node;
    std::string where;
    Node rule;
};

/// A YAML or JSON document.
class Document {
public:
    /// Parse `text`; `name` stands for it in errors, and `rule` has the defaults of its values.
    Document(std::string_view text, const std::string &name, Node rule = {});
    Value operator[](const std::string &key) const { return whole[key]; }
    const Value &root() const { return whole; }

private:
    std::unique_ptr<ryml::Tree> tree;
    Value whole;
};

} // namespace symawe

