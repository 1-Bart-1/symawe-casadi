#include "document.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <stdexcept>

namespace symawe {
namespace {

[[noreturn]] void refuse_document(const char *message, size_t length, ryml::Location at,
                                  void *name) {
    throw std::invalid_argument(*static_cast<const std::string *>(name) + ", line "
                                + std::to_string(at.line + 1) + ": "
                                + std::string(message, length));
}

/// The error callback holds the document's name only while the document is parsed; what is
/// read later is checked here before it reaches the parser's library.
std::unique_ptr<ryml::Tree> parse(std::string_view text, std::string name) {
    ryml::Callbacks callbacks(&name, nullptr, nullptr, refuse_document);
    ryml::Tree parsed(callbacks);
    ryml::parse_in_arena(ryml::to_csubstr(name), ryml::csubstr(text.data(), text.size()),
                         &parsed);
    parsed.resolve();
    auto tree = std::make_unique<ryml::Tree>();
    *tree = std::move(parsed);
    tree->callbacks(ryml::Callbacks());
    return tree;
}

/// The value under `keyword` in a rule or in one that it refers to.
Node told(Node rule, std::string_view keyword) {
    if (rule.invalid()) return {};
    Node found = entry(rule, keyword);
    return found.invalid() ? told(referred(rule), keyword) : found;
}

/// The rule for the value of a map under `key` where `rule` is that for the map.
Node rule_under(Node rule, std::string_view key) {
    if (Node properties = told(rule, "properties"); !properties.invalid())
        return entry(properties, key);
    if (Node options = told(rule, "anyOf"); !options.invalid())
        for (Node option : options.children())
            if (Node found = rule_under(option, key); !found.invalid()) return found;
    return {};
}

bool is_one_of(ryml::csubstr text, std::initializer_list<const char *> words) {
    for (const char *word : words)
        if (text == ryml::to_csubstr(word)) return true;
    return false;
}

/// A number of a document with a point and a signed exponent, as YAML 1.1 reads a float.
std::string in_both_yamls(std::string text) {
    size_t exponent = text.find_first_of("eE");
    if (exponent == std::string::npos || exponent + 1 == text.size()) return text;
    if (text[exponent + 1] != '+' && text[exponent + 1] != '-') text.insert(exponent + 1, "+");
    if (text.find('.') == std::string::npos) text.insert(exponent, ".0");
    return text;
}

} // namespace

std::string string_of(ryml::csubstr text) { return {text.str, text.len}; }

std::string key_of(Node node) { return string_of(node.key()); }

Node entry(Node map, std::string_view key) {
    if (map.invalid() || !map.is_map()) return {};
    return map.find_child(ryml::csubstr(key.data(), key.size()));
}

Node referred(Node rule) {
    Node reference = entry(rule, "$ref");
    if (reference.invalid()) return {};
    std::string path = string_of(reference.val());
    Node found = rule.tree()->crootref();
    for (size_t start = 2; start < path.size();) { // after "#/"
        size_t end = std::min(path.find('/', start), path.size());
        found = entry(found, std::string_view(path).substr(start, end - start));
        start = end + 1;
    }
    if (found.invalid()) throw std::logic_error("the schema has no " + path);
    return found;
}

std::optional<double> number_in(Node node) {
    if (!node.has_val() || node.is_val_quoted()) return {};
    ryml::csubstr text = node.val();
    const char *start = text.str, *end = text.str + text.len;
    if (is_one_of(text, {".nan", ".NaN", ".NAN"})) return NAN;
    if (is_one_of(text, {".inf", ".Inf", ".INF", "+.inf"})) return INFINITY;
    if (is_one_of(text, {"-.inf", "-.Inf", "-.INF"})) return -INFINITY;
    if (start != end && *start == '+') start++;
    const char *digits = start != end && *start == '-' ? start + 1 : start;
    if (digits == end || !(std::isdigit(static_cast<unsigned char>(*digits)) || *digits == '.'))
        return {};
    double value;
    auto [stop, error] = std::from_chars(start, end, value);
    if (error != std::errc() || stop != end) return {};
    return value;
}

Kind kind_of(Node node) {
    if (node.invalid()) return Kind::NONE;
    if (node.is_map()) return Kind::MAP;
    if (node.is_seq()) return Kind::LIST;
    if (node.is_val_quoted()) return Kind::STRING;
    if (!node.has_val() || node.val_is_null()) return Kind::NONE;
    if (is_one_of(node.val(), {"true", "True", "TRUE", "false", "False", "FALSE"}))
        return Kind::BOOLEAN;
    return number_in(node) ? Kind::NUMBER : Kind::STRING;
}

std::string flow_text(Node node) {
    auto joined = [&](char open, char close) {
        std::string text(1, open);
        for (Node child : node.children()) {
            if (text.size() > 1) text += ", ";
            if (node.is_map()) text += quoted(key_of(child)) + ": ";
            text += flow_text(child);
        }
        return text + close;
    };
    switch (kind_of(node)) {
    case Kind::NONE: return "null";
    case Kind::STRING: return quoted(string_of(node.val()));
    case Kind::LIST: return joined('[', ']');
    case Kind::MAP: return joined('{', '}');
    case Kind::NUMBER: return in_both_yamls(string_of(node.val()));
    default: return string_of(node.val());
    }
}

std::string yaml(double number) {
    char buffer[32];
    std::string text(buffer, std::to_chars(buffer, buffer + sizeof buffer, number).ptr);
    if (text.find_first_of(".n") == std::string::npos)
        text.insert(std::min(text.find('e'), text.size()), ".0");
    return text;
}

std::string quoted(const std::string &text) {
    std::string found = "\"";
    for (char character : text) {
        if (character == '"' || character == '\\') found += '\\';
        if (character == '\n') found += "\\n";
        else if (character == '\t') found += "\\t";
        else found += character;
    }
    return found + "\"";
}

Value::Value(Node node, std::string where, Node rule)
    : node(node), where(std::move(where)), rule(rule) {
    if (!given()) this->node = told(rule, "default");
}

bool Value::given() const {
    return !node.invalid() && !(node.has_val() && !node.is_val_quoted() && node.val_is_null());
}

void Value::refuse(const std::string &problem) const {
    throw std::invalid_argument(where + " " + problem);
}

Value Value::operator[](const std::string &key) const {
    if (given() && !node.is_map()) refuse("is not a map");
    return {entry(node, key), where + " " + key, rule_under(rule, key)};
}

bool Value::is_list() const { return given() && node.is_seq(); }
bool Value::is_map() const { return given() && node.is_map(); }

std::vector<Value> Value::items() const {
    if (!is_list()) refuse("must be a list");
    std::vector<Value> items;
    for (Node child : node.children())
        items.emplace_back(child, where + " item " + std::to_string(items.size() + 1));
    return items;
}

double Value::number_of(Node scalar) const {
    std::optional<double> number = number_in(scalar);
    if (!number) refuse("must be a number");
    return *number;
}

double Value::number() const {
    if (!given()) refuse("is missing");
    return number_of(node);
}

int Value::integer() const {
    double value = number();
    if (value != std::floor(value) || std::fabs(value) > 1e9) refuse("must be a whole number");
    return static_cast<int>(value);
}

bool Value::truth() const {
    if (kind_of(node) == Kind::BOOLEAN) return is_one_of(node.val(), {"true", "True", "TRUE"});
    return number() > 0.5;
}

std::string Value::text() const {
    if (!given()) refuse("is missing");
    if (!node.has_val()) refuse("must be a single value");
    return string_of(node.val());
}

std::vector<double> Value::numbers() const {
    if (!is_list()) refuse("must be a list of numbers");
    std::vector<double> numbers;
    for (Node child : node.children()) numbers.push_back(number_of(child));
    return numbers;
}

std::vector<std::string> Value::texts() const {
    std::vector<std::string> texts;
    for (const Value &item : items()) texts.push_back(item.text());
    return texts;
}

Document::Document(std::string_view text, const std::string &name, Node rule)
    : tree(parse(text, name)), whole(tree->crootref(), name, rule) {}

} // namespace symawe
