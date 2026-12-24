#include "document.hpp"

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

std::string string_of(ryml::csubstr text) { return {text.str, text.len}; }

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

} // namespace

bool Value::given() const {
    return !node.invalid() && !(node.has_val() && !node.is_val_quoted() && node.val_is_null());
}

void Value::refuse(const std::string &problem) const {
    throw std::invalid_argument(where + " " + problem);
}

Value Value::operator[](const std::string &key) const {
    if (given() && !node.is_map()) refuse("is not a map");
    return {given() ? node.find_child(ryml::to_csubstr(key)) : ryml::ConstNodeRef(),
            where + " " + key};
}

bool Value::is_list() const { return given() && node.is_seq(); }
bool Value::is_map() const { return given() && node.is_map(); }

std::vector<Value> Value::items() const {
    if (!is_list()) refuse("must be a list");
    std::vector<Value> items;
    for (ryml::ConstNodeRef child : node.children())
        items.emplace_back(child, where + " item " + std::to_string(items.size() + 1));
    return items;
}

std::vector<ryml::ConstNodeRef> Value::children() const {
    if (!is_list()) refuse("must be a list");
    std::vector<ryml::ConstNodeRef> children;
    for (ryml::ConstNodeRef child : node.children()) children.push_back(child);
    return children;
}

double Value::number_of(ryml::ConstNodeRef scalar) const {
    if (scalar.has_val()) {
        ryml::csubstr text = scalar.val();
        const char *start = text.str, *end = text.str + text.len;
        if (start != end && *start == '+') start++;
        double value;
        auto [stop, error] = std::from_chars(start, end, value);
        if (error == std::errc() && stop == end) return value;
        if (text == ".nan" || text == ".NaN") return NAN;
        if (text == ".inf" || text == "-.inf") return text.str[0] == '-' ? -INFINITY : INFINITY;
    }
    refuse("must be a number");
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
    std::string value = text();
    if (value == "true" || value == "True" || value == "TRUE") return true;
    if (value == "false" || value == "False" || value == "FALSE") return false;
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
    for (ryml::ConstNodeRef child : node.children()) numbers.push_back(number_of(child));
    return numbers;
}

std::vector<std::string> Value::texts() const {
    std::vector<std::string> texts;
    for (const Value &item : items()) texts.push_back(item.text());
    return texts;
}

Document::Document(std::string_view text, const std::string &name)
    : tree(parse(text, name)), root(tree->crootref(), name) {}

Table::Table(const Document &document, const std::string &block) : block(block) {
    Value table = document[block];
    if (!table.given()) return;
    for (const std::string &header : table["headers"].texts())
        headers.emplace(header, headers.size());
    if (!table["data"].given()) return;
    for (const Value &row : table["data"].items()) rows.push_back(row.children());
    for (size_t k = 0; k < rows.size(); k++)
        if (rows[k].size() != headers.size())
            throw std::invalid_argument(block + " row " + std::to_string(k + 1)
                                        + " does not have one value per header");
}

Value Table::at(int row, const std::string &header) const {
    auto found = headers.find(header);
    return {found == headers.end() ? ryml::ConstNodeRef() : rows.at(row).at(found->second),
            block + " row " + std::to_string(row + 1) + " " + header};
}

std::map<std::string, int> Table::index() const {
    std::map<std::string, int> index;
    for (int row = 0; row < size(); row++) {
        Value name = at(row, "name");
        if (!index.emplace(name.text(), row).second) name.refuse("is taken: " + name.text());
    }
    return index;
}

int find(const std::map<std::string, int> &index, const Value &name) {
    auto found = index.find(name.text());
    if (found == index.end()) name.refuse("names " + name.text() + ", which is not there");
    return found->second;
}

} // namespace symawe
