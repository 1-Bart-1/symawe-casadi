#include "schema.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <regex>
#include <set>
#include <stdexcept>

#include "sha256.hpp"

namespace symawe {
namespace {

const Document &structure_schema() {
    static const Document schema(STRUCTURE_SCHEMA, "structure_schema.yml");
    return schema;
}

const Document &structure_columns() {
    static const Document columns(STRUCTURE_COLUMNS, "structure_columns.yml");
    return columns;
}

std::vector<Node> children(Node node) {
    std::vector<Node> found;
    if (!node.invalid() && node.is_container())
        for (Node child : node.children()) found.push_back(child);
    return found;
}

} // namespace

const Document &settings_schema() {
    static const Document schema(SETTINGS_SCHEMA, "settings_schema.yml");
    return schema;
}

namespace {

/// A scalar as it is told of in a message.
std::string told(Node node) {
    return kind_of(node) == Kind::STRING ? string_of(node.val()) : flow_text(node);
}

std::string listed(const std::vector<Node> &nodes) {
    std::string text;
    for (Node node : nodes) text += (text.empty() ? "" : ", ") + told(node);
    return text;
}

bool same(Node a, Node b) {
    if (kind_of(a) != kind_of(b)) return false;
    if (kind_of(a) == Kind::NUMBER) return number_in(a) == number_in(b);
    return told(a) == told(b);
}

bool is_true(Node node) { return kind_of(node) == Kind::BOOLEAN && told(node) == "true"; }

bool is_of(Node node, const std::string &type) {
    static const std::map<std::string, Kind> KINDS = {
        {"object", Kind::MAP},     {"array", Kind::LIST},  {"string", Kind::STRING},
        {"number", Kind::NUMBER},  {"null", Kind::NONE},   {"boolean", Kind::BOOLEAN},
        {"integer", Kind::NUMBER}};
    if (kind_of(node) != KINDS.at(type)) return false;
    return type != "integer" || std::floor(*number_in(node)) == *number_in(node);
}

/// Holds values to rules in the language of awesIO's schemas: draft 7 of JSON Schema as far as
/// they use it, and awesIO's own keywords for tables.
class Checker {
public:
    std::vector<std::string> problems;

    void check(const Value &value, Node rule) {
        if (is_true(rule)) return;
        for (Node argument : rule.children()) {
            auto keyword = KEYWORDS.find(key_of(argument));
            if (keyword == KEYWORDS.end())
                throw std::logic_error("the schema uses " + key_of(argument)
                                       + ", which the library does not know");
            if (keyword->second) (this->*keyword->second)(value, argument);
        }
    }

    /// Hold the columns of the `table` that are among `columns` to their unit and rule.
    void check_columns(const Value &table, Node columns) {
        table_data = entry(table.raw(), "data");
        headers = children(entry(table.raw(), "headers"));
        std::vector<Node> units = children(entry(table.raw(), "units"));
        for (size_t k = 0; k < headers.size(); k++) {
            Node column = kind_of(headers[k]) == Kind::STRING ? entry(columns, told(headers[k]))
                                                              : Node();
            if (column.invalid()) continue;
            Node unit = entry(column, "unit");
            if (k < units.size() && !same(units[k], unit))
                add(table.place() + " " + told(headers[k]),
                    "must be in " + told(unit) + ", not " + told(units[k]));
            Value data(table_data, table.place() + " data");
            for (size_t row = 0; row < children(table_data).size(); row++) {
                Value cells = item(data, row);
                if (k >= children(cells.raw()).size()) continue;
                if (Value cell = item(cells, k); cell.given()) check(cell, entry(column, "value"));
            }
        }
    }

    void add(const std::string &where, const std::string &problem) {
        problems.push_back(where + " " + problem);
    }

    /// Refuse the document where it has problems.
    void judge() const {
        constexpr size_t MOST = 10;
        if (problems.empty()) return;
        std::string text;
        for (size_t k = 0; k < std::min(problems.size(), MOST); k++)
            text += (k ? "\n" : "") + problems[k];
        if (problems.size() > MOST)
            text += "\nand " + std::to_string(problems.size() - MOST) + " problems more";
        throw std::invalid_argument(text);
    }

private:
    using Keyword = void (Checker::*)(const Value &, Node);

    /// Item `k` of a list, named by its header where it is a cell of a table.
    Value item(const Value &list, int k) const {
        Node node = list.raw(), child = node.child(k);
        std::string where = list.place();
        if (!table_data.invalid() && node == table_data) {
            where.replace(where.rfind(" data"), std::string::npos, " row " + std::to_string(k + 1));
            Node name = child.is_seq() && child.has_children() ? child.child(0) : Node();
            if (kind_of(name) == Kind::STRING) where += " (" + told(name) + ")";
            return {child, where};
        }
        bool is_cell = !node.is_root() && !table_data.invalid() && node.parent() == table_data;
        if (is_cell && k < static_cast<int>(headers.size()))
            return {child, where + " " + told(headers[k])};
        return {child, where + " item " + std::to_string(k + 1)};
    }

    /// The problems of `value` by another rule.
    std::vector<std::string> found_by(const Value &value, Node rule) const {
        Checker other;
        other.table_data = table_data, other.headers = headers;
        other.check(value, rule);
        return other.problems;
    }

    void reference(const Value &value, Node argument) { check(value, referred(argument.parent())); }

    void type(const Value &value, Node argument) {
        std::vector<Node> types = argument.is_seq() ? children(argument) : std::vector{argument};
        if (std::ranges::none_of(types, [&](Node one) { return is_of(value.raw(), told(one)); }))
            add(value.place(), "must be of the type " + listed(types));
    }

    void constant(const Value &value, Node argument) {
        if (!same(value.raw(), argument))
            add(value.place(), "must be " + told(argument) + ", not " + told(value.raw()));
    }

    void choice(const Value &value, Node argument) {
        std::vector<Node> choices = children(argument);
        if (std::ranges::none_of(choices, [&](Node one) { return same(value.raw(), one); }))
            add(value.place(), "is " + told(value.raw()) + ", none of " + listed(choices));
    }

    void pattern(const Value &value, Node argument) {
        if (kind_of(value.raw()) != Kind::STRING) return;
        if (!std::regex_search(told(value.raw()), std::regex(told(argument))))
            add(value.place(), "is " + told(value.raw()) + ", which does not match "
                                   + told(argument));
    }

    void least_length(const Value &value, Node argument) {
        if (kind_of(value.raw()) == Kind::STRING && told(value.raw()).size() < *number_in(argument))
            add(value.place(), "must not be empty");
    }

    template <typename Fits>
    void bound(const Value &value, Node argument, const char *how, Fits fits) {
        std::optional<double> number = number_in(value.raw());
        if (number && !std::isnan(*number) && !fits(*number, *number_in(argument)))
            add(value.place(), "is " + told(value.raw()) + ", which must be " + how + " "
                                   + told(argument));
    }
    void minimum(const Value &value, Node argument) {
        bound(value, argument, "at least", std::greater_equal());
    }
    void maximum(const Value &value, Node argument) {
        bound(value, argument, "at most", std::less_equal());
    }
    void above(const Value &value, Node argument) {
        bound(value, argument, "above", std::greater());
    }

    void least_items(const Value &value, Node argument) {
        if (!value.is_list()) return;
        size_t size = children(value.raw()).size(), least = *number_in(argument);
        std::vector<Node> rules = children(entry(argument.parent(), "items"));
        std::vector<Node> lacking;
        for (size_t k = size; k < std::min(least, rules.size()); k++)
            if (Node wanted = entry(rules[k], "const"); !wanted.invalid())
                lacking.push_back(wanted);
        if (!lacking.empty()) add(value.place(), "lack " + listed(lacking));
        else if (size < least)
            add(value.place(), "must have " + told(argument) + " items or more");
    }

    void most_items(const Value &value, Node argument) {
        if (value.is_list() && children(value.raw()).size() > *number_in(argument))
            add(value.place(), "must have " + told(argument) + " items or fewer");
    }

    void unique_items(const Value &value, Node argument) {
        if (!value.is_list() || !is_true(argument)) return;
        std::set<std::string> met;
        for (Node one : value.raw().children())
            if (!met.insert(flow_text(one)).second)
                add(value.place(), "has " + told(one) + " twice");
    }

    void items(const Value &value, Node argument) {
        if (!value.is_list()) return;
        size_t size = children(value.raw()).size();
        if (argument.is_seq()) size = std::min(size, children(argument).size());
        for (size_t k = 0; k < size; k++)
            check(item(value, k), argument.is_seq() ? argument.child(k) : argument);
    }

    void required(const Value &value, Node argument) {
        if (!value.is_map()) return;
        for (Node key : argument.children())
            if (entry(value.raw(), told(key)).invalid())
                add(value.place(), "has no " + told(key));
    }

    void properties(const Value &value, Node argument) {
        if (!value.is_map()) return;
        if (Node data = entry(value.raw(), "data"); !data.invalid())
            table_data = data, headers = children(entry(value.raw(), "headers"));
        for (Node rule : argument.children())
            if (Node one = entry(value.raw(), key_of(rule)); !one.invalid())
                check({one, value.place() + " " + key_of(rule)}, rule);
    }

    void other_properties(const Value &value, Node argument) {
        if (!value.is_map() || is_true(argument)) return;
        Node known = entry(argument.parent(), "properties");
        Node moved = entry(argument.parent(), "movedKeys");
        for (Node one : value.raw().children()) {
            if (!entry(known, key_of(one)).invalid()) continue;
            Value other(one, value.place() + " " + key_of(one));
            if (argument.is_map()) check(other, argument);
            else if (std::string home = section_of(argument.parent(), key_of(one)); !home.empty())
                add(other.place(), "belongs to " + home);
            else tell_of(other, entry(moved, key_of(one)));
        }
    }

    /// The property beside the one that `rule` is of that has the `key`, if any.
    static std::string section_of(Node rule, const std::string &key) {
        if (rule.is_root() || !rule.parent().has_key() || key_of(rule.parent()) != "properties")
            return "";
        for (Node section : rule.parent().children())
            if (!entry(entry(section, "properties"), key).invalid()) return key_of(section);
        return "";
    }

    /// Refuse a value that is not known where it stands, with where it `moved`, if anywhere.
    void tell_of(const Value &value, Node moved) {
        if (moved.invalid()) return add(value.place(), "is not known");
        if (!moved.is_map()) return add(value.place(), told(moved));
        if (!value.is_map()) return add(value.place(), "is no longer a part of it");
        for (Node one : value.raw().children())
            tell_of({one, value.place() + " " + key_of(one)}, entry(moved, key_of(one)));
    }

    void property_names(const Value &value, Node argument) {
        if (!value.is_map()) return;
        for (Node one : value.raw().children())
            if (!std::regex_search(key_of(one), std::regex(told(entry(argument, "pattern")))))
                add(value.place(), "has " + key_of(one) + ", which is not known");
    }

    void all_of(const Value &value, Node argument) {
        for (Node rule : argument.children()) check(value, rule);
    }

    /// Where no rule fits, tell of the one that `value` comes farthest by.
    void any_of(const Value &value, Node argument) {
        std::vector<std::string> best;
        for (Node rule : argument.children()) {
            std::vector<std::string> found = found_by(value, rule);
            if (found.empty()) return;
            if (best.empty() || found[0].size() > best[0].size()) best = found;
        }
        problems.insert(problems.end(), best.begin(), best.end());
    }

    void one_of(const Value &value, Node argument) {
        any_of(value, argument);
        if (std::ranges::count_if(children(argument), [&](Node rule) {
                return found_by(value, rule).empty();
            }) > 1)
            add(value.place(), "fits more than one of its forms");
    }

    void condition(const Value &value, Node argument) {
        if (found_by(value, argument).empty()) check(value, entry(argument.parent(), "then"));
    }

    void rows_match(const Value &value, Node argument) {
        Node header = entry(value.raw(), "headers"), data = entry(value.raw(), "data");
        if (!is_true(argument) || kind_of(header) != Kind::LIST) return;
        size_t n_headers = children(header).size();
        auto compare = [&](const std::string &where, Node list, const char *what) {
            if (kind_of(list) == Kind::LIST && children(list).size() != n_headers)
                add(where, "has " + std::to_string(children(list).size()) + what + " for "
                               + std::to_string(n_headers) + " headers");
        };
        compare(value.place(), entry(value.raw(), "units"), " units");
        if (kind_of(data) != Kind::LIST) return;
        table_data = data, headers = children(header);
        for (size_t k = 0; k < children(data).size(); k++) {
            Value row = item({data, value.place() + " data"}, k);
            compare(row.place(), row.raw(), " values");
        }
    }

    static const std::map<std::string, Keyword> KEYWORDS;

    Node table_data; ///< of the table that is being checked
    std::vector<Node> headers;
};

/// What each keyword asks of a value; those without a function ask nothing by themselves.
const std::map<std::string, Checker::Keyword> Checker::KEYWORDS = {
    {"$schema", nullptr},
    {"$id", nullptr},
    {"title", nullptr},
    {"description", nullptr},
    {"default", nullptr},
    {"definitions", nullptr},
    {"then", nullptr},
    {"movedKeys", nullptr},
    {"$ref", &Checker::reference},
    {"type", &Checker::type},
    {"const", &Checker::constant},
    {"enum", &Checker::choice},
    {"pattern", &Checker::pattern},
    {"minLength", &Checker::least_length},
    {"minimum", &Checker::minimum},
    {"maximum", &Checker::maximum},
    {"exclusiveMinimum", &Checker::above},
    {"minItems", &Checker::least_items},
    {"maxItems", &Checker::most_items},
    {"uniqueItems", &Checker::unique_items},
    {"items", &Checker::items},
    {"required", &Checker::required},
    {"properties", &Checker::properties},
    {"additionalProperties", &Checker::other_properties},
    {"propertyNames", &Checker::property_names},
    {"allOf", &Checker::all_of},
    {"anyOf", &Checker::any_of},
    {"oneOf", &Checker::one_of},
    {"if", &Checker::condition},
    {"rowsMatchHeaders", &Checker::rows_match},
    {"optionalColumns", &Checker::check_columns}};

/// A block as awesIO defines it, with the columns of its own that the library adds.
Block block_of(Node rule) {
    Block block{.name = key_of(rule), .required = false, .leading = {}, .columns = {}};
    for (Node name : structure_schema()["required"].raw().children())
        block.required |= told(name) == block.name;
    Node references = entry(structure_columns()["references"].raw(), block.name);
    Node defaults = entry(structure_columns()["defaults"].raw(), block.name);
    auto add = [&](const std::string &header, Node unit, Node value, Node reference) {
        Node own = entry(defaults, header);
        Column column{told(unit), own.invalid() ? value : own,
                      reference.invalid() ? "" : told(reference)};
        if (!block.columns.emplace(header, column).second)
            throw std::logic_error("the column " + header + " of " + block.name
                                   + " is defined twice");
    };
    for (Node part : entry(rule, "allOf").children()) {
        Node table = entry(part, "properties");
        if (table.invalid()) continue;
        Node headers = entry(entry(table, "headers"), "items");
        Node units = entry(entry(table, "units"), "items");
        Node values = entry(entry(entry(table, "data"), "items"), "items");
        for (size_t k = 0; k < headers.num_children(); k++) {
            std::string header = told(entry(headers.child(k), "const"));
            block.leading.push_back(header);
            add(header, entry(units.child(k), "const"), values.child(k),
                entry(references, header));
        }
    }
    for (Node column : children(entry(rule, "optionalColumns")))
        add(key_of(column), entry(column, "unit"), entry(column, "value"),
            entry(references, key_of(column)));
    for (Node column : children(entry(structure_columns()["columns"].raw(), block.name)))
        add(key_of(column), entry(column, "unit"), entry(column, "value"),
            entry(column, "reference"));
    return block;
}

/// Every name in a cell that refers to rows, whatever it lists them with.
void for_each_name(Node cell, const std::function<void(const std::string &)> &with) {
    if (kind_of(cell) == Kind::STRING) with(told(cell));
    for (Node child : children(cell)) for_each_name(child, with);
}

/// Checks what a schema cannot say of a structure document that fits it.
class Consistency {
public:
    Consistency(const Document &document, Checker &checker)
        : document(document), checker(checker) {}

    void check() {
        for (const Block &block : structure_blocks()) {
            Table table(document, block.name);
            for (int row = 0; row < table.size(); row++)
                if (!names[block.name].insert(table.at(row, "name").text()).second)
                    checker.add(table.row_name(row), "has a name that is taken");
        }
        for (const Block &block : structure_blocks()) check_references(block);
        check_laws();
        check_riders();
        if (checker.problems.empty()) check_metadata();
    }

private:
    void check_references(const Block &block) {
        Table table(document, block.name);
        for (const auto &[header, column] : block.columns) {
            if (column.reference.empty()) continue;
            for (int row = 0; row < table.size(); row++) {
                Value cell = table.at(row, header);
                if (cell.given())
                    for_each_name(cell.raw(), [&](const std::string &name) {
                        if (!names[column.reference].contains(name))
                            checker.add(cell.place(), "names " + name + ", which is not there in "
                                                          + column.reference);
                    });
            }
        }
    }

    void check_laws() {
        Table materials(document, "materials");
        for (int row = 0; row < materials.size(); row++) {
            Node rule = entry(structure_columns()["laws"].raw(), materials.at(row, "law").text());
            if (!rule.invalid()) checker.check(materials.at(row, "parameters"), rule);
        }
    }

    void check_riders() {
        Table points(document, "points");
        for (int row = 0; row < points.size(); row++) {
            bool on_body = points.at(row, "body").given(), fixed = points.at(row, "fixed").truth();
            if (fixed && on_body)
                checker.add(points.row_name(row), "is fixed, so it is on no body");
            if (points.at(row, "tube").given() && (on_body || fixed))
                checker.add(points.row_name(row),
                            "rides a tube, so it is on no body and not fixed");
        }
    }

    void check_metadata() {
        Value metadata = document["metadata"];
        std::string version = metadata["awesIO_version"].text(), ours = awesio_version();
        if (version.substr(0, version.find('.')) != ours.substr(0, ours.find('.')))
            checker.add(metadata["awesIO_version"].place(),
                        "is " + version + ", of another major version than " + ours);
        int n_points = Table(document, "points").size();
        if (metadata["n_points"].integer() != n_points)
            checker.add(metadata["n_points"].place(), "is " + metadata["n_points"].text()
                                                          + ", not the number of points, "
                                                          + std::to_string(n_points));
        if (std::string sha = connectivity_sha(document);
            metadata["connectivity_sha"].text() != sha)
            checker.add(metadata["connectivity_sha"].place(),
                        "is of another structure; that of this one is " + sha);
    }

    const Document &document;
    Checker &checker;
    std::map<std::string, std::set<std::string>> names; ///< of the rows of each block
};

/// Where a column belongs that its block does not have.
std::string home_of(const std::string &header) {
    std::string homes;
    for (const Block &block : structure_blocks())
        if (block.columns.contains(header)) homes += (homes.empty() ? "" : ", ") + block.name;
    return homes.empty() ? "is not known" : "belongs to " + homes;
}

} // namespace

const char *definition_text(const std::string &name) {
    const std::map<std::string, const char *> texts = {{"structure_schema", STRUCTURE_SCHEMA},
                                                       {"structure_columns", STRUCTURE_COLUMNS},
                                                       {"settings_schema", SETTINGS_SCHEMA}};
    if (!texts.count(name)) throw std::invalid_argument("no definition " + name);
    return texts.at(name);
}

const std::vector<Block> &structure_blocks() {
    static const std::vector<Block> blocks = [] {
        std::vector<Block> found;
        for (Node rule : structure_schema()["properties"].raw().children())
            if (key_of(rule) != "metadata") found.push_back(block_of(rule));
        return found;
    }();
    return blocks;
}

const Block &structure_block(const std::string &name) {
    auto found = std::ranges::find(structure_blocks(), name, &Block::name);
    if (found == structure_blocks().end())
        throw std::logic_error("structure documents have no block " + name);
    return *found;
}

std::string awesio_version() { return structure_columns()["awesIO"]["version"].text(); }

Table::Table(const Document &document, const std::string &name) : block(structure_block(name)) {
    Value table = document[name];
    if (!table.given()) return;
    headers = table["headers"].texts();
    units = table["units"].texts();
    for (const Value &row : table["data"].items()) rows.push_back(children(row.raw()));
}

std::string Table::row_name(int row) const {
    std::string name = headers.empty() ? "" : " (" + told(rows.at(row).at(0)) + ")";
    return block.name + " row " + std::to_string(row + 1) + name;
}

Value Table::cell(int row, int column) const {
    return {rows.at(row).at(column), row_name(row) + " " + headers.at(column)};
}

Value Table::at(int row, const std::string &header) const {
    auto defined = block.columns.find(header);
    if (defined == block.columns.end())
        throw std::logic_error("no column " + header + " is defined for " + block.name);
    size_t column = std::ranges::find(headers, header) - headers.begin();
    return {column < headers.size() ? rows.at(row).at(column) : Node(),
            row_name(row) + " " + header, defined->second.rule};
}

std::map<std::string, int> Table::index() const {
    std::map<std::string, int> index;
    for (int row = 0; row < size(); row++) index.emplace(at(row, "name").text(), row);
    return index;
}

int find(const std::map<std::string, int> &index, const Value &name) {
    auto found = index.find(name.text());
    if (found == index.end()) name.refuse("names " + name.text() + ", which is not there");
    return found->second;
}

Document read_structure_document(std::string_view text, bool strict) {
    Document document(text, "the structure");
    Checker checker;
    Value root = document.root();
    if (root.is_map() && !root["metadata"].given() && !root["points"]["units"].given())
        checker.add("the structure", "is not a placed document: KiteGeometry.jl places a kite "
                                     "from a file of its own and writes the document that is "
                                     "read here, with to_yaml");
    checker.check(document.root(), structure_schema().root().raw());
    for (const Block &block : structure_blocks()) {
        Value table(entry(document.root().raw(), block.name), block.name);
        if (!table.given() || !table.is_map()) continue;
        checker.check_columns(table, entry(structure_columns()["columns"].raw(), block.name));
    }
    checker.judge();
    if (strict)
        for (const Block &block : structure_blocks()) {
            Table table(document, block.name);
            for (size_t k = 0; k < table.headers.size(); k++) {
                bool filled = false;
                for (int row = 0; row < table.size(); row++) filled |= table.cell(row, k).given();
                if (filled && !block.columns.contains(table.headers[k]))
                    checker.add(block.name, "has the column " + table.headers[k] + ", which "
                                                + home_of(table.headers[k]));
            }
        }
    Consistency(document, checker).check();
    checker.judge();
    return document;
}

Document read_settings_document(std::string_view text) {
    Node rule = settings_schema().root().raw();
    Document document(text, "the settings", rule);
    Checker checker;
    checker.check(document.root(), rule);
    checker.judge();
    return document;
}

std::string connectivity_sha(const Document &structure) {
    std::string connectivity;
    for (auto [rows, joining, ends] :
         {std::tuple("points", "segments", "points"), std::tuple("bodies", "tubes", "bodies"),
          std::tuple("points", "canopy_faces", "points")}) {
        Table table(structure, joining);
        std::map<std::string, int> index = Table(structure, rows).index();
        bool counts_joining = std::string(joining) == "canopy_faces";
        connectivity += std::to_string(counts_joining ? table.size() : index.size()) + ";";
        for (int row = 0; row < table.size(); row++) {
            std::string joined;
            for (const Value &end : table.at(row, ends).items())
                joined += (joined.empty() ? "" : ",") + std::to_string(find(index, end) + 1);
            connectivity += joined + ";";
        }
    }
    return sha256(connectivity);
}

} // namespace symawe
