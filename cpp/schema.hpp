/// Documents held to the definitions in schema/, which the library carries: awesIO's of a
/// structure as it is, and this library's own of further columns and of the settings.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "document.hpp"

namespace symawe {

/// The texts of the files in schema/.
extern const char *const STRUCTURE_SCHEMA, *const STRUCTURE_COLUMNS, *const SETTINGS_SCHEMA;

/// A column that a block of structure documents may have.
struct Column {
    std::string unit;
    Node rule;             ///< that has the default of its values, if any
    std::string reference; ///< the block whose rows it names, if any
};

/// A table of structure documents.
struct Block {
    std::string name;
    bool required;                     ///< whether every document has it
    std::vector<std::string> leading;  ///< the columns it starts with
    std::map<std::string, Column> columns;
};

/// The tables that structure documents may have, in order.
const std::vector<Block> &structure_blocks();
const Block &structure_block(const std::string &name);
/// The definition of the settings, with `movedKeys` for those of KiteUtils.jl that it has not.
const Document &settings_schema();
/// The version of awesIO's definition.
std::string awesio_version();

/// A block of a structure document. One that the document does not have is empty.
class Table {
public:
    Table(const Document &document, const std::string &block);
    int size() const { return rows.size(); }
    /// The value of `row` under a `header` that is defined for the block; its default, if any,
    /// where the document has none.
    Value at(int row, const std::string &header) const;
    /// The value of `row` in `column` of the document.
    Value cell(int row, int column) const;
    std::string row_name(int row) const;
    /// The row each name under the header `name` stands in.
    std::map<std::string, int> index() const;

    std::vector<std::string> headers, units;

private:
    const Block &block;
    std::vector<std::vector<Node>> rows;
};

/// The entry of `index` that `name` names; throws where there is none.
int find(const std::map<std::string, int> &index, const Value &name);

/// The document `text`, refused with all that is wrong with it unless it is a structure document:
/// as awesIO's own validator does, and where names are taken twice or not there, its
/// `n_points` or `connectivity_sha` is of another structure, or the values of a further column
/// are not what this library defines. A column that neither defines is refused too, or with
/// `strict` false let be.
Document read_structure_document(std::string_view text, bool strict);
/// The document `text`, refused with all that is wrong with it unless it holds settings.
Document read_settings_document(std::string_view text);

/// The hash of a structure's connectivity: for points, bodies and canopy faces in turn, their
/// count and the one-based rows each segment, tube or face joins.
std::string connectivity_sha(const Document &structure);

} // namespace symawe
