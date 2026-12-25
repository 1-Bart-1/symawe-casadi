/// Reads the tables of numbers that Arrow.jl writes.
#pragma once

#include <Eigen/Core>
#include <string>
#include <string_view>
#include <vector>

namespace vsm {

/// Columns of numbers under their names.
struct NumberTable {
    std::vector<std::string> names;
    Eigen::MatrixXd values; ///< (rows, columns)
};

/// The table in the `bytes` of an Arrow file or stream. Every column holds floats of 4 or 8 bytes
/// or, in each row, a list of as many of them, which is as many columns; the entry `columns` of
/// the metadata names those, separated by commas, else they are n0, n1 and so on. Throws on
/// anything else and on compressed or missing values.
NumberTable read_arrow(std::string_view bytes);

} // namespace vsm
