/// Reads the arrays numpy's `savez` writes.
#pragma once

#include <Eigen/Core>
#include <map>
#include <string>

namespace vsm {

/// The arrays of an uncompressed .npz file by name, vectors as one column. Reads little-endian
/// floats of 4 and 8 bytes in at most two dimensions; throws on anything else.
std::map<std::string, Eigen::MatrixXd> read_npz(const std::string &path);

} // namespace vsm
