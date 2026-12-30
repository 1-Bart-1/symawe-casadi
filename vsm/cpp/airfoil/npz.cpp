#include "npz.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <regex>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace vsm {

namespace {

using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

constexpr std::uint32_t ZIP_ENTRY = 0x04034b50; ///< signature of a member's header
constexpr std::uint16_t ZIP64_SIZES = 1; ///< id of the extra field of 64-bit sizes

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

template <typename Number>
Eigen::MatrixXd matrix_of(std::string_view numbers, int rows, int columns, bool by_columns) {
    std::vector<Number> read(std::size_t(rows) * columns);
    std::string_view bytes = part(numbers, 0, read.size() * sizeof(Number));
    std::ranges::copy(bytes, reinterpret_cast<char *>(read.data()));
    std::vector<double> wide(read.begin(), read.end());
    if (by_columns) return Eigen::Map<Eigen::MatrixXd>(wide.data(), rows, columns);
    return Eigen::Map<RowMajor>(wide.data(), rows, columns);
}

/// The array of a .npy file, whose header is a Python dictionary after ten bytes, or twelve from
/// version 2 on.
Eigen::MatrixXd array_of(std::string_view npy) {
    if (part(npy, 0, 6) != "\x93NUMPY") throw std::invalid_argument("a member is no .npy file");
    bool is_first_version = npy.at(6) == 1;
    std::size_t start = is_first_version ? 10 : 12;
    std::size_t size = is_first_version ? number_at<std::uint16_t>(npy, 8)
                                        : number_at<std::uint32_t>(npy, 8);
    std::string header(part(npy, start, size));
    static const std::regex layout(
        R"('descr': '<f([48])', 'fortran_order': (True|False), 'shape': \((\d+),(?: (\d+))?\))");
    std::smatch found;
    if (!std::regex_search(header, found, layout))
        throw std::invalid_argument("an array that is no vector or matrix of floats: " + header);
    int rows = std::stoi(found[3]), columns = found[4].matched ? std::stoi(found[4]) : 1;
    std::string_view numbers = npy.substr(start + size);
    bool by_columns = found[2] == "True";
    return found[1] == "4" ? matrix_of<float>(numbers, rows, columns, by_columns)
                           : matrix_of<double>(numbers, rows, columns, by_columns);
}

/// Size of a member, from the extra field of its header where it is not in the header itself.
std::size_t member_size(std::string_view extra, std::uint32_t in_header) {
    if (in_header != 0xffffffff) return in_header;
    for (std::size_t at = 0; at < extra.size(); at += 4 + number_at<std::uint16_t>(extra, at + 2))
        if (number_at<std::uint16_t>(extra, at) == ZIP64_SIZES)
            return number_at<std::uint64_t>(extra, at + 4);
    throw std::invalid_argument("a member without a size");
}

std::map<std::string, Eigen::MatrixXd> arrays_of(std::string_view zip) {
    std::map<std::string, Eigen::MatrixXd> arrays;
    std::size_t at = 0;
    while (number_at<std::uint32_t>(zip, at) == ZIP_ENTRY) {
        std::uint16_t flags = number_at<std::uint16_t>(zip, at + 6);
        if (number_at<std::uint16_t>(zip, at + 8) != 0 || (flags & 8) != 0)
            throw std::invalid_argument("the file is compressed or streamed; write it again "
                                        "with numpy.savez(path, **numpy.load(path))");
        std::size_t name_size = number_at<std::uint16_t>(zip, at + 26);
        std::size_t extra_size = number_at<std::uint16_t>(zip, at + 28);
        std::string name(part(zip, at + 30, name_size));
        std::string_view extra = part(zip, at + 30 + name_size, extra_size);
        std::size_t size = member_size(extra, number_at<std::uint32_t>(zip, at + 22));
        std::size_t start = at + 30 + name_size + extra_size;
        arrays[name.substr(0, name.rfind(".npy"))] = array_of(part(zip, start, size));
        at = start + size;
    }
    if (arrays.empty()) throw std::invalid_argument("the file is no .npz archive");
    return arrays;
}

} // namespace

std::map<std::string, Eigen::MatrixXd> read_npz(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::invalid_argument("cannot open " + path);
    std::string bytes(std::istreambuf_iterator<char>(file), {});
    try {
        return arrays_of(bytes);
    } catch (const std::exception &error) {
        throw std::invalid_argument(path + ": " + error.what());
    }
}

} // namespace vsm
