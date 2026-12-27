#include "polar_files.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "arrow.hpp"

namespace vsm {
namespace {

constexpr double DEGREE = M_PI / 180;

/// What `read` makes of the bytes of the file at `path`, which an error names.
template <typename Read>
auto read_file(const std::string &path, Read &&read) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::invalid_argument("cannot open " + path);
    std::string bytes(std::istreambuf_iterator<char>(file), {});
    try {
        return read(bytes);
    } catch (const std::exception &error) {
        throw std::invalid_argument(path + ": " + error.what());
    }
}

std::string_view trimmed(std::string_view text) {
    constexpr const char *BLANK = " \t\r\n";
    std::size_t first = text.find_first_not_of(BLANK);
    if (first == std::string_view::npos) return {};
    return text.substr(first, text.find_last_not_of(BLANK) - first + 1);
}

std::vector<std::string> split(std::string_view line, char mark) {
    std::vector<std::string> fields;
    for (std::size_t from = 0; from <= line.size();) {
        std::size_t to = std::min(line.find(mark, from), line.size());
        fields.emplace_back(trimmed(line.substr(from, to - from)));
        from = to + 1;
    }
    return fields;
}

std::optional<double> number_in(std::string_view text) {
    text = trimmed(text);
    if (text.starts_with('+')) text.remove_prefix(1);
    double number;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), number);
    if (error != std::errc() || end != text.data() + text.size()) return {};
    return number;
}

double need_number(std::string_view text) {
    if (std::optional<double> number = number_in(text)) return *number;
    throw std::invalid_argument("'" + std::string(text) + "' is not a number");
}

/// The fields of every line that is not blank, all as many.
std::vector<std::vector<std::string>> rows_of_csv(const std::string &bytes) {
    std::istringstream lines(bytes);
    std::vector<std::vector<std::string>> rows;
    for (std::string line; std::getline(lines, line);) {
        if (trimmed(line).empty()) continue;
        rows.push_back(split(line, ','));
        if (rows.back().size() != rows.front().size())
            throw std::invalid_argument("line " + std::to_string(rows.size()) + " has "
                                        + std::to_string(rows.back().size()) + " fields, not "
                                        + std::to_string(rows.front().size()));
    }
    if (rows.size() < 2) throw std::invalid_argument("the table has no rows");
    return rows;
}

NumberTable read_csv(const std::string &bytes) {
    std::vector<std::vector<std::string>> rows = rows_of_csv(bytes);
    NumberTable table{rows.front(), MatrixXd(rows.size() - 1, rows.front().size())};
    for (int row = 0; row < table.values.rows(); row++)
        for (int column = 0; column < table.values.cols(); column++)
            table.values(row, column) = need_number(rows[row + 1][column]);
    return table;
}

/// A table of numbers, its angles in radians and in columns of their own.
struct AngleTable {
    VectorXd alpha, delta; ///< of each row
    std::vector<std::string> names;
    MatrixXd values;

    VectorXd column(const std::string &name) const {
        auto found = std::ranges::find(names, name);
        if (found == names.end())
            found = std::ranges::find_if(names, [&](const std::string &longer) {
                return longer.find(name) != std::string::npos;
            });
        if (found == names.end()) throw std::invalid_argument("there is no column " + name);
        return values.col(found - names.begin());
    }
};

AngleTable by_angles(NumberTable table) {
    AngleTable found;
    found.delta = VectorXd::Zero(table.values.rows());
    int n_values = 0;
    MatrixXd values(table.values.rows(), table.values.cols());
    for (int k = 0; k < table.values.cols(); k++) {
        std::string name = table.names[k];
        std::ranges::transform(name, name.begin(),
                               [](unsigned char letter) { return std::tolower(letter); });
        if (name == "alpha") found.alpha = DEGREE * table.values.col(k);
        else if (name == "delta") found.delta = DEGREE * table.values.col(k);
        else found.names.push_back(name), values.col(n_values++) = table.values.col(k);
    }
    if (!found.alpha.size()) throw std::invalid_argument("there is no column alpha");
    found.values = values.leftCols(n_values);
    return found;
}

AngleTable read_angle_table(const std::string &path) {
    return read_file(path, [&](const std::string &bytes) {
        return by_angles(path.ends_with(".arrow") ? read_arrow(bytes) : read_csv(bytes));
    });
}

/// The different ones of `values`, rising.
VectorXd levels(const VectorXd &values) {
    std::vector<double> sorted(values.begin(), values.end());
    std::ranges::sort(sorted);
    auto doubles = std::ranges::unique(sorted);
    sorted.erase(doubles.begin(), doubles.end());
    return Eigen::Map<VectorXd>(sorted.data(), sorted.size());
}

int level_of(const VectorXd &levels, double value) {
    return std::ranges::lower_bound(levels, value) - levels.begin();
}

/// The rows of `table` in which all the coefficients are numbers.
AngleTable complete_rows(const AngleTable &table) {
    MatrixXd wanted(table.values.rows(), 3);
    int filled = 0;
    for (const char *name : {"cl", "cd", "cm"}) wanted.col(filled++) = table.column(name);
    std::vector<int> rows;
    for (int row = 0; row < wanted.rows(); row++)
        if (!wanted.row(row).hasNaN()) rows.push_back(row);
    if (rows.empty()) throw std::invalid_argument("the polar holds no numbers");
    return {table.alpha(rows), table.delta(rows), {"cl", "cd", "cm"},
            wanted(rows, Eigen::all)};
}

void fill(PolarTable &polar) {
    for (MatrixXd *table : {&polar.cl, &polar.cd, &polar.cm}) fill_nans(*table);
}

/// A matrix with the deflections and angles of attack [rad] it is labelled with.
struct LabelledMatrix {
    VectorXd alpha, delta;
    MatrixXd values;
};

/// The angle in a label such as α=2.0°.
double angle_in(const std::string &label) {
    constexpr std::string_view DEGREE_SIGN = "°";
    std::size_t from = label.find('='), to = label.find(DEGREE_SIGN);
    if (from == std::string::npos || to == std::string::npos || to < from)
        throw std::invalid_argument("'" + label + "' is no angle such as α=2.0°");
    return DEGREE * need_number(std::string_view(label).substr(from + 1, to - from - 1));
}

LabelledMatrix read_labelled(const std::string &path) {
    return read_file(path, [](const std::string &bytes) {
        std::vector<std::vector<std::string>> rows = rows_of_csv(bytes);
        int n_alpha = rows.size() - 1, n_delta = rows.front().size() - 1;
        LabelledMatrix matrix{VectorXd(n_alpha), VectorXd(n_delta), MatrixXd(n_alpha, n_delta)};
        for (int k = 0; k < n_delta; k++) matrix.delta(k) = angle_in(rows[0][k + 1]);
        for (int row = 0; row < n_alpha; row++) {
            matrix.alpha(row) = angle_in(rows[row + 1][0]);
            for (int k = 0; k < n_delta; k++)
                matrix.values(row, k) = need_number(rows[row + 1][k + 1]);
        }
        return matrix;
    });
}

/// How the file of a contour is marked that is deflected by `delta` [rad].
std::string deflection_mark(double delta) {
    std::ostringstream degrees;
    degrees << std::round(delta / DEGREE * 1000) / 1000;
    std::string mark = "_d" + degrees.str();
    std::ranges::replace(mark, '-', 'm');
    std::ranges::replace(mark, '.', 'p');
    return mark;
}

/// What the rows of a table over `grid` are multiplied by for those at `wanted`, held at the ends
/// of the grid or going on beyond them.
MatrixXd interpolation(const VectorXd &grid, const VectorXd &wanted, bool held) {
    MatrixXd weights = MatrixXd::Zero(wanted.size(), grid.size());
    for (int k = 0; k < wanted.size(); k++) {
        GridPlace place = place_in(grid, wanted(k));
        double share = held ? std::clamp(place.share, 0.0, 1.0) : place.share;
        weights(k, place.low) = 1 - share;
        if (share != 0) weights(k, place.low + 1) = share;
    }
    return weights;
}

} // namespace

PolarTable PolarTable::at(const VectorXd &wanted_alpha, const VectorXd &wanted_delta) const {
    if (same_grid(wanted_alpha, alpha) && same_grid(wanted_delta, delta)) return *this;
    MatrixXd held = interpolation(alpha, wanted_alpha, true);
    MatrixXd going_on = interpolation(alpha, wanted_alpha, false);
    MatrixXd turned = interpolation(delta, wanted_delta, false).transpose();
    PolarTable found{wanted_alpha, wanted_delta, held * cl * turned, going_on * cd * turned,
                     held * cm * turned};
    for (int row = 0; row < wanted_alpha.size(); row++)
        if (wanted_alpha(row) < alpha(0) || wanted_alpha(row) > alpha(alpha.size() - 1))
            found.cd.row(row) = found.cd.row(row).cwiseMax(0);
    return found;
}

PolarTable PolarTable::blended(const PolarTable &other, double share) const {
    auto of_both = [](const VectorXd &one, const VectorXd &two) {
        if (same_grid(one, two)) return one;
        for (const VectorXd *own : {&one, &two})
            if (std::ranges::adjacent_find(*own, std::greater_equal<>()) != own->end())
                throw std::invalid_argument("the angles of a polar do not ascend, so it cannot be "
                                            "read at those of another");
        std::vector<double> angles(one.begin(), one.end());
        angles.insert(angles.end(), two.begin(), two.end());
        return different_angles(std::move(angles));
    };
    VectorXd all_alpha = of_both(alpha, other.alpha), all_delta = of_both(delta, other.delta);
    PolarTable one = at(all_alpha, all_delta), two = other.at(all_alpha, all_delta);
    auto mixed = [&](const MatrixXd &first, const MatrixXd &second) -> MatrixXd {
        return share * first + (1 - share) * second;
    };
    return {all_alpha, all_delta, mixed(one.cl, two.cl), mixed(one.cd, two.cd),
            mixed(one.cm, two.cm)};
}

VectorXd different_angles(std::vector<double> angles) {
    constexpr double SAME_ANGLE = 1e-9; // [rad]
    std::ranges::sort(angles);
    auto same = [](double one, double next) { return next - one < SAME_ANGLE; };
    angles.erase(std::unique(angles.begin(), angles.end(), same), angles.end());
    return Eigen::Map<VectorXd>(angles.data(), angles.size());
}

PolarTable read_polar(const std::string &path) {
    AngleTable table = read_angle_table(path);
    try {
        VectorXd delta = levels(table.delta);
        if (delta.size() == 1) table = complete_rows(table);
        VectorXd alpha = levels(table.alpha);
        MatrixXd unknown = MatrixXd::Constant(alpha.size(), delta.size(), NAN);
        PolarTable polar{alpha, delta, unknown, unknown, unknown};
        for (auto [name, grid] : {std::pair("cl", &polar.cl), std::pair("cd", &polar.cd),
                                  std::pair("cm", &polar.cm)}) {
            VectorXd values = table.column(name);
            for (int row = 0; row < values.size(); row++)
                (*grid)(level_of(alpha, table.alpha(row)), level_of(delta, table.delta(row))) =
                    values(row);
        }
        fill(polar);
        return polar;
    } catch (const std::exception &error) {
        throw std::invalid_argument(path + ": " + error.what());
    }
}

PolarTable read_polar_matrices(const std::string &cl, const std::string &cd,
                               const std::string &cm) {
    LabelledMatrix lift = read_labelled(cl);
    PolarTable polar{lift.alpha, lift.delta, lift.values, {}, {}};
    for (auto [path, table] : {std::pair(cd, &polar.cd), std::pair(cm, &polar.cm)}) {
        LabelledMatrix matrix = read_labelled(path);
        if (!same_grid(matrix.alpha, lift.alpha) || !same_grid(matrix.delta, lift.delta))
            throw std::invalid_argument(path + ": the angles are not those of " + cl);
        *table = matrix.values;
    }
    fill(polar);
    return polar;
}

Contour read_contour(const std::string &path) {
    return read_file(path, [](const std::string &bytes) {
        std::istringstream lines(bytes);
        std::vector<double> x, y;
        for (std::string line; std::getline(lines, line);) {
            for (char mark : {',', ';'}) std::ranges::replace(line, mark, ' ');
            std::istringstream fields(line);
            std::string first, second;
            if (!(fields >> first >> second)) continue;
            std::optional<double> along = number_in(first), up = number_in(second);
            if (!along || !up || !std::isfinite(*along) || !std::isfinite(*up)) continue;
            x.push_back(*along), y.push_back(*up);
        }
        if (x.empty()) throw std::invalid_argument("there are no coordinates");
        int n = x.size();
        return Contour{Eigen::Map<VectorXd>(x.data(), n), Eigen::Map<VectorXd>(y.data(), n)};
    });
}

SectionAero read_surface(const std::string &contour, const std::string &cp,
                         const std::string &cf) {
    AngleTable pressure = read_angle_table(cp), friction = read_angle_table(cf);
    if (!same_grid(friction.alpha, pressure.alpha) || !same_grid(friction.delta, pressure.delta)
        || friction.values.cols() != pressure.values.cols())
        throw std::invalid_argument(cf + ": the angles or nodes are not those of " + cp);
    VectorXd alpha = levels(pressure.alpha), delta = levels(pressure.delta);
    int n_nodes = pressure.values.cols(), n_alpha = alpha.size(), n_delta = delta.size();
    if (pressure.alpha.size() != n_alpha * n_delta)
        throw std::invalid_argument(cp + ": not every angle of attack is there at every "
                                         "deflection");
    MatrixXd x(n_nodes, n_delta), y = x;
    std::string stem = contour.substr(0, contour.rfind(".dat"));
    for (int k = 0; k < n_delta; k++) {
        std::string path =
            delta(k) == 0 ? contour : stem + deflection_mark(delta(k)) + ".dat";
        Contour deflected = read_contour(path);
        if (deflected.size() != n_nodes)
            throw std::invalid_argument(path + ": has " + std::to_string(deflected.size())
                                        + " nodes, not the " + std::to_string(n_nodes) + " of "
                                        + cp);
        x.col(k) = deflected.x, y.col(k) = deflected.y;
    }
    MatrixXd of_pressure(n_nodes, n_alpha * n_delta), of_friction = of_pressure;
    for (int row = 0; row < pressure.alpha.size(); row++) {
        int state = level_of(alpha, pressure.alpha(row))
                    + n_alpha * level_of(delta, pressure.delta(row));
        of_pressure.col(state) = pressure.values.row(row);
        of_friction.col(state) = friction.values.row(row);
    }
    for (MatrixXd *table : {&of_pressure, &of_friction})
        for (int node = 0; node < n_nodes; node++) {
            MatrixXd of_node = table->row(node).reshaped(n_alpha, n_delta);
            if (fill_nans(of_node)) table->row(node) = of_node.reshaped();
        }
    return {alpha, delta, x, y, of_pressure, of_friction};
}

} // namespace vsm
