#include "section_aero.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "surface_pressure.hpp"

namespace vsm {

namespace {

/// Where a value lies on a grid: from node `low` on by `share` of the way to the next.
struct Place {
    int low;
    double share;
};

/// The place of `value` in ascending `grid`, extrapolated beyond its ends.
Place place_in(const VectorXd &grid, double value) {
    if (grid.size() == 1) return {0, 0};
    int next = std::upper_bound(grid.begin(), grid.end(), value) - grid.begin();
    int low = std::clamp<int>(next - 1, 0, grid.size() - 2);
    return {low, (value - grid(low)) / (grid(low + 1) - grid(low))};
}

/// Shares of a place's node and of the next one.
Eigen::RowVector2d shares(double share) { return {1 - share, share}; }

/// The sum of four columns of `table`, `column` and those `strides` further on, by `weights`.
VectorXd weighted(const MatrixXd &table, int column, const Eigen::Vector2i &strides,
                  const Eigen::Matrix2d &weights) {
    VectorXd sum = VectorXd::Zero(table.rows());
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            if (weights(i, j) != 0)
                sum += weights(i, j) * table.col(column + i * strides(0) + j * strides(1));
    return sum;
}

void check_grid(const VectorXd &grid, const char *what) {
    if (grid.size() < 1 || !std::ranges::is_sorted(grid, std::ranges::less_equal{}))
        throw std::invalid_argument(std::string("the ") + what + " of a table do not ascend");
}

void check_table(const MatrixXd &table, int rows, int columns, const char *what) {
    if (table.rows() != rows || table.cols() != columns)
        throw std::invalid_argument(std::string("a table of ") + what + " of " +
                                    std::to_string(table.rows()) + " x " +
                                    std::to_string(table.cols()) + ", where the grid has " +
                                    std::to_string(rows) + " x " + std::to_string(columns));
}

/// The mean of the numbers of `table` nearest to (`row`, `column`) in steps along rows and
/// columns, weighted by the inverse of their distance; not a number where it holds none.
double neighbour_mean(const Eigen::Ref<MatrixXd> &table, int row, int column) {
    for (int steps = 1; steps < table.rows() + table.cols() - 1; steps++) {
        double sum = 0, total_weight = 0;
        for (int i = 0; i < table.rows(); i++)
            for (int j = 0; j < table.cols(); j++) {
                int down = std::abs(i - row), across = std::abs(j - column);
                if (down + across != steps || std::isnan(table(i, j))) continue;
                double weight = 1 / std::hypot(down, across);
                sum += weight * table(i, j);
                total_weight += weight;
            }
        if (total_weight > 0) return sum / total_weight;
    }
    return std::nan("");
}

} // namespace

SectionAero::SectionAero(VectorXd alpha, VectorXd delta, MatrixXd x, MatrixXd y, MatrixXd cp,
                         MatrixXd cf)
    : alpha(std::move(alpha)), delta(std::move(delta)), x(std::move(x)), y(std::move(y)),
      cp(std::move(cp)), cf(std::move(cf)) {
    check_grid(this->alpha, "angles of attack");
    check_grid(this->delta, "deflections");
    int n_delta = this->delta.size(), n_states = this->alpha.size() * n_delta;
    check_table(this->x, n_nodes(), n_delta, "x");
    check_table(this->y, n_nodes(), n_delta, "y");
    check_table(this->cp, n_nodes(), n_states, "cp");
    check_table(this->cf, n_nodes(), n_states, "cf");
}

SurfaceState SectionAero::at(double alpha, double delta) const {
    Place pitch = place_in(this->alpha, alpha), turn = place_in(this->delta, delta);
    int n_alpha = this->alpha.size(), corner = pitch.low + n_alpha * turn.low;
    Eigen::RowVector2d along_pitch = shares(pitch.share), along_turn = shares(turn.share);
    Eigen::RowVector2d in_pitch = shares(std::clamp(pitch.share, 0.0, 1.0));
    Eigen::RowVector2d in_turn = shares(std::clamp(turn.share, 0.0, 1.0));
    // beyond both ranges the slopes of the grid's corner add up, without their product
    Eigen::Matrix2d weights = along_pitch.transpose() * in_turn +
                              in_pitch.transpose() * along_turn - in_pitch.transpose() * in_turn;
    Eigen::Matrix2d turned;
    turned << along_turn, 0, 0;
    return {{weighted(x, turn.low, {0, 1}, turned), weighted(y, turn.low, {0, 1}, turned)},
            weighted(cp, corner, {1, n_alpha}, weights),
            weighted(cf, corner, {1, n_alpha}, weights)};
}

SectionAero SectionAero::blended(const SectionAero &other, double share) const {
    if (alpha != other.alpha || delta != other.delta || n_nodes() != other.n_nodes())
        throw std::invalid_argument("two airfoils on different grids cannot be blended");
    auto blend = [&](const MatrixXd &own, const MatrixXd &others) -> MatrixXd {
        return share * own + (1 - share) * others;
    };
    return {alpha, delta, blend(x, other.x), blend(y, other.y), blend(cp, other.cp),
            blend(cf, other.cf)};
}

int fill_nans(Eigen::Ref<MatrixXd> table) {
    int n_filled = 0;
    for (int row = 0; row < table.rows(); row++)
        for (int column = 0; column < table.cols(); column++) {
            if (!std::isnan(table(row, column))) continue;
            table(row, column) = neighbour_mean(table, row, column);
            if (std::isnan(table(row, column)))
                throw std::invalid_argument("a table without a number");
            n_filled++;
        }
    return n_filled;
}

SectionSweep sweep_section(const NeuralFoil &network, const Contour &contour,
                           const VectorXd &alpha, const VectorXd &delta, double reynolds,
                           const SweepSettings &settings) {
    int n_alpha = alpha.size(), n_delta = delta.size();
    int n_nodes = 2 * settings.wrap.n_points - 1;
    MatrixXd cl(n_alpha, n_delta), cd = cl, cm = cl, confidence = cl;
    MatrixXd x(n_nodes, n_delta), y = x, cp(n_nodes, n_alpha * n_delta), cf = cp;
    for (int turn = 0; turn < n_delta; turn++) {
        DeformedSection section =
            deform_section(contour, delta(turn), settings.deflection, settings.wrap);
        x.col(turn) = section.contour.x;
        y.col(turn) = section.contour.y;
        cf.middleCols(turn * n_alpha, n_alpha).colwise() =
            section.contour.x.unaryExpr(
                [&](double fraction) { return flat_plate_friction(fraction, reynolds); }).eval();

        MatrixXf inputs(NeuralFoil::N_INPUTS, n_alpha);
        for (int pitch = 0; pitch < n_alpha; pitch++)
            inputs.col(pitch) = NeuralFoil::input_of(
                section.fit.parameters, {alpha(pitch), reynolds, settings.n_crit,
                                         settings.xtr_upper, settings.xtr_lower});
        NeuralFoilOutput output = network.evaluate(inputs);
        AirfoilCoefficients coefficients = output.coefficients();
        cl.col(turn) = coefficients.cl;
        cd.col(turn) = coefficients.cd;
        cm.col(turn) = coefficients.cm;
        confidence.col(turn) = coefficients.confidence;
        MatrixXd upper = output.edge_velocity(Side::UPPER);
        MatrixXd lower = output.edge_velocity(Side::LOWER);
        for (int pitch = 0; pitch < n_alpha; pitch++)
            cp.col(turn * n_alpha + pitch) = contour_pressure(
                section.contour, network.stations, upper.col(pitch), lower.col(pitch));
    }
    return {cl, cd, cm, confidence, SectionAero(alpha, delta, x, y, cp, cf)};
}

} // namespace vsm
