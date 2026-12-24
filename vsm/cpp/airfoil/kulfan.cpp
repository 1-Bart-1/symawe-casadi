#include "kulfan.hpp"

#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace vsm {

namespace {

constexpr double EPSILON = std::numeric_limits<double>::epsilon();
constexpr double FIT_RTOL = 1e-4; ///< singular values dropped below this over the largest

VectorXd cosine_stations(int n_stations) {
    return (1 - VectorXd::LinSpaced(n_stations, 0, std::numbers::pi).array().cos()) / 2;
}

/// `x (1 - x)^(n_weights + 0.5)`, the modification of the leading edge.
VectorXd leading_edge_basis(const VectorXd &x, int n_weights) {
    return x.array() * (1 - x.array()).max(0).pow(n_weights + 0.5);
}

/// The shortest least-squares solution without the directions `matrix` hardly resolves.
VectorXd truncated_least_squares(const MatrixXd &matrix, const VectorXd &heights,
                                 int &n_dropped) {
    Eigen::JacobiSVD<MatrixXd> svd(matrix, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const VectorXd &singular = svd.singularValues();
    int n_kept = (singular.array() > FIT_RTOL * singular(0)).count();
    n_dropped = singular.size() - n_kept;
    VectorXd along = svd.matrixU().leftCols(n_kept).transpose() * heights;
    return svd.matrixV().leftCols(n_kept) * along.cwiseQuotient(singular.head(n_kept));
}

MatrixXd ridge_projection(const VectorXd &x, int n_weights, double ridge) {
    MatrixXd shape = shape_matrix(x, n_weights);
    if (ridge == 0) return shape.completeOrthogonalDecomposition().pseudoInverse();
    double largest = Eigen::JacobiSVD<MatrixXd>(shape).singularValues()(0);
    MatrixXd normal = shape.transpose() * shape;
    normal.diagonal().array() += ridge * largest * largest;
    return normal.ldlt().solve(shape.transpose());
}

VectorXd checked_stations(int n_stations, int n_weights, double ridge) {
    if (n_weights < 1 || n_stations <= n_weights)
        throw std::invalid_argument("a Kulfan basis needs more stations than weights, not " +
                                    std::to_string(n_stations) + " and " +
                                    std::to_string(n_weights));
    if (!(ridge >= 0)) throw std::invalid_argument("the ridge of a Kulfan basis is negative");
    return cosine_stations(n_stations);
}

} // namespace

int Contour::leading_edge() const {
    int node;
    x.minCoeff(&node);
    return node;
}

void check_contour(const Contour &contour, int n_least) {
    if (contour.x.size() != contour.y.size())
        throw std::invalid_argument("a contour has " + std::to_string(contour.x.size()) +
                                    " x and " + std::to_string(contour.y.size()) + " y");
    if (contour.size() < n_least)
        throw std::invalid_argument("a contour of " + std::to_string(contour.size()) +
                                    " nodes, where " + std::to_string(n_least) +
                                    " are needed");
    if (!contour.x.allFinite() || !contour.y.allFinite())
        throw std::invalid_argument("a contour with a node that is not finite");
}

Contour normalized(const Contour &contour, Chord chord, ChordFrame *frame) {
    check_contour(contour, 2);
    int front = contour.leading_edge(), rear;
    contour.x.maxCoeff(&rear);
    double end_x = contour.x(rear), end_y = contour.y(rear);
    if (chord == Chord::TO_MIDDLE_OF_ENDS) {
        int last = contour.size() - 1;
        end_x = (contour.x(0) + contour.x(last)) / 2;
        end_y = (contour.y(0) + contour.y(last)) / 2;
        ((contour.x.array() - end_x).square() + (contour.y.array() - end_y).square())
            .maxCoeff(&front);
    }
    double along = end_x - contour.x(front), up = end_y - contour.y(front);
    double length = std::hypot(along, up);
    if (length == 0) throw std::invalid_argument("a contour without a chord");
    Eigen::ArrayXd x = contour.x.array() - contour.x(front);
    Eigen::ArrayXd y = contour.y.array() - contour.y(front);
    double cosine = along / length, sine = up / length;
    if (frame) *frame = {contour.x(front), contour.y(front), length, std::atan2(up, along)};
    return {(cosine * x + sine * y) / length, (cosine * y - sine * x) / length};
}

MatrixXd shape_matrix(const VectorXd &x, int n_weights) {
    MatrixXd shape(x.size(), n_weights);
    for (int node = 0; node < x.size(); node++) {
        double fraction = std::clamp(x(node), 0.0, 1.0);
        double inside = std::clamp(fraction, EPSILON, 1 - EPSILON);
        double power = std::sqrt(inside) * (1 - inside);
        for (int i = 0; i < n_weights; i++) {
            shape(node, i) = power;
            power *= fraction * (n_weights - 1 - i) / (i + 1);
        }
        power = 1;
        for (int i = n_weights - 1; i >= 0; i--) {
            shape(node, i) *= power;
            power *= 1 - fraction;
        }
    }
    return shape;
}

KulfanFit fit_kulfan(const Contour &contour, int n_weights, Chord chord) {
    if (n_weights < 1) throw std::invalid_argument("a Kulfan fit needs weights");
    check_contour(contour, 3);
    Contour unit = normalized(contour, chord);
    VectorXd x = unit.x.cwiseMax(0).cwiseMin(1);
    int n_upper = Contour{x, unit.y}.leading_edge() + 1, n_lower = x.size() - n_upper;

    MatrixXd shape = shape_matrix(x, n_weights);
    MatrixXd matrix = MatrixXd::Zero(x.size(), 2 * n_weights + 2);
    matrix.bottomLeftCorner(n_lower, n_weights) = shape.bottomRows(n_lower);
    matrix.block(0, n_weights, n_upper, n_weights) = shape.topRows(n_upper);
    matrix.col(2 * n_weights) = leading_edge_basis(x, n_weights);
    matrix.col(2 * n_weights + 1) << x.head(n_upper) / 2, -x.tail(n_lower) / 2;

    int n_dropped;
    VectorXd solved = truncated_least_squares(matrix, unit.y, n_dropped);
    double te_thickness = solved(2 * n_weights + 1);
    if (te_thickness < 0) {
        solved = truncated_least_squares(matrix.leftCols(2 * n_weights + 1), unit.y, n_dropped);
        te_thickness = 0;
    }
    return {{solved.segment(n_weights, n_weights), solved.head(n_weights),
             solved(2 * n_weights), te_thickness},
            n_dropped};
}

Contour contour_of(const KulfanParameters &parameters, int n_points) {
    if (n_points < 2) throw std::invalid_argument("a contour needs two points per surface");
    VectorXd x = cosine_stations(n_points);
    int n_upper = parameters.upper_weights.size(), n_lower = parameters.lower_weights.size();
    VectorXd shared = parameters.leading_edge_weight * leading_edge_basis(x, n_upper);
    VectorXd half_edge = x * parameters.te_thickness / 2;
    VectorXd upper = shape_matrix(x, n_upper) * parameters.upper_weights + shared + half_edge;
    VectorXd lower = shape_matrix(x, n_lower) * parameters.lower_weights + shared - half_edge;
    Contour contour{VectorXd(2 * n_points - 1), VectorXd(2 * n_points - 1)};
    contour.x << x.reverse(), x.tail(n_points - 1);
    contour.y << upper.reverse(), lower.tail(n_points - 1);
    return contour;
}

ChordLine chord_line(const VectorXd &x, const VectorXd &deflection) {
    if (x.size() != deflection.size() || x.size() < 1)
        throw std::invalid_argument("a deflection of " + std::to_string(deflection.size()) +
                                    " values at " + std::to_string(x.size()) + " stations");
    int last = x.size() - 1;
    double span = x(last) - x(0);
    if (std::abs(span) < EPSILON) return {deflection(0), 0};
    double slope = (deflection(last) - deflection(0)) / span;
    return {deflection(0) - slope * x(0), slope};
}

VectorXd chord_residual(const VectorXd &x, const VectorXd &deflection) {
    ChordLine line = chord_line(x, deflection);
    return deflection.array() - (line.offset + line.slope * x.array());
}

KulfanBasis::KulfanBasis(int n_stations, int n_weights, double ridge)
    : x(checked_stations(n_stations, n_weights, ridge)),
      projection(ridge_projection(x, n_weights, ridge)) {}

KulfanParameters KulfanBasis::deform(const KulfanParameters &base, const VectorXd &upper,
                                     const VectorXd &lower) const {
    if (base.upper_weights.size() != projection.rows() ||
        base.lower_weights.size() != projection.rows())
        throw std::invalid_argument("an airfoil of " +
                                    std::to_string(base.upper_weights.size()) +
                                    " weights on a basis of " +
                                    std::to_string(projection.rows()));
    return {base.upper_weights + projection * chord_residual(x, upper),
            base.lower_weights + projection * chord_residual(x, lower),
            base.leading_edge_weight, base.te_thickness};
}

VectorXd resampled_deflection(const VectorXd &fractions, const VectorXd &deflections,
                              const VectorXd &x) {
    if (fractions.size() != deflections.size())
        throw std::invalid_argument(std::to_string(fractions.size()) + " chord fractions for " +
                                    std::to_string(deflections.size()) + " deflections");
    if (fractions.size() == 0) return VectorXd::Zero(x.size());
    std::vector<int> order(fractions.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, {}, [&](int point) { return fractions(point); });
    for (std::size_t i = 1; i < order.size(); i++)
        if (fractions(order[i]) == fractions(order[i - 1]))
            throw std::invalid_argument("two deflections at the chord fraction " +
                                        std::to_string(fractions(order[i])));
    VectorXd resampled(x.size());
    for (int station = 0; station < x.size(); station++) {
        auto next = std::ranges::lower_bound(order, x(station), {},
                                             [&](int point) { return fractions(point); });
        if (next == order.begin() || next == order.end()) {
            resampled(station) = deflections(next == order.end() ? order.back() : *next);
            continue;
        }
        int before = next[-1], after = *next;
        double share = (x(station) - fractions(before)) / (fractions(after) - fractions(before));
        resampled(station) = (1 - share) * deflections(before) + share * deflections(after);
    }
    return resampled;
}

} // namespace vsm
