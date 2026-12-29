/// Sections laid over a wing and turned about its span.
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "errors.hpp"
#include "instances.hpp"
#include "vortex_step_method.h"
#include "vortices.h"

namespace vsm {
namespace {

using Edge = Eigen::Map<const Eigen::Matrix3Xd>;

/// Sections between given ones: the first of the two and its share.
struct Laid {
    std::vector<int> left;
    std::vector<double> weight;
};

/// `n` + 1 sections along the quarter-chord line through `nodes`.
Laid lay_along(const Eigen::Matrix3Xd &nodes, int n, bool cosine) {
    int last = nodes.cols() - 2;
    std::vector<double> length = {0};
    for (int k = 0; k <= last; k++)
        length.push_back(length.back() + (nodes.col(k + 1) - nodes.col(k)).norm());
    Laid laid;
    for (int i = 0, k = 0; i <= n; i++) {
        double share = cosine ? 0.5 * (1 - std::cos(M_PI * i / n)) : double(i) / n;
        double at = share * length.back();
        while (k < last && length[k + 1] < at) k++;
        double along = i == n ? 1 : (at - length[k]) / (length[k + 1] - length[k]);
        laid.left.push_back(k);
        laid.weight.push_back(1 - along);
    }
    return laid;
}

Laid split(int n_given, int n) {
    int pairs = n_given - 1, parts = n / pairs;
    if (n % pairs)
        throw std::invalid_argument(std::to_string(n) + " panels are not a multiple of the "
                                    + std::to_string(pairs) + " given");
    Laid laid;
    laid.left.reserve(n + 1), laid.weight.reserve(n + 1);
    for (int i = 0; i <= n; i++) {
        int left = std::min(i / parts, pairs - 1);
        laid.left.push_back(left);
        laid.weight.push_back(1 - double(i - left * parts) / parts);
    }
    return laid;
}

/// Turn the chords of the sections `first` to `last` between the given sections `left` and
/// `left` + 1 so that the trailing edge over them is longer than straight by `billowing`;
/// `swell` is room to work in.
void billow(const Edge &le, const Edge &te, int left, double billowing, int first, int last,
            const Eigen::Matrix3Xd &le_out, Eigen::Matrix3Xd &te_out,
            std::vector<double> &swell) {
    Vector3d span = le.col(left) - le.col(left + 1);
    Vector3d axis = span.normalized();
    swell.clear(); // of each section: none at the given ones, all halfway between them
    for (int section = first; section <= last; section++) {
        double at = (le_out.col(section) - le.col(left + 1)).dot(axis) / span.norm();
        swell.push_back(std::sin(M_PI * at));
    }
    auto turned = [&](int section, double amplitude) -> Vector3d {
        Eigen::AngleAxisd turn(-amplitude * swell[section - first], axis);
        return le_out.col(section) + turn * (te_out.col(section) - le_out.col(section));
    };
    auto arc = [&](double amplitude) {
        Vector3d before = te.col(left);
        double length = 0;
        for (int section = first; section <= last; section++) {
            Vector3d here = turned(section, amplitude);
            length += (here - before).norm();
            before = here;
        }
        return length + (te.col(left + 1) - before).norm();
    };
    double straight = (te.col(left) - te.col(left + 1)).norm();
    if (straight < 1e-12) return;
    double wanted = straight / (1 - billowing);
    double amplitude = 2 * std::sqrt(billowing / (1 - billowing));
    for (int iteration = 0; iteration < 50; iteration++) {
        double length = arc(amplitude), step = 1e-8 * std::max(1.0, amplitude);
        double excess = length - wanted;
        if (std::fabs(excess) < 1e-12 * wanted) break;
        double slope = (arc(amplitude + step) - length) / step;
        if (std::fabs(slope) < 1e-30) break;
        amplitude = std::max(0.0, amplitude - excess / slope);
    }
    std::vector<Vector3d> found;
    found.reserve(last - first + 1);
    for (int section = first; section <= last; section++)
        found.push_back(turned(section, amplitude));
    for (int section = first; section <= last; section++)
        te_out.col(section) = found[section - first];
}

/// The direction the points `le` spread most in, towards `spanwise`.
Vector3d line_of(const Eigen::Matrix3Xd &centred, const Vector3d &spanwise) {
    constexpr double SQUARE = 1e-8; // to the span, below which it does not say which way
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spread(centred * centred.transpose());
    if (!(spread.eigenvalues()(2) > 1e-24)) // [m^2]
        throw std::invalid_argument("the sections coincide, so they have no order along a span");
    Vector3d line = spread.eigenvectors().col(2);
    double along = line.dot(spanwise);
    if (std::fabs(along) < SQUARE) {
        int largest;
        line.cwiseAbs().maxCoeff(&largest);
        along = line(largest);
    }
    return along < 0 ? Vector3d(-line) : line;
}

} // namespace
} // namespace vsm

using namespace vsm;

int vsm_order_sections(int n, const double *le_data, const double *spanwise, int *order) {
    return guarded([&] {
        if (n < 1) throw std::invalid_argument("a wing needs a section");
        std::iota(order, order + n, 0);
        if (n == 1) return;
        Edge le(le_data, 3, n);
        Eigen::Matrix3Xd centred = le.colwise() - le.rowwise().mean();
        Eigen::RowVectorXd place =
            line_of(centred, Eigen::Map<const Vector3d>(spanwise)).transpose() * centred;
        std::iter_swap(order, std::max_element(order, order + n, [&](int one, int other) {
                           return place(one) < place(other);
                       }));
        for (int k = 1; k < n; k++) {
            std::sort(order + k, order + n); // of sections as near, the first given
            auto distance = [&](int i) { return (le.col(i) - le.col(order[k - 1])).norm(); };
            std::iter_swap(order + k,
                           std::min_element(order + k, order + n, [&](int one, int other) {
                               return distance(one) < distance(other);
                           }));
        }
    });
}

int vsm_refine(int n_given, const double *le_data, const double *te_data, int n_panels, int spacing,
               double billowing, double *le_out, double *te_out, int *left, double *weight) {
    return guarded([&] {
        if (n_given < 2 || n_panels < 1)
            throw std::invalid_argument("a wing needs two sections and a panel");
        if (!(billowing >= 0 && billowing < 1) || (billowing > 0 && spacing != VSM_SPLIT))
            throw std::invalid_argument("billowing is from 0 to 1, of panels that are split");
        Edge le(le_data, 3, n_given), te(te_data, 3, n_given);
        if (spacing != VSM_UNIFORM && spacing != VSM_COSINE && spacing != VSM_SPLIT)
            throw std::invalid_argument("there is no such spacing");
        Laid laid = spacing == VSM_SPLIT ? split(n_given, n_panels)
                                         : lay_along(0.75 * le + 0.25 * te, n_panels,
                                                     spacing == VSM_COSINE);
        Eigen::Matrix3Xd new_le(3, n_panels + 1), new_te(3, n_panels + 1);
        for (int i = 0; i <= n_panels; i++) {
            int k = laid.left[i];
            double w = laid.weight[i];
            Vector3d chord_1 = te.col(k) - le.col(k), chord_2 = te.col(k + 1) - le.col(k + 1);
            // direction and length of the chord each change evenly
            Vector3d along = (w * chord_1.stableNormalized()
                              + (1 - w) * chord_2.stableNormalized()).stableNormalized();
            Vector3d chord = (w * chord_1.norm() + (1 - w) * chord_2.norm()) * along;
            Vector3d quarter = w * (le.col(k) + 0.25 * chord_1)
                               + (1 - w) * (le.col(k + 1) + 0.25 * chord_2);
            bool given = w == 1 || w == 0;
            new_le.col(i) = given ? Vector3d(le.col(w == 1 ? k : k + 1)) : quarter - 0.25 * chord;
            new_te.col(i) = given ? Vector3d(te.col(w == 1 ? k : k + 1)) : quarter + 0.75 * chord;
        }
        std::vector<double> swell;
        if (int parts = n_panels / (n_given - 1); billowing > 0 && parts > 1)
            for (int k = 0; k < n_given - 1; k++)
                billow(le, te, k, billowing, k * parts + 1, (k + 1) * parts - 1, new_le, new_te,
                       swell);
        std::copy_n(new_le.data(), new_le.size(), le_out);
        std::copy_n(new_te.data(), new_te.size(), te_out);
        std::copy(laid.left.begin(), laid.left.end(), left);
        std::copy(laid.weight.begin(), laid.weight.end(), weight);
    });
}

int vsm_follow_sections(int n_given, const double *le_data, const double *te_data, int n,
                        const double *le, const double *te, int *left, double *weight) {
    return guarded([&] {
        constexpr double CLOSER = 1e-24; // [m^2] than the bay before
        if (n_given < 2 || n < 2) throw std::invalid_argument("a wing needs two sections");
        auto quarter = [](const double *front, const double *rear, int count) -> Eigen::Matrix3Xd {
            return 0.75 * Edge(front, 3, count) + 0.25 * Edge(rear, 3, count);
        };
        Eigen::Matrix3Xd given = quarter(le_data, te_data, n_given), wanted = quarter(le, te, n);
        for (int i = 0; i < n; i++) {
            double nearest = std::numeric_limits<double>::infinity();
            for (int k = 0; k < n_given - 1; k++) {
                Vector3d bay = given.col(k + 1) - given.col(k);
                Vector3d along = wanted.col(i) - given.col(k);
                double length = bay.squaredNorm();
                double share = length > 1e-30 ? std::clamp(along.dot(bay) / length, 0.0, 1.0) : 0;
                double distance = (along - share * bay).squaredNorm();
                if (distance < nearest - CLOSER)
                    nearest = distance, left[i] = k, weight[i] = 1 - share;
            }
        }
        left[0] = 0, weight[0] = 1;
        left[n - 1] = n_given - 2, weight[n - 1] = 0;
    });
}

int vsm_twist(int n, vsm_directions directions, const double *le, const double *te,
              const double *angle, double *te_out) {
    return guarded([&] {
        if (n < 2) throw std::invalid_argument("the span needs two sections");
        Indices before = range(n, -1), after = range(n, 1);
        before.front() = 0, after.back() = n - 1;
        std::vector<double> is_first(n, 0.0), is_last(n, 0.0);
        is_first.front() = is_last.back() = 1;
        auto out = slabs(3, n, directions);
        add_kernel({kernel_twisted_edge, kernel_twisted_edge_tangent}, n, directions,
                   {{"le", {le, 3, n, {}}}, {"te", {te, 3, n, {}}}, {"before", {le, 3, n, before}},
                    {"after", {le, 3, n, after}}, {"angle", {angle, 1, n, {}}}},
                   {{"is_first", is_first}, {"is_last", is_last}},
                   {{"te", {out.data(), 3, n, {}}}});
        std::ranges::copy(out, te_out);
    });
}
