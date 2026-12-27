/// Whole wings as C functions: the inflow to their panels, what they are measured by, the start
/// of their circulation, and their loads added up.
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "errors.hpp"
#include "jet.hpp"

namespace vsm {
namespace {

using Eigen::Vector3d;
using Points = Eigen::Map<const Eigen::Matrix3Xd>;

/// Three numbers with their derivatives.
struct JetVector {
    Jet<> x, y, z;

    JetVector operator+(const JetVector &other) const {
        return {x + other.x, y + other.y, z + other.z};
    }
    JetVector operator-(const JetVector &other) const {
        return {x - other.x, y - other.y, z - other.z};
    }
    JetVector operator*(const Jet<> &factor) const { return {x * factor, y * factor, z * factor}; }
    Vector3d value() const { return {x.value(), y.value(), z.value()}; }
};

Jet<> dot(const JetVector &one, const JetVector &other) {
    return one.x * other.x + one.y * other.y + one.z * other.z;
}
JetVector cross(const JetVector &one, const JetVector &other) {
    return {one.y * other.z - one.z * other.y, one.z * other.x - one.x * other.z,
            one.x * other.y - one.y * other.x};
}
Jet<> norm(const JetVector &vector) { return sqrt(dot(vector, vector)); }
JetVector unit(const JetVector &vector) { return vector * norm(vector).inverse(); }

/// The arrays of a caller, read and written column by column with their derivatives.
class Slabs {
public:
    explicit Slabs(Directions directions) : directions(directions) {}

    Jet<> number(const double *data, int count, int index) const {
        Jet<>::Slabs slabs(slab_count(directions));
        for (int slab = 0; slab < slabs.size(); slab++) slabs(slab) = data[slab * count + index];
        return {directions, slabs};
    }
    JetVector vector(const double *data, int count, int index) const {
        return {number(data, 3 * count, 3 * index), number(data, 3 * count, 3 * index + 1),
                number(data, 3 * count, 3 * index + 2)};
    }
    Jet<> zero() const {
        return {directions, Jet<>::Slabs::Zero(slab_count(directions))};
    }
    JetVector zeros() const { return constant({0, 0, 0}); }
    JetVector constant(const Vector3d &value) const {
        return {zero() + value.x(), zero() + value.y(), zero() + value.z()};
    }

    void write(const Jet<> &number, double *data, int count, int index) const {
        for (int slab = 0; slab < number.size(); slab++) data[slab * count + index] = number[slab];
    }
    void write(const JetVector &vector, double *data, int count, int index) const {
        write(vector.x, data, 3 * count, 3 * index);
        write(vector.y, data, 3 * count, 3 * index + 1);
        write(vector.z, data, 3 * count, 3 * index + 2);
    }

private:
    Directions directions;
};

/// The directions that lift, drag and side force of an inflow act along.
struct LoadAxes {
    JetVector lift, drag, side;
};

LoadAxes load_axes(const JetVector &inflow, const JetVector &spanwise) {
    JetVector across = cross(inflow, spanwise);
    if (!(across.value().norm() > 0))
        throw std::invalid_argument("the inflow runs along the span: lift has no direction");
    JetVector lift = unit(across), drag = unit(inflow);
    return {lift, drag, cross(lift, drag)};
}

/// Whether `point`, in the plane of a triangle, lies in it.
bool lies_in(const Vector3d &point, const Vector3d &corner, const Vector3d &one,
             const Vector3d &other) {
    constexpr double TOLERANCE = 1e-8, SMALLEST = 1e-12;
    Vector3d u = one - corner, v = other - corner, w = point - corner;
    double uu = u.dot(u), uv = u.dot(v), vv = v.dot(v), wu = w.dot(u), wv = w.dot(v);
    double determinant = uu * vv - uv * uv;
    if (std::abs(determinant) < SMALLEST) return false;
    double s = (vv * wu - uv * wv) / determinant, t = (uu * wv - uv * wu) / determinant;
    return s >= -TOLERANCE && t >= -TOLERANCE && s + t <= 1 + TOLERANCE;
}

/// The area of the triangle between two sides; 0 without derivatives where it has none.
Jet<> triangle(const JetVector &one, const JetVector &other) {
    JetVector normal = cross(one, other);
    return normal.value().norm() > 0 ? norm(normal) * 0.5 : normal.x * 0;
}

} // namespace
} // namespace vsm

using namespace vsm;

int vsm_wind(vsm_directions directions, const double *speed, const double *alpha,
             const double *beta, double *wind) {
    return guarded([&] {
        Slabs slabs(directions);
        Jet<> attack = slabs.number(alpha, 1, 0), sideslip = slabs.number(beta, 1, 0);
        JetVector direction{cos(attack) * cos(sideslip), sin(sideslip),
                            sin(attack) * cos(sideslip)};
        slabs.write(direction * slabs.number(speed, 1, 0), wind, 1, 0);
    });
}

int vsm_inflow(int n, vsm_directions directions, const double *point, int n_winds,
               const double *wind, const double *rates, const double *about, double *inflow) {
    return guarded([&] {
        if (n_winds != 1 && n_winds != n)
            throw std::invalid_argument("the wind is one for all points or one for each");
        Slabs slabs(directions);
        JetVector turning = slabs.vector(rates, 1, 0), centre = slabs.vector(about, 1, 0);
        for (int i = 0; i < n; i++)
            slabs.write(slabs.vector(wind, n_winds, n_winds == 1 ? 0 : i)
                            - cross(turning, slabs.vector(point, n, i) - centre),
                        inflow, n, i);
    });
}

int vsm_mean_wind(int n, vsm_directions directions, const double *inflow, const double *chord,
                  const double *width, double *wind) {
    return guarded([&] {
        Slabs slabs(directions);
        Jet<> area = slabs.zero(), squares = area;
        JetVector mean = slabs.zeros();
        for (int i = 0; i < n; i++) {
            Jet<> own = slabs.number(chord, n, i) * slabs.number(width, n, i);
            JetVector flow = slabs.vector(inflow, n, i);
            area = area + own, squares = squares + own * dot(flow, flow);
            mean = mean + flow * own;
        }
        if (!(mean.value().norm() > 0))
            throw std::invalid_argument("the mean inflow to the panels has no direction");
        slabs.write(mean * (sqrt(squares / area) / norm(mean)), wind, 1, 0);
    });
}

int vsm_extent(int n, vsm_directions directions, const double *points, const double *direction,
               double *extent) {
    return guarded([&] {
        if (n < 1) throw std::invalid_argument("there is no point");
        Slabs slabs(directions);
        Vector3d along = Eigen::Map<const Vector3d>(direction).normalized();
        Eigen::VectorXd places = Points(points, 3, n).transpose() * along;
        int first, last;
        places.minCoeff(&first), places.maxCoeff(&last);
        slabs.write(dot(slabs.vector(points, n, last) - slabs.vector(points, n, first),
                        slabs.constant(along)), extent, 1, 0);
    });
}

int vsm_wing_area(int n_sections, vsm_directions directions, const double *le, const double *te,
                  const double *normal, double *area) {
    return guarded([&] {
        if (n_sections < 2) throw std::invalid_argument("a wing needs two sections");
        Slabs slabs(directions);
        Vector3d across = Vector3d::Zero();
        if (normal) across = Eigen::Map<const Vector3d>(normal).normalized();
        auto seen = [&](const double *edge, int section) {
            JetVector point = slabs.vector(edge, n_sections, section);
            return point - slabs.constant(across) * dot(point, slabs.constant(across));
        };
        Jet<> sum = slabs.zero();
        for (int k = 0; k + 1 < n_sections; k++) {
            JetVector corner = seen(le, k), diagonal = seen(te, k + 1) - corner;
            sum = sum + triangle(seen(te, k) - corner, diagonal)
                  + triangle(diagonal, seen(le, k + 1) - corner);
        }
        slabs.write(sum, area, 1, 0);
    });
}

int vsm_sum_loads(int n, vsm_directions directions, const double *point, const double *force,
                  const double *moment, const double *about, double *total_force,
                  double *total_moment) {
    return guarded([&] {
        Slabs slabs(directions);
        JetVector forces = slabs.zeros(), moments = forces, centre = slabs.vector(about, 1, 0);
        for (int i = 0; i < n; i++) {
            JetVector own = slabs.vector(force, n, i);
            forces = forces + own;
            moments = moments + cross(slabs.vector(point, n, i) - centre, own);
            if (moment) moments = moments + slabs.vector(moment, n, i);
        }
        slabs.write(forces, total_force, 1, 0);
        slabs.write(moments, total_moment, 1, 0);
    });
}

int vsm_load_components(int n, vsm_directions directions, const double *force,
                        const double *inflow, const double *spanwise, double *lift, double *drag,
                        double *side) {
    return guarded([&] {
        Slabs slabs(directions);
        JetVector span = slabs.constant(Eigen::Map<const Vector3d>(spanwise));
        for (int i = 0; i < n; i++) {
            LoadAxes axes = load_axes(slabs.vector(inflow, n, i), span);
            JetVector own = slabs.vector(force, n, i);
            slabs.write(dot(own, axes.lift), lift, n, i);
            slabs.write(dot(own, axes.drag), drag, n, i);
            slabs.write(dot(own, axes.side), side, n, i);
        }
    });
}

int vsm_centre_of_pressure(int n, vsm_directions directions, const double *corners,
                           const double *force, const double *moment, const double *about,
                           double *centre) {
    return guarded([&] {
        constexpr double SMALLEST_FORCE = 1e-12, PARALLEL = 1e-6;
        Slabs slabs(directions);
        slabs.write(slabs.constant(Vector3d::Constant(NAN)), centre, 1, 0);
        JetVector total = slabs.vector(force, 1, 0);
        if (!(total.value().norm() > SMALLEST_FORCE)) return;
        JetVector turned = cross(total, slabs.vector(moment, 1, 0));
        JetVector on_line = slabs.vector(about, 1, 0) + turned * dot(total, total).inverse();
        JetVector along = unit(total);
        for (int i = 0; i < n; i++) {
            std::array<Vector3d, 4> own;
            for (int k = 0; k < 4; k++) own[k] = slabs.vector(corners, 4 * n, 4 * i + k).value();
            JetVector corner = slabs.vector(corners, 4 * n, 4 * i);
            JetVector normal = cross(slabs.vector(corners, 4 * n, 4 * i + 1) - corner,
                                     slabs.vector(corners, 4 * n, 4 * i + 2) - corner);
            double size = normal.value().norm();
            Jet<> across = dot(normal, along);
            if (!(size > 0) || std::abs(across.value()) < PARALLEL * size) continue;
            JetVector met = on_line + along * (dot(normal, corner - on_line) / across);
            if (!lies_in(met.value(), own[0], own[1], own[2])
                && !lies_in(met.value(), own[0], own[2], own[3]))
                continue;
            slabs.write(met, centre, 1, 0);
            return;
        }
    });
}

int vsm_panel_centres_of_pressure(int n, vsm_directions directions, const vsm_panels *panels,
                                  double aero_centre, const double *force, const double *moment,
                                  const double *about, double *centre) {
    return guarded([&] {
        constexpr double SMALLEST_FORCE = 1e-12;
        Slabs slabs(directions);
        JetVector origin = slabs.vector(about, 1, 0);
        for (int i = 0; i < n; i++) {
            JetVector x = slabs.vector(panels->x, n, i), y = slabs.vector(panels->y, n, i);
            JetVector from = slabs.vector(panels->aero_centre, n, i);
            JetVector own = slabs.vector(force, n, i);
            slabs.write(from, centre, n, i);
            Jet<> across = dot(cross(x, own), y), chord = slabs.number(panels->chord, n, i);
            if (!std::isfinite(across.value()) || std::abs(across.value()) < SMALLEST_FORCE)
                continue;
            Jet<> pitching = dot(slabs.vector(moment, n, i) - cross(from - origin, own), y);
            Jet<> along = clamped(pitching / (across * chord), -aero_centre, 1 - aero_centre);
            slabs.write(from + x * (along * chord), centre, n, i);
        }
    });
}

int vsm_elliptic_circulation(int n, const double *point, int n_edges, const double *edge,
                             const double *spanwise, double peak, double *circulation) {
    return guarded([&] {
        Vector3d along = Eigen::Map<const Vector3d>(spanwise).normalized();
        Eigen::VectorXd edges = Points(edge, 3, n_edges).transpose() * along;
        double first = edges.minCoeff(), span = edges.maxCoeff() - first;
        if (!(span > 0)) throw std::invalid_argument("a wing without span has no ellipse");
        for (int i = 0; i < n; i++) {
            double from_tip = Eigen::Map<const Vector3d>(point + 3 * i).dot(along) - first;
            double place = 2 * from_tip / span - 1;
            circulation[i] = peak * std::sqrt(std::max(0.0, 1 - place * place));
        }
    });
}
