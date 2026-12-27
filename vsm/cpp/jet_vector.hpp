/// Vectors that carry their derivatives in directions, and the arrays they come from.
#pragma once

#include <Eigen/Core>

#include "jet.hpp"

namespace vsm {

using Eigen::Vector3d;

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
    JetVector operator*(double factor) const { return {x * factor, y * factor, z * factor}; }
    Vector3d value() const { return {x.value(), y.value(), z.value()}; }
};

inline Jet<> dot(const JetVector &one, const JetVector &other) {
    return one.x * other.x + one.y * other.y + one.z * other.z;
}
inline JetVector cross(const JetVector &one, const JetVector &other) {
    return {one.y * other.z - one.z * other.y, one.z * other.x - one.x * other.z,
            one.x * other.y - one.y * other.x};
}
inline Jet<> norm(const JetVector &vector) { return sqrt(dot(vector, vector)); }
inline JetVector unit(const JetVector &vector) { return vector * norm(vector).inverse(); }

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

} // namespace vsm
