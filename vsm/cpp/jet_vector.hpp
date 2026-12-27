/// Vectors that carry their derivatives in directions, and the arrays they come from.
#pragma once

#include <Eigen/Core>

#include "jet.hpp"

namespace vsm {

using Eigen::Vector3d;

/// Three numbers with their derivatives.
template <int Size = Eigen::Dynamic>
struct JetVector {
    Jet<Size> x, y, z;

    JetVector operator+(const JetVector &other) const {
        return {x + other.x, y + other.y, z + other.z};
    }
    JetVector operator-(const JetVector &other) const {
        return {x - other.x, y - other.y, z - other.z};
    }
    JetVector operator*(const Jet<Size> &factor) const {
        return {x * factor, y * factor, z * factor};
    }
    JetVector operator*(double factor) const { return {x * factor, y * factor, z * factor}; }
    Vector3d value() const { return {x.value(), y.value(), z.value()}; }
};
template <int Size>
JetVector(Jet<Size>, Jet<Size>, Jet<Size>) -> JetVector<Size>;

template <int Size>
Jet<Size> dot(const JetVector<Size> &one, const JetVector<Size> &other) {
    return one.x * other.x + one.y * other.y + one.z * other.z;
}
template <int Size>
JetVector<Size> cross(const JetVector<Size> &one, const JetVector<Size> &other) {
    return {one.y * other.z - one.z * other.y, one.z * other.x - one.x * other.z,
            one.x * other.y - one.y * other.x};
}
template <int Size>
Jet<Size> norm(const JetVector<Size> &vector) {
    return sqrt(dot(vector, vector));
}
template <int Size>
JetVector<Size> unit(const JetVector<Size> &vector) {
    return vector * norm(vector).inverse();
}

/// The arrays of a caller, read and written column by column with their derivatives, in `Size`
/// slabs where that is known when compiling.
template <int Size>
class Slabs {
public:
    explicit Slabs(Directions directions) : directions(directions) {}

    const Directions directions;

    Jet<Size> number(const double *data, int count, int index) const {
        typename Jet<Size>::Slabs slabs(slab_count(directions));
        for (int slab = 0; slab < slabs.size(); slab++) slabs(slab) = data[slab * count + index];
        return {directions, slabs};
    }
    JetVector<Size> vector(const double *data, int count, int index) const {
        return {number(data, 3 * count, 3 * index), number(data, 3 * count, 3 * index + 1),
                number(data, 3 * count, 3 * index + 2)};
    }
    Jet<Size> zero() const {
        return {directions, Jet<Size>::Slabs::Zero(slab_count(directions))};
    }
    JetVector<Size> zeros() const { return constant({0, 0, 0}); }
    JetVector<Size> constant(const Vector3d &value) const {
        return {zero() + value.x(), zero() + value.y(), zero() + value.z()};
    }

    void write(const Jet<Size> &number, double *data, int count, int index) const {
        for (int slab = 0; slab < number.size(); slab++) data[slab * count + index] = number[slab];
    }
    void write(const JetVector<Size> &vector, double *data, int count, int index) const {
        write(vector.x, data, 3 * count, 3 * index);
        write(vector.y, data, 3 * count, 3 * index + 1);
        write(vector.z, data, 3 * count, 3 * index + 2);
    }
};

/// Call `action` with the `Slabs` of `directions`, which are one without any.
template <typename Action>
void with_slabs(Directions directions, Action &&action) {
    constexpr int FEW = 16;
    if (directions.first == 0 && directions.second == 0) action(Slabs<1>(directions));
    else if (slab_count(directions) <= FEW) action(Slabs<at_most(FEW)>(directions));
    else action(Slabs<Eigen::Dynamic>(directions));
}

} // namespace vsm
