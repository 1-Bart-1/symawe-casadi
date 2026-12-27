/// A number that carries its derivatives in directions.
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>

#include "directions.hpp"

namespace vsm {

/// The `Size` of a `Jet` of no more than `most` slabs, two or more, which keeps them in itself.
constexpr int at_most(int most) { return -most; }

/// A number and its first and second derivatives, in the slabs of an array of one number. `Size`
/// is how many those are, where that or the most of them is known when compiling.
template <int Size = Eigen::Dynamic>
class Jet {
public:
    using Slabs = Eigen::Array<double, (Size > 0 ? Size : Eigen::Dynamic), 1, Eigen::ColMajor,
                               (Size < Eigen::Dynamic ? -Size : Size), 1>;

    Jet(Directions directions, Slabs slabs) : directions(directions), slabs(std::move(slabs)) {}
    /// A constant, in the directions of `like`.
    Jet(double value, const Jet &like)
        : directions(like.directions), slabs(Slabs::Zero(like.slabs.size())) {
        slabs(0) = value;
    }

    double operator[](int slab) const { return slabs(slab); }
    double value() const { return slabs(0); }
    int size() const { return slabs.size(); }

    /// A function of this number whose value, slope and curvature here are given.
    Jet mapped(double value, double slope, double curvature) const {
        Jet result(directions, slope * slabs);
        int inner = 1 + directions.first;
        for (int second = 1; second <= directions.second; second++)
            for (int first = 1; first < inner; first++)
                result.slabs(second * inner + first) +=
                    curvature * slabs(first) * slabs(second * inner);
        result.slabs(0) = value;
        return result;
    }
    Jet inverse() const {
        double inverted = 1 / value();
        return mapped(inverted, -inverted * inverted, 2 * inverted * inverted * inverted);
    }

    Jet operator-() const { return {directions, -slabs}; }
    Jet operator+(const Jet &other) const { return {directions, slabs + other.slabs}; }
    Jet operator-(const Jet &other) const { return {directions, slabs - other.slabs}; }
    Jet operator*(const Jet &other) const {
        if constexpr (Size == 1) return {directions, slabs * other.slabs};
        Jet product(0, *this);
        for_products(directions, [&](int slab, int one, int another) {
            product.slabs(slab) += slabs(one) * other.slabs(another);
        });
        return product;
    }
    Jet operator/(const Jet &other) const { return *this * other.inverse(); }
    Jet operator+(double shift) const { return *this + Jet(shift, *this); }
    Jet operator-(double shift) const { return *this + -shift; }
    Jet operator*(double factor) const { return {directions, factor * slabs}; }
    Jet operator/(double divisor) const { return *this * (1 / divisor); }
    friend Jet operator+(double shift, const Jet &jet) { return jet + shift; }
    friend Jet operator-(double from, const Jet &jet) { return -jet + from; }
    friend Jet operator*(double factor, const Jet &jet) { return jet * factor; }
    friend Jet operator/(double dividend, const Jet &jet) { return jet.inverse() * dividend; }

private:
    Directions directions;
    Slabs slabs;
};

template <int Size>
Jet<Size> sin(const Jet<Size> &angle) {
    double sine = std::sin(angle.value());
    return angle.mapped(sine, std::cos(angle.value()), -sine);
}
template <int Size>
Jet<Size> cos(const Jet<Size> &angle) {
    double cosine = std::cos(angle.value());
    return angle.mapped(cosine, -std::sin(angle.value()), -cosine);
}
template <int Size>
Jet<Size> pow(const Jet<Size> &base, double exponent) {
    double power = std::pow(base.value(), exponent), slope = exponent * power / base.value();
    return base.mapped(power, slope, slope * (exponent - 1) / base.value());
}
template <int Size>
Jet<Size> sqrt(const Jet<Size> &square) {
    double root = std::sqrt(square.value()), slope = 0.5 * root / square.value();
    return square.mapped(root, slope, -0.5 * slope / square.value());
}

inline double value_of(double number) { return number; }
template <int Size>
double value_of(const Jet<Size> &number) {
    return number.value();
}
/// `value` as a number of the kind of `like`.
inline double constant(double value, double) { return value; }
template <int Size>
Jet<Size> constant(double value, const Jet<Size> &like) {
    return {value, like};
}
template <typename Number>
Number clamped(const Number &number, double least, double most) {
    if (value_of(number) < least) return constant(least, number);
    return value_of(number) > most ? constant(most, number) : number;
}
template <typename Number>
const Number &larger(const Number &one, const Number &other) {
    return value_of(one) < value_of(other) ? other : one;
}

} // namespace vsm
