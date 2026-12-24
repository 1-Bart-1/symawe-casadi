/// What a run may change in flight: the members of a system that are parameters of its model.
#pragma once

#include <variant>
#include <vector>

#include "system.hpp"

namespace symawe {

/// A member of a kind of component and the name the kernels read it by.
template <typename Component>
struct Held {
    const char *name;
    std::variant<double Component::*, bool Component::*, Vector2d Component::*,
                 Vector3d Component::*, Symmetric Component::*>
        member;
};

/// The parameters of a kind of component: each is the field `p.<PREFIX><name>`, a column per
/// component, that starts at what the system gives.
template <typename Component>
struct Parameters;

template <>
struct Parameters<Environment> {
    static constexpr const char *PREFIX = "";
    static inline const std::vector<Held<Environment>> LIST = {
        {"wind_ground", &Environment::wind_ground},
        {"g", &Environment::g},
        {"cd_tether", &Environment::cd_tether}};
};

template <>
struct Parameters<Point> {
    static constexpr const char *PREFIX = "";
    static inline const std::vector<Held<Point>> LIST = {
        {"extra_mass", &Point::extra_mass},
        {"apparent_mass", &Point::apparent_mass},
        {"area", &Point::area},
        {"drag_coeff", &Point::drag_coeff},
        {"damping_b", &Point::damping_b},
        {"damping_w", &Point::damping_w},
        {"external_force", &Point::external_force},
        {"fix_static", &Point::fix_static},
        {"fix_sphere", &Point::fix_sphere}};
};

template <>
struct Parameters<Segment> {
    static constexpr const char *PREFIX = "";
    static inline const std::vector<Held<Segment>> LIST = {
        {"rest_length", &Segment::rest_length},
        {"diameter", &Segment::diameter},
        {"density", &Segment::density},
        {"unit_stiffness", &Segment::unit_stiffness},
        {"unit_damping", &Segment::unit_damping},
        {"compression_frac", &Segment::compression_frac},
        {"compression_damping_frac", &Segment::compression_damping_frac}};
};

template <>
struct Parameters<Pulley> {
    static constexpr const char *PREFIX = "pulley_";
    static inline const std::vector<Held<Pulley>> LIST = {
        {"length", &Pulley::length},
        {"efficiency", &Pulley::efficiency},
        {"damping", &Pulley::damping},
        {"friction_epsilon", &Pulley::friction_epsilon},
        {"brake", &Pulley::brake}};
};

template <>
struct Parameters<Winch> {
    static constexpr const char *PREFIX = "winch_";
    static inline const std::vector<Held<Winch>> LIST = {
        {"drum_radius", &Winch::drum_radius},
        {"gear_ratio", &Winch::gear_ratio},
        {"inertia", &Winch::inertia},
        {"coulomb_friction", &Winch::coulomb_friction},
        {"viscous_friction", &Winch::viscous_friction},
        {"friction_epsilon", &Winch::friction_epsilon},
        {"brake", &Winch::brake},
        {"speed_controlled", &Winch::speed_controlled},
        {"max_vel", &Winch::max_vel},
        {"position_gain", &Winch::position_gain},
        {"velocity_gain", &Winch::velocity_gain}};
};

template <>
struct Parameters<Body> {
    static constexpr const char *PREFIX = "body_";
    static inline const std::vector<Held<Body>> LIST = {
        {"mass", &Body::mass},
        {"inertia", &Body::inertia},
        {"com_offset", &Body::com_offset},
        {"apparent_mass", &Body::apparent_mass},
        {"external_force", &Body::external_force},
        {"external_force_b", &Body::external_force_b},
        {"external_moment_b", &Body::external_moment_b},
        {"angular_damping", &Body::angular_damping},
        {"damping_b", &Body::damping_b},
        {"damping_w", &Body::damping_w},
        {"fix_static", &Body::fix_static},
        {"fix_sphere", &Body::fix_sphere}};
};

template <>
struct Parameters<Tube> {
    static constexpr const char *PREFIX = "tube_";
    static inline const std::vector<Held<Tube>> LIST = {
        {"axial_stiffness", &Tube::axial_stiffness},
        {"shear_stiffness", &Tube::shear_stiffness},
        {"torsion_stiffness", &Tube::torsion_stiffness},
        {"bending_stiffness_y", &Tube::bending_stiffness_y},
        {"bending_stiffness_z", &Tube::bending_stiffness_z},
        {"damping", &Tube::damping}};
};

template <>
struct Parameters<Wing> {
    static constexpr const char *PREFIX = "wing_";
    static inline const std::vector<Held<Wing>> LIST = {
        {"wind_disturbance", &Wing::wind_disturbance},
        {"wagner_gains", &Wing::wagner_gains},
        {"wagner_rates", &Wing::wagner_rates},
        {"drag_corr", &Wing::drag_corr},
        {"drag_frac", &Wing::drag_frac}};
};

template <>
struct Parameters<Station> {
    static constexpr const char *PREFIX = "station_";
    static inline const std::vector<Held<Station>> LIST = {
        {"twist", &Station::twist},
        {"moment_frac", &Station::moment_frac},
        {"damping", &Station::damping},
        {"stiffness", &Station::stiffness},
        {"mass", &Station::mass},
        {"area", &Station::area}};
};

template <>
struct Parameters<Flap> {
    static constexpr const char *PREFIX = "flap_";
    static inline const std::vector<Held<Flap>> LIST = {{"rest_angle", &Flap::rest_angle}};
};

/// The member `held` of every one of `list`, a column each.
template <typename Component>
Eigen::MatrixXd values_of(const std::vector<Component> &list, const Held<Component> &held) {
    return std::visit(
        [&](auto member) {
            using Value = std::remove_cvref_t<decltype(list[0].*member)>;
            Eigen::MatrixXd values;
            if constexpr (std::is_arithmetic_v<Value>) {
                values.resize(1, list.size());
                for (size_t k = 0; k < list.size(); k++) values(0, k) = list[k].*member;
            } else {
                values.resize(Value::RowsAtCompileTime, list.size());
                for (size_t k = 0; k < list.size(); k++) values.col(k) = list[k].*member;
            }
            return values;
        },
        held.member);
}

/// The names of the components of `list`.
template <typename Component>
std::vector<std::string> names_of(const std::vector<Component> &list) {
    std::vector<std::string> names;
    for (const Component &one : list) names.push_back(one.name);
    return names;
}

/// Call `with(field, values, names)` for every parameter `p.*` of the components of `system`,
/// the names being those of the components its columns belong to.
template <typename With>
void for_each_parameter(const KiteSystem &system, With with) {
    auto of_kind = [&]<typename Component>(const std::vector<Component> &list,
                                           const std::vector<std::string> &names) {
        for (const Held<Component> &held : Parameters<Component>::LIST)
            with(std::string("p.") + Parameters<Component>::PREFIX + held.name,
                 values_of(list, held), names);
    };
    of_kind(std::vector{system.environment}, {"environment"});
    of_kind(system.points, names_of(system.points));
    of_kind(system.segments, names_of(system.segments));
    of_kind(system.pulleys, names_of(system.pulleys));
    of_kind(system.winches, names_of(system.winches));
    of_kind(system.bodies, names_of(system.bodies));
    of_kind(system.tubes, names_of(system.tubes));
    of_kind(system.stations, names_of(system.stations));
    of_kind(system.flaps, names_of(system.flaps));
    std::vector<Wing> wings;
    if (system.wing) wings.push_back(*system.wing);
    of_kind(wings, names_of(wings));
    if (system.environment.wind_field == WindField::PER_POINT) {
        with("p.wind", values_of(system.points, {"wind", &Point::wind}), names_of(system.points));
        with("p.wing_wind", values_of(wings, {"wind", &Wing::wind}), names_of(wings));
    }
}

} // namespace symawe
