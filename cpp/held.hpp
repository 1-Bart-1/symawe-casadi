/// What may change in a model: the members of a system that it holds as numbers of its own.
#pragma once

#include <variant>
#include <vector>

#include "laws.hpp"
#include "system.hpp"

namespace symawe {

/// A member of a kind of component and the name the kernels read it by.
template <typename Component>
struct Held {
    const char *name;
    std::variant<double Component::*, Flag Component::*, Choice Component::*,
                 Vector2d Component::*, Vector3d Component::*, Vector4d Component::*,
                 Symmetric Component::*>
        member;
};

template <typename Component>
using HeldList = std::vector<Held<Component>>;

/// The numbers of a kind of component that a model starts with as the system gives them, a column
/// per component. Each parameter is the field `p.<PREFIX><name>`; each constant, to which no
/// derivative is taken, the field `c.<PREFIX><name>`.
template <typename Component>
struct Parameters;

template <>
struct Parameters<Environment> {
    static constexpr const char *PREFIX = "";
    static inline const HeldList<Environment> LIST = {
        {"wind_ground", &Environment::wind_ground},
        {"g", &Environment::g}};
    static inline const HeldList<Environment> CONSTANTS = {
        {"profile_law", &Environment::profile_law},
        {"h_ref", &Environment::h_ref},
        {"alpha", &Environment::alpha},
        {"z0", &Environment::z0},
        {"rho_0", &Environment::rho_0},
        {"temp_ref", &Environment::temp_ref},
        {"height_ground", &Environment::height_ground}};
};

template <>
struct Parameters<Point> {
    static constexpr const char *PREFIX = "";
    static inline const HeldList<Point> LIST = {
        {"extra_mass", &Point::extra_mass},
        {"apparent_mass", &Point::apparent_mass},
        {"area", &Point::area},
        {"drag_coeff", &Point::drag_coeff},
        {"damping_b", &Point::damping_b},
        {"damping_w", &Point::damping_w},
        {"external_force", &Point::external_force},
        {"fix_static", &Point::fix_static},
        {"fix_sphere", &Point::fix_sphere}};
    static inline const HeldList<Point> CONSTANTS = {};
};

template <>
struct Parameters<Segment> {
    static constexpr const char *PREFIX = "";
    static inline const HeldList<Segment> LIST = {
        {"rest_length", &Segment::rest_length},
        {"diameter", &Segment::diameter},
        {"density", &Segment::density},
        {"cd_tether", &Segment::cd_tether},
        {"friction_coeff", &Segment::friction_coeff},
        {"unit_stiffness", &Segment::unit_stiffness},
        {"unit_damping", &Segment::unit_damping},
        {"compression_frac", &Segment::compression_frac},
        {"compression_damping_frac", &Segment::compression_damping_frac}};
    static inline const HeldList<Segment> CONSTANTS = {{"has_drag", &Segment::has_drag},
                                                       {"has_spring", &Segment::has_spring}};
};

template <>
struct Parameters<Face> {
    static constexpr const char *PREFIX = "face_";
    static inline const HeldList<Face> LIST = {
        {"rest_lengths", &Face::rest_lengths},
        {"stiffness", &Face::stiffness},
        {"poisson_ratio", &Face::poisson_ratio},
        {"damping", &Face::damping},
        {"areal_density", &Face::areal_density}};
    static inline const HeldList<Face> CONSTANTS = {};
};

template <>
struct Parameters<Pulley> {
    static constexpr const char *PREFIX = "pulley_";
    static inline const HeldList<Pulley> LIST = {
        {"length", &Pulley::length},
        {"efficiency", &Pulley::efficiency},
        {"damping", &Pulley::damping},
        {"friction_epsilon", &Pulley::friction_epsilon},
        {"brake", &Pulley::brake}};
    static inline const HeldList<Pulley> CONSTANTS = {};
};

template <>
struct Parameters<Winch> {
    static constexpr const char *PREFIX = "winch_";
    static inline const HeldList<Winch> LIST = {
        {"drum_radius", &Winch::drum_radius},
        {"gear_ratio", &Winch::gear_ratio},
        {"inertia", &Winch::inertia},
        {"coulomb_friction", &Winch::coulomb_friction},
        {"viscous_friction", &Winch::viscous_friction},
        {"friction_epsilon", &Winch::friction_epsilon},
        {"brake", &Winch::brake},
        {"speed_controlled", &Winch::speed_controlled}};
    static inline const HeldList<Winch> CONSTANTS = {};
};

template <>
struct Parameters<Body> {
    static constexpr const char *PREFIX = "body_";
    static inline const HeldList<Body> LIST = {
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
    static inline const HeldList<Body> CONSTANTS = {};
};

template <>
struct Parameters<Tube> {
    static constexpr const char *PREFIX = "tube_";
    static inline const HeldList<Tube> LIST = {
        {"axial_stiffness", &Tube::axial_stiffness},
        {"shear_stiffness", &Tube::shear_stiffness},
        {"torsion_stiffness", &Tube::torsion_stiffness},
        {"bending_stiffness_y", &Tube::bending_stiffness_y},
        {"bending_stiffness_z", &Tube::bending_stiffness_z},
        {"damping", &Tube::damping}};
    static inline const HeldList<Tube> CONSTANTS = {{"shear_coeff", &Tube::shear_coeff},
                                                    {"anchor_a", &Tube::anchor_a},
                                                    {"anchor_b", &Tube::anchor_b}};
};

template <>
struct Parameters<Wing> {
    static constexpr const char *PREFIX = "wing_";
    static inline const HeldList<Wing> LIST = {
        {"wind_disturbance", &Wing::wind_disturbance},
        {"wagner_gains", &Wing::wagner_gains},
        {"wagner_rates", &Wing::wagner_rates},
        {"drag_corr", &Wing::drag_corr},
        {"drag_frac", &Wing::drag_frac}};
    static inline const HeldList<Wing> CONSTANTS = {
        {"turned_by_stations", &Wing::turned_by_stations}};
};

template <>
struct Parameters<Station> {
    static constexpr const char *PREFIX = "station_";
    static inline const HeldList<Station> LIST = {
        {"twist", &Station::twist},
        {"moment_frac", &Station::moment_frac},
        {"damping", &Station::damping},
        {"stiffness", &Station::stiffness},
        {"mass", &Station::mass},
        {"area", &Station::area}};
    static inline const HeldList<Station> CONSTANTS = {{"leading_edge", &Station::leading_edge},
                                                       {"chord", &Station::chord},
                                                       {"spanwise", &Station::spanwise}};
};

template <>
struct Parameters<Flap> {
    static constexpr const char *PREFIX = "flap_";
    static inline const HeldList<Flap> LIST = {{"rest_angle", &Flap::rest_angle}};
    static inline const HeldList<Flap> CONSTANTS = {{"axis", &Flap::axis},
                                                    {"chord_a", &Flap::chord_a},
                                                    {"chord_b", &Flap::chord_b}};
};

/// The member `held` of every one of `list`, a column each.
template <typename Component>
Eigen::MatrixXd values_of(const std::vector<Component> &list, const Held<Component> &held) {
    return std::visit(
        [&](auto member) {
            using Value = std::remove_cvref_t<decltype(list[0].*member)>;
            Eigen::MatrixXd values;
            if constexpr (std::is_convertible_v<Value, double>) {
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

/// Call `with(field, values, names)` for every parameter `p.*` of the components of `system`, or
/// every constant `c.*` where `constant`, the names being those of the components its columns
/// belong to. The own numbers of the laws that winches, segments and tubes follow are among them.
template <typename With>
void for_each_held(const KiteSystem &system, bool constant, With with) {
    std::string prefix = constant ? "c." : "p.";
    auto of_kind = [&]<typename Component>(const std::vector<Component> &list,
                                           const std::vector<std::string> &names) {
        using Of = Parameters<Component>;
        for (const Held<Component> &held : constant ? Of::CONSTANTS : Of::LIST)
            with(prefix + Of::PREFIX + held.name, values_of(list, held), names);
    };
    auto of_laws = [&]<typename Component>(const std::vector<Component> &list) {
        for (const auto &[name, values] : law_numbers(list, constant))
            with(prefix + Parameters<Component>::PREFIX + name, values, names_of(list));
    };
    of_kind(std::vector{system.environment}, {"environment"});
    of_kind(system.points, names_of(system.points));
    of_kind(system.segments, names_of(system.segments));
    of_kind(system.faces, names_of(system.faces));
    of_kind(system.pulleys, names_of(system.pulleys));
    of_kind(system.winches, names_of(system.winches));
    of_kind(system.bodies, names_of(system.bodies));
    of_kind(system.tubes, names_of(system.tubes));
    of_kind(system.stations, names_of(system.stations));
    of_kind(system.flaps, names_of(system.flaps));
    of_laws(system.segments);
    of_laws(system.winches);
    of_laws(system.tubes);
    const std::vector<Wing> &wings = system.wings;
    of_kind(wings, names_of(wings));
    of_laws(wings);
    if (!constant && system.environment.wind_field == WindField::PER_POINT) {
        with("p.wind", values_of(system.points, {"wind", &Point::wind}), names_of(system.points));
        with("p.wing_wind", values_of(wings, {"wind", &Wing::wind}), names_of(wings));
    }
}

} // namespace symawe
