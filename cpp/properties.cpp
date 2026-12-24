#include "properties.hpp"

#include <algorithm>
#include <functional>
#include <optional>
#include <set>
#include <stdexcept>

#include "elimination.hpp"
#include "held.hpp"

namespace symawe {
namespace {

/// Where a system holds some numbers.
struct Place {
    double *numbers;
    int size = 1, count = 1;
};

Place place_of(double &number) { return {&number}; }
template <typename Value>
Place place_of(Stored<Value> &choice) { return {&choice.number}; }
template <int N>
Place place_of(Eigen::Matrix<double, N, 1> &vector) { return {vector.data(), N}; }

template <typename Component, typename Value>
PropertyKind kind_of(Value Component::*) {
    return std::is_same_v<Value, Flag>     ? PropertyKind::FLAG
           : std::is_same_v<Value, Choice> ? PropertyKind::CHOICE
                                           : PropertyKind::NUMBER;
}

/// A property of a kind of component: where a system holds it, and the fields that a model may
/// have it in, the first that can be changed there being its own.
struct Row {
    std::string name;
    std::function<Place(KiteSystem &, int)> in_system; ///< none where only a model has it
    std::vector<std::string> fields;
    std::string hint = {}; ///< what to change instead, where it cannot be
    Indices WingPart::*of_all = nullptr; ///< the columns of a wing that are its own, if many
    bool places = false; ///< whether a system holds it even where its model has it otherwise
    PropertyKind kind = PropertyKind::NUMBER;
};
using Rows = std::vector<Row>;

std::vector<Point> &list_of(KiteSystem &system, Point *) { return system.points; }
std::vector<Segment> &list_of(KiteSystem &system, Segment *) { return system.segments; }
std::vector<Pulley> &list_of(KiteSystem &system, Pulley *) { return system.pulleys; }
std::vector<Tether> &list_of(KiteSystem &system, Tether *) { return system.tethers; }
std::vector<Winch> &list_of(KiteSystem &system, Winch *) { return system.winches; }
std::vector<Body> &list_of(KiteSystem &system, Body *) { return system.bodies; }
std::vector<Tube> &list_of(KiteSystem &system, Tube *) { return system.tubes; }
std::vector<Station> &list_of(KiteSystem &system, Station *) { return system.stations; }
std::vector<Flap> &list_of(KiteSystem &system, Flap *) { return system.flaps; }

template <typename Component>
Component &component_of(KiteSystem &system, int index) {
    if constexpr (std::is_same_v<Component, Environment>)
        return system.environment;
    else if constexpr (std::is_same_v<Component, Wing>)
        return system.wings.at(index);
    else
        return list_of(system, static_cast<Component *>(nullptr)).at(index);
}

/// The place of a member of a component.
template <typename Component, typename Value>
std::function<Place(KiteSystem &, int)> in(Value Component::*member) {
    return [member](KiteSystem &system, int index) {
        return place_of(component_of<Component>(system, index).*member);
    };
}

/// The place of a number of the wing's mesh.
std::function<Place(KiteSystem &, int)> in_mesh(double AeroMesh::*member) {
    return [member](KiteSystem &system, int index) {
        return place_of(system.wings.at(index).mesh.value().*member);
    };
}

/// What `Parameters` lists of a kind of component, and `more`, whose fields come after those of a
/// parameter or constant of the same name.
template <typename Component>
Rows with_held(const Rows &more) {
    using Of = Parameters<Component>;
    Rows rows;
    for (auto [kind, list] : {std::pair("p.", &Of::LIST), std::pair("c.", &Of::CONSTANTS)})
        for (const Held<Component> &held : *list)
            std::visit([&](auto member) {
                rows.push_back({.name = held.name,
                                .in_system = in(member),
                                .fields = {std::string(kind) + Of::PREFIX + held.name},
                                .kind = kind_of(member)});
            }, held.member);
    for (const Row &row : more) {
        auto same = std::ranges::find(rows, row.name, &Row::name);
        if (same == rows.end()) {
            rows.push_back(row);
            continue;
        }
        same->fields.insert(same->fields.end(), row.fields.begin(), row.fields.end());
        same->hint = row.hint;
    }
    return rows;
}

/// What only a model works out, each in the field of its name but for a `prefix`.
Rows worked_out(const std::string &prefix, std::initializer_list<const char *> names) {
    Rows rows;
    for (const char *name : names) rows.push_back({name, {}, {prefix + name}});
    return rows;
}

Rows joined(Rows rows, const Rows &more) {
    rows.insert(rows.end(), more.begin(), more.end());
    return rows;
}

const char *const FOLLOWS_WING = "it follows from how the wing flies";

const std::map<std::string, Rows> &table() {
    static const std::map<std::string, Rows> TABLE = {
        {"environment", with_held<Environment>({})},
        {"points",
         with_held<Point>(joined(
             {{"pos", in(&Point::pos), {"x.pos", "c.fixed_pos", "pos"},
               "it rides a body or a tube, at its anchor or its tube_frac and tube_offset",
               nullptr, true},
              {"vel", in(&Point::vel), {"x.vel", "vel"}, "the point does not move on its own"},
              {"wind", in(&Point::wind), {"p.wind", "wind"},
               "it follows the environment's wind_ground, but in a wind_field per_point"},
              {"anchor", {}, {"c.anchor"}, "the point rides no body"},
              {"tube_frac", {}, {"c.tube_frac"}, "the point rides no tube"},
              {"tube_offset", {}, {"c.tube_offset"}, "the point rides no tube"}},
             worked_out("", {"acc", "force", "aero_force", "drag_force", "mass", "rho"})))},
        {"segments",
         with_held<Segment>(joined(
             {{"rest_length", {}, {"rest_length"}, "it follows the length of its tether or pulley"},
              {"wind", {}, {"segment_wind"}}},
             worked_out("", {"length", "tension", "rest_rate"})))},
        {"pulleys",
         with_held<Pulley>(
             {{"first_length",
               [](KiteSystem &system, int index) {
                   return place_of(system.segments[system.pulleys.at(index).first].rest_length);
               },
               {"x.pulley_len"}},
              {"vel", in(&Pulley::vel), {"x.pulley_vel"}},
              {"acc", {}, {"d.pulley_vel"}}})},
        {"tethers",
         {{"length", in(&Tether::length), {"x.tether_len"}},
          {"vel", {}, {"tether_vel"}, "it follows the vel of its winch"},
          {"stretched_length", {}, {"stretched_length"}},
          {"force", {}, {"tether_force"}}}},
        {"winches",
         with_held<Winch>(joined({{"torque", in(&Winch::torque), {"p.torque"},
                                   "its length controller sets it"},
                                  {"set_length", in(&Winch::set_length), {"p.winch_set_length"},
                                   "it follows its torque"},
                                  {"vel", in(&Winch::initial_vel), {"x.winch_vel"}},
                                  {"acc", {}, {"d.winch_vel"}},
                                  {"holding_torque", {}, {"holding_torque"}}},
                                 worked_out("winch_", {"length", "force", "friction"})))},
        {"bodies",
         with_held<Body>({{"pos", in(&Body::pos), {"x.body_pos"}},
                          {"vel", in(&Body::vel), {"x.body_vel"}},
                          {"quat", in(&Body::quat), {"x.body_quat"}},
                          {"omega_b", in(&Body::omega_b), {"x.body_omega"}},
                          {"acc", {}, {"d.body_vel"}},
                          {"omega_rate_b", {}, {"d.body_omega"}},
                          {"force", {}, {"body_force"}},
                          {"moment", {}, {"body_moment"}},
                          {"total_mass", {}, {"body_mass"}},
                          {"total_com_offset", {}, {"com_offset"}},
                          {"total_inertia", {}, {"body_inertia"}}})},
        {"tubes",
         with_held<Tube>({{"rest_length", in(&Tube::rest_length), {"c.tube_rest_length"}}})},
        {"stations",
         with_held<Station>(
             {{"twist", {}, {"x.station_twist"}},
              {"twist_vel", in(&Station::twist_vel), {"x.station_twist_vel", "station_rate"},
               "it does not turn by its loads"},
              {"angle", {}, {"station_angle"}},
              {"acc", {}, {"station_acc"}},
              {"moment", {}, {"station_moment"}},
              {"aero_moment", {}, {"station_aero_moment"}},
              {"tether_moment", {}, {"station_tether_moment"}},
              {"total_mass", {}, {"station_mass"}}})},
        {"flaps", with_held<Flap>({{"deflection", {}, {"flap_deflection"}}})},
        {"wing",
         with_held<Wing>(joined(
             {{"wind", in(&Wing::wind), {"p.wing_wind", "wing_air"},
               "it follows the environment's wind_ground, but in a wind_field per_point"},
              {"force_scale",
               [](KiteSystem &system, int index) {
                   Wing &wing = system.wings.at(index); // its mesh takes the number as it is laid
                   return place_of(wing.mesh ? wing.mesh->force_scale : wing.force_scale);
               },
               {"c.wing_force_scale"}},
              {"inflow_le_frac", in_mesh(&AeroMesh::inflow_le_frac), {"c.wing_inflow_le_frac"}},
              {"span_friction",
               [](KiteSystem &system, int index) {
                   return place_of(system.wings.at(index).mesh.value().solver.span_friction);
               },
               {"c.wing_span_friction"}},
              {"chord_weight",
               [](KiteSystem &system, int index) {
                   std::vector<double> &weights = system.wings.at(index).mesh.value().chord_weight;
                   return Place{weights.data(), 1, int(weights.size())};
               },
               {"p.chord_weight"}, "it is found with the circulation", &WingPart::panels},
              {"induced_vel", {}, {"p.induced_vel"}, "it is found with the circulation",
               &WingPart::panels},
              {"induced_gap", {}, {"p.induced_gap"}, "it is found with the circulation",
               &WingPart::panels},
              {"leg_force", {}, {"p.leg_force"}, "it is found with the circulation",
               &WingPart::sections},
              {"le_offset", {}, {"p.le_offset"}, "it is found with the circulation",
               &WingPart::sections},
              {"te_offset", {}, {"p.te_offset"}, "it is found with the circulation",
               &WingPart::sections},
              {"wake_lag", {}, {"x.wake_lag"}},
              {"panel_alpha", {}, {"alpha"}, FOLLOWS_WING, &WingPart::panels},
              {"pos", {}, {"wing_pos"}, FOLLOWS_WING},
              {"vel", {}, {"wing_vel"}, FOLLOWS_WING},
              {"acc", {}, {"wing_acc"}, FOLLOWS_WING}},
             worked_out("", {"axes", "omega_b", "omega_rate", "elevation", "azimuth", "distance",
                             "elevation_vel", "azimuth_vel", "distance_vel", "elevation_acc",
                             "azimuth_acc", "distance_acc", "heading", "course", "turn_rate",
                             "turn_acc", "apparent_wind_b", "angle_of_attack", "side_slip",
                             "aero_force_b", "aero_moment_b"})))}};
    return TABLE;
}

const Rows &rows_of_kind(const std::string &kind) {
    auto found = table().find(kind);
    if (found == table().end())
        throw std::invalid_argument("there is no kind of component named " + kind);
    return found->second;
}

/// What a model is built as, which none of its numbers can change.
const std::set<std::string> STRUCTURE = {
    "name", "fixed", "body", "tube", "station", "wing", "wind_field", "src", "dst", "law",
    "table", "first", "second", "segments", "tethers", "point", "points", "model", "body_a",
    "body_b", "torsion_law", "bending_law", "turns", "aero_mode", "mesh", "chords", "plate",
    "origin", "base_point", "wagner", "flow_curvature", "apparent_mass_share",
    "depower_lengths", "aero_z_offset", "geometry_axes_b", "geometry_pos_b"};

const Row &row_of(const std::string &kind, const std::string &name) {
    const Rows &rows = rows_of_kind(kind);
    auto found = std::ranges::find(rows, name, &Row::name);
    if (found != rows.end()) return *found;
    if (STRUCTURE.contains(name))
        throw std::invalid_argument("the " + name + " of the " + kind
                                    + " is part of what a model is built as, not a number that "
                                      "can change; build one of another document");
    std::string all;
    for (const std::string &known : property_names(kind)) all += (all.empty() ? "" : ", ") + known;
    throw std::invalid_argument("the " + kind + " have no " + name + ", only " + all);
}

/// The refusal of a number `name` of the own of a law for one of a `kind` that follows another.
std::invalid_argument not_of_its_law(const std::string &kind, const std::string &name) {
    return std::invalid_argument("the " + kind + " have no " + name
                                 + ", except those whose law has one");
}

/// A kind of component that follows a law: the kinds of that law and the prefix of its fields.
struct LawFollower {
    std::vector<const char *> law_kinds;
    const char *prefix;
};
const std::map<std::string, LawFollower> LAW_FOLLOWERS = {
    {"segments", {{"line"}, Parameters<Segment>::PREFIX}},
    {"winches", {{"winch"}, Parameters<Winch>::PREFIX}},
    {"tubes", {{"tube"}, Parameters<Tube>::PREFIX}},
    {"wing", {{"aero", "panel"}, Parameters<Wing>::PREFIX}}};

/// The law that component `index` of a `kind` follows, null for a kind that follows none.
LawChoice *law_of(KiteSystem &system, const std::string &kind, int index) {
    if (kind == "segments") return &system.segments.at(index).law;
    if (kind == "winches") return &system.winches.at(index).law;
    if (kind == "tubes") return &system.tubes.at(index).law;
    if (kind == "wing") return &system.wings.at(index).law;
    return nullptr;
}

/// The property `name` of a `kind` of component where it is no row of the table but a number or
/// a state of the own of a law that the kind may follow.
std::optional<Row> own_row(const std::string &kind, const std::string &name) {
    const Rows &rows = rows_of_kind(kind);
    auto follower = LAW_FOLLOWERS.find(kind);
    if (std::ranges::find(rows, name, &Row::name) != rows.end() || follower == LAW_FOLLOWERS.end())
        return {};
    auto has_it = [&](const char *law_kind) {
        std::vector<std::string> own = own_names(law_kind);
        return std::ranges::find(own, name) != own.end();
    };
    if (std::ranges::none_of(follower->second.law_kinds, has_it)) return {};
    auto in_law = [kind, name](KiteSystem &system, int index) {
        LawChoice &law = *law_of(system, kind, index);
        for (auto *held : law.all())
            if (auto found = held->find(name); found != held->end())
                return Place{found->second.data(), int(found->second.size())};
        throw not_of_its_law(kind, name);
    };
    std::string field = follower->second.prefix + name;
    return Row{.name = name, .in_system = in_law, .fields = {"x." + field, "p." + field,
                                                             "c." + field}};
}

/// A column of a field of a model, or all of them.
struct Columns {
    const Field *field;
    int first, count;
    int place() const { return field->at(0, first); }
    bool is_own() const { return field->name.starts_with("x.") || is_given(); }
    bool is_given() const {
        return field->name.starts_with("p.") || field->name.starts_with("c.");
    }
};

/// The columns of component `index` in the fields of a `row` that `network` has.
std::vector<Columns> columns_of(const KiteNetwork &network, const Row &row, int index) {
    std::vector<Columns> found;
    // the state goes before what a parameter of the same name gives
    std::vector<std::string> fields = row.fields;
    std::ranges::stable_partition(fields,
                                  [](const std::string &name) { return name.starts_with("x."); });
    for (const std::string &name : fields) {
        auto field = std::ranges::find(network.fields, name, &Field::name);
        if (field == network.fields.end()) continue;
        int column = index;
        if (auto owners = network.owners.find(name); owners != network.owners.end()) {
            auto owner = std::ranges::find(owners->second, index);
            if (owner == owners->second.end()) continue;
            column = owner - owners->second.begin();
        }
        int count = 1;
        if (row.of_all) {
            const Indices &own = network.wings.at(index).*row.of_all;
            if (own.empty()) continue;
            column = own.front(), count = own.size();
        }
        if (column < field->count) found.push_back({&*field, column, count});
    }
    return found;
}

std::string refusal_of(const std::string &kind, const Row &row) {
    return "the " + row.name + " of the " + kind + " cannot be changed here"
           + (row.hint.empty() ? "" : ": " + row.hint);
}

} // namespace

std::vector<std::string> property_names(const std::string &kind) {
    std::vector<std::string> names;
    for (const Row &row : rows_of_kind(kind)) names.push_back(row.name);
    return names;
}

std::vector<std::string> own_property_names(const KiteSystem &system, const std::string &kind,
                                            int index) {
    std::vector<std::string> names;
    if (const LawChoice *law = law_of(const_cast<KiteSystem &>(system), kind, index))
        for (const auto *held : law->all())
            for (const auto &[name, values] : *held) names.push_back(name);
    return names;
}

std::vector<std::string> worked_out_fields(const KiteNetwork &network) {
    std::vector<std::string> fields;
    for (const auto &[kind, rows] : table())
        for (const Row &row : rows)
            for (const std::string &name : row.fields) {
                bool is_given = name.starts_with("x.") || name.starts_with("p.")
                                || name.starts_with("c.");
                if (!is_given && std::ranges::count(network.fields, name, &Field::name)
                    && !std::ranges::count(fields, name))
                    fields.push_back(name);
            }
    return fields;
}

Property system_property(KiteSystem &system, const KiteNetwork &network, const std::string &kind,
                         int index, const std::string &name) {
    std::optional<Row> own = own_row(kind, name);
    const Row &row = own ? *own : row_of(kind, name);
    if (!row.in_system)
        throw std::invalid_argument("the " + name + " of the " + kind
                                    + " is only known to a model, which works it out");
    Place place = row.in_system(system, index);
    std::vector<char> read = numbers_read(network);
    std::vector<Columns> columns = columns_of(network, row, index);
    bool changes = std::ranges::any_of(columns, [&](const Columns &own) {
        return own.field->name.starts_with("x.") || (own.is_given() && read[own.place()]);
    });
    return {place.size, place.count, row.kind, place.numbers, {},
            changes || row.places ? "" : refusal_of(kind, row)};
}

Property model_property(Model &model, const std::string &kind, int index,
                        const std::string &name) {
    std::optional<Row> own = own_row(kind, name);
    const Row &row = own ? *own : row_of(kind, name);
    std::vector<Columns> columns = columns_of(model.network(), row, index);
    if (columns.empty() && own) throw not_of_its_law(kind, name);
    if (columns.empty())
        throw std::invalid_argument("the model has no " + name + " of the " + kind
                                    + (row.hint.empty() ? "" : ": " + row.hint));
    for (const Columns &own : columns)
        if (own.field->name.starts_with("x.")
            || (own.is_given() && model.has_effect(own.place())))
            return {own.field->size, own.count, row.kind,
                    model.own_number(own.place()), {}, ""};
    const Columns &last = columns.back();
    MatrixXd all = model.read_present(last.field->name), found = all.middleCols(last.first,
                                                                              last.count);
    int size = found.rows() == 9 ? 3 : found.rows();
    return {size, int(found.size()) / size, row.kind, nullptr,
            {found.data(), found.data() + found.size()}, refusal_of(kind, row)};
}

} // namespace symawe
