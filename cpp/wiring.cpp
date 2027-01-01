#include "wiring.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <set>
#include <stdexcept>

#include "airfoil/live_polars.hpp"
#include "bodies.h"
#include "compiled_network.hpp"
#include "elimination.hpp"
#include "fabric.h"
#include "held.hpp"
#include "laws.hpp"
#include "lines.h"
#include "panels.hpp"
#include "wing.h"

namespace symawe {
namespace {

/// The vector member `member` of every one of `list`, side by side.
template <typename Component, int N>
MatrixXd columns(const std::vector<Component> &list,
                 Eigen::Matrix<double, N, 1> Component::*member) {
    MatrixXd vectors(N, list.size());
    for (size_t k = 0; k < list.size(); k++) vectors.col(k) = list[k].*member;
    return vectors;
}

/// The columns of `matrix` at `indices`.
MatrixXd columns_at(const MatrixXd &matrix, const Indices &indices) {
    return matrix(Eigen::all, indices);
}

/// Those of `given` that are among the `count` `quantities` of a kernel.
template <typename Given>
std::map<std::string, Given> read_of(const kernel_quantity *quantities, int count,
                                     std::map<std::string, Given> given) {
    auto is_read = [&](const std::string &name) {
        return std::any_of(quantities, quantities + count,
                           [&](const kernel_quantity &one) { return name == one.name; });
    };
    std::erase_if(given, [&](const auto &one) { return !is_read(one.first); });
    return given;
}

/// Call `with(kernel, members)` for the kernel of every `kind` of law that some of the components
/// `which` of `list` follow: `members` are the places of those in `which`.
template <typename Component, typename With>
void for_each_law(const std::string &kind, const std::vector<Component> &list,
                  const Indices &which, With with) {
    std::map<std::string, Indices> by_law;
    for (size_t k = 0; k < which.size(); k++) by_law[list[which[k]].law.name].push_back(k);
    for (const auto &[name, members] : by_law) with(law(kind, name), members);
}

/// The rows of the output `name` in the `stacked` ones of `kernel`.
MatrixXd rows_of(const MatrixXd &stacked, const compiled_kernel &kernel, const char *name) {
    auto [first, size] = output_rows(kernel, name);
    return stacked.middleRows(first, size);
}

/// What the tubes' kernels take for constant, a column per tube: how they are at rest in the
/// bodies' initial pose, and their laws.
class TubeConstants {
public:
    explicit TubeConstants(const KiteSystem &system) {
        const std::vector<Tube> &tubes = system.tubes;
        int n = tubes.size();
        MatrixXd ends[2], origins[2], quats[2];
        for (int end : {0, 1}) {
            Vector3d Tube::*anchor = end ? &Tube::anchor_b : &Tube::anchor_a;
            ends[end].resize(3, n), origins[end].resize(3, n), quats[end].resize(4, n);
            for (int k = 0; k < n; k++) {
                const Body &body = system.bodies[end ? tubes[k].body_b : tubes[k].body_a];
                origins[end].col(k) = body.pos;
                ends[end].col(k) = body.pos + rotated(body.quat, tubes[k].*anchor);
                quats[end].col(k) = body.quat;
            }
        }
        starts = ends[0];
        MatrixXd placed =
            evaluate(kernel_placed_tube, {ends[0], ends[1], quats[0], quats[1]});
        for (const char *name : {"axes", "rest_length", "rest_rot_a", "rest_rot_b",
                                 "rest_rotation"})
            by_name[name] = rows_of(placed, kernel_placed_tube, name);
        by_name["rest_origin_offset"] = rows_of(
            evaluate(kernel_placed_tube, {origins[0], origins[1], quats[0], quats[1]}),
            kernel_placed_tube, "rest_offset");
        for (int k = 0; k < n; k++)
            if (!std::isnan(tubes[k].rest_length))
                by_name["rest_length"](0, k) = tubes[k].rest_length;
        MatrixXd &torsion = by_name["torsion_law"], &bending = by_name["bending_law"];
        torsion.resize(5, n), bending.resize(5, n);
        for (int k = 0; k < n; k++) {
            torsion.col(k) = tubes[k].torsion_law.numbers();
            bending.col(k) = tubes[k].bending_law.numbers();
        }
    }

    MatrixXd of(const std::string &name, const Indices &tubes) const {
        return columns_at(by_name.at(name), tubes);
    }
    /// Those that `kernel` takes, for the `tubes`.
    std::map<std::string, Constant> of(const compiled_kernel &kernel,
                                       const Indices &tubes) const {
        std::map<std::string, Constant> taken;
        for (int k = 0; k < kernel.n_constants; k++)
            if (std::string name = kernel.constants[k].name;
                by_name.contains(name) && name != "rest_length")
                taken.insert({name, of(name, tubes)});
        return taken;
    }

    MatrixXd starts; ///< the tubes' first ends [m]

private:
    std::map<std::string, MatrixXd> by_name;
};

/// Where each riding point sits, from the bodies' initial pose: on its body, in the body
/// frame; on its tube, the chord fraction and the offset in the tube's frame.
struct Riders {
    Indices on_body, on_section, on_tube;
    TubeConstants tubes;
    MatrixXd anchor, frac, offset; ///< a column per point

    explicit Riders(const KiteSystem &system)
        : on_body(indices_where(system.points,
                                [](const Point &p) {
                                    return p.body >= 0 && p.tube < 0 && p.station < 0;
                                })),
          on_section(indices_where(system.points,
                                   [](const Point &p) { return p.station >= 0; })),
          on_tube(indices_where(system.points, [](const Point &p) { return p.tube >= 0; })),
          tubes(system) {
        MatrixXd points = columns(system.points, &Point::pos);
        auto on_bodies = [&](const Indices &riding) {
            Indices body = pick(column(system.points, &Point::body), riding);
            return evaluate(kernel_placed_on_body,
                            {columns_at(points, riding),
                             columns_at(columns(system.bodies, &Body::pos), body),
                             columns_at(columns(system.bodies, &Body::quat), body)});
        };
        auto spread = [&](const MatrixXd &found, const Indices &riding) {
            MatrixXd all = MatrixXd::Zero(found.rows(), points.cols());
            all(Eigen::all, riding) = found;
            return all;
        };
        anchor = spread(on_bodies(on_body), on_body)
                 + spread(on_bodies(on_section), on_section);
        Indices tube = pick(column(system.points, &Point::tube), on_tube);
        MatrixXd on = evaluate(kernel_placed_on_tube,
                               {columns_at(points, on_tube), columns_at(tubes.starts, tube),
                                tubes.of("axes", tube), tubes.of("rest_length", tube)});
        frac = spread(rows_of(on, kernel_placed_on_tube, "frac"), on_tube);
        offset = spread(rows_of(on, kernel_placed_on_tube, "offset"), on_tube);
    }
};

/// Wires one system, kind of component by kind of component.
class Wiring {
public:
    explicit Wiring(const KiteSystem &system)
        : system(system), environment(system.environment), n_points(system.points.size()),
          n_wings(system.wings.size()), free(free_points(system)),
          turning(indices_where(system.stations, [](const Station &one) { return one.turns; })),
          paneled(wings_where([&](int wing) { return mesh(wing) != nullptr; })),
          lagging(wings_where([&](int wing) { return lags(wing); })), placed(n_wings),
          surfaces(n_wings) {
        net.wings = parts_of(system);
        for (int wing : paneled) {
            n_panels += part(wing).panels.size();
            n_struts += part(wing).struts.size();
            placed[wing].emplace(system, wing);
        }
        for (int wing : wings_where([&](int wing) { return flies_by(wing, AeroMode::PRESSURE); })) {
            surfaces[wing].emplace(system, wing, *placed[wing]);
            net.wings[wing].pairs = range(surfaces[wing]->panel.size(), n_pairs);
            n_pairs += part(wing).pairs.size();
            for (int point : surfaces[wing]->point)
                if (!std::ranges::count(loaded, point)) loaded.push_back(point);
        }
    }

    KiteNetwork run() {
        require_profile_law(environment.profile_law.number);
        std::optional<Riders> riders;
        if (!system.bodies.empty()) riders.emplace(system);
        add_state_fields("x.");
        add_parameter_fields();
        add_constant_fields(riders);
        add_state_fields("d.");

        add_points();
        add_stations();
        if (riders) add_riding_points(*riders);
        add_air();
        add_segments();
        add_faces();
        add_pulleys();
        add_winches();
        apply<Point>(kernel_point_load, range(n_points),
                     {{"vel", "vel"}, {"wind", "wind"}, {"rho", "rho"},
                      {"mass", "mass"}}, {},
                     {{"load", {"force"}}, {"drag", {"drag_force"}}});
        if (n_wings) add_wing_frames();
        add_flaps();
        add_linearized_fields();
        add_aero_laws();
        if (!paneled.empty()) add_panel_fields();
        for (int wing : paneled) add_aerodynamics(wing);
        add_plate_fields();
        for (int wing = 0; wing < n_wings; wing++) {
            if (flies_by(wing, AeroMode::LINEARIZED)) add_linearized(wing);
            if (system.wings[wing].aero_mode == AeroMode::PLATE) add_plates(wing);
        }
        add_point_rates();
        if (riders) add_bodies(*riders);
        add_line_outputs();
        add_accelerations(riders);
        if (n_wings) add_wing_outputs();
        return std::move(net);
    }

private:
    const AeroMesh *mesh(int wing) const { return system.wings[wing].panels(); }

    /// Whether the circulation of a wing's panels lags their angle of attack.
    bool lags(int wing) const { return mesh(wing) && system.wings[wing].wagner; }

    bool flies_by(int wing, AeroMode mode) const {
        return mesh(wing) && system.wings[wing].aero_mode == mode;
    }

    /// The wings that the air loads as a whole by a law.
    Indices lawful() const {
        return wings_where([&](int k) { return system.wings[k].aero_mode == AeroMode::LAW; });
    }

    /// The fields of the force [N] and moment [N m] of the air on a wing that it loads as a
    /// whole, in the wing's frame.
    std::optional<std::pair<const char *, const char *>> whole_load(int wing) const {
        if (flies_by(wing, AeroMode::LINEARIZED)) return {{"linear_force_b", "linear_moment_b"}};
        if (system.wings[wing].aero_mode == AeroMode::LAW) return {{"law_force_b", "law_moment_b"}};
        if (!is_rigid(wing)) return {};
        if (flies_by(wing, AeroMode::DIRECT)) return {{"p.held_force_b", "p.held_moment_b"}};
        return {{"solved_force_b", "solved_moment_b"}};
    }

    /// Whether a wing that flies by panels is a rigid body.
    bool is_rigid(int wing) const { return flies_rigid(system, system.wings[wing]); }

    /// Whether the polars of a wing are sampled as it flies.
    bool is_live(int wing) const { return surfaces[wing] && mesh(wing)->network; }

    const WingPart &part(int wing) const { return net.wings[wing]; }

    template <typename Condition>
    Indices wings_where(Condition condition) const {
        Indices found;
        for (int wing = 0; wing < n_wings; wing++)
            if (condition(wing)) found.push_back(wing);
        return found;
    }

    /// Whether any wing has `part` of its numbers.
    bool has_any(Indices WingPart::*part) const {
        return std::ranges::any_of(net.wings, [&](const WingPart &of) {
            return !(of.*part).empty();
        });
    }

    /// `tables` of the columns `which` of a field of `count`, the others being left as they are.
    static Tables only_for(const Indices &which, int count, Tables tables) {
        for (MatrixXd &values : tables.values) {
            MatrixXd all = MatrixXd::Zero(count, values.cols());
            all(which, Eigen::all) = values;
            values = all;
        }
        return tables;
    }

    /// Add fields of a column for each of the components `names`, each a name and a size.
    void add_fields(const std::vector<std::string> &names,
                    std::initializer_list<std::pair<std::string, int>> fields,
                    Order order = Order::LANE_ROWS) {
        for (const auto &[name, size] : fields) {
            net.add_field(name, size, names.size(), {}, order);
            net.names[name] = names;
        }
    }

    /// The parameters that hold `held_fields`, with the derivatives of linearized wings.
    void add_held_fields() {
        for (const auto &[field, parameter] : held_fields(system)) {
            bool of_struts = field.starts_with("strut_force");
            int count = of_struts                     ? n_struts
                        : field == "surface_traction" ? n_pairs
                        : field == "aero_inputs"      ? count_of(&WingPart::inputs)
                        : field == "solved_coefficients" ? count_of(&WingPart::coefficients)
                        : field == "station_air_moment"  ? int(system.stations.size())
                        : field.starts_with("solved_")   ? n_wings
                                                         : n_panels;
            bool is_number = field == "aero_inputs" || field == "solved_coefficients"
                             || field == "station_air_moment";
            int size = is_number ? 1 : 3;
            net.add_field(parameter, size, count, {}, Order::COLUMNS);
        }
        if (has_any(&WingPart::slopes))
            net.add_field("p.aero_jacobian", 1, count_of(&WingPart::slopes), {}, Order::COLUMNS);
    }

    /// How many of `part` all wings have together.
    int count_of(Indices WingPart::*part) const {
        int count = 0;
        for (const WingPart &of : net.wings) count += (of.*part).size();
        return count;
    }

    void add_parameter_fields() {
        for_each_held(system, false, [&](const std::string &name, const MatrixXd &values,
                                         const std::vector<std::string> &names) {
            add_fields(names, {{name, values.rows()}}, Order::COLUMNS);
        });
        add_fields(names_of(system.winches), {{"p.torque", 1}, {"p.winch_set_length", 1}},
                   Order::COLUMNS);
        if (!lagging.empty())
            for (auto [name, size] : {std::pair("p.mean_chordwise", 3),
                                      std::pair("p.mean_normal", 3),
                                      std::pair("p.mean_chord", 1)}) {
                add_fields(pick(names_of(system.wings), lagging), {{name, size}}, Order::COLUMNS);
                net.owners[name] = lagging;
            }
        if (!paneled.empty())
            for (const char *name : {"p.le_offset", "p.te_offset"})
                net.add_field(name, 3, count_of(&WingPart::sections), {}, Order::COLUMNS);
        add_held_fields();
        if (!wings_where([&](int wing) { return is_live(wing); }).empty())
            for (auto [name, size, count] :
                 {std::tuple("p.live_alpha", 1, n_panels),
                  std::tuple("p.live_polars", 3 * live_samples(), n_panels),
                  std::tuple("p.live_confidence", 1, n_panels),
                  std::tuple("p.live_drift", 1, int(system.wings.size())),
                  std::tuple("p.live_traction", 8, n_pairs),
                  std::tuple("p.live_pattern", 12, n_panels)})
                net.add_field(name, size, count, {}, Order::COLUMNS);
        net.add_field("p.induced_vel", 3, n_panels, {}, Order::COLUMNS);
        net.add_field("p.chord_weight", 1, n_panels, {}, Order::COLUMNS);
        net.add_field("p.induced_gap", 3, n_panels, {}, Order::COLUMNS);
        net.add_field("p.leg_force", 3, count_of(&WingPart::sections), {}, Order::COLUMNS);
    }

    /// The numbers that kernels take for constant and that yet may change between steps.
    void add_constant_fields(const std::optional<Riders> &riders) {
        auto add = [&](const std::string &name, const MatrixXd &values,
                       const std::vector<std::string> &names) {
            net.add_field(name, values.rows(), values.cols(), values, Order::COLUMNS);
            net.names[name] = names;
        };
        for_each_held(system, true, add);
        std::vector<std::string> names = names_of(system.points);
        add("c.fixed_pos", columns(system.points, &Point::pos), names);
        if (riders) {
            add("c.anchor", riders->anchor, names);
            add("c.tube_frac", riders->frac, names);
            add("c.tube_offset", riders->offset, names);
            add("c.tube_rest_length", riders->tubes.of("rest_length", range(system.tubes.size())),
                names_of(system.tubes));
        }
        if (paneled.empty()) return;
        MatrixXd force_scale(1, n_wings), inflow_le_frac = MatrixXd::Zero(1, n_wings);
        for (int wing = 0; wing < n_wings; wing++) {
            force_scale(wing) = mesh(wing) ? mesh(wing)->force_scale
                                           : system.wings[wing].force_scale;
            if (mesh(wing)) inflow_le_frac(wing) = mesh(wing)->inflow_le_frac;
        }
        add("c.wing_force_scale", force_scale, names_of(system.wings));
        add("c.wing_inflow_le_frac", inflow_le_frac, names_of(system.wings));
    }

    /// Evaluate `kernel` for the components `which`. An input that is given no source is the
    /// parameter of that name, the environment's where it has one and else their own; a constant
    /// likewise.
    template <typename Component>
    void apply(const compiled_kernel &kernel, const Indices &which,
               std::map<std::string, Source> inputs, std::map<std::string, Constant> constants,
               const std::map<std::string, std::vector<Target>> &outputs) {
        auto held = [&](const char *kind, const HeldList<Environment> &shared,
                        const std::string &name) {
            bool is_shared = std::ranges::any_of(
                shared, [&](const auto &held) { return held.name == name; });
            return is_shared
                       ? of_environment(kind + name, which.size())
                       : Source(kind + (Parameters<Component>::PREFIX + name), which);
        };
        using Shared = Parameters<Environment>;
        for (int k = 0; k < kernel.n_inputs; k++)
            if (std::string name = kernel.inputs[k].name; !inputs.contains(name))
                inputs.insert({name, held("p.", Shared::LIST, name)});
        for (int k = 0; k < kernel.n_constants; k++)
            if (std::string name = kernel.constants[k].name; !constants.contains(name))
                constants.insert({name, held("c.", Shared::CONSTANTS, name)});
        net.apply(kernel, which.size(), inputs, constants, outputs);
    }

    static Source of_environment(const std::string &field, int count) {
        return Source(field, Indices(count, 0));
    }

    void add_state_fields(const std::string &prefix) {
        auto add = [&](const std::vector<std::string> &names,
                       std::initializer_list<std::pair<const char *, int>> fields) {
            for (auto [name, size] : fields)
                add_fields(names, {{prefix + name, size}}, Order::COLUMNS);
        };
        add(pick(names_of(system.points), free), {{"pos", 3}, {"vel", 3}});
        for (const char *name : {"pos", "vel"}) net.owners[prefix + name] = free;
        add(names_of(system.pulleys), {{"pulley_len", 1}, {"pulley_vel", 1}});
        add(names_of(system.tethers), {{"tether_len", 1}});
        add(names_of(system.winches), {{"winch_vel", 1}});
        if (!lagging.empty()) {
            add(pick(names_of(system.wings), lagging), {{"wake_lag", 2}});
            net.owners[prefix + "wake_lag"] = lagging;
        }
        add(pick(names_of(system.stations), turning),
            {{"station_twist", 1}, {"station_twist_vel", 1}});
        for (const char *name : {"station_twist", "station_twist_vel"})
            net.owners[prefix + name] = turning;
        add(names_of(system.bodies),
            {{"body_pos", 3}, {"body_vel", 3}, {"body_quat", 4}, {"body_omega", 3}});
        auto add_law_states = [&]<typename Component>(const std::vector<Component> &list) {
            for (const auto &[name, state] : law_states(list)) {
                std::string field = Parameters<Component>::PREFIX + name;
                add_fields(pick(names_of(list), state.owners),
                           {{prefix + field, int(state.initial.rows())}}, Order::COLUMNS);
                net.owners[prefix + field] = state.owners;
                if (prefix == "x.") net.law_states.push_back(field);
            }
        };
        add_law_states(system.segments);
        add_law_states(system.winches);
        add_law_states(system.tubes);
        add_law_states(system.wings);
    }

    /// Apply the `kernel` of a law to the components `which` of a kind: it reads what of
    /// `given` and the `constants` it declares and its states, whose rates it gives besides the
    /// `outputs`.
    template <typename Component>
    void apply_law(const compiled_kernel &kernel, const Indices &which,
                   const std::map<std::string, Source> &given,
                   const std::map<std::string, Constant> &constants,
                   std::map<std::string, std::vector<Target>> outputs) {
        std::map<std::string, Source> inputs = read_of(kernel.inputs, kernel.n_inputs, given);
        for (int k = 0; k < kernel.n_inputs; k++) {
            std::string name = kernel.inputs[k].name;
            std::string field = Parameters<Component>::PREFIX + name;
            auto owners = net.owners.find("x." + field);
            if (!output_of(kernel, rate_of(name)) || owners == net.owners.end()) continue;
            Indices columns;
            for (int one : which)
                columns.push_back(std::ranges::find(owners->second, one) - owners->second.begin());
            inputs.insert({name, {"x." + field, columns}});
            outputs.insert({rate_of(name), {{"d." + field, columns}}});
        }
        apply<Component>(kernel, which, inputs,
                         read_of(kernel.constants, kernel.n_constants, constants), outputs);
    }

    static bool output_of(const compiled_kernel &kernel, const std::string &name) {
        return std::any_of(kernel.outputs, kernel.outputs + kernel.n_outputs,
                           [&](const kernel_quantity &output) { return name == output.name; });
    }

    /// How far each station has turned and how fast.
    void add_stations() {
        add_fields(names_of(system.stations),
                   {{"station_angle", 1}, {"station_rate", 1}, {"station_acc", 1},
                    {"station_moment", 1}, {"station_aero_moment", 1},
                    {"station_tether_moment", 1}, {"station_mass", 1}});
        net.apply(kernel_section_angle, turning.size(), {{"twist", "x.station_twist"}}, {},
                  {{"angle", {{"station_angle", turning}}}});
        net.copy("station_rate", turning, "x.station_twist_vel");
        Combination given;
        for (size_t k = 0; k < system.stations.size(); k++)
            if (!system.stations[k].turns) given.push_back({int(k), int(k), 1});
        net.combine("station_angle", "p.station_twist", given);
    }


    /// The rate of the turning stations, by the loads on their points: of the air and, as their
    /// tether moment, all others.
    void add_station_rates(const Riders &riders) {
        Indices station = pick(column(system.points, &Point::station), riders.on_section);
        int count = station.size();
        Combination masses, loads, air;
        for (int k = 0; k < count; k++) {
            masses.push_back({riders.on_section[k], station[k], 1});
            loads.push_back({riders.on_section[k], k, 1});
            air.push_back({riders.on_section[k], k, -1});
        }
        net.add_field("airless_force", 3, count);
        net.combine("airless_force", "force", loads);
        net.combine("airless_force", "aero_force", air);
        for (auto [force, moment] :
             {std::pair(Source("force", riders.on_section), "station_moment"),
              std::pair(Source("airless_force"), "station_tether_moment")})
            apply<Station>(kernel_section_moment, station,
                           {{"force", force},
                            {"mass", {"mass", riders.on_section}},
                            {"quat", {"x.body_quat", pick(column(system.points, &Point::body),
                                                          riders.on_section)}},
                            {"angle", {"station_angle", station}}},
                           {{"anchor", Source("c.anchor", riders.on_section)}},
                           {{"moment", {{moment, station}}}});
        Indices all = range(system.stations.size());
        net.copy("station_aero_moment", all, "station_moment");
        net.copy("station_aero_moment", all, "station_tether_moment", -1);
        net.combine("station_mass", "mass", masses);
        apply<Station>(kernel_section_twist, turning,
                       {{"angle", {"station_angle", turning}},
                        {"turn_rate", {"station_rate", turning}},
                        {"moment", {"station_moment", turning}},
                        {"carried_mass", {"station_mass", turning}}}, {},
                       {{"acc", {{"d.station_twist_vel"}, {"station_acc", turning}}}});
        net.copy("d.station_twist", range(turning.size()), "x.station_twist_vel");
    }

    /// How far each flap is deflected from its angle at rest.
    void add_flaps() {
        const std::vector<Flap> &flaps = system.flaps;
        add_fields(names_of(flaps), {{"flap_deflection", 1}});
        Indices of_points = indices_where(flaps, [](const Flap &f) { return f.body_a < 0; });
        Indices of_bodies = indices_where(flaps, [](const Flap &f) { return f.body_a >= 0; });
        Indices ahead, hinge, behind, the_wing = pick(column(flaps, &Flap::wing), of_points);
        for (int k : of_points) {
            ahead.push_back(flaps[k].points[0]);
            hinge.push_back(flaps[k].points[1]);
            behind.push_back(flaps[k].points[2]);
        }
        apply<Flap>(kernel_flap_of_points, of_points,
                    {{"pos_ahead", {"pos", ahead}}, {"pos_hinge", {"pos", hinge}},
                     {"pos_behind", {"pos", behind}}, {"axes", {"axes", the_wing}}},
                    {}, {{"angle", {{"flap_deflection", of_points}}}});
        apply<Flap>(kernel_flap_of_bodies, of_bodies,
                    {{"quat_a", {"x.body_quat", pick(column(flaps, &Flap::body_a), of_bodies)}},
                     {"quat_b", {"x.body_quat", pick(column(flaps, &Flap::body_b), of_bodies)}}},
                    {}, {{"angle", {{"flap_deflection", of_bodies}}}});
        net.copy("flap_deflection", range(flaps.size()), "p.flap_rest_angle", -1);
    }

    void add_plate_fields() {
        auto is_plate = [](const Wing &wing) { return wing.aero_mode == AeroMode::PLATE; };
        if (std::ranges::any_of(system.wings, is_plate))
            add_fields(names_of(system.stations),
                       {{"plate_inflow", 3}, {"plate_chordwise", 3}, {"plate_alpha", 1},
                        {"plate_lines", 4}, {"plate_pos_b", 3}, {"plate_force_b", 3}});
    }

    /// The load of the air on the plate at every station of a wing.
    void add_plates(int wing) {
        const PlatePolar &polar = *system.wings[wing].plate;
        const Indices &stations = part(wing).stations;
        int n = stations.size();
        Indices the_wing(n, wing), point;
        for (int station : stations) point.push_back(system.stations[station].points.front());
        apply<Station>(kernel_plate_wind, stations,
                       {{"vel", {"vel", point}}, {"wind", {"wind", point}},
                        {"axes", {"axes", the_wing}}, {"twist", {"station_angle", stations}}},
                       {},
                       {{"inflow", {{"plate_inflow", stations}}},
                        {"chordwise", {{"plate_chordwise", stations}}},
                        {"alpha", {{"plate_alpha", stations}}}});
        auto same = [&](const std::vector<double> &values) -> MatrixXd {
            return Eigen::Map<const Eigen::RowVectorXd>(values.data(), values.size())
                .replicate(n, 1);
        };
        net.look_up("plate_lines", {"plate_alpha"},
                    only_for(stations, system.stations.size(),
                             {polar.alpha, {same(polar.cl), same(polar.cd)}}));
        apply<Station>(kernel_plate_load, stations,
                       {{"inflow", {"plate_inflow", stations}},
                        {"chordwise", {"plate_chordwise", stations}},
                        {"alpha", {"plate_alpha", stations}}, {"rho", {"rho", point}},
                        {"polar_lines", {"plate_lines", stations}}, {"axes", {"axes", the_wing}},
                        {"drag_corr", {"p.wing_drag_corr", the_wing}}},
                       {},
                       {{"force", {{"force", point}, {"aero_force", point}}},
                        {"force_b", {{"plate_force_b", stations}}}});
    }

    /// The sum of the forces on the plates of a wing and their moment about the wing.
    void add_plate_outputs(int wing) {
        const Indices &stations = part(wing).stations;
        Indices the_wing(stations.size(), wing), point;
        for (int station : stations) point.push_back(system.stations[station].points.front());
        apply<Station>(kernel_wing_point, stations,
                       {{"pos", {"pos", point}}, {"origin", {"wing_pos", the_wing}},
                        {"axes", {"axes", the_wing}}},
                       {}, {{"pos_b", {{"plate_pos_b", stations}}}});
        apply<Station>(kernel_wing_load, stations,
                       {{"pos_b", {"plate_pos_b", stations}},
                        {"force_b", {"plate_force_b", stations}}},
                       {}, {{"force", {{"aero_force_b", the_wing}}},
                            {"moment", {{"aero_moment_b", the_wing}}}});
    }

    void add_points() {
        add_fields(names_of(system.points), {{"pos", 3}, {"vel", 3}, {"wind", 3}, {"rho", 1},
                                             {"mass", 1}, {"force", 3}, {"aero_force", 3},
                                             {"drag_force", 3}, {"deceleration", 3}});
        Combination held;
        for (int k = 0; k < n_points; k++)
            if (system.points[k].fixed) held.push_back({k, k, 1});
        net.combine("pos", "c.fixed_pos", held);
        net.copy("pos", free, "x.pos");
        net.copy("vel", free, "x.vel");
        net.copy("mass", range(n_points), "p.extra_mass");
        for (auto [name, size] : {std::pair("wing_pos", 3), std::pair("wing_vel", 3),
                                  std::pair("wing_base", 3), std::pair("axes", 9),
                                  std::pair("omega_b", 3), std::pair("frame_spin", 3),
                                  std::pair("frame_stretch", 1)})
            net.add_field(name, size, std::max(n_wings, 1));
    }

    /// The rates of the free points: those of free motion, and by stages that are idle while no
    /// point is confined what confinement takes from them.
    void add_point_rates() {
        add_fields(pick(names_of(system.points), free), {{"free_acc", 3}});
        net.copy("d.pos", range(free.size()), "x.vel");
        apply<Point>(kernel_point_acceleration, free,
                     {{"vel", "x.vel"}, {"force", {"force", free}}, {"mass", {"mass", free}},
                      {"deceleration", {"deceleration", free}}},
                     {}, {{"acc", {"d.vel", "free_acc"}}});
        size_t first = net.stages.size();
        apply<Point>(kernel_point_confinement, free,
                     {{"pos", "x.pos"}, {"vel", "x.vel"}, {"acc", "free_acc"}}, {},
                     {{"vel", {"d.pos"}}, {"acc", {"d.vel"}}});
        net.idle_since(first, CONFINEMENT);
    }

    /// Add the density of the air at `pos` to `rho`.
    void add_density(const char *rho, int count, const char *pos) {
        apply<Environment>(kernel_air_density, Indices(count, 0), {{"pos", pos}}, {},
                           {{"rho", {rho}}});
    }

    void add_air() {
        add_density("rho", n_points, "pos");
        if (environment.wind_field == WindField::PER_POINT)
            net.copy("wind", range(n_points), "p.wind");
        else
            blow("wind", n_points, "pos");
    }

    /// The wind of each segment: the mean of its ends' own, or the profile's at its midpoint.
    void add_segment_wind(const Indices &src, const Indices &dst) {
        int n = system.segments.size();
        add_fields(names_of(system.segments), {{"segment_wind", 3}, {"segment_pos", 3}});
        Combination middle;
        for (const Indices *ends : {&src, &dst})
            for (int k = 0; k < n; k++) middle.push_back({(*ends)[k], k, 0.5});
        if (environment.wind_field == WindField::PER_POINT)
            return net.combine("segment_wind", "wind", middle);
        net.combine("segment_pos", "pos", middle);
        blow("segment_wind", n, "segment_pos");
    }

    /// Add the wind at `pos` to `wind`: the ground's, and what the height profile adds to it by
    /// a stage that is idle under the constant law.
    void blow(const std::string &wind, int count, const std::string &pos) {
        Combination everywhere;
        for (int k = 0; k < count; k++) everywhere.push_back({0, k, 1});
        net.combine(wind, "p.wind_ground", everywhere);
        size_t first = net.stages.size();
        apply<Environment>(kernel_profile_wind, Indices(count, 0), {{"pos", pos.c_str()}}, {},
                           {{"excess", {wind.c_str()}}});
        net.idle_since(first, WIND_PROFILE);
    }

    /// The speeds of pulley ropes and drums, stopped by the brakes.
    void add_brakes() {
        add_fields(names_of(system.pulleys), {{"pulley_rate", 1}});
        add_fields(names_of(system.winches), {{"reel_rate", 1}});
        add_fields(names_of(system.tethers), {{"tether_vel", 1}});
        apply<Pulley>(kernel_brake, range(system.pulleys.size()), {{"speed", "x.pulley_vel"}},
                      {}, {{"speed", {"pulley_rate"}}});
        apply<Winch>(kernel_brake, range(system.winches.size()), {{"speed", "x.winch_vel"}}, {},
                     {{"speed", {"reel_rate"}}});
        Combination reeled;
        for (size_t w = 0; w < system.winches.size(); w++)
            for (int tether : system.winches[w].tethers) reeled.push_back({int(w), tether, 1});
        net.combine("tether_vel", "reel_rate", reeled);
        net.copy("d.tether_len", range(system.tethers.size()), "tether_vel");
        net.copy("d.pulley_len", range(system.pulleys.size()), "pulley_rate");
    }

    /// The segments' rest lengths, from the pulley or tether each belongs to or, where it has
    /// none, from the parameters; a pulley's segment follows the pulley.
    void add_rest_lengths() {
        int n = system.segments.size();
        std::vector<char> follows_pulley(n, 0), follows_any(n, 0);
        Combination of_tethers, of_pulleys, of_ropes, prescribed;
        for (size_t p = 0; p < system.pulleys.size(); p++) {
            const Pulley &pulley = system.pulleys[p];
            for (int k : pulley.first) of_pulleys.push_back({int(p), k, 1.0 / pulley.first.size()});
            for (int k : pulley.second) {
                of_pulleys.push_back({int(p), k, -1.0 / pulley.second.size()});
                of_ropes.push_back({int(p), k, 1.0 / pulley.second.size()});
            }
            for (const Indices *side : {&pulley.first, &pulley.second})
                for (int k : *side) follows_pulley[k] = follows_any[k] = 1;
        }
        for (size_t t = 0; t < system.tethers.size(); t++) {
            const Indices &members = system.tethers[t].segments;
            for (int k : members) {
                follows_any[k] = 1;
                if (!follows_pulley[k]) of_tethers.push_back({int(t), k, 1.0 / members.size()});
            }
        }
        for (int k = 0; k < n; k++)
            if (!follows_any[k]) prescribed.push_back({k, k, 1});
        add_fields(names_of(system.segments), {{"rest_length", 1}, {"rest_rate", 1}});
        net.combine("rest_length", "p.rest_length", prescribed);
        net.combine("rest_length", "p.pulley_length", of_ropes);
        for (auto [target, of_pulley, of_tether] :
             {std::tuple("rest_length", "x.pulley_len", "x.tether_len"),
              std::tuple("rest_rate", "pulley_rate", "tether_vel")}) {
            net.combine(target, of_pulley, of_pulleys);
            net.combine(target, of_tether, of_tethers);
        }
    }

    void add_segments() {
        const std::vector<Segment> &segments = system.segments;
        add_brakes();
        add_rest_lengths();
        add_fields(names_of(segments), {{"tension", 1}, {"spring", 3}, {"drag_src", 3},
                                        {"drag_dst", 3}});
        add_segment_wind(column(segments, &Segment::src), column(segments, &Segment::dst));
        auto has_law = [](const Segment &segment) { return !segment.law.name.empty(); };
        pull(kernel_segment, indices_where(segments, [&](const Segment &segment) {
                 return !has_law(segment) && !segment.sags;
             }));
        add_sagged_segments();
        Indices by_law = indices_where(segments, has_law);
        if (by_law.empty()) return;
        std::vector<std::string> names = pick(names_of(segments), by_law);
        add_fields(names, {{"strain", 1}, {"force_line", 2}, {"line_force", 1}});
        net.apply(kernel_segment_strain, by_law.size(),
                  {{"pos_src", {"pos", pick(column(segments, &Segment::src), by_law)}},
                   {"pos_dst", {"pos", pick(column(segments, &Segment::dst), by_law)}},
                   {"rest_length", {"rest_length", by_law}}},
                  {}, {{"strain", {"strain"}}});
        if (Tables tables = force_tables(by_law); !tables.grid.empty())
            net.look_up("force_line", {"strain"}, tables);
        for_each_law("line", segments, by_law,
                     [&](const compiled_kernel &kernel, const Indices &members) {
                         Indices following = pick(by_law, members);
                         apply_law<Segment>(kernel, following,
                                            {{"strain", {"strain", members}},
                                             {"force_line", {"force_line", members}},
                                             {"rest_length", {"rest_length", following}}},
                                            {}, {{"force", {{"line_force", members}}}});
                     });
        pull(kernel_segment_of_law, by_law, {{"force", "line_force"}});
    }

    /// The fabric's pull and weight on its corners.
    void add_faces() {
        const std::vector<Face> &faces = system.faces;
        if (faces.empty()) return;
        add_fields(names_of(faces), {{"face_tension", 2}});
        std::map<std::string, Source> inputs;
        std::map<std::string, std::vector<Target>> outputs = {{"tension", {{"face_tension"}}}};
        for (int corner = 0; corner < 3; corner++) {
            Indices points;
            for (const Face &face : faces) points.push_back(face.points[corner]);
            std::string number = std::to_string(corner + 1);
            inputs.insert({{"pos_" + number, {"pos", points}}, {"vel_" + number, {"vel", points}}});
            outputs["force_" + number] = {{"force", points}};
            outputs["corner_mass"].push_back({"mass", points});
        }
        apply<Face>(kernel_face, range(faces.size()), inputs, {}, outputs);
    }

    void add_sagged_segments() {
        const std::vector<Segment> &segments = system.segments;
        Indices sagged = indices_where(segments, [](const Segment &one) { return one.sags; });
        pull(kernel_sagged_segment, sagged,
             {{"wind_src", {"wind", pick(column(segments, &Segment::src), sagged)}},
              {"wind_dst", {"wind", pick(column(segments, &Segment::dst), sagged)}}});
    }

    /// The tables of force that the segments `which` have, over all their strains together; no
    /// force where one has none.
    Tables force_tables(const Indices &which) const {
        std::set<double> strains;
        for (int k : which)
            if (const std::optional<ForceLaw> &table = system.segments[k].table)
                strains.insert(table->strain.begin(), table->strain.end());
        std::vector<double> grid(strains.begin(), strains.end());
        MatrixXd force = MatrixXd::Zero(which.size(), grid.size());
        for (int row = 0; row < force.rows(); row++)
            for (int k = 0; k < force.cols(); k++)
                if (const std::optional<ForceLaw> &table = system.segments[which[row]].table)
                    force(row, k) = table->at(grid[k]);
        return {grid, {force}};
    }

    /// The loads of the segments `which` on their ends, by a `kernel` that takes `inputs` for
    /// its law.
    void pull(const compiled_kernel &kernel, const Indices &which,
              std::map<std::string, Source> inputs = {}) {
        const std::vector<Segment> &segments = system.segments;
        Indices src = pick(column(segments, &Segment::src), which);
        Indices dst = pick(column(segments, &Segment::dst), which);
        inputs.insert({{"pos_src", {"pos", src}},
                       {"pos_dst", {"pos", dst}},
                       {"vel_src", {"vel", src}},
                       {"vel_dst", {"vel", dst}},
                       {"wind", {"segment_wind", which}},
                       {"rest_length", {"rest_length", which}},
                       {"rest_rate", {"rest_rate", which}}});
        apply<Segment>(kernel, which, inputs, {},
                       {{"tension", {{"tension", which}}},
                        {"spring", {{"force", src}, {"force", dst, -1.0}, {"spring", which}}},
                        {"drag_src", {{"force", src}, {"drag_src", which}}},
                        {"drag_dst", {{"force", dst}, {"drag_dst", which}}},
                        {"end_mass", {{"mass", src}, {"mass", dst}}}});
    }

    /// The pulleys, whose rope is of the material of their first segment.
    void add_pulleys() {
        const std::vector<Pulley> &pulleys = system.pulleys;
        Indices first, second;
        for (const Pulley &pulley : pulleys)
            first.push_back(pulley.first.front()), second.push_back(pulley.second.front());
        apply<Pulley>(kernel_pulley, range(pulleys.size()),
                      {{"tension_1", {"tension", first}},
                       {"tension_2", {"tension", second}},
                       {"pulley_vel", "x.pulley_vel"}, {"density", {"p.density", first}},
                       {"diameter", {"p.diameter", first}}},
                      {}, {{"acc", {"d.pulley_vel"}}});
    }

    /// Winches, each pulled by the segments of its tethers that end at its point and reeling
    /// their mean length as its law says.
    void add_winches() {
        const std::vector<Winch> &winches = system.winches;
        int n = winches.size();
        add_fields(names_of(winches),
                   {{"winch_pull", 3}, {"winch_length", 1}, {"winch_force", 1},
                    {"winch_friction", 1}, {"holding_torque", 1}});
        Combination pulls, lengths;
        for (int w = 0; w < n; w++)
            for (int tether : winches[w].tethers) {
                lengths.push_back({tether, w, 1.0 / winches[w].tethers.size()});
                for (int k : system.tethers[tether].segments) {
                    const Segment &segment = system.segments[k];
                    int point = winches[w].point;
                    double pull = (segment.src == point) - (segment.dst == point);
                    pulls.push_back({k, w, pull});
                }
            }
        net.combine("winch_pull", "spring", pulls);
        net.combine("winch_length", "x.tether_len", lengths);
        apply<Winch>(kernel_winch_load, range(n),
                     {{"pull", "winch_pull"}, {"reel_vel", "x.winch_vel"}}, {},
                     {{"force", {"winch_force"}}, {"friction", {"winch_friction"}},
                      {"holding_torque", {"holding_torque"}}});
        for_each_law("winch", winches, range(n),
                     [&](const compiled_kernel &kernel, const Indices &which) {
                         std::map<std::string, Source> given;
                         for (auto [name, field] :
                              {std::pair("pull", "winch_pull"), std::pair("force", "winch_force"),
                               std::pair("reel_vel", "x.winch_vel"),
                               std::pair("length", "winch_length"), std::pair("torque", "p.torque"),
                               std::pair("set_length", "p.winch_set_length"),
                               std::pair("friction", "winch_friction"),
                               std::pair("holding_torque", "holding_torque")})
                             given.insert({name, {field, which}});
                         apply_law<Winch>(kernel, which, given, {},
                                          {{"acc", {{"d.winch_vel", which}}}});
                     });
    }

    /// The body frames of the wings of points, fitted from them.
    void add_fitted_frames() {
        for (int wing : fitted) {
            const Wing &of = system.wings[wing];
            for (auto [point, weight] : of.origin) origin.push_back({point, wing, weight});
            int group = N_REFERENCES * wing;
            for (const WeightedPoints *points : {&of.z_from, &of.z_to, &of.y_from, &of.y_to}) {
                for (auto [point, weight] : *points) references.push_back({point, group, weight});
                group++;
            }
        }
        for (std::string name : {"pos", "vel"}) {
            net.add_field("reference_" + name, 3, N_REFERENCES * n_wings);
            net.combine("wing_" + name, name, origin);
            net.combine("reference_" + name, name, references);
        }
        net.apply(kernel_wing_frame, fitted.size(),
                  reference_groups({{"", "pos"}, {"_vel", "vel"}}), {},
                  {{"axes", {{"axes", fitted}}}, {"omega_b", {{"omega_b", fitted}}}});
    }

    /// The body frames of the wings, and the damping of the points against the frame that
    /// follows the wing each hangs from.
    void add_wing_frames() {
        Indices rigid = wings_where([&](int wing) { return system.wings[wing].body >= 0; });
        Indices bodies = pick(column(system.wings, &Wing::body), rigid);
        fitted = wings_where([&](int wing) { return system.wings[wing].body < 0; });
        add_fitted_frames();
        Combination of_bodies, bases;
        for (size_t k = 0; k < rigid.size(); k++) of_bodies.push_back({bodies[k], rigid[k], 1});
        for (int wing = 0; wing < n_wings; wing++)
            if (int base = system.wings[wing].base_point; base >= 0)
                bases.push_back({base, wing, 1});
        net.combine("wing_pos", "x.body_pos", of_bodies);
        net.combine("wing_vel", "x.body_vel", of_bodies);
        net.combine("omega_b", "x.body_omega", of_bodies);
        net.combine("wing_base", "pos", bases);
        net.apply(kernel_body_axes, rigid.size(), {{"quat", {"x.body_quat", bodies}}}, {},
                  {{"axes", {{"axes", rigid}}}});
        net.apply(kernel_tether_frame, n_wings,
                  {{"wing_pos", "wing_pos"}, {"wing_vel", "wing_vel"}, {"base", "wing_base"},
                   {"axes", "axes"}, {"omega_b", "omega_b"}},
                  {}, {{"spin", {"frame_spin"}}, {"stretch", {"frame_stretch"}}});
        add_fields(names_of(system.wings), {{"wing_air", 3}});
        if (environment.wind_field == WindField::PER_POINT)
            net.copy("wing_air", range(n_wings), "p.wing_wind");
        else
            blow("wing_air", n_wings, "wing_pos");
        std::vector<int> damped_by = damping_wings(system);
        Indices damped, columns, wings;
        for (size_t k = 0; k < free.size(); k++)
            if (int wing = damped_by[free[k]]; wing >= 0)
                damped.push_back(free[k]), columns.push_back(k), wings.push_back(wing);
        std::map<std::string, Source> moving = frame_for(wings);
        moving.insert({{"pos", {"x.pos", columns}}, {"vel", {"x.vel", columns}}});
        apply<Point>(kernel_frame_damping, damped, moving, {},
                     {{"deceleration", {{"deceleration", damped}}}});
    }

    /// The kernel inputs `z_from`, `z_to`, `y_from` and `y_to`, each with a suffix, of the wings
    /// of points, from the quantity of their reference points that belongs to the suffix.
    std::map<std::string, Source>
    reference_groups(const std::map<std::string, std::string> &quantities) const {
        std::map<std::string, Source> inputs;
        for (const auto &[suffix, quantity] : quantities)
            for (int group = 0; const char *name : {"z_from", "z_to", "y_from", "y_to"}) {
                Indices of_wings;
                for (int wing : fitted) of_wings.push_back(N_REFERENCES * wing + group);
                inputs.insert({name + suffix, {"reference_" + quantity, of_wings}});
                group++;
            }
        return inputs;
    }

    /// Lengths of the segments and, of each tether, its stretched length and mean tension.
    void add_line_outputs() {
        const std::vector<Segment> &segments = system.segments;
        add_fields(names_of(segments), {{"length", 1}});
        add_fields(names_of(system.tethers), {{"stretched_length", 1}, {"tether_force", 1}});
        net.apply(kernel_segment_length, segments.size(),
                  {{"pos_src", {"pos", column(segments, &Segment::src)}},
                   {"pos_dst", {"pos", column(segments, &Segment::dst)}}},
                  {}, {{"length", {"length"}}});
        for (auto [end, drag] : {std::pair(&Segment::src, "drag_src"),
                                 std::pair(&Segment::dst, "drag_dst")}) {
            Combination at_points;
            for (size_t k = 0; k < segments.size(); k++)
                at_points.push_back({int(k), segments[k].*end, 1});
            net.combine("drag_force", drag, at_points);
        }
        Combination sum, mean;
        for (size_t t = 0; t < system.tethers.size(); t++)
            for (int k : system.tethers[t].segments) {
                sum.push_back({k, int(t), 1});
                mean.push_back({k, int(t), 1.0 / system.tethers[t].segments.size()});
            }
        net.combine("stretched_length", "length", sum);
        net.combine("tether_force", "tension", mean);
    }

    /// The points' accelerations, those of riders by the chain rule from their bodies' rates.
    void add_accelerations(const std::optional<Riders> &riders) {
        add_fields(names_of(system.points), {{"acc", 3}});
        net.copy("acc", free, "d.vel");
        if (!riders) return;
        add_riders(*riders, kernel_body_point_acc, kernel_section_point_acc, kernel_tube_point_acc,
                   {{"acc", "acc"}}, true);
    }

    /// Where the wing is, how it points and moves and what the air does to it.
    void add_wing_outputs() {
        std::vector<std::string> names = names_of(system.wings);
        std::initializer_list<std::pair<std::string, int>> outputs = {
            {"elevation", 1}, {"azimuth", 1}, {"distance", 1}, {"elevation_vel", 1},
            {"azimuth_vel", 1}, {"distance_vel", 1}, {"elevation_acc", 1}, {"azimuth_acc", 1},
            {"distance_acc", 1}, {"heading", 1}, {"course", 1}, {"turn_rate", 3},
            {"turn_acc", 3}, {"apparent_wind_b", 3}, {"angle_of_attack", 1}, {"side_slip", 1}};
        add_fields(names, outputs);
        add_fields(names, {{"wing_acc", 3}, {"omega_rate", 3}, {"mid_twist", 1},
                           {"aero_force_b", 3}, {"aero_moment_b", 3}});
        Combination middle, of_bodies;
        for (int wing = 0; wing < n_wings; wing++) {
            const Indices &stations = part(wing).stations;
            int n = stations.size(); // the middle one, or the two next to the middle
            if (n) middle.insert(middle.end(), {{stations[(n - 1) / 2], wing, 0.5},
                                                {stations[n / 2], wing, 0.5}});
            if (int body = system.wings[wing].body; body >= 0) of_bodies.push_back({body, wing, 1});
        }
        net.combine("mid_twist", "station_angle", middle);
        net.combine("wing_acc", "d.body_vel", of_bodies);
        net.combine("omega_rate", "d.body_omega", of_bodies);
        net.add_field("reference_acc", 3, N_REFERENCES * n_wings);
        net.combine("wing_acc", "acc", origin);
        net.combine("reference_acc", "acc", references);
        net.apply(kernel_wing_spin_rate, fitted.size(),
                  reference_groups({{"", "pos"}, {"_vel", "vel"}, {"_acc", "acc"}}), {},
                  {{"omega_rate", {{"omega_rate", fitted}}}});
        std::map<std::string, std::vector<Target>> targets;
        for (const auto &[name, size] : outputs) targets.insert({name, {name.c_str()}});
        apply<Wing>(kernel_wing_kinematics, range(n_wings),
                    {{"pos", "wing_pos"}, {"vel", "wing_vel"}, {"acc", "wing_acc"},
                     {"base", "wing_base"}, {"axes", "axes"}, {"omega_b", "omega_b"},
                     {"omega_rate", "omega_rate"}, {"wind", "wing_air"},
                     {"mid_twist", "mid_twist"}},
                    {}, targets);
        for (int wing = 0; wing < n_wings; wing++) {
            if (auto whole = whole_load(wing)) {
                net.combine("aero_force_b", whole->first, {{wing, wing, 1}});
                net.combine("aero_moment_b", whole->second, {{wing, wing, 1}});
            } else if (system.wings[wing].aero_mode == AeroMode::PLATE) {
                add_plate_outputs(wing);
            } else if (flies_by(wing, AeroMode::PRESSURE)) {
                add_surface_outputs(wing);
            } else if (mesh(wing)) {
                sum_struts(wing, "aero_force_b", "aero_moment_b");
            }
        }
    }

    /// The frames following the `wings`, as the instances of a kernel read them, one each; that
    /// of the first wing for -1, which the kernel then leaves aside.
    static std::map<std::string, Source> frame_for(Indices wings) {
        std::ranges::replace(wings, -1, 0);
        return {{"frame_pos", {"wing_pos", wings}}, {"frame_vel", {"wing_vel", wings}},
                {"frame_axes", {"axes", wings}}, {"frame_spin", {"frame_spin", wings}},
                {"frame_stretch", {"frame_stretch", wings}}};
    }

    /// How the struts of a wing, the sections between them and its panels share their numbers.
    struct Spread {
        Combination blend, to_panels, to_struts; ///< struts to sections, to panels and back
        Combination sections_to_struts, sections_to_panels;
    };
    static Spread spread_of(const AeroMesh &mesh, const WingPart &own) {
        Spread spread;
        for (int section = 0; section <= mesh.n_panels(); section++) {
            int strut = own.struts[mesh.strut_left[section]];
            double weight = mesh.strut_weight[section];
            for (auto [source, share] :
                 {std::pair(strut, weight), std::pair(strut + 1, 1 - weight)}) {
                spread.blend.push_back({source, own.sections[section], share});
                spread.sections_to_struts.push_back({own.sections[section], source, share});
                for (int panel : {section - 1, section})
                    if (panel >= 0 && panel < mesh.n_panels()) {
                        spread.to_panels.push_back({source, own.panels[panel], 0.5 * share});
                        spread.to_struts.push_back({own.panels[panel], source, 0.5 * share});
                    }
            }
            bool at_an_end = section == 0 || section == mesh.n_panels();
            for (int panel : {section - 1, section})
                if (panel >= 0 && panel < mesh.n_panels())
                    spread.sections_to_panels.push_back(
                        {own.sections[section], own.panels[panel], at_an_end ? 1 : 0.5});
        }
        return spread;
    }

    /// What a wing's motion adds, where it is asked for: Wagner's lag, which every panel's angle
    /// of attack lacks where the polars are read, and the apparent wind at the panels' trailing
    /// edges less that at their leading edges.
    void add_unsteady(int wing, const Spread &spread) {
        const AeroMesh &mesh = *this->mesh(wing);
        const WingPart &own = part(wing);
        int n_struts = own.struts.size(), n = own.panels.size();
        if (lags(wing)) {
            Indices one = {wing}, state = {int(std::ranges::find(lagging, wing) - lagging.begin())};
            Combination mean, lacking;
            for (const Entry &entry : spread.blend)
                mean.push_back({entry.source, wing, entry.weight / (n + 1)});
            for (int panel : own.panels) lacking.push_back({wing, panel, -1});
            net.combine("mean_inflow", "strut_inflow", mean);
            net.apply(kernel_wagner_lag, 1,
                      {{"inflow", {"mean_inflow", one}}, {"lag", {"x.wake_lag", state}},
                       {"wagner_gains", {"p.wing_wagner_gains", one}},
                       {"wagner_rates", {"p.wing_wagner_rates", one}},
                       {"chordwise", {"p.mean_chordwise", state}},
                       {"normal", {"p.mean_normal", state}}, {"chord", {"p.mean_chord", state}}},
                      {},
                      {{"rate", {{"d.wake_lag", state}}},
                       {"deficiency", {{"wake_deficiency", one}}},
                       {"steady", {{"steady_lag", one}}}});
            net.combine("effective_alpha", "wake_deficiency", lacking);
        }
        if (!system.wings[wing].flow_curvature) return;
        net.apply(kernel_strut_inflow_gap, n_struts,
                  {{"vel_le", {"vel", mesh.strut_le}}, {"vel_te", {"vel", mesh.strut_te}},
                   {"wind_le", {"wind", mesh.strut_le}}, {"wind_te", {"wind", mesh.strut_te}},
                   {"axes", {"axes", Indices(n_struts, wing)}}},
                  {}, {{"inflow_gap", {{"strut_inflow_gap", own.struts}}}});
        net.combine("inflow_gap", "strut_inflow_gap", spread.to_panels);
    }

    /// The fields of the struts, sections and panels of all wings, one wing after the other.
    void add_panel_fields() {
        int n_sections = count_of(&WingPart::sections);
        for (const char *name : {"strut_le", "strut_te", "strut_inflow", "strut_force_le",
                                 "strut_force_te"})
            net.add_field(name, 3, n_struts);
        net.add_field("strut_rho", 1, n_struts);
        for (const char *name : {"inflow_b", "panel_force_le", "panel_force_te"})
            net.add_field(name, 3, n_panels);
        net.add_field("panel_rho", 1, n_panels);
        net.add_field("alpha", 1, n_panels);
        net.add_field("polar_lines", 6, n_panels);
        bool lags = !lagging.empty(), curved = false, deflected = false;
        for (int wing : paneled) {
            curved |= system.wings[wing].flow_curvature;
            deflected |= !mesh(wing)->deflections.empty();
        }
        for (const char *name : {"le_b", "te_b", "leg_force_le", "leg_force_te"})
            net.add_field(name, 3, n_sections);
        net.add_field("section_rho", 1, n_sections);
        if (std::ranges::any_of(paneled, [&](int wing) { return is_rigid(wing); })) {
            for (const char *name : {"rigid_le_b", "untwisted_te_b", "twisted_te_b", "te_vel_b"})
                net.add_field(name, 3, n_sections);
            for (const char *name : {"section_twist", "section_twist_rate"})
                net.add_field(name, 1, n_sections);
            for (const char *name : {"panel_normal", "panel_pitching"})
                net.add_field(name, 1, n_panels);
        }
        net.eliminate_first = {"panel_rho", "inflow_b", "le_b", "te_b", "panel_force_le",
                               "panel_force_te"};
        if (deflected || n_pairs) net.add_field("panel_deflection", 1, n_panels);
        if (deflected) net.add_field("polar_cells", 12, n_panels);
        if (n_pairs) add_surface_fields();
        has_effective = lags || curved;
        if (!has_effective) return;
        net.add_field("effective_alpha", 1, n_panels);
        net.add_field("inflow_gap", 3, n_panels);
        add_fields(names_of(system.wings), {{"wake_deficiency", 1}});
        if (lags) add_fields(names_of(system.wings), {{"mean_inflow", 3}, {"steady_lag", 2}});
        if (curved) net.add_field("strut_inflow_gap", 3, n_struts);
    }

    /// The edges and inflow of a wing's struts, spread to its panels.
    void add_strut_flow(int wing, const Spread &spread) {
        const AeroMesh &mesh = *this->mesh(wing);
        const Indices &struts = part(wing).struts;
        Indices the_wing(struts.size(), wing);
        net.apply(kernel_strut, struts.size(),
                  {{"pos_le", {"pos", mesh.strut_le}}, {"pos_te", {"pos", mesh.strut_te}},
                   {"vel_le", {"vel", mesh.strut_le}}, {"vel_te", {"vel", mesh.strut_te}},
                   {"wind_le", {"wind", mesh.strut_le}}, {"wind_te", {"wind", mesh.strut_te}},
                   {"rho_le", {"rho", mesh.strut_le}}, {"rho_te", {"rho", mesh.strut_te}},
                   {"axes", {"axes", the_wing}}, {"origin", {"wing_pos", the_wing}}},
                  {{"inflow_le_frac", Source("c.wing_inflow_le_frac", the_wing)}},
                  {{"le", {{"strut_le", struts}}}, {"te", {{"strut_te", struts}}},
                   {"inflow", {{"strut_inflow", struts}}}, {"rho", {{"strut_rho", struts}}}});
        if (is_rigid(wing)) return add_rigid_flow(wing, spread);
        net.combine("le_b", "strut_le", spread.blend);
        net.combine("te_b", "strut_te", spread.blend);
        Combination each;
        for (int section : part(wing).sections) each.push_back({section, section, 1});
        net.combine("le_b", "p.le_offset", each);
        net.combine("te_b", "p.te_offset", each);
        net.combine("inflow_b", "strut_inflow", spread.to_panels);
        net.combine("panel_rho", "strut_rho", spread.to_panels);
    }

    /// The sections of a rigid wing as it is built, each turned about its leading edge by the
    /// twist of the stations beside it, and the air its panels meet: the wind of the wing's
    /// origin, as the wing moves as a whole, at the density of its struts' heights.
    void add_rigid_flow(int wing, const Spread &spread) {
        const AeroMesh &mesh = *this->mesh(wing);
        const WingPart &own = part(wing);
        const Indices &sections = own.sections;
        int n = own.panels.size(), n_sections = sections.size();
        Combination le, te, twist, each;
        for (const Entry &entry : spread.blend) {
            int strut = entry.source - own.struts.front();
            le.push_back({mesh.strut_le[strut], entry.target, entry.weight});
            te.push_back({mesh.strut_te[strut], entry.target, entry.weight});
            if (int station = system.points[mesh.strut_le[strut]].station; station >= 0)
                twist.push_back({station, entry.target, entry.weight});
        }
        for (int section : sections) each.push_back({section, section, 1});
        net.combine("rigid_le_b", "c.anchor", le);
        net.combine("rigid_le_b", "p.le_offset", each);
        net.combine("untwisted_te_b", "c.anchor", te);
        net.combine("untwisted_te_b", "p.te_offset", each);
        net.combine("section_twist", "station_angle", twist);
        net.combine("section_twist_rate", "station_rate", twist);
        Indices before = sections, after = sections;
        std::shift_right(before.begin(), before.end(), 1);
        std::shift_left(after.begin(), after.end(), 1);
        before.front() = sections.front(), after.back() = sections.back();
        std::vector<double> is_first(n_sections, 0.0), is_last(n_sections, 0.0);
        is_first.front() = is_last.back() = 1;
        net.apply(kernel_twisted_section, n_sections,
                  {{"le", {"rigid_le_b", sections}}, {"te", {"untwisted_te_b", sections}},
                   {"before", {"rigid_le_b", before}}, {"after", {"rigid_le_b", after}},
                   {"angle", {"section_twist", sections}},
                   {"rate", {"section_twist_rate", sections}}},
                  {{"is_first", is_first}, {"is_last", is_last}},
                  {{"te", {{"te_b", sections}, {"twisted_te_b", sections}}},
                   {"te_vel", {{"te_vel_b", sections}}}});
        // what the circulation is solved on leads to nothing else that it is
        net.combine("le_b", "rigid_le_b", each);
        Indices left(sections.begin(), sections.end() - 1), the_wing(n, wing);
        Indices right(sections.begin() + 1, sections.end());
        net.apply(kernel_rigid_panel_inflow, n,
                  {{"le_1", {"rigid_le_b", left}}, {"te_1", {"twisted_te_b", left}},
                   {"le_2", {"rigid_le_b", right}}, {"te_2", {"twisted_te_b", right}},
                   {"te_vel_1", {"te_vel_b", left}},
                   {"te_vel_2", {"te_vel_b", right}}, {"inflow_b", {"wing_inflow_b", the_wing}},
                   {"omega_b", {"omega_b", the_wing}},
                   {"chord_weight", {"p.chord_weight", own.panels}}},
                  {{"inflow_le_frac", Source("c.wing_inflow_le_frac", the_wing)}},
                  {{"inflow", {{"inflow_b", own.panels}}}});
        net.combine("panel_rho", "strut_rho", spread.to_panels);
    }

    /// The forces on the legs of a wing's vortices from the bound ones to the trailing edge, on
    /// the edges of its sections.
    void add_leg_loads(int wing, const Spread &spread) {
        const Indices &sections = part(wing).sections;
        net.combine("section_rho", "strut_rho", spread.blend);
        double acts_at = mesh(wing)->solver.lifting_line ? 0.25 : 0.75;
        net.apply(kernel_leg_load, sections.size(),
                  {{"leg_force", {"p.leg_force", sections}}, {"rho", {"section_rho", sections}}},
                  {{"force_scale", Source("c.wing_force_scale", Indices(sections.size(), wing))},
                   {"acts_at", acts_at}},
                  {{"force_le", {{"leg_force_le", sections}}},
                   {"force_te", {{"leg_force_te", sections}}}});
    }

    /// How many samples the model holds of every live polar: the least size that takes those of
    /// each of its live wings.
    int live_samples() const {
        size_t most = 0;
        for (int wing : paneled)
            if (is_live(wing)) most = std::max<size_t>(most, mesh(wing)->live.offsets.size());
        return *std::ranges::lower_bound(AeroMesh::LiveSampling::SIZES, most);
    }

    /// The kernel of polars of `n_samples` samples.
    static const compiled_kernel &sampled_polars(int n_samples) {
        const compiled_kernel *kernels[] = {&kernel_sampled_polars_9, &kernel_sampled_polars_17,
                                            &kernel_sampled_polars_33, &kernel_sampled_polars_65};
        const auto &sizes = AeroMesh::LiveSampling::SIZES;
        return *kernels[std::ranges::find(sizes, n_samples) - sizes.begin()];
    }

    /// Each panel of a wing at the deflection of the flap nearest to it.
    void deflect_panels(int wing) {
        if (part(wing).flaps.empty()) return;
        Combination nearest;
        for (int flap : nearest_flaps(system, wing, *placed[wing]))
            nearest.push_back({flap, part(wing).panels[nearest.size()], 1});
        net.combine("panel_deflection", "flap_deflection", nearest);
    }

    /// The coefficients of a wing's panels where they are at the angles of attack `alpha`: the
    /// lines their polars follow there.
    void look_up_polars(int wing, const std::string &alpha) {
        const AeroMesh &mesh = *this->mesh(wing);
        const Indices &panels = part(wing).panels;
        if (is_live(wing))
            return net.apply(sampled_polars(live_samples()), panels.size(),
                             {{"alpha", {alpha, panels}}, {"reference", {"p.live_alpha", panels}},
                              {"samples", {"p.live_polars", panels}}},
                             {{"offsets", mesh.live.all_offsets(live_samples())}},
                             {{"polar_lines", {{"polar_lines", panels}}}});
        Tables polars = only_for(panels, n_panels, {mesh.alpha_grid, {mesh.cl, mesh.cd, mesh.cm},
                                                    mesh.deflections});
        if (mesh.deflections.empty()) return net.look_up("polar_lines", {alpha}, polars);
        net.look_up("polar_cells", {alpha, "panel_deflection"}, polars);
        net.apply(kernel_deflected_polars, panels.size(),
                  {{"polar_cells", {"polar_cells", panels}},
                   {"deflection", {"panel_deflection", panels}}},
                  {}, {{"polar_lines", {{"polar_lines", panels}}}});
    }

    /// A wing's panels between sections blended from its struts, and their forces back on the
    /// struts' points.
    void add_aerodynamics(int wing) {
        const AeroMesh &mesh = *this->mesh(wing);
        const WingPart &own = part(wing);
        const Indices &panels = own.panels;
        int n_struts = own.struts.size(), n = panels.size();
        Spread spread = spread_of(mesh, own);
        add_strut_flow(wing, spread);
        Indices the_wing(n_struts, wing), of_panels(n, wing);
        Indices left(own.sections.begin(), own.sections.end() - 1);
        Indices right(own.sections.begin() + 1, own.sections.end());
        std::map<std::string, Source> panel = {
            {"le_1", {"le_b", left}}, {"te_1", {"te_b", left}}, {"le_2", {"le_b", right}},
            {"te_2", {"te_b", right}}, {"inflow", {"inflow_b", panels}},
            {"induced_vel", {"p.induced_vel", panels}},
            {"chord_weight", {"p.chord_weight", panels}}};
        net.apply(kernel_panel_alpha, n, panel, {}, {{"alpha", {{"alpha", panels}}}});
        bool unsteady = lags(wing) || system.wings[wing].flow_curvature;
        if (has_effective) { // what the polars are read at, of every wing where of any
            Combination as_it_is;
            for (int k : panels) as_it_is.push_back({k, k, 1});
            net.combine("effective_alpha", "alpha", as_it_is);
        }
        if (unsteady) add_unsteady(wing, spread);
        if (!mesh.deflections.empty() || flies_by(wing, AeroMode::PRESSURE)) deflect_panels(wing);
        look_up_polars(wing, unsteady ? "effective_alpha" : "alpha");
        panel.insert({"induced_gap", {"p.induced_gap", panels}});
        panel.insert({"rho", {"panel_rho", panels}});
        panel.insert({"polar_lines", {"polar_lines", panels}});
        if (unsteady) {
            panel.insert({"deficiency", {"wake_deficiency", of_panels}});
            panel.insert({"inflow_gap", {"inflow_gap", panels}});
        }
        std::map<std::string, Constant> constants = {
            {"force_scale", Source("c.wing_force_scale", of_panels)}};
        std::map<std::string, std::vector<Target>> loads = {
            {"force_le", {{"panel_force_le", panels}}}, {"force_te", {{"panel_force_te", panels}}}};
        if (const std::string &own = system.wings[wing].law.name; !own.empty()) {
            panel.insert({"alpha", {"alpha", panels}});
            apply_law<Wing>(law("panel", own), of_panels, panel, constants, loads);
        } else {
            net.apply(unsteady ? kernel_unsteady_panel_load : kernel_panel_load, n, panel,
                      constants, loads);
            if (double viscosity = mesh.solver.span_friction; viscosity > 0) {
                constants.insert({"viscosity", viscosity});
                std::map<std::string, Source> flow = panel;
                for (const char *other : {"polar_lines", "deficiency", "inflow_gap"})
                    flow.erase(other);
                net.apply(kernel_span_friction, n, flow, constants, loads);
            }
        }
        if (mesh.solver.leg_force) add_leg_loads(wing, spread);
        if (flies_by(wing, AeroMode::PRESSURE)) {
            // the surface takes a leg's force by the panels beside it
            for (std::string edge : {"le", "te"})
                if (mesh.solver.leg_force)
                    net.combine("panel_force_" + edge, "leg_force_" + edge,
                                spread.sections_to_panels);
            return add_surface_loads(wing, panel);
        }
        if (is_rigid(wing)) return add_rigid_loads(wing, panel);
        for (std::string edge : {"le", "te"}) {
            net.combine("strut_force_" + edge, "panel_force_" + edge, spread.to_struts);
            if (mesh.solver.leg_force)
                net.combine("strut_force_" + edge, "leg_force_" + edge,
                            spread.sections_to_struts);
        }
        std::string held = flies_by(wing, AeroMode::DIRECT) ? "p.held" : "strut";
        for (auto [edge, points] : {std::pair("_force_le", &mesh.strut_le),
                                    std::pair("_force_te", &mesh.strut_te)})
            net.apply(kernel_to_world, n_struts,
                      {{"axes", {"axes", the_wing}}, {"force_b", {held + edge, own.struts}}}, {},
                      {{"force", {{"force", *points}, {"aero_force", *points}}}});
    }

    /// The station that the moment of each panel of a rigid wing turns, or none where the wing
    /// has no stations: that of the strut the panel lies nearest to along the span, of two equally
    /// near the outer one; the only one of a wing with one station.
    Indices nearest_stations(int wing) const {
        constexpr double TIED = 1e-9; ///< of the way from strut to strut
        const AeroMesh &mesh = *this->mesh(wing);
        const Indices &stations = part(wing).stations;
        int n_struts = mesh.strut_le.size();
        auto along = [&](int section) {
            return mesh.strut_left[section] + 1 - mesh.strut_weight[section];
        };
        auto outer = [&](int strut) { return std::abs(2 * strut - (n_struts - 1)); };
        Indices nearest;
        for (size_t panel = 0; panel < mesh.chord_weight.size() && !stations.empty(); panel++) {
            double place = 0.5 * (along(panel) + along(panel + 1));
            int before = std::min(int(place), n_struts - 2), strut = std::lround(place);
            if (std::abs(place - before - 0.5) < TIED)
                strut = outer(before) > outer(before + 1) ? before : before + 1;
            int station = system.points[mesh.strut_le[strut]].station;
            nearest.push_back(station < 0 ? stations.front() : station);
        }
        return nearest;
    }

    /// The loads of a rigid wing's panels on the wing as a whole, at its origin, and the moments
    /// that turn its stations, each station's those of the panels nearest to it. A wing that
    /// holds its forces holds the wing's share of each panel's drag.
    void add_rigid_loads(int wing, std::map<std::string, Source> panel) {
        const WingPart &own = part(wing);
        const Indices &panels = own.panels, &sections = own.sections;
        int n = panels.size();
        Indices the_wing(n, wing), stations = nearest_stations(wing);
        std::map<std::string, std::vector<Target>> loads = {
            {"force", {{"solved_force_b", the_wing}}}, {"moment", {{"solved_moment_b", the_wing}}},
            {"normal", {{"panel_normal", panels}}}, {"pitching", {{"panel_pitching", panels}}}};
        for (const char *other : {"induced_vel", "induced_gap", "rho", "polar_lines",
                                  "deficiency", "inflow_gap", "alpha"})
            panel.erase(other);
        panel.insert({{"force_le", {"panel_force_le", panels}},
                      {"force_te", {"panel_force_te", panels}}});
        bool held = flies_by(wing, AeroMode::DIRECT);
        if (held) {
            panel.insert({"drag_frac", {"p.wing_drag_frac", the_wing}});
        } else {
            panel.erase("inflow");
        }
        net.apply(held ? kernel_shared_panel_wrench : kernel_panel_wrench, n, panel, {}, loads);
        if (!stations.empty())
            net.apply(kernel_panel_hinge, n,
                      {{"normal", {"panel_normal", panels}},
                       {"pitching", {"panel_pitching", panels}},
                       {"moment_frac", {"p.station_moment_frac", stations}}},
                      {}, {{"moment", {{"station_air_moment", stations}}}});
        if (mesh(wing)->solver.leg_force)
            for (std::string edge : {"le", "te"})
                net.apply(kernel_wing_load, sections.size(),
                          {{"pos_b", {edge + "_b", sections}},
                           {"force_b", {"leg_force_" + edge, sections}}},
                          {},
                          {{"force", {{"solved_force_b", Indices(sections.size(), wing)}}},
                           {"moment", {{"solved_moment_b", Indices(sections.size(), wing)}}}});
        if (flies_by(wing, AeroMode::LINEARIZED)) return;
        Combination each;
        for (int station : own.stations) each.push_back({station, station, 1});
        net.combine("station_moment", held ? "p.held_station_moment" : "station_air_moment",
                    each);
    }

    /// The loads of the air on the rigid wings that it loads as a whole, by the laws that they
    /// follow.
    void add_aero_laws() {
        Indices wings = lawful();
        if (wings.empty()) return;
        for (auto [name, size] : {std::pair("wing_alpha", 1), std::pair("wing_beta", 1),
                                  std::pair("law_force_b", 3), std::pair("law_moment_b", 3)})
            net.add_field(name, size, n_wings);
        net.apply(kernel_wing_flow, wings.size(),
                  {{"inflow", {"wing_inflow", wings}}, {"axes", {"axes", wings}},
                   {"omega_b", {"omega_b", wings}}},
                  {},
                  {{"inflow_b", {{"wing_inflow_b", wings}}}, {"alpha", {{"wing_alpha", wings}}},
                   {"beta", {{"wing_beta", wings}}}});
        for_each_law("aero", system.wings, wings,
                     [&](const compiled_kernel &kernel, const Indices &members) {
                         Indices which = pick(wings, members);
                         std::map<std::string, Source> given;
                         for (auto [name, field] :
                              {std::pair("inflow_b", "wing_inflow_b"), std::pair("rho", "wing_rho"),
                               std::pair("omega_b", "omega_b"), std::pair("axes", "axes"),
                               std::pair("alpha", "wing_alpha"), std::pair("beta", "wing_beta")})
                             given.insert({name, {field, which}});
                         apply_law<Wing>(kernel, which, given, {},
                                         {{"force_b", {{"law_force_b", which}}},
                                          {"moment_b", {{"law_moment_b", which}}}});
                     });
    }

    /// The forces on a wing's struts, summed over them to `force`, and their moment about the
    /// wing to `moment`, in its frame.
    void sum_struts(int wing, const std::string &force, const std::string &moment) {
        const Indices &struts = part(wing).struts;
        Indices the_wing(struts.size(), wing);
        for (std::string edge : {"le", "te"})
            net.apply(kernel_wing_load, struts.size(),
                      {{"pos_b", {"strut_" + edge, struts}},
                       {"force_b", {"strut_force_" + edge, struts}}},
                      {}, {{"force", {{force, the_wing}}}, {"moment", {{moment, the_wing}}}});
    }

    /// The fields of the wings that are loaded as a whole, by coefficients or by a law, and the
    /// wind that each wing as a whole meets, in the world's frame, where a wing reads it.
    void add_linearized_fields() {
        bool linearized = has_any(&WingPart::inputs);
        bool rigid = std::ranges::any_of(paneled, [&](int wing) { return is_rigid(wing); });
        bool whole = rigid || !lawful().empty();
        if (!whole && !n_pairs) return;
        net.add_field("wing_inflow", 3, n_wings);
        net.copy("wing_inflow", range(n_wings), "wing_air");
        net.copy("wing_inflow", range(n_wings), "p.wing_wind_disturbance");
        net.copy("wing_inflow", range(n_wings), "wing_vel", -1);
        if (!whole) return;
        net.add_field("wing_inflow_b", 3, n_wings);
        net.add_field("wing_rho", 1, n_wings);
        add_density("wing_rho", n_wings, "wing_pos");
        if (!rigid) return;
        for (const char *name : {"solved_force_b", "solved_moment_b"})
            net.add_field(name, 3, n_wings);
        net.add_field("station_air_moment", 1, system.stations.size());
        if (linearized) add_coefficient_fields();
        for (int wing : paneled)
            if (is_rigid(wing)) add_wing_flow(wing);
    }

    void add_coefficient_fields() {
        for (const char *name : {"linear_force_b", "linear_moment_b"})
            net.add_field(name, 3, n_wings);
        net.add_field("aero_inputs", 1, count_of(&WingPart::inputs));
        int n_coefficients = count_of(&WingPart::coefficients);
        for (const char *name : {"solved_coefficients", "aero_coefficients"})
            net.add_field(name, 1, n_coefficients);
        net.copy("aero_coefficients", range(n_coefficients), "p.aero_coefficients");
    }

    /// The outputs of a kernel, each to the column of `field` that is next of `columns`.
    static std::map<std::string, std::vector<Target>>
    into(const char *field, const Indices &columns, std::initializer_list<const char *> outputs) {
        std::map<std::string, std::vector<Target>> targets;
        for (int k = 0; const char *output : outputs)
            targets.insert({output, {{field, {columns[k++]}}}});
        return targets;
    }

    /// The air past the origin of a rigid wing in its frame and, of a linearized one, what its
    /// coefficients follow.
    void add_wing_flow(int wing) {
        const WingPart &own = part(wing);
        Indices one = {wing};
        std::map<std::string, std::vector<Target>> flow;
        if (!own.inputs.empty()) {
            flow = into("aero_inputs", own.inputs,
                        {"alpha", "beta", "omega_x", "omega_y", "omega_z"});
            Combination twists;
            for (size_t k = 0; k < own.stations.size(); k++)
                twists.push_back({own.stations[k], own.inputs[N_FLOW_INPUTS + k], 1});
            net.combine("aero_inputs", "station_angle", twists);
        }
        flow.insert({"inflow_b", {{"wing_inflow_b", one}}});
        net.apply(kernel_wing_flow, 1,
                  {{"inflow", {"wing_inflow", one}}, {"axes", {"axes", one}},
                   {"omega_b", {"omega_b", one}}},
                  {}, flow);
    }

    /// The coefficients of a wing's panels' forces and those that follow the flow linearly,
    /// whose loads the wing's body and its stations take.
    void add_linearized(int wing) {
        const WingPart &own = part(wing);
        const Indices &stations = own.stations;
        int n_stations = stations.size();
        Indices one = {wing}, the_wing(n_stations, wing);
        Indices of_stations(own.coefficients.begin() + N_WING_COEFFICIENTS,
                            own.coefficients.end());

        std::map<std::string, Constant> reference = {
            {"area", placed[wing]->projected_area()},
            {"chord", std::ranges::max(placed[wing]->chord)}};
        std::map<std::string, Source> air = {{"inflow_b", {"wing_inflow_b", one}},
                                             {"rho", {"wing_rho", one}}};
        std::map<std::string, Source> at_stations = {{"inflow_b", {"wing_inflow_b", the_wing}},
                                                     {"rho", {"wing_rho", the_wing}}};
        auto with = [](std::map<std::string, Source> inputs,
                       std::map<std::string, Source> more) {
            inputs.merge(more);
            return inputs;
        };
        std::initializer_list<const char *> names = {"cl", "cd", "cs", "cm_x", "cm_y", "cm_z"};
        net.apply(kernel_wing_coefficients, 1,
                  with(air, {{"force", {"solved_force_b", one}},
                             {"moment", {"solved_moment_b", one}}}),
                  reference, into("solved_coefficients", own.coefficients, names));
        net.apply(kernel_station_coefficient, n_stations,
                  with(at_stations, {{"moment", {"station_air_moment", stations}}}), reference,
                  {{"cm", {{"solved_coefficients", of_stations}}}});

        Indices coefficient, input;
        for (int j : own.inputs)
            for (int i : own.coefficients) coefficient.push_back(i), input.push_back(j);
        net.apply(kernel_taylor_term, input.size(),
                  {{"slope", {"p.aero_jacobian", own.slopes}}, {"input", {"aero_inputs", input}},
                   {"about", {"p.aero_inputs", input}}},
                  {}, {{"change", {{"aero_coefficients", coefficient}}}});

        std::map<std::string, Source> coefficients =
            with(air, {{"drag_frac", {"p.wing_drag_frac", one}}});
        for (int k = 0; const char *name : names)
            coefficients.insert({name, {"aero_coefficients", {own.coefficients[k++]}}});
        net.apply(kernel_coefficient_load, 1, coefficients, reference,
                  {{"force", {{"linear_force_b", one}}}, {"moment", {{"linear_moment_b", one}}}});
        net.apply(kernel_station_load, n_stations,
                  with(at_stations, {{"cm", {"aero_coefficients", of_stations}}}), reference,
                  {{"moment", {{"station_moment", stations}}}});
    }

    /// The fields of the surfaces of the wings that fly by the pressure on them.
    void add_surface_fields() {
        for (const char *name : {"surface_chordwise", "surface_normal", "surface_moment",
                                 "surface_arm", "surface_net", "residual", "couple"})
            net.add_field(name, 3, n_panels);
        net.add_field("surface_traction", 3, n_pairs);
        for (const char *name : {"pair_alpha", "pair_deflection"}) net.add_field(name, 1, n_pairs);
        auto has_tables = [&](int wing) { return surfaces[wing] && !is_live(wing); };
        if (std::ranges::any_of(paneled, has_tables)) {
            net.add_field("pattern_cells", 12, n_panels);
            net.add_field("traction_cells", 8, n_pairs);
        }
        add_fields(pick(names_of(system.points), loaded), {{"point_force_b", 3}});
        net.add_field("loaded_pos_b", 3, loaded.size());
    }

    /// The columns of `loaded` that hold the points of a wing's pairs, or each of them once.
    Indices loaded_by(int wing, bool once = false) const {
        Indices columns;
        for (int point : surfaces[wing]->point)
            columns.push_back(std::ranges::find(loaded, point) - loaded.begin());
        if (!once) return columns;
        std::ranges::sort(columns);
        columns.erase(std::ranges::unique(columns).begin(), columns.end());
        return columns;
    }

    /// The forces of a wing's panels, whose edges and flow are the kernel inputs `panel`, spread
    /// over the points of the ribs: the traction of their surfaces, held, and what it lacks.
    void add_surface_loads(int wing, const std::map<std::string, Source> &panel) {
        const SurfaceMap &surface = *surfaces[wing];
        const Indices &panels = part(wing).panels, &pairs = part(wing).pairs;
        Indices of_pairs = pick(panels, surface.panel), points = loaded_by(wing);
        bool live = is_live(wing);
        std::map<std::string, Source> edges;
        for (const char *name : {"le_1", "te_1", "le_2", "te_2", "chord_weight"})
            edges.insert(*panel.find(name));
        std::optional<SurfaceTables> tables;
        if (!live) {
            tables.emplace(surface);
            net.look_up("pattern_cells", {"alpha", "panel_deflection"},
                        only_for(panels, n_panels, tables->pattern));
        }
        std::map<std::string, Source> flow = edges;
        flow.insert({{"rho", {"panel_rho", panels}},
                     {"inflow", {"wing_inflow", Indices(panels.size(), wing)}},
                     {"alpha", {"alpha", panels}}, {"deflection", {"panel_deflection", panels}},
                     {"cells", {live ? "p.live_pattern" : "pattern_cells", panels}}});
        net.apply(kernel_surface_pattern, panels.size(), flow, {},
                  {{"chordwise", {{"surface_chordwise", panels}}},
                   {"normal", {{"surface_normal", panels}}},
                   {"moment", {{"surface_moment", panels}}}, {"arm", {{"surface_arm", panels}}}});

        Combination to_pairs, to_panels, to_points, residuals, couples;
        for (size_t k = 0; k < pairs.size(); k++) {
            to_pairs.push_back({of_pairs[k], pairs[k], 1});
            to_panels.push_back({pairs[k], of_pairs[k], 1});
            to_points.push_back({pairs[k], points[k], 1});
            residuals.push_back({of_pairs[k], points[k], surface.residual_share[k]});
            couples.push_back({of_pairs[k], points[k], surface.couple_share[k]});
        }
        net.combine("pair_alpha", "alpha", to_pairs);
        net.combine("pair_deflection", "panel_deflection", to_pairs);
        if (tables)
            net.look_up("traction_cells", {"pair_alpha", "pair_deflection"},
                        only_for(pairs, n_pairs, tables->traction));
        net.apply(kernel_surface_traction, pairs.size(),
                  {{"chordwise", {"surface_chordwise", of_pairs}},
                   {"normal", {"surface_normal", of_pairs}}, {"alpha", {"pair_alpha", pairs}},
                   {"deflection", {"pair_deflection", pairs}},
                   {"cells", {live ? "p.live_traction" : "traction_cells", pairs}}},
                  {}, {{"traction", {{"surface_traction", pairs}}}});

        net.combine("surface_net", "p.held_traction", to_panels);
        edges.insert({{"force_le", {"panel_force_le", panels}},
                      {"force_te", {"panel_force_te", panels}}, {"net", {"surface_net", panels}},
                      {"moment", {"p.held_traction_moment", panels}},
                      {"arm", {"p.held_residual_arm", panels}}});
        net.apply(kernel_surface_balance, panels.size(), edges, {},
                  {{"residual", {{"residual", panels}}}, {"couple", {{"couple", panels}}}});
        net.combine("point_force_b", "p.held_traction", to_points);
        net.combine("point_force_b", "residual", residuals);
        net.combine("point_force_b", "couple", couples);
        Indices columns = loaded_by(wing, true), in_world = pick(loaded, columns);
        net.apply(kernel_to_world, columns.size(),
                  {{"axes", {"axes", Indices(columns.size(), wing)}},
                   {"force_b", {"point_force_b", columns}}},
                  {}, {{"force", {{"force", in_world}, {"aero_force", in_world}}}});
    }

    /// The sum of the forces that the points of a wing's surface take and their moment about
    /// the wing.
    void add_surface_outputs(int wing) {
        Indices columns = loaded_by(wing, true);
        Indices points = pick(loaded, columns), the_wing(columns.size(), wing);
        net.apply(kernel_wing_point, columns.size(),
                  {{"pos", {"pos", points}}, {"origin", {"wing_pos", the_wing}},
                   {"axes", {"axes", the_wing}}},
                  {}, {{"pos_b", {{"loaded_pos_b", columns}}}});
        net.apply(kernel_wing_load, columns.size(),
                  {{"pos_b", {"loaded_pos_b", columns}}, {"force_b", {"point_force_b", columns}}},
                  {}, {{"force", {{"aero_force_b", the_wing}}},
                       {"moment", {{"aero_moment_b", the_wing}}}});
    }

    /// The state of each of `bodies` as a kernel reads it, the names ending in `suffix`; with
    /// `rates` also its rate, the names ending in `_rate`.
    static std::map<std::string, Source> body_states(const Indices &bodies,
                                                     const std::string &pose_prefix,
                                                     const std::string &suffix, bool rates) {
        std::map<std::string, Source> states;
        for (auto [name, state] :
             {std::pair(pose_prefix + "pos", "body_pos"),
              std::pair(pose_prefix + "vel", "body_vel"),
              std::pair(std::string("quat"), "body_quat"),
              std::pair(std::string("omega_b"), "body_omega")}) {
            states.insert({name + suffix, {std::string("x.") + state, bodies}});
            if (rates)
                states.insert({name + suffix + "_rate", {std::string("d.") + state, bodies}});
        }
        return states;
    }

    /// The states of the two bodies of the tubes `which`, as a tube kernel reads them.
    std::map<std::string, Source> tube_ends(const Indices &which, bool rates = false) const {
        auto ends = body_states(pick(column(system.tubes, &Tube::body_a), which), "", "_a", rates);
        ends.merge(body_states(pick(column(system.tubes, &Tube::body_b), which), "", "_b", rates));
        return ends;
    }

    /// Position and velocity of every point riding a body or a tube.
    void add_riding_points(const Riders &riders) {
        add_riders(riders, kernel_body_point, kernel_section_point, kernel_tube_point,
                   {{"pos", "pos"}, {"vel", "vel"}}, false);
    }

    /// Give the `quantities` of the riding points, each an output of the kernels and the points'
    /// field it goes to; the kernels take the bodies' states and, with `rates`, their rates.
    void add_riders(const Riders &riders, const compiled_kernel &on_body,
                    const compiled_kernel &on_section, const compiled_kernel &on_tube,
                    const std::map<std::string, std::string> &quantities, bool rates) {
        Indices body = pick(column(system.points, &Point::body), riders.on_body);
        Indices section_body = pick(column(system.points, &Point::body), riders.on_section);
        Indices station = pick(column(system.points, &Point::station), riders.on_section);
        Indices tube = pick(column(system.points, &Point::tube), riders.on_tube);
        auto of = [&](const Indices &points) {
            std::map<std::string, std::vector<Target>> targets;
            for (const auto &[output, field] : quantities)
                targets.insert({output, {{field, points}}});
            return targets;
        };
        net.apply(on_body, body.size(), body_states(body, "body_", "", rates),
                  {{"anchor", Source("c.anchor", riders.on_body)}}, of(riders.on_body));
        std::map<std::string, Source> turned = body_states(section_body, "body_", "", rates);
        turned.insert({{"angle", {"station_angle", station}},
                       {"turn_rate", {"station_rate", station}}});
        if (rates)
            turned.insert({{"angle_rate", {"station_rate", station}},
                           {"turn_rate_rate", {"station_acc", station}}});
        apply<Station>(on_section, station, turned,
                       {{"anchor", Source("c.anchor", riders.on_section)}},
                       of(riders.on_section));
        std::map<std::string, Constant> constants = riders.tubes.of(on_tube, tube);
        constants.insert({"frac", Source("c.tube_frac", riders.on_tube)});
        constants.insert({"offset", Source("c.tube_offset", riders.on_tube)});
        apply<Tube>(on_tube, tube, tube_ends(tube, rates), constants, of(riders.on_tube));
    }

    /// The kernel of the law of a `tube`: of a `timoshenko` one that does not soften, the one
    /// without softening.
    static const compiled_kernel &tube_kernel(const Tube &tube) {
        bool soft = tube.torsion_law.softening != Softening::NONE
                    || tube.bending_law.softening != Softening::NONE;
        static const std::map<std::string, const compiled_kernel *> unsoftened = {
            {"timoshenko", &kernel_tube}, {"elastic", &kernel_elastic_tube},
            {"elastic_energy", &kernel_elastic_energy_tube}};
        auto plain = unsoftened.find(tube.law.name);
        return soft || plain == unsoftened.end() ? law("tube", tube.law.name) : *plain->second;
    }

    /// Rate of every body's state: the loads of its tubes and of the points riding it.
    void add_bodies(const Riders &riders) {
        const std::vector<Tube> &tubes = system.tubes;
        int n = system.bodies.size();
        add_fields(names_of(system.bodies),
                   {{"body_force", 3}, {"body_moment", 3}, {"carried_mass", 1},
                    {"carried_first", 3}, {"carried_second", 6}, {"carried_apparent_mass", 1},
                    {"body_mass", 1}, {"com_offset", 3}, {"body_inertia", 6}});
        for (int wing = 0; wing < n_wings; wing++)
            if (auto whole = whole_load(wing))
                for (auto [load, field] : {std::pair(whole->first, "body_force"),
                                           std::pair(whole->second, "body_moment")})
                    net.apply(kernel_to_world, 1,
                              {{"axes", {"axes", {wing}}}, {"force_b", {load, {wing}}}}, {},
                              {{"force", {{field, {system.wings[wing].body}}}}});
        Indices body_a = column(tubes, &Tube::body_a), body_b = column(tubes, &Tube::body_b);
        std::map<const compiled_kernel *, Indices> by_kernel;
        for (size_t k = 0; k < tubes.size(); k++)
            by_kernel[&tube_kernel(tubes[k])].push_back(k);
        for (const auto &[kernel, which] : by_kernel)
            apply_law<Tube>(*kernel, which, tube_ends(which), riders.tubes.of(*kernel, which),
                        {{"force_a", {{"body_force", pick(body_a, which)}}},
                         {"moment_a", {{"body_moment", pick(body_a, which)}}},
                         {"force_b", {{"body_force", pick(body_b, which)}}},
                         {"moment_b", {{"body_moment", pick(body_b, which)}}}});
        Indices carried = riders.on_body, carrier;
        carried.insert(carried.end(), riders.on_section.begin(), riders.on_section.end());
        int n_rigid = carried.size();
        for (int k : carried) carrier.push_back(system.points[k].body);
        std::vector<double> on_station(n_rigid, 0.0);
        std::fill_n(on_station.begin() + riders.on_body.size(), riders.on_section.size(), 1.0);
        Indices on_tubes, end_body;
        std::vector<double> tube_end;
        for (int k : riders.on_tube) {
            const Tube &tube = tubes[system.points[k].tube];
            for (auto [body, end] : {std::pair(tube.body_a, 0.0), std::pair(tube.body_b, 1.0)})
                on_tubes.push_back(k), end_body.push_back(body), tube_end.push_back(end);
        }
        auto load = [&](const Indices &points, const Indices &bodies,
                        std::map<std::string, Constant> constants) {
            Indices wings;
            for (int point : points) {
                int station = system.points[point].station;
                wings.push_back(station < 0 ? 0 : system.stations[station].wing);
            }
            constants.insert(
                {"turned_by_stations",
                 n_wings ? Constant(Source("c.wing_turned_by_stations", wings)) : Constant(1.0)});
            net.apply(kernel_rider_load, points.size(),
                      {{"pos", {"pos", points}}, {"body_pos", {"x.body_pos", bodies}},
                       {"force", {"force", points}}, {"mass", {"mass", points}},
                       {"apparent_mass", {"p.apparent_mass", points}}},
                      constants,
                      {{"force", {{"body_force", bodies}}}, {"moment", {{"body_moment", bodies}}},
                       {"apparent_mass", {{"carried_apparent_mass", bodies}}}});
        };
        load(carried, carrier, {{"on_tube", 0.0}, {"tube_end", 0.0}, {"tube_frac", 0.0},
                                {"on_station", on_station}});
        load(on_tubes, end_body, {{"on_tube", 1.0}, {"tube_end", tube_end},
                                  {"tube_frac", Source("c.tube_frac", on_tubes)},
                                  {"on_station", 0.0}});
        net.apply(kernel_rider_mass, n_rigid, {{"mass", {"mass", carried}}},
                  {{"anchor", Source("c.anchor", carried)}},
                  {{"mass", {{"carried_mass", carrier}}}, {"first", {{"carried_first", carrier}}},
                   {"second", {{"carried_second", carrier}}}});
        apply<Body>(kernel_body_mass, range(n),
                    {{"carried_mass", "carried_mass"}, {"carried_first", "carried_first"},
                     {"carried_second", "carried_second"}}, {},
                    {{"mass", {"body_mass"}}, {"com_offset", {"com_offset"}},
                     {"inertia", {"body_inertia"}}});
        add_body_rates();
        add_station_rates(riders);
    }

    /// The motion of every body that is not fixed, damped against the frame following its wing
    /// where it has one.
    void add_body_rates() {
        Indices moving =
            indices_where(system.bodies, [](const Body &body) { return !body.fixed; });
        Indices wings = pick(damping_wings_of_bodies(system), moving);
        std::vector<double> follows_wing;
        for (int wing : wings) follows_wing.push_back(wing >= 0);
        std::map<std::string, Source> inputs = frame_for(wings);
        for (auto [name, field] :
             {std::pair("pos", "x.body_pos"), std::pair("vel", "x.body_vel"),
              std::pair("quat", "x.body_quat"), std::pair("omega_b", "x.body_omega"),
              std::pair("force", "body_force"), std::pair("moment", "body_moment"),
              std::pair("carried_mass", "carried_mass"),
              std::pair("carried_first", "carried_first"),
              std::pair("carried_second", "carried_second"),
              std::pair("carried_apparent_mass", "carried_apparent_mass")})
            inputs.insert({name, {field, moving}});
        apply<Body>(kernel_body_rates, moving, inputs,
                    {{"follows_wing", follows_wing}},
                    {{"vel", {{"d.body_pos", moving}}}, {"acc", {{"d.body_vel", moving}}},
                     {"quat_rate", {{"d.body_quat", moving}}},
                     {"omega_rate", {{"d.body_omega", moving}}}});
    }

    static constexpr int N_REFERENCES = 4; ///< groups of points that a fitted frame is of

    const KiteSystem &system;
    const Environment &environment;
    int n_points, n_wings, n_panels = 0, n_struts = 0; ///< the last two of all wings
    Indices free, turning; ///< points, and stations, with a state of their own
    Indices paneled, lagging, fitted; ///< wings that fly by panels, that lag, and those of points
    Combination origin, references; ///< of the fitted frames, from the points
    std::vector<std::optional<PlacedPanels>> placed; ///< of the wings that fly by panels
    std::vector<std::optional<SurfaceMap>> surfaces; ///< of a wing that flies by the pressure on it
    int n_pairs = 0; ///< of a panel and a point that its surface loads, of all wings
    bool has_effective = false; ///< whether a wing reads its polars off its angles of attack
    Indices loaded; ///< points that the surfaces load
    KiteNetwork net;
};

} // namespace

KiteNetwork wire(const KiteSystem &system) { return Wiring(system).run(); }

const std::string &KiteNetwork::component(const std::string &name, int column) const {
    auto found = names.find(field(name).name);
    if (found == names.end())
        throw std::invalid_argument("the columns of " + name + " belong to no named component");
    return found->second.at(column);
}

std::vector<std::string> section_fields(const KiteSystem &system) {
    std::vector<std::string> fields;
    bool deflected = false;
    for (const Wing &wing : system.wings)
        if (const AeroMesh *mesh = wing.panels()) {
            fields = {"le_b", "te_b", "inflow_b"};
            deflected |= !mesh->deflections.empty();
        }
    if (deflected) fields.push_back("panel_deflection");
    return fields;
}

std::vector<std::pair<std::string, std::string>> held_fields(const KiteSystem &system) {
    auto flies_by = [&](AeroMode mode) {
        return std::ranges::any_of(system.wings, [&](const Wing &wing) {
            return wing.panels() && wing.aero_mode == mode;
        });
    };
    std::vector<std::pair<std::string, std::string>> held;
    auto holds_forces = [&](bool rigid) {
        return std::ranges::any_of(system.wings, [&](const Wing &wing) {
            return wing.panels() && wing.aero_mode == AeroMode::DIRECT
                   && rigid == flies_rigid(system, wing);
        });
    };
    if (holds_forces(false))
        held.insert(held.end(), {{"strut_force_le", "p.held_force_le"},
                                 {"strut_force_te", "p.held_force_te"}});
    if (holds_forces(true))
        held.insert(held.end(), {{"solved_force_b", "p.held_force_b"},
                                 {"solved_moment_b", "p.held_moment_b"},
                                 {"station_air_moment", "p.held_station_moment"}});
    if (flies_by(AeroMode::PRESSURE))
        held.insert(held.end(), {{"surface_traction", "p.held_traction"},
                                 {"surface_moment", "p.held_traction_moment"},
                                 {"surface_arm", "p.held_residual_arm"}});
    if (flies_by(AeroMode::LINEARIZED))
        held.insert(held.end(), {{"aero_inputs", "p.aero_inputs"},
                                 {"solved_coefficients", "p.aero_coefficients"}});
    return held;
}

std::vector<WingPart> parts_of(const KiteSystem &system) {
    std::vector<WingPart> parts(system.wings.size());
    int n_panels = 0, n_sections = 0, n_struts = 0, n_inputs = 0, n_coefficients = 0, n_slopes = 0;
    auto take = [](Indices &own, int count, int &taken) {
        own = range(count, taken);
        taken += count;
    };
    for (size_t wing = 0; wing < parts.size(); wing++) {
        WingPart &part = parts[wing];
        part.whole = {int(wing)};
        auto is_own = [&](const auto &one) { return one.wing == int(wing); };
        part.stations = indices_where(system.stations, is_own);
        part.flaps = indices_where(system.flaps, is_own);
        const AeroMesh *mesh = system.wings[wing].panels();
        if (!mesh) continue;
        take(part.panels, mesh->n_panels(), n_panels);
        take(part.sections, mesh->n_panels() + 1, n_sections);
        take(part.struts, mesh->strut_le.size(), n_struts);
        if (system.wings[wing].aero_mode != AeroMode::LINEARIZED) continue;
        take(part.inputs, N_FLOW_INPUTS + part.stations.size(), n_inputs);
        take(part.coefficients, N_WING_COEFFICIENTS + part.stations.size(), n_coefficients);
        take(part.slopes, part.inputs.size() * part.coefficients.size(), n_slopes);
    }
    return parts;
}

const Indices &WingPart::held(const std::string &field) const {
    return field.starts_with("strut_force")         ? struts
           : field == "station_air_moment"          ? stations
           : field.starts_with("solved_") && field.ends_with("_b") ? whole
           : field == "surface_traction"            ? pairs
           : field == "aero_inputs"                 ? inputs
           : field == "solved_coefficients"         ? coefficients
                                                    : panels;
}

Eigen::Matrix3Xd tube_lines(const KiteSystem &system, const MatrixXd &body_pos,
                            const MatrixXd &body_quat, int n_parts) {
    const std::vector<Tube> &tubes = system.tubes;
    int n_places = n_parts + 1;
    Indices tube, body_a, body_b;
    for (int k = 0; k < int(tubes.size()); k++) {
        tube.insert(tube.end(), n_places, k);
        body_a.insert(body_a.end(), n_places, tubes[k].body_a);
        body_b.insert(body_b.end(), n_places, tubes[k].body_b);
    }
    MatrixXd still = MatrixXd::Zero(3, tube.size());
    MatrixXd frac = Eigen::RowVectorXd::LinSpaced(n_places, 0, 1).replicate(1, tubes.size());
    TubeConstants rest(system);
    MatrixXd places = evaluate(
        kernel_tube_point,
        {columns_at(body_pos, body_a), still, columns_at(body_quat, body_a), still,
         columns_at(body_pos, body_b), still, columns_at(body_quat, body_b), still,
         columns_at(columns(tubes, &Tube::anchor_a), tube),
         columns_at(columns(tubes, &Tube::anchor_b), tube), rest.of("rest_rot_a", tube),
         rest.of("rest_rot_b", tube), frac, still});
    return rows_of(places, kernel_tube_point, "pos");
}

Indices free_points(const KiteSystem &system) {
    return indices_where(system.points, [](const Point &point) { return point.free(); });
}

/// All numbers of `network` where its state and parameters are those of `values`, the `fields`
/// evaluated.
std::vector<double> evaluated(const Network &network, std::vector<double> values,
                              const std::vector<std::string> &fields) {
    CompiledNetwork compiled(network, network.fields_of("d.").front()->offset);
    values.push_back(0); // where the lanes left over write to
    compiled.run(stages_leading_to(network, fields), values.data());
    return values;
}

/// Put in the parameters among `values` what follows from the panels as they are placed: the
/// mean axes and chord that Wagner's lag is taken along, and the air the points carry along.
void set_by_placed_panels(const KiteSystem &system, const Network &network,
                          std::vector<double> &values) {
    std::vector<double> placed_wings = evaluated(network, values, {"le_b", "te_b", "panel_rho"});
    auto read = [&](const char *field) -> MatrixXd {
        return network.field(field).read(placed_wings.data());
    };
    MatrixXd le = read("le_b"), te = read("te_b"), weights = read("p.chord_weight");
    MatrixXd rho = read("panel_rho"), carried = read("p.apparent_mass");
    std::vector<WingPart> parts = parts_of(system);
    int lagging = 0;
    for (size_t k = 0; k < parts.size(); k++) {
        const Wing &wing = system.wings[k];
        const AeroMesh *mesh = wing.panels();
        if (!mesh) continue;
        const Indices &sections = parts[k].sections, &panels = parts[k].panels;
        Indices left(sections.begin(), sections.end() - 1);
        Indices right(sections.begin() + 1, sections.end());
        int n_panels = panels.size();
        auto all = Eigen::all;
        MatrixXd placed =
            evaluate(kernel_placed_panel, {le(all, left), te(all, left), le(all, right),
                                           te(all, right), weights(all, panels), rho(all, panels)});
        auto of = [&](const char *name) { return rows_of(placed, kernel_placed_panel, name); };
        if (wing.wagner) {
            auto set = [&](const char *field, const MatrixXd &mean) {
                MatrixXd of_all = network.field(field).read(values.data());
                of_all.col(lagging) = mean;
                network.field(field).write(of_all, values.data());
            };
            set("p.mean_chordwise", of("chordwise").rowwise().mean().normalized());
            set("p.mean_normal", of("normal").rowwise().mean().normalized());
            set("p.mean_chord", of("chord").rowwise().mean());
            lagging++;
        }
        MatrixXd mass = wing.apparent_mass_share * of("apparent_mass");
        for (int section = 0; section <= n_panels; section++)
            for (int panel : {section - 1, section}) {
                if (panel < 0 || panel >= n_panels) continue;
                for (auto [strut, weight] :
                     {std::pair(mesh->strut_left[section], mesh->strut_weight[section]),
                      std::pair(mesh->strut_left[section] + 1, 1 - mesh->strut_weight[section])}) {
                    // as a force on the quarter chord is shared
                    carried(0, mesh->strut_le[strut]) += 0.75 * 0.5 * weight * mass(0, panel);
                    carried(0, mesh->strut_te[strut]) += 0.25 * 0.5 * weight * mass(0, panel);
                }
            }
    }
    network.field("p.apparent_mass").write(carried, values.data());
}

Initial initial_values(const KiteSystem &system, const Network &network) {
    std::vector<double> values = network.base();
    auto set = [&](const std::string &field, const MatrixXd &columns) {
        network.field(field).write(columns, values.data());
    };
    Indices free = free_points(system);
    set("x.pos", columns_at(columns(system.points, &Point::pos), free));
    set("x.vel", columns_at(columns(system.points, &Point::vel), free));
    set("x.pulley_vel", Constant(column(system.pulleys, &Pulley::vel)).columns);
    set("x.pulley_len", Constant(column(system.pulleys, &Pulley::first_length)).columns);
    set("x.tether_len", Constant(column(system.tethers, &Tether::length)).columns);
    set("x.winch_vel", Constant(column(system.winches, &Winch::initial_vel)).columns);
    set("x.body_pos", columns(system.bodies, &Body::pos));
    set("x.body_quat", columns(system.bodies, &Body::quat));
    set("x.body_vel", columns(system.bodies, &Body::vel));
    set("x.body_omega", columns(system.bodies, &Body::omega_b));
    std::vector<double> twist, twist_vel;
    for (const Station &station : system.stations)
        if (station.turns)
            twist.push_back(station.twist), twist_vel.push_back(station.twist_vel);
    set("x.station_twist", Constant(twist).columns);
    set("x.station_twist_vel", Constant(twist_vel).columns);
    auto set_law_states = [&]<typename Component>(const std::vector<Component> &list) {
        for (const auto &[name, state] : law_states(list))
            set(std::string("x.") + Parameters<Component>::PREFIX + name, state.initial);
    };
    set_law_states(system.segments);
    set_law_states(system.winches);
    set_law_states(system.tubes);
    set_law_states(system.wings);
    for_each_held(system, false, [&](const std::string &field, const MatrixXd &columns,
                                   const auto &) { set(field, columns); });
    set("p.torque", Constant(column(system.winches, &Winch::torque)).columns);
    MatrixXd set_length = Constant(column(system.winches, &Winch::set_length)).columns;
    for (size_t w = 0; w < system.winches.size(); w++) {
        if (!std::isnan(set_length(0, w))) continue;
        set_length(0, w) = 0;
        for (int tether : system.winches[w].tethers)
            set_length(0, w) += system.tethers[tether].length / system.winches[w].tethers.size();
    }
    set("p.winch_set_length", set_length);
    if (!system.flaps.empty()) {
        const Field &rest = network.field("p.flap_rest_angle");
        MatrixXd given = rest.read(values.data());
        rest.write(MatrixXd::Zero(1, rest.count), values.data());
        std::vector<double> placed = evaluated(network, values, {"flap_deflection"});
        MatrixXd as_placed = network.field("flap_deflection").read(placed.data());
        rest.write(given.array().isNaN().select(as_placed, given), values.data());
    }
    std::vector<double> chord_weights;
    Indices lagging;
    std::vector<WingPart> parts = parts_of(system);
    for (size_t wing = 0; wing < system.wings.size(); wing++)
        if (const AeroMesh *panels = system.wings[wing].panels()) {
            chord_weights.insert(chord_weights.end(), panels->chord_weight.begin(),
                                 panels->chord_weight.end());
            for (auto [name, offsets] : {std::pair("p.le_offset", &panels->le_offset_b),
                                         std::pair("p.te_offset", &panels->te_offset_b)}) {
                MatrixXd all = network.field(name).read(values.data());
                all(Eigen::all, parts[wing].sections) = *offsets;
                set(name, all);
            }
            if (system.wings[wing].wagner) lagging.push_back(wing);
        }
    if (!chord_weights.empty()) {
        set("p.chord_weight", Constant(chord_weights).columns);
        set_by_placed_panels(system, network, values);
    }
    if (!lagging.empty()) {
        std::vector<double> flying = evaluated(network, values, {"steady_lag"});
        set("x.wake_lag", columns_at(network.field("steady_lag").read(flying.data()), lagging));
    }
    auto parameters = values.begin() + network.fields_of("p.").front()->offset;
    return {{values.begin(), parameters},
            {parameters, values.begin() + network.fields_of("c.").front()->offset}};
}

} // namespace symawe
