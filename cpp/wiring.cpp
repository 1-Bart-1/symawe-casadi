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

template <typename Component, typename Condition>
Indices indices_where(const std::vector<Component> &list, Condition condition) {
    Indices found;
    for (size_t k = 0; k < list.size(); k++)
        if (condition(list[k])) found.push_back(k);
    return found;
}

/// Those of `sources` that are inputs of `kernel`.
std::map<std::string, Source> read_by(const compiled_kernel &kernel,
                                      std::map<std::string, Source> sources) {
    auto is_read = [&](const std::string &name) {
        return std::any_of(kernel.inputs, kernel.inputs + kernel.n_inputs,
                           [&](const kernel_quantity &input) { return name == input.name; });
    };
    std::erase_if(sources, [&](const auto &source) { return !is_read(source.first); });
    return sources;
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
          free(free_points(system)),
          turning(indices_where(system.stations, [](const Station &one) { return one.turns; })) {
        if (mesh() && (system.wing->body < 0 || flies_by(AeroMode::LINEARIZED)))
            placed.emplace(system);
        if (flies_by(AeroMode::PRESSURE)) surface.emplace(system, *placed);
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
        add_pulleys();
        add_winches();
        apply<Point>(kernel_point_load, range(n_points),
                     {{"vel", "vel"}, {"wind", "wind"}, {"rho", "rho"},
                      {"mass", "mass"}}, {},
                     {{"load", {"force"}}});
        if (system.wing) add_wing_frame();
        add_flaps();
        if (mesh()) add_aerodynamics(*mesh());
        if (flies_by(AeroMode::LINEARIZED)) add_linearized(*riders);
        if (follows_aero_law()) add_aero_law();
        if (system.wing && system.wing->aero_mode == AeroMode::PLATE) add_plates();
        apply<Point>(kernel_point_rates, free,
                     {{"pos", "x.pos"}, {"vel", "x.vel"}, {"force", {"force", free}},
                      {"mass", {"mass", free}}, {"deceleration", {"deceleration", free}}},
                     {}, {{"vel", {"d.pos"}}, {"acc", {"d.vel"}}});
        if (riders) add_bodies(*riders);
        add_line_outputs();
        add_accelerations(riders);
        if (system.wing) add_wing_outputs();
        return std::move(net);
    }

private:
    const AeroMesh *mesh() const {
        return system.wing ? system.wing->panels() : nullptr;
    }

    /// Whether the circulation of the wing's panels lags their angle of attack.
    bool lags() const { return mesh() && system.wing->wagner; }

    bool flies_by(AeroMode mode) const { return mesh() && system.wing->aero_mode == mode; }

    bool follows_aero_law() const {
        return system.wing && system.wing->aero_mode == AeroMode::LAW;
    }

    /// The fields of the force [N] and moment [N m] of the air on a wing that it loads as a
    /// whole, in the wing's frame.
    std::optional<std::pair<const char *, const char *>> whole_load() const {
        if (flies_by(AeroMode::LINEARIZED)) return {{"linear_force_b", "linear_moment_b"}};
        if (follows_aero_law()) return {{"law_force_b", "law_moment_b"}};
        return {};
    }

    /// Whether the polars are sampled as the wing flies.
    bool is_live() const { return mesh() && mesh()->network; }

    /// Add fields of a column for each of the components `names`, each a name and a size.
    void add_fields(const std::vector<std::string> &names,
                    std::initializer_list<std::pair<std::string, int>> fields,
                    Order order = Order::LANE_ROWS) {
        for (const auto &[name, size] : fields) {
            net.add_field(name, size, names.size(), {}, order);
            net.names[name] = names;
        }
    }

    /// The parameters that hold `held_fields`, with the derivatives of a linearized wing.
    void add_held_fields(int n_panels) {
        int n_stations = system.stations.size(), size = flies_by(AeroMode::LINEARIZED) ? 1 : 3;
        int n_inputs = N_FLOW_INPUTS + n_stations;
        int n_coefficients = N_WING_COEFFICIENTS + n_stations;
        for (const auto &[field, parameter] : held_fields(system)) {
            int count = flies_by(AeroMode::DIRECT)      ? mesh()->strut_le.size()
                        : field == "surface_traction"    ? surface->panel.size()
                        : field == "aero_inputs"         ? n_inputs
                        : field == "solved_coefficients" ? n_coefficients
                                                         : n_panels;
            net.add_field(parameter, size, count, {}, Order::COLUMNS);
        }
        if (flies_by(AeroMode::LINEARIZED))
            net.add_field("p.aero_jacobian", 1, n_coefficients * n_inputs, {}, Order::COLUMNS);
    }

    void add_parameter_fields() {
        for_each_held(system, false, [&](const std::string &name, const MatrixXd &values,
                                         const std::vector<std::string> &names) {
            add_fields(names, {{name, values.rows()}}, Order::COLUMNS);
        });
        add_fields(names_of(system.winches), {{"p.torque", 1}, {"p.winch_set_length", 1}},
                   Order::COLUMNS);
        if (lags())
            add_fields({system.wing->name}, {{"p.mean_chordwise", 3}, {"p.mean_normal", 3},
                                             {"p.mean_chord", 1}}, Order::COLUMNS);
        int n_panels = mesh() ? mesh()->n_panels() : 0;
        add_held_fields(n_panels);
        if (is_live())
            for (auto [name, size, count] :
                 {std::tuple("p.live_alpha", 1, n_panels),
                  std::tuple("p.live_polars", 3 * int(LivePolars::default_offsets().size()),
                             n_panels),
                  std::tuple("p.live_confidence", 1, n_panels),
                  std::tuple("p.live_traction", 8, int(surface->panel.size())),
                  std::tuple("p.live_pattern", 12, n_panels)})
                net.add_field(name, size, count, {}, Order::COLUMNS);
        net.add_field("p.induced_vel", 3, n_panels, {}, Order::COLUMNS);
        net.add_field("p.chord_weight", 1, n_panels, {}, Order::COLUMNS);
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
        if (!mesh()) return;
        add("c.wing_force_scale", Constant(mesh()->force_scale).columns, {system.wing->name});
        add("c.wing_inflow_le_frac", Constant(mesh()->inflow_le_frac).columns,
            {system.wing->name});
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
        if (lags()) add({system.wing->name}, {{"wake_lag", 2}});
        add(pick(names_of(system.stations), turning),
            {{"station_twist", 1}, {"station_twist_vel", 1}});
        for (const char *name : {"station_twist", "station_twist_vel"})
            net.owners[prefix + name] = turning;
        add(names_of(system.bodies),
            {{"body_pos", 3}, {"body_vel", 3}, {"body_quat", 4}, {"body_omega", 3}});
    }

    /// How far each station has turned and how fast.
    void add_stations() {
        add_fields(names_of(system.stations),
                   {{"station_angle", 1}, {"station_rate", 1}, {"station_acc", 1},
                    {"station_moment", 1}, {"station_mass", 1}});
        net.apply(kernel_section_angle, turning.size(), {{"twist", "x.station_twist"}}, {},
                  {{"angle", {{"station_angle", turning}}}});
        net.copy("station_rate", turning, "x.station_twist_vel");
        Combination given;
        for (size_t k = 0; k < system.stations.size(); k++)
            if (!system.stations[k].turns) given.push_back({int(k), int(k), 1});
        net.combine("station_angle", "p.station_twist", given);
    }


    /// The rate of the turning stations, by the loads on their points.
    void add_station_rates(const Riders &riders) {
        Indices station = pick(column(system.points, &Point::station), riders.on_section);
        int count = station.size();
        apply<Station>(kernel_section_moment, station,
                       {{"force", {"force", riders.on_section}},
                        {"mass", {"mass", riders.on_section}},
                        {"quat", {"x.body_quat", pick(column(system.points, &Point::body),
                                                      riders.on_section)}},
                        {"angle", {"station_angle", station}}},
                       {{"anchor", Source("c.anchor", riders.on_section)}},
                       {{"moment", {{"station_moment", station}}}});
        Combination masses;
        for (int k = 0; k < count; k++)
            masses.push_back({riders.on_section[k], station[k], 1});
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
        Indices ahead, hinge, behind, the_wing(of_points.size(), 0);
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

    /// The load of the air on the plate at every station.
    void add_plates() {
        const std::vector<Station> &stations = system.stations;
        const PlatePolar &polar = *system.wing->plate;
        int n = stations.size();
        Indices all = range(n), the_wing(n, 0), point;
        for (const Station &station : stations) point.push_back(station.points.front());
        add_fields(names_of(stations), {{"plate_inflow", 3}, {"plate_chordwise", 3}, {"alpha", 1},
                                        {"polar_lines", 4}});
        apply<Station>(kernel_plate_wind, all,
                       {{"vel", {"vel", point}}, {"wind", {"wind", point}},
                        {"axes", {"axes", the_wing}}, {"twist", "station_angle"}},
                       {},
                       {{"inflow", {"plate_inflow"}}, {"chordwise", {"plate_chordwise"}},
                        {"alpha", {"alpha"}}});
        auto same = [&](const std::vector<double> &values) -> MatrixXd {
            return Eigen::Map<const Eigen::RowVectorXd>(values.data(), values.size())
                .replicate(n, 1);
        };
        net.look_up("polar_lines", {"alpha"}, {polar.alpha, {same(polar.cl), same(polar.cd)}});
        apply<Station>(kernel_plate_load, all,
                       {{"inflow", "plate_inflow"}, {"chordwise", "plate_chordwise"},
                        {"alpha", "alpha"}, {"rho", {"rho", point}},
                        {"polar_lines", "polar_lines"}, {"axes", {"axes", the_wing}},
                        {"drag_corr", {"p.wing_drag_corr", the_wing}}},
                       {}, {{"force", {{"force", point}}}});
    }

    void add_points() {
        add_fields(names_of(system.points), {{"pos", 3}, {"vel", 3}, {"wind", 3}, {"rho", 1},
                                             {"mass", 1}, {"force", 3}, {"deceleration", 3}});
        Combination held;
        for (int k = 0; k < n_points; k++)
            if (system.points[k].fixed) held.push_back({k, k, 1});
        net.combine("pos", "c.fixed_pos", held);
        net.copy("pos", free, "x.pos");
        net.copy("vel", free, "x.vel");
        net.copy("mass", range(n_points), "p.extra_mass");
        for (auto [name, size] : {std::pair("wing_pos", 3), std::pair("wing_vel", 3),
                                  std::pair("axes", 9), std::pair("omega_b", 3),
                                  std::pair("frame_spin", 3), std::pair("frame_stretch", 1)})
            net.add_field(name, size, 1);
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

    /// Add the wind of the height profile at `pos` to `wind`.
    void blow(const std::string &wind, int count, const std::string &pos) {
        apply<Environment>(kernel_profile_wind, Indices(count, 0), {{"pos", pos.c_str()}}, {},
                           {{"wind", {wind.c_str()}}});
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
        Indices first = column(system.pulleys, &Pulley::first);
        Indices second = column(system.pulleys, &Pulley::second);
        for (const Indices *side : {&first, &second})
            for (int k : *side) follows_pulley[k] = follows_any[k] = 1;
        Combination of_tethers, prescribed;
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
        net.copy("rest_length", second, "p.pulley_length");
        for (auto [target, of_pulley, of_tether] :
             {std::tuple("rest_length", "x.pulley_len", "x.tether_len"),
              std::tuple("rest_rate", "pulley_rate", "tether_vel")}) {
            net.copy(target, first, of_pulley);
            net.copy(target, second, of_pulley, -1);
            net.combine(target, of_tether, of_tethers);
        }
    }

    void add_segments() {
        const std::vector<Segment> &segments = system.segments;
        add_brakes();
        add_rest_lengths();
        add_fields(names_of(segments), {{"tension", 1}, {"spring", 3}});
        add_segment_wind(column(segments, &Segment::src), column(segments, &Segment::dst));
        auto has_law = [](const Segment &segment) { return !segment.law.name.empty(); };
        pull(kernel_segment, indices_where(segments, std::not_fn(has_law)));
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
                         apply<Segment>(kernel, following,
                                        read_by(kernel,
                                                {{"strain", {"strain", members}},
                                                 {"force_line", {"force_line", members}},
                                                 {"rest_length", {"rest_length", following}}}),
                                        {}, {{"force", {{"line_force", members}}}});
                     });
        pull(kernel_segment_of_law, by_law, {{"force", "line_force"}});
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
                        {"end_drag", {{"force", src}, {"force", dst}}},
                        {"end_mass", {{"mass", src}, {"mass", dst}}}});
    }

    /// The pulleys, whose rope is of the material of their first segment.
    void add_pulleys() {
        const std::vector<Pulley> &pulleys = system.pulleys;
        Indices first = column(pulleys, &Pulley::first);
        apply<Pulley>(kernel_pulley, range(pulleys.size()),
                      {{"tension_1", {"tension", first}},
                       {"tension_2", {"tension", column(pulleys, &Pulley::second)}},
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
                         apply<Winch>(kernel, which, read_by(kernel, given), {},
                                      {{"acc", {{"d.winch_vel", which}}}});
                     });
    }

    /// The body frame of a wing of points, fitted from them.
    void add_fitted_frame(const Wing &wing) {
        for (auto [point, weight] : wing.origin) origin.push_back({point, 0, weight});
        int group = 0;
        for (const WeightedPoints *points : {&wing.z_from, &wing.z_to, &wing.y_from, &wing.y_to}) {
            for (auto [point, weight] : *points) references.push_back({point, group, weight});
            group++;
        }
        for (std::string name : {"pos", "vel"}) {
            net.add_field("reference_" + name, 3, group);
            net.combine("wing_" + name, name, origin);
            net.combine("reference_" + name, name, references);
        }
        net.apply(kernel_wing_frame, 1, reference_groups({{"", "pos"}, {"_vel", "vel"}}), {},
                  {{"axes", {"axes"}}, {"omega_b", {"omega_b"}}});
    }

    /// The body frame of the wing, and the damping of the points against the frame that follows
    /// it.
    void add_wing_frame() {
        const Wing &wing = *system.wing;
        if (wing.body < 0) {
            add_fitted_frame(wing);
        } else {
            Combination body = {{wing.body, 0, 1}};
            net.combine("wing_pos", "x.body_pos", body);
            net.combine("wing_vel", "x.body_vel", body);
            net.combine("omega_b", "x.body_omega", body);
            net.apply(kernel_body_axes, 1, {{"quat", {"x.body_quat", {wing.body}}}}, {},
                      {{"axes", {"axes"}}});
        }
        net.apply(kernel_tether_frame, 1,
                  {{"wing_pos", "wing_pos"}, {"wing_vel", "wing_vel"},
                   {"base", {"pos", {wing.base_point}}}, {"axes", "axes"},
                   {"omega_b", "omega_b"}},
                  {}, {{"spin", {"frame_spin"}}, {"stretch", {"frame_stretch"}}});
        add_fields({wing.name}, {{"wing_air", 3}});
        if (environment.wind_field == WindField::PER_POINT)
            net.copy("wing_air", {0}, "p.wing_wind");
        else
            blow("wing_air", 1, "wing_pos");
        std::map<std::string, Source> moving = frame_for(free.size());
        moving.insert({{"pos", "x.pos"}, {"vel", "x.vel"}});
        apply<Point>(kernel_frame_damping, free, moving, {},
                     {{"deceleration", {{"deceleration", free}}}});
    }

    /// The kernel inputs `z_from`, `z_to`, `y_from` and `y_to`, each with a suffix, from the
    /// quantity of the reference points that belongs to the suffix.
    static std::map<std::string, Source>
    reference_groups(const std::map<std::string, std::string> &quantities) {
        std::map<std::string, Source> inputs;
        for (const auto &[suffix, quantity] : quantities)
            for (int group = 0; const char *name : {"z_from", "z_to", "y_from", "y_to"})
                inputs.insert({name + suffix, {"reference_" + quantity, {group++}}});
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
        const Wing &wing = *system.wing;
        std::initializer_list<std::pair<std::string, int>> outputs = {
            {"elevation", 1}, {"azimuth", 1}, {"distance", 1}, {"elevation_vel", 1},
            {"azimuth_vel", 1}, {"distance_vel", 1}, {"elevation_acc", 1}, {"azimuth_acc", 1},
            {"distance_acc", 1}, {"heading", 1}, {"course", 1}, {"turn_rate", 3},
            {"turn_acc", 3}, {"apparent_wind_b", 3}, {"angle_of_attack", 1}, {"side_slip", 1}};
        add_fields({wing.name}, outputs);
        add_fields({wing.name}, {{"wing_acc", 3}, {"omega_rate", 3}, {"mid_twist", 1},
                                  {"aero_force_b", 3}, {"aero_moment_b", 3}});
        if (!system.stations.empty()) {
            int n = system.stations.size(); // the middle one, or the two next to the middle
            net.combine("mid_twist", "station_angle", {{(n - 1) / 2, 0, 0.5}, {n / 2, 0, 0.5}});
        }
        if (wing.body >= 0) {
            net.combine("wing_acc", "d.body_vel", {{wing.body, 0, 1}});
            net.combine("omega_rate", "d.body_omega", {{wing.body, 0, 1}});
        } else {
            net.add_field("reference_acc", 3, 4);
            net.combine("wing_acc", "acc", origin);
            net.combine("reference_acc", "acc", references);
            net.apply(kernel_wing_spin_rate, 1,
                      reference_groups({{"", "pos"}, {"_vel", "vel"}, {"_acc", "acc"}}), {},
                      {{"omega_rate", {"omega_rate"}}});
        }
        std::map<std::string, std::vector<Target>> targets;
        for (const auto &[name, size] : outputs) targets.insert({name, {name.c_str()}});
        apply<Wing>(kernel_wing_kinematics, {0},
                    {{"pos", "wing_pos"}, {"vel", "wing_vel"}, {"acc", "wing_acc"},
                     {"base", {"pos", {wing.base_point}}}, {"axes", "axes"},
                     {"omega_b", "omega_b"}, {"omega_rate", "omega_rate"},
                     {"wind", "wing_air"}, {"mid_twist", "mid_twist"}},
                    {}, targets);
        if (auto whole = whole_load()) {
            net.copy("aero_force_b", {0}, whole->first);
            net.copy("aero_moment_b", {0}, whole->second);
            return;
        }
        if (!mesh()) return;
        if (flies_by(AeroMode::PRESSURE)) return add_surface_outputs();
        sum_struts("aero_force_b", "aero_moment_b");
    }

    /// The frame following the wing, as each of `count` instances of a kernel reads it.
    static std::map<std::string, Source> frame_for(int count) {
        Indices the_wing(count, 0);
        return {{"frame_pos", {"wing_pos", the_wing}}, {"frame_vel", {"wing_vel", the_wing}},
                {"frame_axes", {"axes", the_wing}}, {"frame_spin", {"frame_spin", the_wing}},
                {"frame_stretch", {"frame_stretch", the_wing}}};
    }

    /// What the wing's motion adds, where it is asked for: Wagner's lag, which every panel's
    /// angle of attack lacks where the polars are read, and the apparent wind at the panels'
    /// trailing edges less that at their leading edges. The sections are a `blend` of the
    /// struts, and `to_panels` takes the struts' means to the panels.
    void add_unsteady(const AeroMesh &mesh, const Combination &blend,
                      const Combination &to_panels) {
        const Wing &wing = *system.wing;
        int n_struts = mesh.strut_le.size(), n_panels = mesh.n_panels();
        net.add_field("effective_alpha", 1, n_panels);
        net.add_field("inflow_gap", 3, n_panels);
        add_fields({wing.name}, {{"wake_deficiency", 1}});
        net.copy("effective_alpha", range(n_panels), "alpha");
        if (lags()) {
            add_fields({wing.name}, {{"mean_inflow", 3}, {"steady_lag", 2}});
            Combination mean, lacking;
            for (const Entry &entry : blend)
                mean.push_back({entry.source, 0, entry.weight / (n_panels + 1)});
            for (int k = 0; k < n_panels; k++) lacking.push_back({0, k, -1});
            net.combine("mean_inflow", "strut_inflow", mean);
            net.apply(kernel_wagner_lag, 1,
                      {{"inflow", "mean_inflow"}, {"lag", "x.wake_lag"},
                       {"wagner_gains", "p.wing_wagner_gains"},
                       {"wagner_rates", "p.wing_wagner_rates"},
                       {"chordwise", "p.mean_chordwise"}, {"normal", "p.mean_normal"},
                       {"chord", "p.mean_chord"}},
                      {},
                      {{"rate", {"d.wake_lag"}}, {"deficiency", {"wake_deficiency"}},
                       {"steady", {"steady_lag"}}});
            net.combine("effective_alpha", "wake_deficiency", lacking);
        }
        if (!wing.flow_curvature) return;
        net.add_field("strut_inflow_gap", 3, n_struts);
        net.apply(kernel_strut_inflow_gap, n_struts,
                  {{"vel_le", {"vel", mesh.strut_le}}, {"vel_te", {"vel", mesh.strut_te}},
                   {"wind_le", {"wind", mesh.strut_le}}, {"wind_te", {"wind", mesh.strut_te}},
                   {"axes", {"axes", Indices(n_struts, 0)}}},
                  {}, {{"inflow_gap", {"strut_inflow_gap"}}});
        net.combine("inflow_gap", "strut_inflow_gap", to_panels);
    }

    /// How the struts, the sections between them and the panels share their numbers.
    struct Spread {
        Combination blend, to_panels, to_struts; ///< struts to sections, to panels and back
    };
    static Spread spread_of(const AeroMesh &mesh) {
        Spread spread;
        for (int section = 0; section <= mesh.n_panels(); section++) {
            int strut = mesh.strut_left[section];
            double weight = mesh.strut_weight[section];
            spread.blend.push_back({strut, section, weight});
            spread.blend.push_back({strut + 1, section, 1 - weight});
        }
        for (const Entry &entry : spread.blend)
            for (int panel : {entry.target - 1, entry.target})
                if (panel >= 0 && panel < mesh.n_panels()) {
                    spread.to_panels.push_back({entry.source, panel, 0.5 * entry.weight});
                    spread.to_struts.push_back({panel, entry.source, 0.5 * entry.weight});
                }
        return spread;
    }

    /// The fields of struts and panels, and the struts' edges and inflow spread to the panels.
    void add_strut_flow(const AeroMesh &mesh, const Spread &spread) {
        int n_struts = mesh.strut_le.size(), n_panels = mesh.n_panels();
        for (const char *name : {"strut_le", "strut_te", "strut_inflow", "strut_force_le",
                                 "strut_force_te"})
            net.add_field(name, 3, n_struts);
        net.add_field("strut_rho", 1, n_struts);
        for (const char *name : {"inflow_b", "panel_force_le", "panel_force_te"})
            net.add_field(name, 3, n_panels);
        net.add_field("panel_rho", 1, n_panels);
        net.add_field("alpha", 1, n_panels);
        net.add_field("polar_lines", 6, n_panels);
        net.add_field("le_b", 3, n_panels + 1, mesh.le_offset_b);
        net.add_field("te_b", 3, n_panels + 1, mesh.te_offset_b);
        Indices the_wing(n_struts, 0);
        net.apply(kernel_strut, n_struts,
                  {{"pos_le", {"pos", mesh.strut_le}}, {"pos_te", {"pos", mesh.strut_te}},
                   {"vel_le", {"vel", mesh.strut_le}}, {"vel_te", {"vel", mesh.strut_te}},
                   {"wind_le", {"wind", mesh.strut_le}}, {"wind_te", {"wind", mesh.strut_te}},
                   {"rho_le", {"rho", mesh.strut_le}}, {"rho_te", {"rho", mesh.strut_te}},
                   {"axes", {"axes", the_wing}}, {"origin", {"wing_pos", the_wing}}},
                  {{"inflow_le_frac", Source("c.wing_inflow_le_frac", the_wing)}},
                  {{"le", {"strut_le"}}, {"te", {"strut_te"}}, {"inflow", {"strut_inflow"}},
                   {"rho", {"strut_rho"}}});
        net.combine("le_b", "strut_le", spread.blend);
        net.combine("te_b", "strut_te", spread.blend);
        net.combine("inflow_b", "strut_inflow", spread.to_panels);
        net.combine("panel_rho", "strut_rho", spread.to_panels);
    }

    /// Each panel at the deflection of the flap nearest to it.
    void deflect_panels() {
        net.add_field("panel_deflection", 1, mesh()->n_panels());
        if (system.flaps.empty()) return;
        Combination nearest;
        for (int flap : nearest_flaps(system, *placed))
            nearest.push_back({flap, int(nearest.size()), 1});
        net.combine("panel_deflection", "flap_deflection", nearest);
    }

    /// The coefficients of the panels where they are at the angles of attack `alpha`: the lines
    /// their polars follow there.
    void look_up_polars(const AeroMesh &mesh, const std::string &alpha) {
        if (is_live())
            return net.apply(kernel_sampled_polars, mesh.n_panels(),
                             {{"alpha", alpha.c_str()}, {"reference", "p.live_alpha"},
                              {"samples", "p.live_polars"}},
                             {{"offsets", LivePolars::default_offsets()}},
                             {{"polar_lines", {"polar_lines"}}});
        Tables polars{mesh.alpha_grid, {mesh.cl, mesh.cd, mesh.cm}, mesh.deflections};
        if (mesh.deflections.empty()) return net.look_up("polar_lines", {alpha}, polars);
        int n_panels = mesh.n_panels();
        net.add_field("polar_cells", 12, n_panels);
        net.look_up("polar_cells", {alpha, "panel_deflection"}, polars);
        net.apply(kernel_deflected_polars, n_panels,
                  {{"polar_cells", "polar_cells"}, {"deflection", "panel_deflection"}}, {},
                  {{"polar_lines", {"polar_lines"}}});
    }

    /// The wing's panels between sections blended from its struts, and their forces back on the
    /// struts' points.
    void add_aerodynamics(const AeroMesh &mesh) {
        int n_struts = mesh.strut_le.size(), n_panels = mesh.n_panels();
        Spread spread = spread_of(mesh);
        add_strut_flow(mesh, spread);
        Indices the_wing(n_struts, 0), left = range(n_panels), right = range(n_panels, 1);
        std::map<std::string, Source> panel = {
            {"le_1", {"le_b", left}}, {"te_1", {"te_b", left}}, {"le_2", {"le_b", right}},
            {"te_2", {"te_b", right}}, {"inflow", "inflow_b"}, {"induced_vel", "p.induced_vel"},
            {"chord_weight", "p.chord_weight"}};
        net.apply(kernel_panel_alpha, n_panels, panel, {}, {{"alpha", {"alpha"}}});
        bool unsteady = lags() || system.wing->flow_curvature;
        if (unsteady) add_unsteady(mesh, spread.blend, spread.to_panels);
        if (!mesh.deflections.empty() || flies_by(AeroMode::PRESSURE)) deflect_panels();
        look_up_polars(mesh, unsteady ? "effective_alpha" : "alpha");
        panel.insert({"rho", "panel_rho"});
        panel.insert({"polar_lines", "polar_lines"});
        if (unsteady) {
            panel.insert({"deficiency", {"wake_deficiency", Indices(n_panels, 0)}});
            panel.insert({"inflow_gap", "inflow_gap"});
        }
        net.apply(unsteady ? kernel_unsteady_panel_load : kernel_panel_load, n_panels, panel,
                  {{"spanwise", mesh.spanwise_b},
                   {"force_scale", Source("c.wing_force_scale", Indices(n_panels, 0))}},
                  {{"force_le", {"panel_force_le"}}, {"force_te", {"panel_force_te"}}});
        net.eliminate_first = {"panel_rho", "inflow_b", "le_b", "te_b", "panel_force_le",
                               "panel_force_te"};
        if (flies_by(AeroMode::PRESSURE)) return add_surface_loads(panel);
        net.combine("strut_force_le", "panel_force_le", spread.to_struts);
        net.combine("strut_force_te", "panel_force_te", spread.to_struts);
        if (flies_by(AeroMode::LINEARIZED)) return;
        std::string held = flies_by(AeroMode::DIRECT) ? "p.held" : "strut";
        for (auto [edge, points] : {std::pair("_force_le", &mesh.strut_le),
                                    std::pair("_force_te", &mesh.strut_te)})
            net.apply(kernel_to_world, n_struts,
                      {{"axes", {"axes", the_wing}}, {"force_b", (held + edge).c_str()}}, {},
                      {{"force", {{"force", *points}}}});
    }

    /// The wind that the wing as a whole meets, in the world's frame.
    void add_wing_inflow() {
        net.add_field("wing_inflow", 3, 1);
        net.copy("wing_inflow", {0}, "wing_air");
        net.copy("wing_inflow", {0}, "p.wing_wind_disturbance");
        net.copy("wing_inflow", {0}, "wing_vel", -1);
    }

    /// The load of the air on a rigid wing as a whole, by the law that it follows.
    void add_aero_law() {
        add_wing_inflow();
        for (auto [name, size] :
             {std::pair("wing_inflow_b", 3), std::pair("wing_rho", 1), std::pair("wing_alpha", 1),
              std::pair("wing_beta", 1), std::pair("law_force_b", 3), std::pair("law_moment_b", 3)})
            net.add_field(name, size, 1);
        add_density("wing_rho", 1, "wing_pos");
        net.apply(kernel_wing_flow, 1,
                  {{"inflow", "wing_inflow"}, {"axes", "axes"}, {"omega_b", "omega_b"}}, {},
                  {{"inflow_b", {"wing_inflow_b"}}, {"alpha", {"wing_alpha"}},
                   {"beta", {"wing_beta"}}});
        const compiled_kernel &kernel = law("aero", system.wing->law.name);
        apply<Wing>(kernel, {0},
                    read_by(kernel, {{"inflow_b", "wing_inflow_b"}, {"rho", "wing_rho"},
                                     {"omega_b", "omega_b"}, {"axes", "axes"},
                                     {"alpha", "wing_alpha"}, {"beta", "wing_beta"}}),
                    {}, {{"force_b", {"law_force_b"}}, {"moment_b", {"law_moment_b"}}});
    }

    /// The forces on the struts, summed over them to `force`, and their moment about the wing to
    /// `moment`, in its frame.
    void sum_struts(const std::string &force, const std::string &moment) {
        int n_struts = mesh()->strut_le.size();
        Indices the_wing(n_struts, 0);
        for (std::string edge : {"le", "te"})
            net.apply(kernel_wing_load, n_struts,
                      {{"pos_b", ("strut_" + edge).c_str()},
                       {"force_b", ("strut_force_" + edge).c_str()}},
                      {}, {{"force", {{force, the_wing}}}, {"moment", {{moment, the_wing}}}});
    }

    /// The moments of the struts' forces on the stations their points belong to.
    void add_station_air_moments(const Riders &riders) {
        for (auto [field, points] : {std::pair("strut_force_le", &mesh()->strut_le),
                                     std::pair("strut_force_te", &mesh()->strut_te)}) {
            Indices struts, station, rider;
            for (size_t strut = 0; strut < points->size(); strut++) {
                auto found = std::ranges::find(riders.on_section, (*points)[strut]);
                if (found == riders.on_section.end()) continue;
                struts.push_back(strut);
                station.push_back(system.points[*found].station);
                rider.push_back(*found);
            }
            apply<Station>(kernel_section_air_moment, station,
                           {{"force_b", {field, struts}}, {"angle", {"station_angle", station}}},
                           {{"anchor", Source("c.anchor", rider)}},
                           {{"moment", {{"station_air_moment", station}}}});
        }
    }

    /// The coefficients of the panels' forces and those that follow the flow linearly, whose
    /// loads the wing's body and its stations take.
    void add_linearized(const Riders &riders) {
        int n_stations = system.stations.size();
        int n_inputs = N_FLOW_INPUTS + n_stations;
        int n_coefficients = N_WING_COEFFICIENTS + n_stations;
        Indices the_wing(n_stations, 0), of_stations = range(n_stations, N_WING_COEFFICIENTS);
        add_wing_inflow();
        for (const char *name : {"wing_inflow_b", "solved_force_b", "solved_moment_b",
                                 "linear_force_b", "linear_moment_b"})
            net.add_field(name, 3, 1);
        net.add_field("wing_rho", 1, 1);
        net.add_field("station_air_moment", 1, n_stations);
        net.add_field("aero_inputs", 1, n_inputs);
        for (const char *name : {"solved_coefficients", "aero_coefficients"})
            net.add_field(name, 1, n_coefficients);
        add_density("wing_rho", 1, "wing_pos");
        auto into = [](const char *field, std::initializer_list<const char *> outputs) {
            std::map<std::string, std::vector<Target>> targets;
            for (int column = 0; const char *output : outputs)
                targets.insert({output, {{field, {column++}}}});
            return targets;
        };
        auto flow = into("aero_inputs", {"alpha", "beta", "omega_x", "omega_y", "omega_z"});
        flow.insert({"inflow_b", {"wing_inflow_b"}});
        net.apply(kernel_wing_flow, 1,
                  {{"inflow", "wing_inflow"}, {"axes", "axes"}, {"omega_b", "omega_b"}}, {}, flow);
        net.copy("aero_inputs", range(n_stations, N_FLOW_INPUTS), "station_angle");

        std::map<std::string, Constant> reference = {
            {"area", placed->projected_area()}, {"chord", std::ranges::max(placed->chord)}};
        std::map<std::string, Source> air = {{"inflow_b", "wing_inflow_b"}, {"rho", "wing_rho"}};
        std::map<std::string, Source> at_stations = {{"inflow_b", {"wing_inflow_b", the_wing}},
                                                     {"rho", {"wing_rho", the_wing}}};
        auto with = [](std::map<std::string, Source> inputs,
                       std::map<std::string, Source> more) {
            inputs.merge(more);
            return inputs;
        };
        sum_struts("solved_force_b", "solved_moment_b");
        add_station_air_moments(riders);
        std::initializer_list<const char *> names = {"cl", "cd", "cs", "cm_x", "cm_y", "cm_z"};
        net.apply(kernel_wing_coefficients, 1,
                  with(air, {{"force", "solved_force_b"}, {"moment", "solved_moment_b"}}),
                  reference, into("solved_coefficients", names));
        net.apply(kernel_station_coefficient, n_stations,
                  with(at_stations, {{"moment", "station_air_moment"}}), reference,
                  {{"cm", {{"solved_coefficients", of_stations}}}});

        net.copy("aero_coefficients", range(n_coefficients), "p.aero_coefficients");
        Indices coefficient, input;
        for (int j = 0; j < n_inputs; j++)
            for (int i = 0; i < n_coefficients; i++) coefficient.push_back(i), input.push_back(j);
        net.apply(kernel_taylor_term, input.size(),
                  {{"slope", "p.aero_jacobian"}, {"input", {"aero_inputs", input}},
                   {"about", {"p.aero_inputs", input}}},
                  {}, {{"change", {{"aero_coefficients", coefficient}}}});

        std::map<std::string, Source> coefficients = with(air, {{"drag_frac", "p.wing_drag_frac"}});
        for (int column = 0; const char *name : names)
            coefficients.insert({name, {"aero_coefficients", {column++}}});
        net.apply(kernel_coefficient_load, 1, coefficients, reference,
                  {{"force", {"linear_force_b"}}, {"moment", {"linear_moment_b"}}});
        net.apply(kernel_station_load, n_stations,
                  with(at_stations, {{"cm", {"aero_coefficients", of_stations}}}), reference,
                  {{"moment", {"station_moment"}}});
    }

    /// The forces of the panels, whose edges and flow are the kernel inputs `panel`, spread over
    /// the points of the ribs: the traction of their surfaces, held, and what it lacks.
    void add_surface_loads(const std::map<std::string, Source> &panel) {
        const Indices &panels = surface->panel;
        int n_panels = mesh()->n_panels(), n_pairs = panels.size();
        std::map<std::string, Source> edges;
        for (const char *name : {"le_1", "te_1", "le_2", "te_2", "chord_weight"})
            edges.insert(*panel.find(name));
        add_wing_inflow();
        for (const char *name : {"surface_chordwise", "surface_normal", "surface_moment",
                                 "surface_arm", "surface_net", "residual", "couple"})
            net.add_field(name, 3, n_panels);
        net.add_field("surface_traction", 3, n_pairs);
        std::optional<SurfaceTables> tables;
        if (!is_live()) {
            tables.emplace(*surface);
            net.add_field("pattern_cells", 12, n_panels);
            net.look_up("pattern_cells", {"alpha", "panel_deflection"}, tables->pattern);
        }
        std::map<std::string, Source> flow = edges;
        flow.insert({{"rho", "panel_rho"}, {"inflow", {"wing_inflow", Indices(n_panels, 0)}},
                     {"alpha", "alpha"}, {"deflection", "panel_deflection"},
                     {"cells", is_live() ? "p.live_pattern" : "pattern_cells"}});
        net.apply(kernel_surface_pattern, n_panels, flow, {},
                  {{"chordwise", {"surface_chordwise"}}, {"normal", {"surface_normal"}},
                   {"moment", {"surface_moment"}}, {"arm", {"surface_arm"}}});

        for (const char *name : {"pair_alpha", "pair_deflection"}) net.add_field(name, 1, n_pairs);
        Combination to_pairs, to_panels, to_points, residuals, couples;
        std::map<int, int> column; // of each point
        for (int point : surface->point)
            if (column.emplace(point, loaded.size()).second) loaded.push_back(point);
        for (int k = 0; k < n_pairs; k++) {
            int point = column.at(surface->point[k]);
            to_pairs.push_back({panels[k], k, 1});
            to_panels.push_back({k, panels[k], 1});
            to_points.push_back({k, point, 1});
            residuals.push_back({panels[k], point, surface->residual_share[k]});
            couples.push_back({panels[k], point, surface->couple_share[k]});
        }
        net.combine("pair_alpha", "alpha", to_pairs);
        net.combine("pair_deflection", "panel_deflection", to_pairs);
        if (tables) {
            net.add_field("traction_cells", 8, n_pairs);
            net.look_up("traction_cells", {"pair_alpha", "pair_deflection"}, tables->traction);
        }
        net.apply(kernel_surface_traction, n_pairs,
                  {{"chordwise", {"surface_chordwise", panels}},
                   {"normal", {"surface_normal", panels}}, {"alpha", "pair_alpha"},
                   {"deflection", "pair_deflection"},
                   {"cells", is_live() ? "p.live_traction" : "traction_cells"}},
                  {}, {{"traction", {"surface_traction"}}});

        net.combine("surface_net", "p.held_traction", to_panels);
        edges.insert({{"force_le", "panel_force_le"}, {"force_te", "panel_force_te"},
                      {"net", "surface_net"}, {"moment", "p.held_traction_moment"},
                      {"arm", "p.held_residual_arm"}});
        net.apply(kernel_surface_balance, n_panels, edges, {},
                  {{"residual", {"residual"}}, {"couple", {"couple"}}});
        add_fields(pick(names_of(system.points), loaded), {{"point_force_b", 3}});
        net.combine("point_force_b", "p.held_traction", to_points);
        net.combine("point_force_b", "residual", residuals);
        net.combine("point_force_b", "couple", couples);
        net.apply(kernel_to_world, loaded.size(),
                  {{"axes", {"axes", Indices(loaded.size(), 0)}}, {"force_b", "point_force_b"}},
                  {}, {{"force", {{"force", loaded}}}});
    }

    /// The sum of the forces that the surfaces' points take and their moment about the wing.
    void add_surface_outputs() {
        int n = loaded.size();
        Indices the_wing(n, 0);
        net.add_field("loaded_pos_b", 3, n);
        net.apply(kernel_wing_point, n,
                  {{"pos", {"pos", loaded}}, {"origin", {"wing_pos", the_wing}},
                   {"axes", {"axes", the_wing}}},
                  {}, {{"pos_b", {"loaded_pos_b"}}});
        net.apply(kernel_wing_load, n,
                  {{"pos_b", "loaded_pos_b"}, {"force_b", "point_force_b"}}, {},
                  {{"force", {{"aero_force_b", the_wing}}},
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
        return tube.law.name == "timoshenko" && !soft ? kernel_tube : law("tube", tube.law.name);
    }

    /// Rate of every body's state: the loads of its tubes and of the points riding it.
    void add_bodies(const Riders &riders) {
        const std::vector<Tube> &tubes = system.tubes;
        int n = system.bodies.size();
        add_fields(names_of(system.bodies),
                   {{"body_force", 3}, {"body_moment", 3}, {"carried_mass", 1},
                    {"carried_first", 3}, {"carried_second", 6}, {"carried_apparent_mass", 1},
                    {"body_mass", 1}, {"com_offset", 3}, {"body_inertia", 6}});
        if (auto whole = whole_load())
            for (auto [load, field] : {std::pair(whole->first, "body_force"),
                                       std::pair(whole->second, "body_moment")})
                net.apply(kernel_to_world, 1, {{"axes", "axes"}, {"force_b", load}}, {},
                          {{"force", {{field, {system.wing->body}}}}});
        Indices body_a = column(tubes, &Tube::body_a), body_b = column(tubes, &Tube::body_b);
        std::map<const compiled_kernel *, Indices> by_kernel;
        for (size_t k = 0; k < tubes.size(); k++)
            by_kernel[&tube_kernel(tubes[k])].push_back(k);
        for (const auto &[kernel, which] : by_kernel)
            apply<Tube>(*kernel, which, read_by(*kernel, tube_ends(which)),
                        riders.tubes.of(*kernel, which),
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
            constants.insert(
                {"turned_by_stations",
                 system.wing ? Constant(Source("c.wing_turned_by_stations",
                                               Indices(points.size(), 0)))
                             : Constant(1.0)});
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

    /// The motion of every body that is not fixed, damped against the frame following the wing
    /// where there is one.
    void add_body_rates() {
        Indices moving =
            indices_where(system.bodies, [](const Body &body) { return !body.fixed; });
        std::map<std::string, Source> inputs = frame_for(moving.size());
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
                    {{"follows_wing", system.wing ? 1.0 : 0.0}},
                    {{"vel", {{"d.body_pos", moving}}}, {"acc", {{"d.body_vel", moving}}},
                     {"quat_rate", {{"d.body_quat", moving}}},
                     {"omega_rate", {{"d.body_omega", moving}}}});
    }

    const KiteSystem &system;
    const Environment &environment;
    int n_points;
    Indices free, turning; ///< points, and stations, with a state of their own
    Combination origin, references; ///< of the wing's frame, from the points
    std::optional<PlacedPanels> placed; ///< of a wing of points or a linearized one
    std::optional<SurfaceMap> surface;  ///< of one that flies by the pressure on it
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

std::vector<std::string> section_fields(const AeroMesh &mesh) {
    std::vector<std::string> fields = {"le_b", "te_b", "inflow_b"};
    if (!mesh.deflections.empty()) fields.push_back("panel_deflection");
    return fields;
}

std::vector<std::pair<std::string, std::string>> held_fields(const KiteSystem &system) {
    if (!system.wing || !system.wing->panels()) return {};
    if (system.wing->aero_mode == AeroMode::DIRECT)
        return {{"strut_force_le", "p.held_force_le"}, {"strut_force_te", "p.held_force_te"}};
    if (system.wing->aero_mode == AeroMode::PRESSURE)
        return {{"surface_traction", "p.held_traction"},
                {"surface_moment", "p.held_traction_moment"},
                {"surface_arm", "p.held_residual_arm"}};
    if (system.wing->aero_mode == AeroMode::LINEARIZED)
        return {{"aero_inputs", "p.aero_inputs"}, {"solved_coefficients", "p.aero_coefficients"}};
    return {};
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
void set_by_placed_panels(const Wing &wing, const Network &network,
                          std::vector<double> &values) {
    std::vector<double> placed_wing = evaluated(network, values, {"le_b", "te_b", "panel_rho"});
    auto read = [&](const char *field) -> MatrixXd {
        return network.field(field).read(placed_wing.data());
    };
    MatrixXd le = read("le_b"), te = read("te_b");
    int n_panels = le.cols() - 1;
    MatrixXd placed =
        evaluate(kernel_placed_panel,
                 {le.leftCols(n_panels), te.leftCols(n_panels), le.rightCols(n_panels),
                  te.rightCols(n_panels), read("p.chord_weight"), read("panel_rho")});
    auto of = [&](const char *name) { return rows_of(placed, kernel_placed_panel, name); };
    if (wing.wagner) {
        for (auto [axis, field] : {std::pair("chordwise", "p.mean_chordwise"),
                                   std::pair("normal", "p.mean_normal")})
            network.field(field).write(of(axis).rowwise().mean().normalized(), values.data());
        network.field("p.mean_chord").write(of("chord").rowwise().mean(), values.data());
    }
    const AeroMesh &mesh = *wing.panels();
    MatrixXd mass = wing.apparent_mass_share * of("apparent_mass");
    MatrixXd carried = read("p.apparent_mass");
    for (int section = 0; section <= n_panels; section++)
        for (int panel : {section - 1, section}) {
            if (panel < 0 || panel >= n_panels) continue;
            for (auto [strut, weight] :
                 {std::pair(mesh.strut_left[section], mesh.strut_weight[section]),
                  std::pair(mesh.strut_left[section] + 1, 1 - mesh.strut_weight[section])}) {
                // as a force on the quarter chord is shared
                carried(0, mesh.strut_le[strut]) += 0.75 * 0.5 * weight * mass(0, panel);
                carried(0, mesh.strut_te[strut]) += 0.25 * 0.5 * weight * mass(0, panel);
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
    std::vector<double> pulley_len;
    for (const Pulley &pulley : system.pulleys)
        pulley_len.push_back(system.segments[pulley.first].rest_length);
    set("x.pulley_len", Constant(pulley_len).columns);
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
    const AeroMesh *panels = system.wing ? system.wing->panels() : nullptr;
    if (panels) {
        set("p.chord_weight", Constant(panels->chord_weight).columns);
        set_by_placed_panels(*system.wing, network, values);
    }
    if (panels && system.wing->wagner) {
        std::vector<double> flying = evaluated(network, values, {"steady_lag"});
        set("x.wake_lag", network.field("steady_lag").read(flying.data()));
    }
    auto parameters = values.begin() + network.fields_of("p.").front()->offset;
    return {{values.begin(), parameters},
            {parameters, values.begin() + network.fields_of("c.").front()->offset}};
}

} // namespace symawe
