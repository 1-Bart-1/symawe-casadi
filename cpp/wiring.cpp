#include "wiring.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bodies.h"
#include "lines.h"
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

/// Where each riding point sits, from the bodies' initial pose: on its body, in the body
/// frame; on its tube, the chord fraction and the offset in the tube's frame. Also the rest
/// length [m] of every tube and the rotation of each end body relative to its element.
struct Riders {
    Indices on_body, on_tube;
    MatrixXd anchor, frac, offset, rest_length, rest_rot_a, rest_rot_b;

    explicit Riders(const KiteSystem &system)
        : on_body(indices_where(system.points,
                                [](const Point &p) { return p.body >= 0 && p.tube < 0; })),
          on_tube(indices_where(system.points, [](const Point &p) { return p.tube >= 0; })) {
        MatrixXd points = columns(system.points, &Point::pos);
        MatrixXd bodies = columns(system.bodies, &Body::pos);
        MatrixXd quats = columns(system.bodies, &Body::quat);
        Indices a = column(system.tubes, &Tube::body_a);
        Indices b = column(system.tubes, &Tube::body_b);
        MatrixXd placed = evaluate(kernel_placed_tube,
                                   {columns_at(bodies, a), columns_at(bodies, b),
                                    columns_at(quats, a), columns_at(quats, b)});
        auto of = [](const MatrixXd &stacked, const compiled_kernel &kernel, const char *name) {
            auto [first, size] = output_rows(kernel, name);
            return MatrixXd(stacked.middleRows(first, size));
        };
        rest_length = of(placed, kernel_placed_tube, "rest_length");
        rest_rot_a = of(placed, kernel_placed_tube, "rest_rot_a");
        rest_rot_b = of(placed, kernel_placed_tube, "rest_rot_b");
        MatrixXd axes = of(placed, kernel_placed_tube, "axes");

        Indices body = pick(column(system.points, &Point::body), on_body);
        anchor = evaluate(kernel_placed_on_body,
                          {columns_at(points, on_body), columns_at(bodies, body),
                           columns_at(quats, body)});
        Indices tube = pick(column(system.points, &Point::tube), on_tube);
        MatrixXd on = evaluate(kernel_placed_on_tube,
                               {columns_at(points, on_tube), columns_at(bodies, pick(a, tube)),
                                columns_at(axes, tube), columns_at(rest_length, tube)});
        frac = of(on, kernel_placed_on_tube, "frac");
        offset = of(on, kernel_placed_on_tube, "offset");
    }
};

/// Wires one system, kind of component by kind of component.
class Wiring {
public:
    explicit Wiring(const KiteSystem &system)
        : system(system), environment(system.environment), n_points(system.points.size()),
          free(free_points(system)) {}

    Network run() {
        add_state_fields("x.");
        net.add_field("p.rest_length", 1, system.segments.size(), {}, Order::COLUMNS);
        net.add_field("p.torque", 1, system.winches.size(), {}, Order::COLUMNS);
        int n_panels = mesh() ? mesh()->n_panels() : 0;
        net.add_field("p.induced_vel", 3, n_panels, {}, Order::COLUMNS);
        net.add_field("p.chord_weight", 1, n_panels, {}, Order::COLUMNS);
        add_state_fields("d.");

        add_points();
        std::optional<Riders> riders;
        if (!system.bodies.empty()) {
            riders.emplace(system);
            add_riding_points(*riders);
        }
        add_air();
        add_segments();
        add_pulleys();
        add_winches();
        net.apply(kernel_point_load, n_points,
                  {{"vel", "vel"}, {"wind", "wind"}, {"rho", "rho"}, {"mass", "mass"}},
                  {{"drag_coeff", column(system.points, &Point::drag_coeff)},
                   {"area", column(system.points, &Point::area)}, {"g", environment.g}},
                  {{"load", {"force"}}});
        if (system.wing) add_wing_frame();
        if (mesh()) add_aerodynamics(*mesh());
        net.apply(kernel_point_acceleration, free.size(),
                  {{"force", {"force", free}}, {"mass", {"mass", free}},
                   {"deceleration", {"deceleration", free}}},
                  {}, {{"acc", {"d.vel"}}});
        if (riders) add_bodies(*riders);
        return std::move(net);
    }

private:
    const AeroMesh *mesh() const {
        return system.wing && system.wing->mesh ? &*system.wing->mesh : nullptr;
    }

    void add_state_fields(const std::string &prefix) {
        int n_free = free.size(), n_pulleys = system.pulleys.size();
        int n_bodies = system.bodies.size();
        for (auto [name, size, count] : std::initializer_list<std::tuple<const char *, int, int>>{
                 {"pos", 3, n_free}, {"vel", 3, n_free}, {"pulley_len", 1, n_pulleys},
                 {"pulley_vel", 1, n_pulleys}, {"tether_len", 1, system.tethers.size()},
                 {"winch_vel", 1, system.winches.size()}, {"body_pos", 3, n_bodies},
                 {"body_vel", 3, n_bodies}, {"body_quat", 4, n_bodies},
                 {"body_omega", 3, n_bodies}})
            net.add_field(prefix + name, size, count, {}, Order::COLUMNS);
    }

    void add_points() {
        MatrixXd held = columns(system.points, &Point::pos);
        for (int k = 0; k < n_points; k++)
            if (!system.points[k].fixed) held.col(k).setZero();
        std::vector<double> extra_mass = column(system.points, &Point::extra_mass);
        net.add_field("pos", 3, n_points, held);
        net.add_field("vel", 3, n_points);
        net.add_field("wind", 3, n_points);
        net.add_field("rho", 1, n_points);
        net.add_field("mass", 1, n_points, Constant(extra_mass).columns);
        net.add_field("force", 3, n_points);
        net.add_field("deceleration", 3, n_points);
        net.copy("pos", free, "x.pos");
        net.copy("vel", free, "x.vel");
        net.copy("d.pos", range(free.size()), "x.vel");
    }

    void add_air() {
        static const compiled_kernel *const BY_PROFILE_LAW[] = {
            &kernel_atmosphere_constant, &kernel_atmosphere_exponential,
            &kernel_atmosphere_logarithmic, &kernel_atmosphere_exponential_logarithmic};
        int law = environment.profile_law;
        if (law < 0 || law >= int(std::size(BY_PROFILE_LAW)))
            throw std::invalid_argument("the wind has no profile law " + std::to_string(law));
        net.apply(*BY_PROFILE_LAW[law], n_points, {{"pos", "pos"}},
                  {{"wind_ground", environment.wind_ground}, {"h_ref", environment.h_ref},
                   {"alpha", environment.alpha}, {"z0", environment.z0},
                   {"rho_0", environment.rho_0}, {"temp_ref", environment.temp_ref},
                   {"height_ground", environment.height_ground}},
                  {{"wind", {"wind"}}, {"rho", {"rho"}}});
    }

    double rope_length(const Pulley &pulley) const {
        return system.segments[pulley.first].rest_length
               + system.segments[pulley.second].rest_length;
    }

    /// The segments' rest lengths, from the pulley or tether each belongs to or, where it has
    /// none, from the parameters; a pulley's segment follows the pulley.
    void add_rest_lengths() {
        int n = system.segments.size();
        MatrixXd base = MatrixXd::Zero(1, n);
        std::vector<char> follows_pulley(n, 0), follows_any(n, 0);
        Indices first = column(system.pulleys, &Pulley::first);
        Indices second = column(system.pulleys, &Pulley::second);
        for (const Pulley &pulley : system.pulleys) {
            base(0, pulley.second) = rope_length(pulley);
            for (int k : {pulley.first, pulley.second}) follows_pulley[k] = follows_any[k] = 1;
        }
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
        net.add_field("rest_length", 1, n, base);
        net.add_field("rest_rate", 1, n);
        net.add_field("tether_vel", 1, system.tethers.size());
        net.combine("rest_length", "p.rest_length", prescribed);
        Combination reeled;
        for (int k : reeling()) reeled.push_back({k, system.winches[k].tether, 1});
        net.combine("tether_vel", "x.winch_vel", reeled);
        net.copy("d.tether_len", range(system.tethers.size()), "tether_vel");
        net.copy("d.pulley_len", range(system.pulleys.size()), "x.pulley_vel");
        for (auto [target, of_pulley, of_tether] :
             {std::tuple("rest_length", "x.pulley_len", "x.tether_len"),
              std::tuple("rest_rate", "x.pulley_vel", "tether_vel")}) {
            net.copy(target, first, of_pulley);
            net.copy(target, second, of_pulley, -1);
            net.combine(target, of_tether, of_tethers);
        }
    }

    void add_segments() {
        const std::vector<Segment> &segments = system.segments;
        add_rest_lengths();
        net.add_field("tension", 1, segments.size());
        net.add_field("spring", 3, segments.size());
        Indices src = column(segments, &Segment::src), dst = column(segments, &Segment::dst);
        std::vector<double> drag_coeff;
        for (const Segment &segment : segments)
            drag_coeff.push_back(segment.has_drag ? environment.cd_tether : 0);
        net.apply(kernel_segment, segments.size(),
                  {{"pos_src", {"pos", src}}, {"pos_dst", {"pos", dst}},
                   {"vel_src", {"vel", src}}, {"vel_dst", {"vel", dst}},
                   {"wind_src", {"wind", src}}, {"wind_dst", {"wind", dst}},
                   {"rest_length", "rest_length"}, {"rest_rate", "rest_rate"}},
                  {{"unit_stiffness", column(segments, &Segment::unit_stiffness)},
                   {"unit_damping", column(segments, &Segment::unit_damping)},
                   {"compression_frac", column(segments, &Segment::compression_frac)},
                   {"compression_damping_frac",
                    column(segments, &Segment::compression_damping_frac)},
                   {"diameter", column(segments, &Segment::diameter)},
                   {"drag_coeff", drag_coeff},
                   {"density", column(segments, &Segment::density)},
                   {"rho_0", environment.rho_0}, {"temp_ref", environment.temp_ref},
                   {"height_ground", environment.height_ground}},
                  {{"tension", {"tension"}},
                   {"spring", {{"force", src}, {"force", dst, -1.0}, "spring"}},
                   {"end_drag", {{"force", src}, {"force", dst}}},
                   {"end_mass", {{"mass", src}, {"mass", dst}}}});
    }

    void add_pulleys() {
        const std::vector<Pulley> &pulleys = system.pulleys;
        std::vector<double> rope_mass;
        for (const Pulley &pulley : pulleys) {
            const Segment &rope = system.segments[pulley.first];
            rope_mass.push_back(rope_length(pulley) * rope.density * rope.cross_section());
        }
        net.apply(kernel_pulley, pulleys.size(),
                  {{"tension_1", {"tension", column(pulleys, &Pulley::first)}},
                   {"tension_2", {"tension", column(pulleys, &Pulley::second)}},
                   {"pulley_vel", "x.pulley_vel"}},
                  {{"rope_mass", rope_mass}, {"efficiency", column(pulleys, &Pulley::efficiency)},
                   {"damping", column(pulleys, &Pulley::damping)},
                   {"friction_epsilon", column(pulleys, &Pulley::friction_epsilon)}},
                  {{"acc", {"d.pulley_vel"}}});
    }

    /// The winches whose brake is off.
    Indices reeling() const {
        return indices_where(system.winches, [](const Winch &winch) { return !winch.brake; });
    }

    /// Winches, each pulled by its tether's segments that end at its point.
    void add_winches() {
        std::vector<Winch> winches = pick(system.winches, reeling());
        net.add_field("winch_pull", 3, system.winches.size());
        Combination pulls;
        for (int w : reeling()) {
            const Winch &winch = system.winches[w];
            for (int k : system.tethers[winch.tether].segments) {
                const Segment &segment = system.segments[k];
                double pull = (segment.src == winch.point) - (segment.dst == winch.point);
                pulls.push_back({k, w, pull});
            }
        }
        net.combine("winch_pull", "spring", pulls);
        net.apply(kernel_winch, winches.size(),
                  {{"pull", {"winch_pull", reeling()}}, {"reel_vel", {"x.winch_vel", reeling()}},
                   {"torque", {"p.torque", reeling()}}},
                  {{"drum_radius", column(winches, &Winch::drum_radius)},
                   {"gear_ratio", column(winches, &Winch::gear_ratio)},
                   {"inertia", column(winches, &Winch::inertia)},
                   {"coulomb_friction", column(winches, &Winch::coulomb_friction)},
                   {"viscous_friction", column(winches, &Winch::viscous_friction)},
                   {"friction_epsilon", column(winches, &Winch::friction_epsilon)}},
                  {{"acc", {{"d.winch_vel", reeling()}}}});
    }

    /// The body frame of the wing, fitted to its reference points, and the damping of the
    /// points against the frame that follows the wing.
    void add_wing_frame() {
        const Wing &wing = *system.wing;
        Combination origin, references;
        for (auto [point, weight] : wing.origin) origin.push_back({point, 0, weight});
        int group = 0;
        std::map<std::string, Source> inputs;
        for (auto [name, points] :
             {std::pair("z_from", &wing.z_from), std::pair("z_to", &wing.z_to),
              std::pair("y_from", &wing.y_from), std::pair("y_to", &wing.y_to)}) {
            for (auto [point, weight] : *points) references.push_back({point, group, weight});
            inputs.insert({name, {"reference_pos", {group}}});
            inputs.insert({std::string(name) + "_vel", {"reference_vel", {group}}});
            group++;
        }
        for (std::string name : {"pos", "vel"}) {
            net.add_field("wing_" + name, 3, 1);
            net.add_field("reference_" + name, 3, group);
            net.combine("wing_" + name, name, origin);
            net.combine("reference_" + name, name, references);
        }
        net.add_field("axes", 9, 1);
        net.add_field("omega_b", 3, 1);
        net.apply(kernel_wing_frame, 1, inputs, {},
                  {{"axes", {"axes"}}, {"omega_b", {"omega_b"}}});
        Indices damped = indices_where(system.points, [](const Point &point) {
            return point.free() && !point.damping_b.isZero(0);
        });
        Indices the_wing(damped.size(), 0);
        net.apply(kernel_frame_damping, damped.size(),
                  {{"pos", {"pos", damped}}, {"vel", {"vel", damped}},
                   {"wing_pos", {"wing_pos", the_wing}}, {"wing_vel", {"wing_vel", the_wing}},
                   {"base", {"pos", Indices(damped.size(), wing.base_point)}},
                   {"axes", {"axes", the_wing}}, {"omega_b", {"omega_b", the_wing}}},
                  {{"damping_b", columns_at(columns(system.points, &Point::damping_b), damped)}},
                  {{"deceleration", {{"deceleration", damped}}}});
    }

    /// The wing's panels between sections blended from its struts, and their forces back on the
    /// struts' points.
    void add_aerodynamics(const AeroMesh &mesh) {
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

        Combination blend, to_panels, to_struts;
        for (int section = 0; section <= n_panels; section++) {
            int strut = mesh.strut_left[section];
            double weight = mesh.strut_weight[section];
            blend.push_back({strut, section, weight});
            blend.push_back({strut + 1, section, 1 - weight});
        }
        for (const Entry &entry : blend)
            for (int panel : {entry.target - 1, entry.target})
                if (panel >= 0 && panel < n_panels) {
                    to_panels.push_back({entry.source, panel, 0.5 * entry.weight});
                    to_struts.push_back({panel, entry.source, 0.5 * entry.weight});
                }
        Indices the_wing(n_struts, 0);
        net.apply(kernel_strut, n_struts,
                  {{"pos_le", {"pos", mesh.strut_le}}, {"pos_te", {"pos", mesh.strut_te}},
                   {"vel_le", {"vel", mesh.strut_le}}, {"vel_te", {"vel", mesh.strut_te}},
                   {"wind_le", {"wind", mesh.strut_le}}, {"wind_te", {"wind", mesh.strut_te}},
                   {"rho_le", {"rho", mesh.strut_le}}, {"rho_te", {"rho", mesh.strut_te}},
                   {"axes", {"axes", the_wing}}, {"origin", {"wing_pos", the_wing}}},
                  {{"inflow_le_frac", mesh.inflow_le_frac}},
                  {{"le", {"strut_le"}}, {"te", {"strut_te"}}, {"inflow", {"strut_inflow"}},
                   {"rho", {"strut_rho"}}});
        net.combine("le_b", "strut_le", blend);
        net.combine("te_b", "strut_te", blend);
        net.combine("inflow_b", "strut_inflow", to_panels);
        net.combine("panel_rho", "strut_rho", to_panels);
        Indices left = range(n_panels), right = range(n_panels, 1);
        std::map<std::string, Source> panel = {
            {"le_1", {"le_b", left}}, {"te_1", {"te_b", left}}, {"le_2", {"le_b", right}},
            {"te_2", {"te_b", right}}, {"inflow", "inflow_b"}, {"induced_vel", "p.induced_vel"},
            {"chord_weight", "p.chord_weight"}};
        net.apply(kernel_panel_alpha, n_panels, panel, {}, {{"alpha", {"alpha"}}});
        net.look_up("polar_lines", "alpha", {mesh.alpha_grid, {mesh.cl, mesh.cd, mesh.cm}});
        panel.insert({"rho", "panel_rho"});
        panel.insert({"polar_lines", "polar_lines"});
        net.apply(kernel_panel_load, n_panels, panel,
                  {{"spanwise", mesh.spanwise_b}, {"force_scale", mesh.force_scale}},
                  {{"force_le", {"panel_force_le"}}, {"force_te", {"panel_force_te"}}});
        for (auto [edge, points] : {std::pair("le", &mesh.strut_le),
                                    std::pair("te", &mesh.strut_te)}) {
            std::string on_strut = std::string("strut_force_") + edge;
            net.combine(on_strut, std::string("panel_force_") + edge, to_struts);
            net.apply(kernel_to_world, n_struts,
                      {{"axes", {"axes", the_wing}}, {"force_b", on_strut.c_str()}}, {},
                      {{"force", {{"force", *points}}}});
        }
        net.eliminate_first = {"panel_rho", "inflow_b", "le_b", "te_b", "panel_force_le",
                               "panel_force_te"};
    }

    /// The states of the two bodies of the tubes `which`, as a tube kernel reads them.
    std::map<std::string, Source> tube_ends(const Indices &which) const {
        std::map<std::string, Source> ends;
        for (auto [side, bodies] : {std::pair("_a", column(system.tubes, &Tube::body_a)),
                                    std::pair("_b", column(system.tubes, &Tube::body_b))})
            for (auto [name, state] :
                 {std::pair("pos", "x.body_pos"), std::pair("vel", "x.body_vel"),
                  std::pair("quat", "x.body_quat"), std::pair("omega_b", "x.body_omega")})
                ends.insert({std::string(name) + side, {state, pick(bodies, which)}});
        return ends;
    }

    /// Position and velocity of every point riding a body or a tube.
    void add_riding_points(const Riders &riders) {
        Indices body = pick(column(system.points, &Point::body), riders.on_body);
        Indices tube = pick(column(system.points, &Point::tube), riders.on_tube);
        net.apply(kernel_body_point, body.size(),
                  {{"body_pos", {"x.body_pos", body}}, {"body_vel", {"x.body_vel", body}},
                   {"quat", {"x.body_quat", body}}, {"omega_b", {"x.body_omega", body}}},
                  {{"anchor", riders.anchor}},
                  {{"pos", {{"pos", riders.on_body}}}, {"vel", {{"vel", riders.on_body}}}});
        net.apply(kernel_tube_point, tube.size(), tube_ends(tube),
                  {{"rest_rot_a", columns_at(riders.rest_rot_a, tube)},
                   {"rest_rot_b", columns_at(riders.rest_rot_b, tube)}, {"frac", riders.frac},
                   {"offset", riders.offset}},
                  {{"pos", {{"pos", riders.on_tube}}}, {"vel", {{"vel", riders.on_tube}}}});
    }

    /// Rate of every body's state: the loads of its tubes and of the points riding it.
    void add_bodies(const Riders &riders) {
        const std::vector<Tube> &tubes = system.tubes;
        int n = system.bodies.size();
        net.add_field("body_force", 3, n);
        net.add_field("body_moment", 3, n);
        net.add_field("carried_mass", 1, n);
        Indices body_a = column(tubes, &Tube::body_a), body_b = column(tubes, &Tube::body_b);
        net.apply(kernel_tube, tubes.size(), tube_ends(range(tubes.size())),
                  {{"rest_rot_a", riders.rest_rot_a}, {"rest_rot_b", riders.rest_rot_b},
                   {"rest_length", riders.rest_length},
                   {"shear_coeff", column(tubes, &Tube::shear_coeff)},
                   {"axial_stiffness", column(tubes, &Tube::axial_stiffness)},
                   {"shear_stiffness", column(tubes, &Tube::shear_stiffness)},
                   {"torsion_stiffness", column(tubes, &Tube::torsion_stiffness)},
                   {"bending_stiffness", column(tubes, &Tube::bending_stiffness)},
                   {"damping", column(tubes, &Tube::damping)}},
                  {{"force_a", {{"body_force", body_a}}}, {"moment_a", {{"body_moment", body_a}}},
                   {"force_b", {{"body_force", body_b}}},
                   {"moment_b", {{"body_moment", body_b}}}});
        Indices carried = riders.on_body, carrier;
        std::vector<double> share(carried.size(), 1.0);
        for (int k : carried) carrier.push_back(system.points[k].body);
        for (size_t j = 0; j < riders.on_tube.size(); j++) {
            int k = riders.on_tube[j];
            const Tube &tube = tubes[system.points[k].tube];
            for (auto [body, part] : {std::pair(tube.body_a, 1 - riders.frac(0, j)),
                                      std::pair(tube.body_b, riders.frac(0, j))}) {
                carried.push_back(k), carrier.push_back(body), share.push_back(part);
            }
        }
        net.apply(kernel_rider_load, carried.size(),
                  {{"pos", {"pos", carried}}, {"body_pos", {"x.body_pos", carrier}},
                   {"force", {"force", carried}}, {"mass", {"mass", carried}}},
                  {{"share", share}},
                  {{"force", {{"body_force", carrier}}}, {"moment", {{"body_moment", carrier}}},
                   {"mass", {{"carried_mass", carrier}}}});
        std::vector<double> moving;
        for (const Body &body : system.bodies) moving.push_back(!body.fixed);
        net.apply(kernel_body_rates, n,
                  {{"vel", "x.body_vel"}, {"quat", "x.body_quat"}, {"omega_b", "x.body_omega"},
                   {"force", "body_force"}, {"moment", "body_moment"},
                   {"carried_mass", "carried_mass"}},
                  {{"mass", column(system.bodies, &Body::mass)},
                   {"inertia", columns(system.bodies, &Body::inertia)}, {"g", environment.g},
                   {"moving", moving}},
                  {{"vel", {"d.body_pos"}}, {"acc", {"d.body_vel"}},
                   {"quat_rate", {"d.body_quat"}}, {"omega_rate", {"d.body_omega"}}});
    }

    const KiteSystem &system;
    const Environment &environment;
    int n_points;
    Indices free;
    Network net;
};

} // namespace

Network wire(const KiteSystem &system) { return Wiring(system).run(); }

Indices free_points(const KiteSystem &system) {
    return indices_where(system.points, [](const Point &point) { return point.free(); });
}

std::vector<double> initial_state(const KiteSystem &system, const Network &network) {
    std::vector<double> x = network.base();
    auto set = [&](const char *field, const MatrixXd &columns) {
        network.field(field).write(columns, x.data());
    };
    set("x.pos", columns_at(columns(system.points, &Point::pos), free_points(system)));
    std::vector<double> pulley_len;
    for (const Pulley &pulley : system.pulleys)
        pulley_len.push_back(system.segments[pulley.first].rest_length);
    set("x.pulley_len", Constant(pulley_len).columns);
    set("x.tether_len", Constant(column(system.tethers, &Tether::length)).columns);
    set("x.body_pos", columns(system.bodies, &Body::pos));
    set("x.body_quat", columns(system.bodies, &Body::quat));
    x.resize(network.field("p.rest_length").offset);
    return x;
}

std::vector<double> initial_parameters(const KiteSystem &system, const Network &network) {
    std::vector<double> values = network.base();
    network.field("p.rest_length")
        .write(Constant(column(system.segments, &Segment::rest_length)).columns, values.data());
    if (system.wing && system.wing->mesh)
        network.field("p.chord_weight")
            .write(Constant(system.wing->mesh->chord_weight).columns, values.data());
    int first = network.field("p.rest_length").offset, last = network.field("d.pos").offset;
    return {values.begin() + first, values.begin() + last};
}

} // namespace symawe
